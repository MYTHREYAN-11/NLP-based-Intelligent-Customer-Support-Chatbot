"""Context-aware Dialogue Manager combining Intent, Sentiment, Entities, and Store State."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import INTENT_CONFIDENCE_THRESHOLD
from src.ecommerce.store_service import StoreService
from src.nlp.intent_classifier import IntentClassifier, IntentPrediction
from src.nlp.preprocessing import ExtractedEntities, clean_text, extract_entities
from src.nlp.sentiment_analyzer import SentimentAnalyzer, SentimentPrediction


HUMAN_HANDOFF_CUES = (
    "human agent",
    "speak to a human",
    "talk to a human",
    "real person",
    "live agent",
    "escalate",
    "support specialist",
    "representative",
)


@dataclass
class ChatTurnResult:
    """Complete structured output for a single user-bot conversation turn."""

    reply: str
    intent: str
    intent_confidence: float
    intent_probabilities: Dict[str, float]
    sentiment: str
    sentiment_confidence: float
    sentiment_scores: Dict[str, float]
    entities: Dict[str, Any]
    suggested_actions: List[str] = field(default_factory=list)
    escalation_recommended: bool = False
    out_of_scope: bool = False
    support_ticket: Optional[Dict[str, Any]] = None


class DialogueManager:
    """Orchestrates NLP inference and e-commerce support workflow responses."""

    def __init__(
        self,
        intent_classifier: IntentClassifier,
        sentiment_analyzer: SentimentAnalyzer,
        store_service: StoreService,
        confidence_threshold: float = INTENT_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.intent_classifier = intent_classifier
        self.sentiment_analyzer = sentiment_analyzer
        self.store = store_service
        self.confidence_threshold = confidence_threshold
        # Per-session lightweight memory keyed by session_id
        self.sessions: Dict[str, Dict[str, Optional[str]]] = {}

    def reset_session(self, session_id: str = "default") -> None:
        self.sessions.pop(session_id, None)

    def _get_session(self, session_id: str) -> Dict[str, Optional[str]]:
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "last_order_id": None,
                "last_sku": None,
                "last_email": None,
            }
        return self.sessions[session_id]

    def handle_message(self, message: str, session_id: str = "default") -> ChatTurnResult:
        """Process a customer message through NLP models and generate a tailored reply."""
        cleaned = clean_text(message)
        intent_pred: IntentPrediction = self.intent_classifier.predict(cleaned)
        sentiment_pred: SentimentPrediction = self.sentiment_analyzer.predict(cleaned)
        entities: ExtractedEntities = extract_entities(cleaned)

        session = self._get_session(session_id)
        if entities.order_id:
            session["last_order_id"] = entities.order_id
        if entities.sku:
            session["last_sku"] = entities.sku
        if entities.email:
            session["last_email"] = entities.email

        effective_order_id = entities.order_id or session.get("last_order_id")
        effective_sku = entities.sku or session.get("last_sku")
        effective_email = entities.email or session.get("last_email")

        has_domain_entity = bool(entities.order_id or entities.sku or entities.email)
        lowered = cleaned.lower()
        wants_human = any(cue in lowered for cue in HUMAN_HANDOFF_CUES)

        out_of_scope = False
        support_ticket: Optional[Dict[str, Any]] = None
        escalation = (
            sentiment_pred.sentiment == "Negative"
            and sentiment_pred.confidence >= 0.65
        ) or wants_human

        if wants_human:
            support_ticket = self.store.create_support_ticket(
                session_id=session_id,
                intent=intent_pred.intent,
                sentiment=sentiment_pred.sentiment,
                message=cleaned,
                order_id=effective_order_id,
                email=effective_email,
                priority="High" if sentiment_pred.sentiment == "Negative" else "Normal",
            )
            body = (
                f"I've escalated your request to a senior support specialist.\n"
                f"- **Support Ticket:** `{support_ticket['ticket_id']}`\n"
                f"- **Priority:** {support_ticket['priority']}\n"
                f"- **Detected Topic:** {intent_pred.intent}\n"
                f"- **Status:** {support_ticket['status']}\n\n"
                "An agent will review your conversation context and follow up shortly."
            )
            actions = ["Track ORD-1001", "Browse products"]
        elif intent_pred.confidence < self.confidence_threshold and not has_domain_entity:
            out_of_scope = True
            body = (
                "I'm specialized in NovaCart customer support. I can help with orders, refunds, payments, delivery, products and accounts.\n\n"
                "Try asking:\n"
                "- **Order Tracking & Delivery** (`Where is my order ORD-1001?`)\n"
                "- **Cancellations & Refunds** (`Cancel order ORD-1002`, `Refund ORD-1004`)\n"
                "- **Payment Issues & Account Help** (`ORD-1005`, `priya.sharma@example.com`)\n"
                "- **Product Specifications** (`Tell me about Nova ANC Headphones`)"
            )
            actions = [
                "Where is my order ORD-1001?",
                "Tell me about Nova ANC Headphones",
                "Speak to a human agent",
            ]
        else:
            body, actions = self._dispatch_intent(
                intent=intent_pred.intent,
                message=cleaned,
                order_id=effective_order_id,
                sku=effective_sku,
                email=effective_email,
            )
            if escalation:
                support_ticket = self.store.create_support_ticket(
                    session_id=session_id,
                    intent=intent_pred.intent,
                    sentiment=sentiment_pred.sentiment,
                    message=cleaned,
                    order_id=effective_order_id,
                    email=effective_email,
                    priority="High",
                )

        reply = self._apply_sentiment_tone(
            body=body,
            intent=intent_pred.intent,
            sentiment=sentiment_pred.sentiment,
            confidence=sentiment_pred.confidence,
            support_ticket=support_ticket if not wants_human else None,
            out_of_scope=out_of_scope,
        )

        return ChatTurnResult(
            reply=reply,
            intent="Out of Scope" if out_of_scope else intent_pred.intent,
            intent_confidence=intent_pred.confidence,
            intent_probabilities=intent_pred.probabilities,
            sentiment=sentiment_pred.sentiment,
            sentiment_confidence=sentiment_pred.confidence,
            sentiment_scores=sentiment_pred.scores,
            entities={
                "order_id": entities.order_id,
                "sku": entities.sku,
                "email": entities.email,
                "product_keywords": entities.product_keywords,
            },
            suggested_actions=actions,
            escalation_recommended=escalation,
            out_of_scope=out_of_scope,
            support_ticket=support_ticket,
        )

    def _apply_sentiment_tone(
        self,
        body: str,
        intent: str,
        sentiment: str,
        confidence: float,
        support_ticket: Optional[Dict[str, Any]] = None,
        out_of_scope: bool = False,
    ) -> str:
        if out_of_scope:
            return body

        if sentiment == "Negative":
            prefix = (
                "I'm really sorry to hear you're having a frustrating experience — "
                "I want to help resolve this for you right away.\n\n"
            )
            suffix = (
                f"\n\nI've also created priority escalation ticket **`{support_ticket['ticket_id']}`** "
                "so a senior specialist can step in if needed."
                if support_ticket is not None
                else (
                    "\n\nIf you'd like, I can also escalate this directly to a senior "
                    "support specialist."
                    if confidence >= 0.75 and intent != "General Enquiry"
                    else ""
                )
            )
            return f"{prefix}{body}{suffix}"

        if sentiment == "Positive" and intent != "General Enquiry":
            return f"Thank you for your kind words! Here's what I found for you:\n\n{body}"

        return body

    def _dispatch_intent(
        self,
        intent: str,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        handlers = {
            "Order Tracking": self._handle_order_tracking,
            "Order Cancellation": self._handle_order_cancellation,
            "Refund": self._handle_refund,
            "Product Information": self._handle_product_info,
            "Payment Issue": self._handle_payment_issue,
            "Delivery Enquiry": self._handle_delivery_enquiry,
            "Account Support": self._handle_account_support,
            "General Enquiry": self._handle_general_enquiry,
        }
        handler = handlers.get(intent, self._handle_general_enquiry)
        return handler(message=message, order_id=order_id, sku=sku, email=email)

    def _handle_order_tracking(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        if order_id:
            order = self.store.get_order(order_id)
            if not order:
                return (
                    f"I couldn't find an order with ID **{order_id}**. "
                    "Please double-check your order number (for example: `ORD-1001` through `ORD-1005`).",
                    ["Track ORD-1001", "Track ORD-1002", "Track ORD-1003"],
                )
            return (
                f"**Order {order['order_id']}** ({order['item']}):\n"
                f"- **Status:** {order['status']}\n"
                f"- **Carrier:** {order['carrier']}\n"
                f"- **Tracking Number:** `{order['tracking_number']}`\n"
                f"- **Estimated Delivery:** {order['estimated_delivery']}\n"
                f"- **Shipping Address:** {order['shipping_address']}",
                ["Check delivery policy", "Request refund", "Cancel order"],
            )

        return (
            "I'd be happy to check your order status! Please share your **Order ID** "
            "(for example, `ORD-1001`, `ORD-1002`, or `ORD-1003`) and I'll pull up live tracking details.",
            ["Track ORD-1001", "Track ORD-1002", "Track ORD-1003"],
        )

    def _handle_order_cancellation(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        if not order_id:
            return (
                "I can help you cancel an eligible order that hasn't shipped yet. "
                "Please provide your **Order ID** (e.g., `ORD-1002` is currently processing).",
                ["Cancel ORD-1002", "Cancel ORD-1001", "Check return policy"],
            )

        result = self.store.cancel_order(order_id)
        if not result["ok"]:
            reason = result["reason"]
            if reason == "not_found":
                return (
                    f"I couldn't locate order **{order_id}**. Please verify the order ID and try again.",
                    ["Track ORD-1001", "Cancel ORD-1002"],
                )
            order = result["order"]
            if reason == "already_cancelled":
                return (
                    f"Order **{order_id}** ({order['item']}) is already **Cancelled** "
                    f"(Refund status: {order['refund_status']}).",
                    ["Check refund status", "Browse products"],
                )
            return (
                f"Order **{order_id}** ({order['item']}) is currently **{order['status']}**, so it can no longer be "
                "cancelled before dispatch. Once it arrives, you can initiate an instant return for a full refund within 30 days.",
                [f"Request refund for {order_id}", f"Track {order_id}"],
            )

        order = result["order"]
        return (
            f"Order **{order_id}** ({order['item']}) has been **Cancelled**.\n"
            f"- **Updated Status:** {order['status']}\n"
            f"- **Refund Status:** {order['refund_status']}\n"
            "A confirmation email has been queued for your inbox.",
            ["Track another order", "Browse products"],
        )

    def _handle_refund(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        if not order_id:
            return (
                f"Our **{self.store.company['return_window_days']}-day hassle-free return policy** covers full refunds "
                "back to your original payment method within **3–5 business days** after approval. "
                "Please share your **Order ID** (e.g., `ORD-1004`) to start or check your refund.",
                ["Request refund for ORD-1004", "Request refund for ORD-1003", "What is your return policy?"],
            )

        result = self.store.request_refund(order_id)
        if not result["ok"]:
            reason = result["reason"]
            if reason == "not_found":
                return (
                    f"I couldn't find order **{order_id}** in our system. Please double-check the order number.",
                    ["Request refund for ORD-1004", "Track ORD-1001"],
                )
            order = result["order"]
            if reason == "already_requested":
                return (
                    f"A refund is already active for **{order_id}** ({order['item']}):\n"
                    f"- **Refund Status:** {order['refund_status']}",
                    [f"Track {order_id}", "Speak to a human agent"],
                )
            return (
                f"Order **{order_id}** has payment status **{order['payment_status']}**, so no captured charge needs refunding. "
                "If you see a temporary bank hold, it automatically drops within 2–3 business days.",
                ["Help with payment failure", "Check another order"],
            )

        order = result["order"]
        return (
            f"Your refund request for **{order_id}** ({order['item']} — **${order['total']:.2f}**) is approved!\n"
            f"- **Refund Ticket:** `{result['ticket']}`\n"
            f"- **Status:** {order['refund_status']}\n"
            f"- **Payment Method:** {order['payment_status']}",
            ["Track another order", "Thank you!"],
        )

    def _handle_product_info(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        product = self.store.get_product(sku) if sku else self.store.find_product_by_query(message)
        if product:
            availability = f"In Stock ({product['stock_count']} units)" if product["in_stock"] else "Out of Stock"
            colors = ", ".join(product["colors"])
            return (
                f"**{product['name']}** (`{product['sku']}`) — **${product['price']:.2f}**\n"
                f"- **Availability:** {availability}\n"
                f"- **Warranty:** {product['warranty']}\n"
                f"- **Colors:** {colors}\n"
                f"- **Specs:** {product['specs']}",
                ["Check shipping options", "What is your warranty policy?", "Browse other products"],
            )

        catalog_lines = [
            f"- **{p['name']}** (`{p['sku']}`) — ${p['price']:.2f} ({p['category']})"
            for p in self.store.list_products()
        ]
        return (
            "Here are our featured products — ask me about any item for full specs, stock, or warranty:\n"
            + "\n".join(catalog_lines),
            [
                "Tell me about Nova ANC Headphones",
                "Specs for ErgoRise Standing Desk",
                "Battery life of Pulse Smartwatch",
            ],
        )

    def _handle_payment_issue(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        lowered = message.lower()
        if order_id:
            order = self.store.get_order(order_id)
            if order:
                return (
                    f"Payment status for **{order['order_id']}** ({order['item']} — **${order['total']:.2f}**):\n"
                    f"- **Payment Status:** {order['payment_status']}\n"
                    "- **Next Step:** If your card was declined or timed out, verify your billing ZIP/3D-Secure prompt "
                    "and retry payment from **My Orders → Complete Payment**, or switch to PayPal / Apple Pay.",
                    ["Cancel ORD-1005", "What payment methods do you accept?"],
                )

        if "double" in lowered or "twice" in lowered or "duplicate" in lowered or "deducted" in lowered:
            return (
                "If you see a duplicate or pending charge after a failed checkout, one entry is usually a temporary "
                "authorization hold that clears automatically within **24–72 hours**. Please share your **Order ID** "
                "(e.g., `ORD-1005`) so I can audit the transaction and trigger an immediate release if settled.",
                ["Check payment for ORD-1005", "Request a refund"],
            )

        return (
            "I can help resolve payment issues! Common fixes:\n"
            "1. **Declined Card / Timeout:** Confirm your billing ZIP, CVV, and bank 3D-Secure verification.\n"
            "2. **Promo Code Not Applying:** Codes apply to full-priced items before tax/shipping.\n"
            "3. **Accepted Methods:** Visa, Mastercard, Amex, PayPal, Apple Pay, and UPI.\n\n"
            "Share an **Order ID** (like `ORD-1005`) if you'd like me to inspect a specific failed payment.",
            ["Check payment for ORD-1005", "Request invoice or refund"],
        )

    def _handle_delivery_enquiry(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        if order_id:
            order = self.store.get_order(order_id)
            if order:
                return (
                    f"Delivery details for **{order['order_id']}** ({order['item']}):\n"
                    f"- **Current Status:** {order['status']}\n"
                    f"- **Courier:** {order['carrier']} (`{order['tracking_number']}`)\n"
                    f"- **ETA:** {order['estimated_delivery']}\n"
                    f"- **Destination:** {order['shipping_address']}",
                    [f"Request refund for {order_id}", "Change delivery address"],
                )

        return (
            f"We offer **Free Standard Shipping** on orders over **${self.store.company['free_shipping_threshold']:.0f}** "
            "(3–5 business days) and **Express Next-Day Delivery** ($12.99). "
            "If your parcel is delayed or marked delivered but missing, share your **Order ID** (e.g., `ORD-1003`) "
            "so I can check carrier scans or open a courier trace.",
            ["Check delivery for ORD-1003", "Track ORD-1001", "Request refund"],
        )

    def _handle_account_support(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        if email:
            result = self.store.unlock_customer_account(email)
            if not result["ok"]:
                return (
                    f"I couldn't find an account matching `{email}`. "
                    "Try one of our demo accounts: `alex.morgan@example.com` or `priya.sharma@example.com`.",
                    ["Check account priya.sharma@example.com", "Check account alex.morgan@example.com"],
                )
            customer = result["customer"]
            action_note = (
                "Your account is active and in good standing."
                if result["already_active"]
                else "I've unlocked your account and sent a fresh password-reset link to your email!"
            )
            return (
                f"**Account Profile — {customer['name']}** (`{customer['email']}`)\n"
                f"- **Tier:** {customer['tier']} ({customer['loyalty_points']} points)\n"
                f"- **Status:** {customer['account_status']}\n"
                f"- **2FA Enabled:** {'Yes' if customer['two_factor_enabled'] else 'No'}\n\n"
                f"{action_note}",
                ["Track my order", "Browse products"],
            )

        return (
            "I can help with password resets, locked accounts, 2FA troubleshooting, and profile updates! "
            "Share your **account email** (for example, `priya.sharma@example.com` or `alex.morgan@example.com`) "
            "to inspect or unlock your account.",
            ["Check account priya.sharma@example.com", "Check account alex.morgan@example.com"],
        )

    def _handle_general_enquiry(
        self,
        message: str,
        order_id: Optional[str],
        sku: Optional[str],
        email: Optional[str],
    ) -> tuple[str, List[str]]:
        lowered = message.lower()
        company = self.store.company

        if any(word in lowered for word in ("thank", "thanks", "awesome", "great", "love", "appreciate")):
            return (
                f"You're very welcome! I'm always here if you need help with orders, deliveries, "
                f"refunds, payments, or products at **{company['name']}**.",
                ["Track ORD-1001", "Browse products"],
            )

        if "return policy" in lowered or "warranty" in lowered:
            return (
                f"**{company['name']} Policies:**\n"
                f"- **Returns & Refunds:** {company['return_window_days']}-day hassle-free returns; refunds process in 3–5 business days.\n"
                f"- **Free Shipping:** On all orders over ${company['free_shipping_threshold']:.0f}.\n"
                f"- **Support Hours:** {company['support_hours']}",
                ["Request refund for ORD-1004", "Browse products"],
            )

        return (
            f"Hello! Welcome to **{company['name']} Support**. I'm your AI customer support assistant.\n\n"
            "I can help you with:\n"
            "- **Order Tracking** (`Track ORD-1001`)\n"
            "- **Order Cancellations & Refunds** (`Cancel ORD-1002`, `Refund ORD-1004`)\n"
            "- **Delivery & Payment Issues** (`ORD-1003`, `ORD-1005`)\n"
            "- **Product Specs & Account Help** (`priya.sharma@example.com`)\n\n"
            f"**Support Hours:** {company['support_hours']}",
            ["Track ORD-1001", "Cancel ORD-1002", "Tell me about Nova ANC Headphones"],
        )
