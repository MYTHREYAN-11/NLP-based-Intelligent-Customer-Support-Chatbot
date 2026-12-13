"""Integration tests for Flask REST API endpoints."""

from __future__ import annotations

from src.api.routes import create_app
from src.ecommerce.store_service import StoreService
from src.nlp.intent_classifier import IntentPrediction
from src.nlp.sentiment_analyzer import SentimentPrediction


class StubIntentClassifier:
    is_loaded = True

    def load(self) -> None:
        pass

    def predict(self, text: str) -> IntentPrediction:
        lowered = text.lower()
        if "weather" in lowered or "poem" in lowered:
            return IntentPrediction(
                intent="General Enquiry",
                confidence=0.25,
                probabilities={"General Enquiry": 0.25},
            )
        if "cancel" in lowered:
            intent = "Order Cancellation"
        elif "refund" in lowered or "money back" in lowered:
            intent = "Refund"
        elif "payment" in lowered:
            intent = "Payment Issue"
        else:
            intent = "Order Tracking"
        return IntentPrediction(intent=intent, confidence=0.96, probabilities={intent: 0.96})


class StubSentimentAnalyzer:
    is_loaded = True
    is_three_class = True

    def load(self) -> None:
        pass

    def predict(self, text: str) -> SentimentPrediction:
        lowered = text.lower()
        if "disappointed" in lowered or "failed" in lowered:
            sentiment = "Negative"
        elif "thank" in lowered:
            sentiment = "Positive"
        else:
            sentiment = "Neutral"
        return SentimentPrediction(
            sentiment=sentiment,
            confidence=0.94,
            scores={"Positive": 0.03, "Neutral": 0.03, "Negative": 0.94}
            if sentiment == "Negative"
            else {"Positive": 0.94, "Neutral": 0.03, "Negative": 0.03},
        )


def _make_client(tmp_path):
    app = create_app(
        intent_classifier=StubIntentClassifier(),  # type: ignore[arg-type]
        sentiment_analyzer=StubSentimentAnalyzer(),  # type: ignore[arg-type]
        store_service=StoreService(sqlite_path=tmp_path / "api_test.db"),
        eager_load=False,
    )
    return app.test_client()


def test_health_and_chat_endpoints(tmp_path) -> None:
    client = _make_client(tmp_path)

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.get_json()["status"] == "ok"

    chat_res = client.post("/api/chat", json={"message": "Where is my order ORD-1001?"})
    assert chat_res.status_code == 200
    payload = chat_res.get_json()
    assert payload["intent"] == "Order Tracking"
    assert payload["sentiment"] == "Neutral"
    assert payload["out_of_scope"] is False
    assert payload["message_id"]
    assert "FX-984312094" in payload["reply"]

    empty_res = client.post("/api/chat", json={"message": "   "})
    assert empty_res.status_code == 400


def test_out_of_scope_escalation_feedback_and_analytics(tmp_path) -> None:
    client = _make_client(tmp_path)

    # 1. Out-of-scope low-confidence fallback
    oos = client.post("/api/chat", json={"message": "What is the weather in Tokyo?"}).get_json()
    assert oos["out_of_scope"] is True
    assert oos["intent"] == "Out of Scope"
    assert (
        "I'm specialized in NovaCart customer support. I can help with orders, refunds, payments, delivery, products and accounts."
        in oos["reply"]
    )

    # 2. Explicit human handoff creates support ticket
    handoff = client.post("/api/chat", json={"message": "Please let me speak to a human agent"}).get_json()
    assert handoff["escalation_recommended"] is True
    assert handoff["support_ticket"]["ticket_id"] == "SUP-4001"

    # 3. Negative sentiment auto-escalation creates second ticket
    neg = client.post("/api/chat", json={"message": "My payment failed for ORD-1005!"}).get_json()
    assert neg["escalation_recommended"] is True
    assert neg["support_ticket"]["ticket_id"] == "SUP-4002"

    # 4. Feedback endpoint
    fb_ok = client.post("/api/feedback", json={"message_id": neg["message_id"], "rating": "up"})
    assert fb_ok.status_code == 200
    fb_bad = client.post("/api/feedback", json={"message_id": neg["message_id"], "rating": "invalid"})
    assert fb_bad.status_code == 400

    # 5. Tickets & Analytics endpoints
    tickets = client.get("/api/tickets").get_json()["tickets"]
    assert len(tickets) == 2

    analytics = client.get("/api/analytics").get_json()
    assert analytics["total_messages"] == 3
    assert analytics["out_of_scope_count"] == 1
    assert analytics["escalations_triggered"] == 2
    assert analytics["feedback"]["positive"] == 1
    assert analytics["feedback"]["helpful_rate_percent"] == 100.0

    # 6. Persisted chat logs endpoint
    logs = client.get("/api/logs").get_json()["logs"]
    assert len(logs) == 3
    assert logs[0]["ticket_id"] == "SUP-4002"
