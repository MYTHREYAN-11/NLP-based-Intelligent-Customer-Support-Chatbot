"""Flask REST API routes and application factory."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Blueprint, Flask, jsonify, render_template, request

from config import (
    BASE_DIR,
    INTENT_LABELS,
    INTENT_MODEL_DIR,
    SENTIMENT_MODEL_DIR,
)
from src.chatbot.analytics import AnalyticsTracker
from src.chatbot.dialogue_manager import DialogueManager
from src.ecommerce.store_service import StoreService
from src.nlp.intent_classifier import IntentClassifier
from src.nlp.sentiment_analyzer import SentimentAnalyzer


def create_app(
    intent_classifier: Optional[IntentClassifier] = None,
    sentiment_analyzer: Optional[SentimentAnalyzer] = None,
    store_service: Optional[StoreService] = None,
    eager_load: bool = True,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    intent_clf = intent_classifier or IntentClassifier()
    sentiment_clf = sentiment_analyzer or SentimentAnalyzer()
    store = store_service or StoreService()

    if eager_load:
        if (INTENT_MODEL_DIR / "config.json").exists():
            intent_clf.load()
        sentiment_clf.load()

    dialogue = DialogueManager(
        intent_classifier=intent_clf,
        sentiment_analyzer=sentiment_clf,
        store_service=store,
    )
    analytics = AnalyticsTracker()

    api = Blueprint("api", __name__)

    @app.route("/")
    def index() -> str:
        return render_template("index.html")

    @api.route("/health", methods=["GET"])
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "intent_model_loaded": intent_clf.is_loaded,
                "sentiment_model_loaded": sentiment_clf.is_loaded,
                "sentiment_three_class": sentiment_clf.is_three_class,
                "supported_intents": INTENT_LABELS,
            }
        )

    @api.route("/chat", methods=["POST"])
    def chat() -> Any:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        session_id = str(payload.get("session_id") or "default")

        if not isinstance(message, str) or not message.strip():
            return jsonify({"error": "Message cannot be empty."}), 400

        try:
            result = dialogue.handle_message(message=message, session_id=session_id)
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503

        analytics.record_turn(
            intent=result.intent,
            sentiment=result.sentiment,
            escalation_recommended=result.escalation_recommended,
            out_of_scope=result.out_of_scope,
        )

        message_id = uuid.uuid4().hex[:12]
        timestamp = datetime.now(timezone.utc).isoformat()
        ticket_id = result.support_ticket["ticket_id"] if result.support_ticket else None
        store.log_chat_turn(
            message_id=message_id,
            session_id=session_id,
            user_message=message,
            bot_reply=result.reply,
            intent=result.intent,
            intent_confidence=result.intent_confidence,
            sentiment=result.sentiment,
            sentiment_confidence=result.sentiment_confidence,
            escalation_recommended=result.escalation_recommended,
            out_of_scope=result.out_of_scope,
            ticket_id=ticket_id,
            created_at=timestamp,
        )

        return jsonify(
            {
                "message_id": message_id,
                "reply": result.reply,
                "timestamp": timestamp,
                "intent": result.intent,
                "intent_confidence": result.intent_confidence,
                "intent_probabilities": result.intent_probabilities,
                "sentiment": result.sentiment,
                "sentiment_confidence": result.sentiment_confidence,
                "sentiment_scores": result.sentiment_scores,
                "entities": result.entities,
                "suggested_actions": result.suggested_actions,
                "escalation_recommended": result.escalation_recommended,
                "out_of_scope": result.out_of_scope,
                "support_ticket": result.support_ticket,
            }
        )

    @api.route("/orders", methods=["GET"])
    def orders() -> Any:
        return jsonify({"orders": store.list_orders()})

    @api.route("/products", methods=["GET"])
    def products() -> Any:
        return jsonify({"products": store.list_products()})

    @api.route("/metrics", methods=["GET"])
    def metrics() -> Any:
        intent_metrics_path = Path(INTENT_MODEL_DIR) / "training_metrics.json"
        sentiment_metrics_path = Path(SENTIMENT_MODEL_DIR) / "training_metrics.json"

        intent_metrics = (
            json.loads(intent_metrics_path.read_text(encoding="utf-8"))
            if intent_metrics_path.exists()
            else None
        )
        sentiment_metrics = (
            json.loads(sentiment_metrics_path.read_text(encoding="utf-8"))
            if sentiment_metrics_path.exists()
            else None
        )
        return jsonify(
            {
                "intent_model": intent_metrics,
                "sentiment_model": sentiment_metrics,
            }
        )

    @api.route("/tickets", methods=["GET"])
    def tickets() -> Any:
        return jsonify({"tickets": store.list_tickets()})

    @api.route("/logs", methods=["GET"])
    def chat_logs() -> Any:
        limit = request.args.get("limit", default=50, type=int)
        safe_limit = max(1, min(limit, 200))
        return jsonify({"logs": store.list_chat_logs(limit=safe_limit)})

    @api.route("/analytics", methods=["GET"])
    def get_analytics() -> Any:
        return jsonify(analytics.summary(store.list_tickets()))

    @api.route("/feedback", methods=["POST"])
    def submit_feedback() -> Any:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        message_id = str(payload.get("message_id") or "").strip()
        rating = str(payload.get("rating") or "").strip().lower()
        if not message_id or not analytics.record_feedback(message_id, rating):
            return jsonify({"error": "Valid message_id and rating ('up' or 'down') are required."}), 400
        return jsonify({"status": "recorded", "message_id": message_id, "rating": rating})

    @api.route("/reset", methods=["POST"])
    def reset() -> Any:
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        session_id = str(payload.get("session_id") or "default")
        reset_store = bool(payload.get("reset_store", False))
        dialogue.reset_session(session_id)
        if reset_store:
            store.reset()
            analytics.reset()
        return jsonify({"status": "reset", "session_id": session_id, "store_reset": reset_store})

    app.register_blueprint(api, url_prefix="/api")
    return app
