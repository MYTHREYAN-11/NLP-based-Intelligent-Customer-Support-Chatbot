"""End-to-end tests for fine-tuned DistilBERT Intent and Sentiment models."""

import pytest

from config import INTENT_MODEL_DIR, SENTIMENT_MODEL_DIR
from src.nlp.intent_classifier import IntentClassifier
from src.nlp.sentiment_analyzer import SentimentAnalyzer


MODELS_TRAINED = (INTENT_MODEL_DIR / "config.json").exists() and (
    SENTIMENT_MODEL_DIR / "config.json"
).exists()


@pytest.mark.skipif(not MODELS_TRAINED, reason="DistilBERT models not trained yet")
@pytest.mark.parametrize(
    "message,expected_intent",
    [
        ("Where is my order?", "Order Tracking"),
        ("I want my money back", "Refund"),
        ("Cancel my purchase", "Order Cancellation"),
        ("My payment failed", "Payment Issue"),
        ("When will my product arrive?", "Delivery Enquiry"),
    ],
)
def test_intent_classifier_examples(message: str, expected_intent: str) -> None:
    clf = IntentClassifier()
    clf.load()
    pred = clf.predict(message)
    assert pred.intent == expected_intent
    assert 0.0 <= pred.confidence <= 1.0


@pytest.mark.skipif(not MODELS_TRAINED, reason="DistilBERT models not trained yet")
@pytest.mark.parametrize(
    "message,expected_sentiment",
    [
        ("Thank you for your excellent service!", "Positive"),
        ("I am very disappointed with the delivery.", "Negative"),
        ("I want to know my order status.", "Neutral"),
    ],
)
def test_sentiment_analyzer_examples(message: str, expected_sentiment: str) -> None:
    analyzer = SentimentAnalyzer()
    analyzer.load()
    pred = analyzer.predict(message)
    assert pred.sentiment == expected_sentiment
    assert 0.0 <= pred.confidence <= 1.0
