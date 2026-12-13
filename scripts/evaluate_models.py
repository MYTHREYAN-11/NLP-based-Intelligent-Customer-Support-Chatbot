"""Evaluate trained DistilBERT Intent and Sentiment models on benchmark prompts."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.intent_classifier import IntentClassifier  # noqa: E402
from src.nlp.sentiment_analyzer import SentimentAnalyzer  # noqa: E402


BENCHMARK_CASES = [
    ("Where is my order?", "Order Tracking", "Neutral"),
    ("I want my money back", "Refund", "Negative"),
    ("Cancel my purchase", "Order Cancellation", "Neutral"),
    ("My payment failed", "Payment Issue", "Negative"),
    ("When will my product arrive?", "Delivery Enquiry", "Neutral"),
    ("Thank you for your excellent service!", "General Enquiry", "Positive"),
    ("I am very disappointed with the delivery.", "Delivery Enquiry", "Negative"),
    ("I want to know my order status.", "Order Tracking", "Neutral"),
    ("Does the Nova ANC Headphones support Bluetooth?", "Product Information", "Neutral"),
    ("My account is locked and I cannot log in.", "Account Support", "Negative"),
]


def main() -> None:
    intent_clf = IntentClassifier()
    intent_clf.load()

    sentiment_clf = SentimentAnalyzer()
    sentiment_clf.load()

    intent_hits = 0
    sentiment_hits = 0

    print(f"{'Message':<48} | {'Intent (Pred/Exp)':<38} | {'Sentiment (Pred/Exp)'}")
    print("-" * 115)

    for text, exp_intent, exp_sentiment in BENCHMARK_CASES:
        i_pred = intent_clf.predict(text)
        s_pred = sentiment_clf.predict(text)
        intent_hits += int(i_pred.intent == exp_intent)
        sentiment_hits += int(s_pred.sentiment == exp_sentiment)

        i_str = f"{i_pred.intent} ({i_pred.confidence:.2f}) / {exp_intent}"
        s_str = f"{s_pred.sentiment} ({s_pred.confidence:.2f}) / {exp_sentiment}"
        print(f"{text[:46]:<48} | {i_str:<38} | {s_str}")

    total = len(BENCHMARK_CASES)
    print("-" * 115)
    print(f"Benchmark Intent Accuracy:    {intent_hits}/{total} ({intent_hits / total:.1%})")
    print(f"Benchmark Sentiment Accuracy: {sentiment_hits}/{total} ({sentiment_hits / total:.1%})")


if __name__ == "__main__":
    main()
