"""CLI script to generate the dataset and fine-tune both DistilBERT NLP models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATASET_PATH  # noqa: E402
from data.intent_dataset import save_dataset_csv  # noqa: E402
from src.nlp.intent_classifier import IntentClassifier  # noqa: E402
from src.nlp.sentiment_analyzer import SentimentAnalyzer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DistilBERT Intent Classification and 3-Class Sentiment models."
    )
    parser.add_argument("--intent-epochs", type=int, default=6, help="Epochs for Intent model.")
    parser.add_argument("--sentiment-epochs", type=int, default=4, help="Epochs for Sentiment model.")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size.")
    args = parser.parse_args()

    print(f"[1/3] Generating dataset CSV at {DATASET_PATH} ...")
    save_dataset_csv(DATASET_PATH)

    print("[2/3] Fine-tuning DistilBERT Intent Classifier ...")
    intent_clf = IntentClassifier()
    intent_metrics = intent_clf.train_from_csv(
        csv_path=DATASET_PATH,
        epochs=args.intent_epochs,
        batch_size=args.batch_size,
    )
    print(
        f"      Intent Val Accuracy: {intent_metrics['val_accuracy']:.4f} | "
        f"Macro F1: {intent_metrics['val_macro_f1']:.4f}"
    )

    print("[3/3] Fine-tuning DistilBERT 3-Class Sentiment Analyzer ...")
    sentiment_clf = SentimentAnalyzer()
    sentiment_metrics = sentiment_clf.train_from_csv(
        csv_path=DATASET_PATH,
        epochs=args.sentiment_epochs,
        batch_size=args.batch_size,
    )
    print(
        f"      Sentiment Val Accuracy: {sentiment_metrics['val_accuracy']:.4f} | "
        f"Macro F1: {sentiment_metrics['val_macro_f1']:.4f}"
    )
    print("Training complete! Saved models under models/intent_model and models/sentiment_model.")


if __name__ == "__main__":
    main()
