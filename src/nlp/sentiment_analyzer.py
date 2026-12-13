"""DistilBERT-based 3-class Sentiment Analysis (Positive, Negative, Neutral)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    SENTIMENT_MODEL_DIR,
    SENTIMENT_MODEL_NAME,
    SENTIMENT_NEUTRAL_LOWER,
    SENTIMENT_NEUTRAL_UPPER,
)
from src.nlp.preprocessing import clean_text
from src.nlp.trainer_utils import fine_tune_sequence_classifier


SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]


@dataclass
class SentimentPrediction:
    """Result of 3-class sentiment classification."""

    sentiment: str
    confidence: float
    scores: Dict[str, float]


class SentimentAnalyzer:
    """DistilBERT-based sentiment classifier returning Positive, Negative, or Neutral."""

    def __init__(
        self,
        model_dir: Path = SENTIMENT_MODEL_DIR,
        pretrained_backbone: str = SENTIMENT_MODEL_NAME,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.pretrained_backbone = pretrained_backbone
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.is_three_class: bool = False
        self.id2label: Dict[int, str] = {i: label for i, label in enumerate(SENTIMENT_LABELS)}
        self.label2id: Dict[str, int] = {label: i for i, label in enumerate(SENTIMENT_LABELS)}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        """Load the fine-tuned 3-class sentiment model, or fall back to SST-2 DistilBERT."""
        if self.model_dir.exists() and (self.model_dir / "config.json").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            self.is_three_class = int(self.model.config.num_labels) == 3
            if getattr(self.model.config, "id2label", None):
                self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
                self.label2id = {v: int(k) for k, v in self.id2label.items()}
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_backbone)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.pretrained_backbone)
            self.is_three_class = False

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> SentimentPrediction:
        """Classify message sentiment as Positive, Negative, or Neutral."""
        if not self.is_loaded:
            self.load()

        cleaned = clean_text(text)
        if not cleaned:
            return SentimentPrediction(
                sentiment="Neutral",
                confidence=1.0,
                scores={"Negative": 0.0, "Neutral": 1.0, "Positive": 0.0},
            )

        assert self.tokenizer is not None and self.model is not None
        encoded = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()

        if self.is_three_class:
            scores = {
                self.id2label[idx]: round(float(probs[idx]), 4)
                for idx in sorted(self.id2label.keys())
            }
            best_idx = int(np.argmax(probs))
            return SentimentPrediction(
                sentiment=self.id2label[best_idx],
                confidence=round(float(probs[best_idx]), 4),
                scores=scores,
            )

        # Fallback calibration when using binary SST-2 DistilBERT directly
        p_neg, p_pos = float(probs[0]), float(probs[1])
        if SENTIMENT_NEUTRAL_LOWER <= p_pos <= SENTIMENT_NEUTRAL_UPPER:
            neutral_conf = round(1.0 - abs(p_pos - 0.5) * 2.0, 4)
            return SentimentPrediction(
                sentiment="Neutral",
                confidence=max(neutral_conf, 0.55),
                scores={
                    "Negative": round(p_neg * 0.5, 4),
                    "Neutral": round(max(neutral_conf, 0.55), 4),
                    "Positive": round(p_pos * 0.5, 4),
                },
            )

        sentiment = "Positive" if p_pos > p_neg else "Negative"
        confidence = round(max(p_pos, p_neg), 4)
        return SentimentPrediction(
            sentiment=sentiment,
            confidence=confidence,
            scores={
                "Negative": round(p_neg, 4),
                "Neutral": 0.0,
                "Positive": round(p_pos, 4),
            },
        )

    def train_from_csv(
        self,
        csv_path: Path,
        epochs: int = 4,
        batch_size: int = 16,
        learning_rate: float = 3e-5,
        val_size: float = 0.2,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Fine-tune a 3-class DistilBERT sentiment classifier initialized from SST-2."""
        df = pd.read_csv(csv_path)
        df["text"] = df["text"].astype(str).map(clean_text)
        df = df[df["text"].str.len() > 0].reset_index(drop=True)

        self.id2label = {i: label for i, label in enumerate(SENTIMENT_LABELS)}
        self.label2id = {label: i for i, label in enumerate(SENTIMENT_LABELS)}

        texts = df["text"].tolist()
        labels = [self.label2id[s] for s in df["sentiment"].tolist()]

        x_train, x_val, y_train, y_val = train_test_split(
            texts,
            labels,
            test_size=val_size,
            random_state=seed,
            stratify=labels,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.pretrained_backbone)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.pretrained_backbone,
            num_labels=len(SENTIMENT_LABELS),
            id2label=self.id2label,
            label2id=self.label2id,
            ignore_mismatched_sizes=True,
        )

        model, history, final_acc, final_f1, y_true, y_pred = fine_tune_sequence_classifier(
            model=model,
            tokenizer=tokenizer,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            device=self.device,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )

        report = classification_report(
            y_true,
            y_pred,
            target_names=SENTIMENT_LABELS,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred).tolist()

        self.model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(self.model_dir))
        tokenizer.save_pretrained(str(self.model_dir))

        metrics = {
            "backbone": self.pretrained_backbone,
            "num_samples": len(df),
            "train_samples": len(x_train),
            "val_samples": len(x_val),
            "val_accuracy": round(final_acc, 4),
            "val_macro_f1": round(final_f1, 4),
            "labels": SENTIMENT_LABELS,
            "confusion_matrix": cm,
            "classification_report": report,
            "history": history,
        }
        (self.model_dir / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )

        self.tokenizer = tokenizer
        self.model = model
        self.is_three_class = True
        return metrics
