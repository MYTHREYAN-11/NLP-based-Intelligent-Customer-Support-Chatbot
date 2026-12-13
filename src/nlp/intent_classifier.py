"""DistilBERT-based Intent Classification model for e-commerce customer support."""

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

from config import INTENT_BASE_MODEL, INTENT_LABELS, INTENT_MODEL_DIR
from src.nlp.preprocessing import clean_text
from src.nlp.trainer_utils import fine_tune_sequence_classifier


@dataclass
class IntentPrediction:
    """Result of intent classification on a single customer message."""

    intent: str
    confidence: float
    probabilities: Dict[str, float]


class IntentClassifier:
    """Fine-tuned DistilBERT sequence classifier for customer support intent detection."""

    def __init__(
        self,
        model_dir: Path = INTENT_MODEL_DIR,
        base_model_name: str = INTENT_BASE_MODEL,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.base_model_name = base_model_name
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.id2label: Dict[int, str] = {i: label for i, label in enumerate(INTENT_LABELS)}
        self.label2id: Dict[str, int] = {label: i for i, label in enumerate(INTENT_LABELS)}

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        """Load a fine-tuned DistilBERT intent model from disk."""
        if not self.model_dir.exists() or not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Trained intent model not found in '{self.model_dir}'. "
                "Run 'python scripts/train_intent_model.py' first."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        label_map_path = self.model_dir / "label_map.json"
        if label_map_path.exists():
            data = json.loads(label_map_path.read_text(encoding="utf-8"))
            self.id2label = {int(k): v for k, v in data["id2label"].items()}
            self.label2id = {k: int(v) for k, v in data["label2id"].items()}
        elif getattr(self.model.config, "id2label", None):
            self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
            self.label2id = {v: int(k) for k, v in self.id2label.items()}

    def predict(self, text: str) -> IntentPrediction:
        """Predict intent label and per-class probabilities for a customer message."""
        if not self.is_loaded:
            self.load()

        cleaned = clean_text(text)
        if not cleaned:
            uniform = 1.0 / len(self.id2label)
            return IntentPrediction(
                intent="General Enquiry",
                confidence=uniform,
                probabilities={label: round(uniform, 4) for label in self.id2label.values()},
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

        best_idx = int(np.argmax(probs))
        probabilities = {
            self.id2label[idx]: round(float(probs[idx]), 4)
            for idx in sorted(self.id2label.keys())
        }
        return IntentPrediction(
            intent=self.id2label[best_idx],
            confidence=round(float(probs[best_idx]), 4),
            probabilities=probabilities,
        )

    def train_from_csv(
        self,
        csv_path: Path,
        epochs: int = 5,
        batch_size: int = 16,
        learning_rate: float = 4e-5,
        val_size: float = 0.2,
        seed: int = 42,
    ) -> Dict[str, object]:
        """Fine-tune DistilBERT on the customer support intent dataset and save artifacts."""
        df = pd.read_csv(csv_path)
        df["text"] = df["text"].astype(str).map(clean_text)
        df = df[df["text"].str.len() > 0].reset_index(drop=True)

        unique_labels = sorted(
            df["intent"].unique().tolist(),
            key=lambda x: INTENT_LABELS.index(x) if x in INTENT_LABELS else 999,
        )
        self.id2label = {i: label for i, label in enumerate(unique_labels)}
        self.label2id = {label: i for i, label in enumerate(unique_labels)}

        texts = df["text"].tolist()
        labels = [self.label2id[label] for label in df["intent"].tolist()]

        x_train, x_val, y_train, y_val = train_test_split(
            texts,
            labels,
            test_size=val_size,
            random_state=seed,
            stratify=labels,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=len(unique_labels),
            id2label=self.id2label,
            label2id=self.label2id,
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

        label_names = [self.id2label[i] for i in range(len(self.id2label))]
        report = classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred).tolist()

        self.model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(self.model_dir))
        tokenizer.save_pretrained(str(self.model_dir))
        (self.model_dir / "label_map.json").write_text(
            json.dumps({"id2label": self.id2label, "label2id": self.label2id}, indent=2),
            encoding="utf-8",
        )

        metrics = {
            "model_name": self.base_model_name,
            "num_samples": len(df),
            "train_samples": len(x_train),
            "val_samples": len(x_val),
            "val_accuracy": round(final_acc, 4),
            "val_macro_f1": round(final_f1, 4),
            "labels": label_names,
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
        return metrics
