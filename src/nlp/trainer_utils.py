"""Shared PyTorch Dataset, training loop, and evaluation utilities for DistilBERT classifiers."""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


class TextClassificationDataset(Dataset):
    """PyTorch Dataset wrapping tokenized texts and integer labels."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer: AutoTokenizer,
        max_length: int = 64,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def evaluate_classifier(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """Evaluate a sequence classifier on a DataLoader and return accuracy, macro-F1, and predictions."""
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return acc, macro_f1, all_labels, all_preds


def fine_tune_sequence_classifier(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    x_train: List[str],
    y_train: List[int],
    x_val: List[str],
    y_val: List[int],
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 4e-5,
    seed: int = 42,
) -> Tuple[AutoModelForSequenceClassification, List[Dict[str, float]], float, float, List[int], List[int]]:
    """Fine-tune a Hugging Face sequence classifier and restore the best validation F1 weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model.to(device)
    train_loader = DataLoader(
        TextClassificationDataset(x_train, y_train, tokenizer),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TextClassificationDataset(x_val, y_val, tokenizer),
        batch_size=batch_size,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(int(0.1 * total_steps), 1),
        num_training_steps=total_steps,
    )

    best_val_f1 = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        avg_train_loss = total_loss / max(len(train_loader), 1)
        val_acc, val_f1, _, _ = evaluate_classifier(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    final_acc, final_f1, y_true, y_pred = evaluate_classifier(model, val_loader, device)
    model.eval()
    return model, history, final_acc, final_f1, y_true, y_pred
