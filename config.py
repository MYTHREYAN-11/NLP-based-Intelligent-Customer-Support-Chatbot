"""Application configuration for the NLP Customer Support Chatbot."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
INTENT_MODEL_DIR = MODELS_DIR / "intent_model"
SENTIMENT_MODEL_DIR = MODELS_DIR / "sentiment_model"

# Use local project HF cache if present (enables offline sandboxed runs after initial download)
LOCAL_HF_CACHE = BASE_DIR / ".hf_cache"
if LOCAL_HF_CACHE.exists() and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = str(LOCAL_HF_CACHE)

DATASET_PATH = DATA_DIR / "customer_support_intents.csv"
MOCK_DB_PATH = DATA_DIR / "mock_ecommerce_db.json"
SQLITE_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", str(DATA_DIR / "novacart_support.db")))

# Pretrained Hugging Face backbones (auto-resolve to local downloaded cache if present)
_PRETRAINED_DIR = LOCAL_HF_CACHE / "pretrained"
_DEFAULT_INTENT_BASE = (
    str(_PRETRAINED_DIR / "distilbert-base-uncased")
    if (_PRETRAINED_DIR / "distilbert-base-uncased" / "model.safetensors").exists()
    else "distilbert-base-uncased"
)
_DEFAULT_SENTIMENT_BASE = (
    str(_PRETRAINED_DIR / "distilbert-base-uncased-finetuned-sst-2-english")
    if (_PRETRAINED_DIR / "distilbert-base-uncased-finetuned-sst-2-english" / "model.safetensors").exists()
    else "distilbert-base-uncased-finetuned-sst-2-english"
)

INTENT_BASE_MODEL = os.getenv("INTENT_BASE_MODEL", _DEFAULT_INTENT_BASE)
SENTIMENT_MODEL_NAME = os.getenv("SENTIMENT_MODEL_NAME", _DEFAULT_SENTIMENT_BASE)

# Neutral calibration threshold for binary SST-2 DistilBERT probabilities.
# When max(P(pos), P(neg)) falls below this confidence margin or neutral cues
# dominate, the message is classified as Neutral.
SENTIMENT_NEUTRAL_LOWER = float(os.getenv("SENTIMENT_NEUTRAL_LOWER", "0.28"))
SENTIMENT_NEUTRAL_UPPER = float(os.getenv("SENTIMENT_NEUTRAL_UPPER", "0.72"))
INTENT_CONFIDENCE_THRESHOLD = float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.55"))

# Flask server settings
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

# Supported customer-support intents
INTENT_LABELS = [
    "Order Tracking",
    "Order Cancellation",
    "Refund",
    "Product Information",
    "Payment Issue",
    "Delivery Enquiry",
    "Account Support",
    "General Enquiry",
]
