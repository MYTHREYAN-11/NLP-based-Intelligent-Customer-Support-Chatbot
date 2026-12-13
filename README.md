# NLP-Based Intelligent Customer Support Chatbot

An end-to-end, portfolio-grade **Customer Support Chatbot** for e-commerce (**NovaCart E-Commerce**) powered by **PyTorch**, **Hugging Face Transformers (DistilBERT)**, **Flask REST API**, and a responsive **Bootstrap 5 + JavaScript** web interface.

---

## Key Capabilities

1. **DistilBERT Intent Classification (8 E-Commerce Intents)**
   - `Order Tracking`
   - `Order Cancellation`
   - `Refund`
   - `Product Information`
   - `Payment Issue`
   - `Delivery Enquiry`
   - `Account Support`
   - `General Enquiry`

2. **DistilBERT 3-Class Sentiment Analysis (`Positive`, `Negative`, `Neutral`)**
   - Fine-tuned from `distilbert-base-uncased-finetuned-sst-2-english` to accurately distinguish `Positive`, `Negative`, and factual/neutral customer queries (`Neutral`).
   - Drives **sentiment-aware response adaptation** (empathetic de-escalation + escalation flagging for frustrated customers).

3. **Entity Extraction & SQLite E-Commerce Persistence**
   - Extracts Order IDs (`ORD-1001`), Product SKUs (`SKU-101`), product keywords, and emails (`priya.sharma@example.com`).
   - Uses Python's built-in `sqlite3` (`data/novacart_support.db`, auto-seeded from `mock_ecommerce_db.json` on first run) to persist orders, products, customer accounts, escalation tickets (`SUP-XXXX`), and `chat_logs` across server restarts.

4. **Modern Interactive Chat UI**
   - Conversation bubbles with timestamps, animated typing indicator, quick-test prompt chips, **Clear Chat**, **Reset Demo**, **Dark/Light Theme Toggle**, and **Export Transcript (`.txt` / `.json`)**.
   - Real-time **NLP Telemetry Inspector** showing predicted intent, confidence progress bar, sentiment breakdown, extracted entities, escalation status, and per-message **👍 / 👎 Feedback** buttons.
   - Tabbed **Orders / Products / Escalation Tickets** sidebar plus a live **Session NLP Analytics** modal.

---

## Project Architecture

```text
nlp-customer-support-chatbot/
├── config.py                               # Paths, DistilBERT model names, Flask settings
├── run.py                                  # Flask application entrypoint
├── requirements.txt
├── data/
│   ├── intent_dataset.py                   # Curated dataset builder (intent + 3-class sentiment)
│   ├── customer_support_intents.csv        # Generated training dataset
│   └── mock_ecommerce_db.json              # Simulated orders, products, and customer accounts
├── models/
│   ├── intent_model/                       # Fine-tuned DistilBERT intent classifier + metrics
│   └── sentiment_model/                    # Fine-tuned 3-class DistilBERT sentiment model
├── notebooks/
│   └── 01_nlp_intent_and_sentiment_modeling.ipynb
├── scripts/
│   ├── train_intent_model.py               # Fine-tunes both DistilBERT models
│   └── evaluate_models.py                  # Evaluates benchmark prompt accuracy
├── src/
│   ├── nlp/
│   │   ├── preprocessing.py                # Text normalization & entity extraction
│   │   ├── trainer_utils.py                # Shared PyTorch Dataset, training loop, evaluation
│   │   ├── intent_classifier.py            # DistilBERT intent classifier
│   │   └── sentiment_analyzer.py           # DistilBERT 3-class sentiment analyzer
│   ├── ecommerce/
│   │   └── store_service.py                # Stateful simulated e-commerce backend
│   ├── chatbot/
│   │   └── dialogue_manager.py             # Context-aware response + sentiment adaptation
│   └── api/
│       └── routes.py                       # Flask REST API (/api/chat, /api/health, /api/orders, ...)
├── static/
│   ├── css/styles.css
│   └── js/chat.js
├── templates/
│   └── index.html
└── tests/
    ├── test_preprocessing.py
    ├── test_store_service.py
    ├── test_api.py
    └── test_nlp_models.py
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Generate Dataset & Train DistilBERT Models
```bash
python scripts/train_intent_model.py
```
This builds `data/customer_support_intents.csv` and fine-tunes both DistilBERT models, saving weights and validation reports to `models/intent_model/` and `models/sentiment_model/`.

### 3. Evaluate Benchmark Prompts
```bash
python scripts/evaluate_models.py
```

### 4. Run the Flask Web Application
```bash
python run.py
```
Open `http://127.0.0.1:5000` in your browser.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## Model Evaluation Summary

| Model | Backbone | Validation Accuracy | Validation Macro F1 | Benchmark Prompts |
|---|---|---|---|---|
| **Intent Classifier (8 classes)** | `distilbert-base-uncased` | `91.43%` | `0.9161` | `10/10 (100.0%)` |
| **Sentiment Analyzer (3 classes)** | `distilbert-base-uncased-finetuned-sst-2-english` | `91.43%` | `0.9217` | `10/10 (100.0%)` |

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web chat interface |
| `GET` | `/api/health` | Model readiness & supported intents |
| `POST` | `/api/chat` | Runs DistilBERT Intent + Sentiment + Dialogue response |
| `GET` | `/api/orders` | Lists simulated orders (`ORD-1001` – `ORD-1005`) |
| `GET` | `/api/products` | Lists simulated product catalog (`SKU-101` – `SKU-104`) |
| `GET` | `/api/tickets` | Lists persisted human-escalation tickets (`SUP-XXXX`) |
| `GET` | `/api/logs` | Lists persisted chat logs (`chat_logs` table in SQLite) |
| `GET` | `/api/analytics` | Returns live session intent/sentiment/feedback KPIs |
| `POST` | `/api/feedback` | Records per-message thumbs-up/down ratings (`up` / `down`) |
| `GET` | `/api/metrics` | Returns saved DistilBERT validation accuracy & macro F1 |
| `POST` | `/api/reset` | Resets conversation memory (and optionally store/analytics state) |
