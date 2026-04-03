# AI Product Safety Scanner

A WhatsApp bot that lets users photograph any product (food, cosmetics, household items) and instantly receive a safety analysis — carcinogen detection, risk rating, and safer alternatives — powered by local Ollama inference.

---

## How it works

```
User sends product photo
        │
        ▼
   WhatsApp Cloud API
        │  webhook POST
        ▼
   FastAPI server
        │
        ▼
┌─────────────────────────────────────────────────────┐
│                  ScannerPipeline                     │
│                                                      │
│  ImageAgent          ← ChatOllama vision (qwen3-vl)  │
│    ↓ product name, category, ingredients             │
│  RiskAgent           ← IARC/FDA local JSON DB        │
│    ↓ risk profile, flagged ingredients               │
│  RecommendationAgent ← Open Food Facts API           │
│    ↓ safer alternatives                              │
│  FormatterAgent      ← ChatOllama text (qwen3)       │
│    ↓ formatted WhatsApp message                      │
└─────────────────────────────────────────────────────┘
        │
        ▼
   WhatsApp reply to user
```

### Example output

```
🔍 Product Identified: Acme Daily Face Cream
⚠️ Risk Level: Moderate

⚗️ Ingredients of Concern:
  • Methylparaben — Linked to potential endocrine disruption and cancer risk (Group 2B)

✅ Safer Alternatives:
  • CeraVe Moisturizing Cream
  • Vanicream Moisturizing Skin Cream

💡 Summary: This product contains parabens which are classified as possibly
carcinogenic. Safer paraben-free alternatives are readily available.

⚠️ This is for informational purposes only and is not medical advice.
```

---

## Tech stack

| Layer | Technology |
|---|---|
| Web framework | FastAPI + Uvicorn |
| LLM inference | Ollama (local) via LangChain |
| Vision model | `qwen3-vl:8b` — reads ingredient labels from photos |
| Text model | `qwen3:latest` — generates natural-language summaries |
| WhatsApp | Meta WhatsApp Cloud API (webhooks) |
| Product search | Open Food Facts (public API, no key needed) |
| Carcinogen data | Local IARC/FDA/EWG JSON database (20+ ingredient families) |
| Validation | Pydantic v2 |

---

## Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com) installed with `qwen3-vl:8b` and `qwen3:latest` pulled
- A [Meta Developer account](https://developers.facebook.com) with a WhatsApp Business app
- [ngrok](https://ngrok.com) (or any tunnel) for local webhook testing

---

## Quick start

### 1. Clone and install

```bash
git clone <your-repo>
cd ai_product_scanner

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Pull Ollama models (if not already available)

```bash
ollama pull qwen3-vl:8b    # vision model — reads ingredient labels
ollama pull qwen3:latest   # text model — generates summaries
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and fill in your Meta WhatsApp credentials:

```env
WHATSAPP_PHONE_NUMBER_ID=your_phone_number_id_here
WHATSAPP_ACCESS_TOKEN=your_access_token_here
WHATSAPP_VERIFY_TOKEN=any_secret_string_you_choose
```

### 4. Start the server

```bash
uvicorn app.main:app --reload --port 8000
```

Check it's running: [http://localhost:8000/health](http://localhost:8000/health)

### 5. Expose via ngrok

```bash
ngrok http 8000
```

Copy the HTTPS URL (e.g. `https://abc123.ngrok-free.app`).

### 6. Register the webhook with Meta

1. Go to [Meta Developer Console](https://developers.facebook.com) → Your App → WhatsApp → Configuration
2. **Callback URL**: `https://YOUR_NGROK_URL/webhook`
3. **Verify Token**: same value as `WHATSAPP_VERIFY_TOKEN` in your `.env`
4. Click **Verify and Save**
5. Under **Webhook Fields**, subscribe to `messages`

### 7. Add a test phone number

In the Meta console → WhatsApp → API Setup → add your personal number as a recipient. Then send a product photo from your phone to the sandbox number.

---

## Running tests

No Ollama or WhatsApp connection needed — all external calls are mocked.

```bash
pytest tests/ -v
```

---

## Project structure

```
ai_product_scanner/
├── app/
│   ├── main.py                     # FastAPI app, webhook routes
│   ├── config.py                   # pydantic-settings config
│   ├── agents/
│   │   ├── base_agent.py           # Abstract BaseAgent
│   │   ├── image_agent.py          # Stage 1: vision LLM → product + ingredients
│   │   ├── risk_agent.py           # Stage 2: carcinogen DB lookup
│   │   ├── recommendation_agent.py # Stage 3: Open Food Facts search
│   │   └── formatter_agent.py      # Stage 4: WhatsApp message builder
│   ├── orchestrator/
│   │   └── pipeline.py             # ScannerPipeline — chains all agents
│   ├── models/
│   │   ├── ingredients.py          # Pydantic models: RiskLevel, IngredientRisk, etc.
│   │   ├── pipeline.py             # PipelineContext, ScanResult
│   │   └── whatsapp.py             # WhatsApp webhook payload models
│   ├── services/
│   │   ├── ollama_client.py        # LangChain ChatOllama wrapper
│   │   ├── whatsapp_client.py      # Meta Graph API client
│   │   └── open_food_facts.py      # Public product search API
│   ├── database/
│   │   └── carcinogen_db.py        # Loads + queries data/carcinogens.json
│   └── utils/
│       └── logging_config.py
├── data/
│   └── carcinogens.json            # IARC/FDA ingredient risk database
├── tests/
│   ├── conftest.py
│   ├── test_carcinogen_db.py
│   ├── test_risk_agent.py
│   ├── test_recommendation_agent.py
│   ├── test_formatter_agent.py
│   ├── test_pipeline.py
│   └── test_webhook.py
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Agent design

Each agent inherits from `BaseAgent` and receives a shared `PipelineContext` object, mutates it, and returns it. Errors are captured per-agent so the pipeline always completes and returns a user-friendly message.

| Agent | LLM? | Responsibility |
|---|---|---|
| `ImageAgent` | Yes — `qwen3-vl:8b` | LCEL chain: identify product + extract ingredients from photo |
| `RiskAgent` | No | Deterministic lookup against local IARC/FDA JSON database |
| `RecommendationAgent` | No | Open Food Facts API search; static fallback by category |
| `FormatterAgent` | Yes — `qwen3:latest` | Template assembly + LLM-generated natural-language summary |

---

## Carcinogen database

`data/carcinogens.json` covers 20+ ingredient families from:
- **IARC Monographs** (Groups 1, 2A, 2B, 3)
- **FDA Restricted Ingredients**
- **EWG Skin Deep Database**

Includes: parabens, formaldehyde-releasers, titanium dioxide, phthalates, coal tar, PFAS, mercury, lead, oxybenzone, triclosan, acrylamide, and more.

To extend the database, add entries to `data/carcinogens.json` following the existing schema — no code changes needed.

---

## Configuration reference

| Variable | Default | Description |
|---|---|---|
| `WHATSAPP_PHONE_NUMBER_ID` | — | From Meta Developer Console |
| `WHATSAPP_ACCESS_TOKEN` | — | From Meta Developer Console |
| `WHATSAPP_VERIFY_TOKEN` | — | Any secret string you choose |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_VISION_MODEL` | `qwen3-vl:8b` | Vision model for image analysis |
| `OLLAMA_TEXT_MODEL` | `qwen3:latest` | Text model for summaries |
| `APP_PORT` | `8000` | Server port |
| `LOG_LEVEL` | `INFO` | Python logging level |

---

## Disclaimer

This tool is for **informational purposes only** and is not medical advice. Risk classifications are based on publicly available databases and may not reflect the latest research or regional regulations. Always consult a healthcare professional for health concerns.
