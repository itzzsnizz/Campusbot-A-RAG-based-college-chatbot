# Campusbot-A-RAG-based-college-chatbot
A Retrieval-Augmented Generation (RAG) chatbot designed for colleges and universities to answer student queries on **Admissions, Fee Structure, Faculty Directory, Campus Placements, and Fests & Events**, complete with **Hybrid Search (ChromaDB + BM25)** and official source citations.

## Project Structure

```text
college-rag-chatbot/
├── .env.example          # Environment template (LLM provider, API keys, college contact)
├── requirements.txt      # Python dependencies
├── config.py             # Settings loader
├── sources.json          # Official college website URLs, sitemap & PDF settings
├── ingest.py             # Web crawler + PDF/table extractor + Vector & BM25 indexer
├── rag_bot.py            # Hybrid search (Dense + BM25 RRF) + grounded LLM answers
├── app.py                # Streamlit chat UI
└── data/
    ├── raw_docs/         # Auto-populated with extracted Markdown from your live college site & PDFs
    ├── custom_docs/      # Optional: add your own custom .md/.txt college notes here
    ├── demo_docs/        # Sample demo college data (used only with --demo)
    └── pdfs/             # Drop official college PDFs (fees, brochures, notices) here
```

---

## Step-by-Step Setup & Run Guide

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
cd college-rag-chatbot
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd college-rag-chatbot
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy `.env.example` to `.env`:
- **Windows:** `copy .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

Open `.env` and configure your preferred LLM provider:
- **Option A — Google Gemini (Recommended / Free Tier):**
  Set `LLM_PROVIDER=gemini` and paste your key in `GOOGLE_API_KEY` (get one from Google AI Studio).
- **Option B — OpenAI:**
  Set `LLM_PROVIDER=openai` and paste your key in `OPENAI_API_KEY`.
- **Option C — 100% Local with Ollama (No API Key):**
  Install Ollama, run `ollama pull llama3.2`, and set `LLM_PROVIDER=ollama`.

Also update `COLLEGE_NAME`, `ADMISSIONS_EMAIL`, and `ADMISSIONS_PHONE` in `.env`.

### 4. Build the Knowledge Base

#### Option A: Quick Demo Mode (Test Immediately)
Uses the sample college documents included in `data/demo_docs/`:
```bash
python ingest.py --demo
```

#### Option B: Your Real College Website
1. Open `sources.json` and replace `base_url`, `seed_urls`, and `pdf_urls` with your official college website URLs.
2. Optionally drop downloaded official PDFs (fee brochures, academic calendars, placement reports) into `data/pdfs/`.
3. Run the live crawler & indexer:
```bash
python ingest.py
```

### 5. Launch the Chatbot UI

```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.
