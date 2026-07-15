# Reading Room — Multimodal Document RAG Chatbot

Ask questions over your own PDFs, Word docs, text files, and images. Retrieval
runs locally (Chroma + sentence-transformers); answers are generated with Claude.

## How it works

```
Upload (PDF/DOCX/TXT/images)
        │
        ▼
  ingest.py  ──► extract text per page/paragraph
        │        extract embedded images
        │        OCR each image (pytesseract) + caption it (Claude vision)
        ▼
  chunk text (~220 words, overlap 40)
        ▼
  embed with sentence-transformers (local, free)
        ▼
  store in ChromaDB (local, persistent, on disk in /data/chroma_db)

Question
        │
        ▼
  embed question → similarity search top-k chunks (text + image-derived)
        ▼
  build context → Claude generates a grounded answer with citations
        ▼
  frontend shows answer + clickable "index card" sources (with thumbnails)
```

Everything — text chunks and image-derived chunks — lives in **one** vector
collection, so retrieval is a single similarity search rather than separate
text/image pipelines you'd have to merge and re-rank.

## 0. Pick your generation engine

This app needs an LLM for two things: answering questions, and writing short
captions for images found in your documents. Embeddings/search are already
100% free and local either way (sentence-transformers + Chroma). For the LLM
part, pick one:

| Provider | Cost | Setup | Best for |
|---|---|---|---|
| **SecureGPT** (default) | Per your office's plan | API key + base URL from your office | Internal/office-approved usage |
| **Groq** | Free tier (generous), needs internet | Just a free API key, no install | Weak/small machines, fastest responses |
| Anthropic | Paid | API key | If you want Claude's answer quality specifically |

### Option A — SecureGPT (default, office-provided)
1. Get these three values from your office: **API key**, **base URL**, **model name**.
2. In `.env`, set:
   ```
   LLM_PROVIDER=securegpt
   SECUREGPT_API_KEY=your-key
   SECUREGPT_BASE_URL=https://your-office-securegpt-url/v1
   SECUREGPT_MODEL=the-model-name-they-gave-you
   ```
3. If SecureGPT doesn't support image input (vision), set
   `USE_VISION_CAPTIONING=false` in `.env` — OCR text will still be extracted
   and indexed, just without AI-written captions for images/charts.

This assumes SecureGPT exposes an OpenAI-compatible `/chat/completions`
endpoint (the common case for these internal gateways). If your office's
SecureGPT works differently, only `_securegpt_chat` / `_securegpt_caption`
in `backend/llm_provider.py` need to change — nothing else in the app.

### Option B — Groq (free API, no local compute needed)
1. Get a free key at https://console.groq.com/keys (no credit card).
2. In `.env`, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=your-key`.

### Option C — Anthropic (paid, optional)
Set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY=your-key` in `.env`.

## 1. Install system dependency (OCR)

Tesseract must be installed on the OS (this is separate from the `pytesseract`
Python package, which just calls it).

```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt-get install tesseract-ocr

# Windows: https://github.com/UB-Mannheim/tesseract/wiki
```

## 2. Install Python dependencies

```bash
cd rag-chatbot/backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Configure

```bash
cd rag-chatbot
cp .env.example .env
# fill in your SecureGPT key/base URL/model — or edit if you chose Groq/Anthropic above
```

The backend reads `.env` automatically only if you export the vars or use
`python-dotenv`. Simplest: just export before running, or add this one line
to the top of `backend/config.py`:
```python
from dotenv import load_dotenv; load_dotenv()
```
(add `python-dotenv` to requirements.txt if you do this).

## 4. Run the backend

```bash
cd rag-chatbot/backend
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** — the frontend is served directly by the backend,
so there's no separate frontend server or build step.

## 5. Use it

1. Drag PDFs / DOCX / images / text files onto the left panel.
2. Wait for "Indexed X/Y" confirmation.
3. Ask questions in the chat box. Each answer shows source "cards" underneath —
   click one to expand it and see the exact snippet (and thumbnail, for images).

## Efficiency notes / how to scale this up

- **Ingestion speed**: set `USE_VISION_CAPTIONING=false` in `.env` to skip the
  Claude vision call per image (OCR text is still indexed) — much faster for
  image-heavy PDFs, at the cost of losing captions for charts/diagrams with no text.
- **Larger corpora**: ChromaDB (local, embedded) is great up to roughly
  hundreds of thousands of chunks on a single machine. Beyond that, swap in
  a managed vector DB (Qdrant, Weaviate, Pinecone) — only `rag_engine.py`
  needs to change, since it's the only file that talks to the vector store.
- **Better retrieval on large corpora**: add a re-ranking pass (e.g.
  `cross-encoder/ms-marco-MiniLM-L-6-v2`) on top of the initial top-k before
  sending context to Claude.
- **Concurrent users**: run with `uvicorn main:app --workers 4` behind a
  process manager, and consider a dedicated embedding server if ingestion volume grows.
- **Cost control**: embeddings and vector search are always free and local
  regardless of `LLM_PROVIDER`. Only answer generation and image captioning
  call out to SecureGPT (or Groq/Anthropic). Switching providers later is a
  one-line change in `.env`; no code edits needed since `llm_provider.py` is
  the only place that talks to an LLM.
- **If SecureGPT feels slow or rate-limited**: check with your office on
  concurrency/rate limits, or switch to `LLM_PROVIDER=groq` for free
  cloud-speed inference as a fallback.

## Project structure

```
rag-chatbot/
├── backend/
│   ├── main.py         # FastAPI app: /upload, /chat, /documents
│   ├── ingest.py       # parsers for pdf/docx/txt/images, OCR + captioning
│   ├── rag_engine.py   # Chroma setup, retrieval, calls llm_provider for answers
│   ├── llm_provider.py # one interface for SecureGPT / Groq / Anthropic
│   ├── config.py       # paths, model names, chunking/env settings
│   └── requirements.txt
├── frontend/
│   └── index.html      # single-file chat UI (no build step)
├── data/                # created automatically: uploads, extracted images, chroma_db
└── .env.example
```
