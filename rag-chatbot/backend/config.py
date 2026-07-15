"""
Central configuration for the RAG chatbot backend.
All paths are relative to the project root (one level above /backend).
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from a .env file in the project root (one level above /backend)
# so this works the same whether you run it via Docker or directly with uvicorn.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ---- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"          # original uploaded files
IMAGES_DIR = DATA_DIR / "images"            # images extracted from docs / uploaded directly
CHROMA_DIR = DATA_DIR / "chroma_db"         # persistent vector store

for d in (UPLOADS_DIR, IMAGES_DIR, CHROMA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- Models ------------------------------------------------------------
# Local, free, fast text embedding model (runs on CPU, no API calls / cost).
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

# Which engine generates answers + image captions. Options: "securegpt"
# (default, your office-provided gateway), "groq" (free API tier, needs a
# free key), or "anthropic" (paid, needs ANTHROPIC_API_KEY).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "securegpt").lower()

# --- SecureGPT (office-provided gateway) ---
# Fill these in your .env file. Assumed OpenAI-compatible: POST {BASE_URL}/chat/completions
# with an "Authorization: Bearer <key>" header. If your office's SecureGPT
# differs from this, only _securegpt_chat / _securegpt_caption in
# llm_provider.py need to change.
SECUREGPT_API_KEY = os.getenv("SECUREGPT_API_KEY", "")
SECUREGPT_BASE_URL = os.getenv("SECUREGPT_BASE_URL", "https://YOUR_SECUREGPT_BASE_URL/v1")
SECUREGPT_MODEL = os.getenv("SECUREGPT_MODEL", "YOUR_SECUREGPT_MODEL_NAME")
# If SecureGPT also supports vision/image input on the same or a different
# model, set this. If it doesn't support vision at all, leave USE_VISION_CAPTIONING=false.
SECUREGPT_VISION_MODEL = os.getenv("SECUREGPT_VISION_MODEL", SECUREGPT_MODEL)

# --- Groq (free API tier, OpenAI-compatible) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_TEXT_MODEL = os.getenv("GROQ_TEXT_MODEL", "llama-3.3-70b-versatile")
GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "llama-3.2-11b-vision-preview")

# --- Anthropic (paid, optional) ---
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Turn off if you want faster ingestion and don't need images to be
# individually understood (OCR text will still be extracted and indexed).
USE_VISION_CAPTIONING = os.getenv("USE_VISION_CAPTIONING", "true").lower() == "true"

# ---- Chunking ----------------------------------------------------------
CHUNK_SIZE_WORDS = int(os.getenv("CHUNK_SIZE_WORDS", "220"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "40"))

# ---- Retrieval -----------------------------------------------------------
TOP_K = int(os.getenv("TOP_K", "6"))

COLLECTION_NAME = "documents"
