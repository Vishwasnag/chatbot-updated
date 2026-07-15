"""
Single interface for both text generation and image captioning, backed by
whichever provider is configured in .env (LLM_PROVIDER).

  securegpt  -> your office-provided gateway, needs SECUREGPT_API_KEY
  groq       -> free API tier, needs a free key from console.groq.com
  anthropic  -> paid, needs ANTHROPIC_API_KEY

Everything else in the app (ingest.py, rag_engine.py) just calls
chat_complete() / caption_image() and doesn't care which provider is active.
"""
import base64
import io
import requests

from config import (
    LLM_PROVIDER,
    SECUREGPT_API_KEY, SECUREGPT_BASE_URL, SECUREGPT_MODEL, SECUREGPT_VISION_MODEL,
    GROQ_API_KEY, GROQ_BASE_URL, GROQ_TEXT_MODEL, GROQ_VISION_MODEL,
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
)


def _image_to_b64(pil_image) -> str:
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Text generation
# ---------------------------------------------------------------------------
def chat_complete(system: str, user_text: str) -> str:
    try:
        if LLM_PROVIDER == "securegpt":
            return _securegpt_chat(system, user_text)
        elif LLM_PROVIDER == "groq":
            return _groq_chat(system, user_text)
        elif LLM_PROVIDER == "anthropic":
            return _anthropic_chat(system, user_text)
        else:
            return f"Unknown LLM_PROVIDER '{LLM_PROVIDER}' in config."
    except requests.exceptions.ConnectionError:
        if LLM_PROVIDER == "securegpt":
            return ("Could not reach SecureGPT at " + SECUREGPT_BASE_URL + ". "
                     "Check SECUREGPT_BASE_URL in your .env and that you have "
                     "network access to it (VPN/office network, etc.).")
        raise
    except Exception as e:
        return f"Generation failed ({LLM_PROVIDER}): {e}"


def _securegpt_chat(system: str, user_text: str) -> str:
    if not SECUREGPT_API_KEY:
        return "SECUREGPT_API_KEY is not set. Add it to your .env file."

    headers = {
        "Authorization": f"Bearer {SECUREGPT_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": SECUREGPT_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
    }
    resp = requests.post(
        f"{SECUREGPT_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _groq_chat(system: str, user_text: str) -> str:
    if not GROQ_API_KEY:
        return "GROQ_API_KEY is not set. Get a free key at console.groq.com and add it to .env."
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={
            "model": GROQ_TEXT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _anthropic_chat(system: str, user_text: str) -> str:
    if not ANTHROPIC_API_KEY:
        return "ANTHROPIC_API_KEY is not set."
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_text}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


# ---------------------------------------------------------------------------
# Image captioning
# ---------------------------------------------------------------------------
CAPTION_PROMPT = ("Describe what this image shows in 1-3 factual sentences. "
                   "Include any numbers, labels, chart types, or diagram structure visible. "
                   "Be concise and literal, no speculation.")


def caption_image(pil_image) -> str:
    try:
        if LLM_PROVIDER == "securegpt":
            return _securegpt_caption(pil_image)
        elif LLM_PROVIDER == "groq":
            return _groq_caption(pil_image)
        elif LLM_PROVIDER == "anthropic":
            return _anthropic_caption(pil_image)
        return ""
    except Exception:
        # Captioning is a nice-to-have; never let it break ingestion.
        return ""


def _securegpt_caption(pil_image) -> str:
    if not SECUREGPT_API_KEY:
        return ""
    b64 = _image_to_b64(pil_image)
    headers = {
        "Authorization": f"Bearer {SECUREGPT_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": SECUREGPT_VISION_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": CAPTION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
    }
    resp = requests.post(
        f"{SECUREGPT_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _groq_caption(pil_image) -> str:
    if not GROQ_API_KEY:
        return ""
    b64 = _image_to_b64(pil_image)
    resp = requests.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={
            "model": GROQ_VISION_MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": CAPTION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _anthropic_caption(pil_image) -> str:
    if not ANTHROPIC_API_KEY:
        return ""
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    b64 = _image_to_b64(pil_image)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": CAPTION_PROMPT},
            ],
        }],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()
