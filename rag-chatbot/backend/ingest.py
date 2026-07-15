"""
Document ingestion pipeline.

Supported inputs: .pdf, .docx, .txt/.md, and standalone images (.png/.jpg/.jpeg/.webp).

Everything - regular text AND image content - ends up as plain-text "chunks"
in a single vector collection. Images are represented by:
  1) OCR'd text found inside them (pytesseract), and
  2) a short natural-language caption (via Claude vision), when enabled.
This keeps retrieval simple: one embedding space, one similarity search,
no separate cross-modal matching logic.
"""
import io
import os
import uuid
from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF
import docx
from PIL import Image
import pytesseract

from config import IMAGES_DIR, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS, USE_VISION_CAPTIONING
import llm_provider


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start = end - overlap if end - overlap > start else end
    return chunks


# ---------------------------------------------------------------------------
# Image understanding (OCR + optional vision caption)
# ---------------------------------------------------------------------------
def _save_image(pil_image: Image.Image, source_name: str) -> str:
    fname = f"{Path(source_name).stem}_{uuid.uuid4().hex[:8]}.png"
    out_path = IMAGES_DIR / fname
    pil_image.save(out_path)
    return str(out_path)


def _ocr_text(pil_image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(pil_image).strip()
    except Exception:
        return ""


def _vision_caption(pil_image: Image.Image) -> str:
    if not USE_VISION_CAPTIONING:
        return ""
    return llm_provider.caption_image(pil_image)


def describe_image(pil_image: Image.Image, source_name: str) -> Dict:
    """Returns a dict with saved path + combined text description for embedding."""
    saved_path = _save_image(pil_image, source_name)
    ocr = _ocr_text(pil_image)
    caption = _vision_caption(pil_image)
    parts = []
    if caption:
        parts.append(f"Image description: {caption}")
    if ocr:
        parts.append(f"Text found in image: {ocr}")
    combined = "\n".join(parts) if parts else "Image with no detectable text or caption available."
    return {"image_path": saved_path, "text": combined}


# ---------------------------------------------------------------------------
# Per-format parsers -> list of {"text": str, "metadata": {...}}
# ---------------------------------------------------------------------------
def parse_pdf(path: Path) -> List[Dict]:
    records = []
    doc = fitz.open(path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text().strip()
        for chunk in chunk_text(page_text):
            records.append({"text": chunk, "metadata": {
                "source": path.name, "page": page_num + 1, "type": "text"}})

        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                pil_img = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                if pil_img.width < 40 or pil_img.height < 40:
                    continue  # skip tiny icons/artifacts
                desc = describe_image(pil_img, path.name)
                records.append({"text": desc["text"], "metadata": {
                    "source": path.name, "page": page_num + 1, "type": "image",
                    "image_path": desc["image_path"]}})
            except Exception:
                continue
    doc.close()
    return records


def parse_docx(path: Path) -> List[Dict]:
    records = []
    d = docx.Document(path)

    full_text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    for chunk in chunk_text(full_text):
        records.append({"text": chunk, "metadata": {"source": path.name, "page": None, "type": "text"}})

    # embedded images live in the docx package under word/media/
    try:
        for rel in d.part.rels.values():
            if "image" in rel.reltype:
                try:
                    image_bytes = rel.target_part.blob
                    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    if pil_img.width < 40 or pil_img.height < 40:
                        continue
                    desc = describe_image(pil_img, path.name)
                    records.append({"text": desc["text"], "metadata": {
                        "source": path.name, "page": None, "type": "image",
                        "image_path": desc["image_path"]}})
                except Exception:
                    continue
    except Exception:
        pass
    return records


def parse_text_file(path: Path) -> List[Dict]:
    text = path.read_text(errors="ignore")
    return [{"text": c, "metadata": {"source": path.name, "page": None, "type": "text"}}
            for c in chunk_text(text)]


def parse_image_file(path: Path) -> List[Dict]:
    pil_img = Image.open(path).convert("RGB")
    desc = describe_image(pil_img, path.name)
    return [{"text": desc["text"], "metadata": {
        "source": path.name, "page": None, "type": "image", "image_path": desc["image_path"]}}]


PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_text_file,
    ".md": parse_text_file,
    ".png": parse_image_file,
    ".jpg": parse_image_file,
    ".jpeg": parse_image_file,
    ".webp": parse_image_file,
}


def parse_file(path: Path) -> List[Dict]:
    ext = path.suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ValueError(f"Unsupported file type: {ext}")
    return parser(path)
