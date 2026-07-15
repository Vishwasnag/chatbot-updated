"""
Vector store + retrieval + generation.
"""
import uuid
from pathlib import Path
from typing import List, Dict

import chromadb
from chromadb.utils import embedding_functions

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL_NAME, TOP_K
from ingest import parse_file
import llm_provider

_embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL_NAME
)

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME, embedding_function=_embedding_fn
)


def ingest_file(path: Path) -> int:
    """Parses a file and adds its chunks to the vector store. Returns #chunks added."""
    records = parse_file(path)
    if not records:
        return 0

    ids, docs, metadatas = [], [], []
    for r in records:
        ids.append(str(uuid.uuid4()))
        docs.append(r["text"])
        meta = {k: v for k, v in r["metadata"].items() if v is not None}
        metadatas.append(meta)

    _collection.add(ids=ids, documents=docs, metadatas=metadatas)
    return len(records)


def list_documents() -> List[str]:
    data = _collection.get(include=["metadatas"])
    return sorted({m["source"] for m in data["metadatas"] if "source" in m})


def delete_document(source_name: str) -> int:
    data = _collection.get(include=["metadatas"])
    ids_to_delete = [i for i, m in zip(data["ids"], data["metadatas"]) if m.get("source") == source_name]
    if ids_to_delete:
        _collection.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def retrieve(query: str, k: int = TOP_K) -> List[Dict]:
    result = _collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits


SYSTEM_PROMPT = """You are a precise research assistant that answers questions using ONLY the provided
document excerpts (which may describe text or images from the user's documents). Rules:
- Answer directly and concretely. Do not pad with filler.
- Ground every claim in the provided excerpts. If the excerpts don't contain the answer, say so plainly
  rather than guessing.
- When different excerpts conflict, point that out.
- When an excerpt came from an image, you may reference what the image shows.
- Keep answers focused; use short paragraphs or bullet points where that's clearer.
"""


def generate_answer(query: str, hits: List[Dict]) -> str:
    if not hits:
        return "I couldn't find anything relevant to that in the ingested documents."

    context_blocks = []
    for i, h in enumerate(hits, 1):
        src = h["metadata"].get("source", "unknown")
        page = h["metadata"].get("page")
        loc = f"{src}" + (f", page {page}" if page else "")
        context_blocks.append(f"[Excerpt {i} — {loc}]\n{h['text']}")
    context = "\n\n".join(context_blocks)

    user_message = f"Document excerpts:\n\n{context}\n\nQuestion: {query}"
    return llm_provider.chat_complete(SYSTEM_PROMPT, user_message)


def answer_query(query: str) -> Dict:
    hits = retrieve(query)
    answer = generate_answer(query, hits)
    sources = [{
        "source": h["metadata"].get("source"),
        "page": h["metadata"].get("page"),
        "type": h["metadata"].get("type"),
        "image_path": h["metadata"].get("image_path"),
        "snippet": h["text"][:280],
    } for h in hits]
    return {"answer": answer, "sources": sources}
