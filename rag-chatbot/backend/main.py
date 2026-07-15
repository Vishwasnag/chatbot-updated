import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import UPLOADS_DIR, IMAGES_DIR, ROOT_DIR
from ingest import PARSERS
import rag_engine

app = FastAPI(title="Document RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve extracted/uploaded images so the frontend can show thumbnails next to citations
app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def root():
    return FileResponse(str(ROOT_DIR / "frontend" / "index.html"))


@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    results = []
    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in PARSERS:
            results.append({"file": f.filename, "status": "skipped", "reason": f"unsupported type {ext}"})
            continue

        dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{f.filename}"
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)

        try:
            n_chunks = rag_engine.ingest_file(dest)
            results.append({"file": f.filename, "status": "ingested", "chunks": n_chunks})
        except Exception as e:
            results.append({"file": f.filename, "status": "error", "reason": str(e)})

    return {"results": results}


@app.post("/chat")
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    result = rag_engine.answer_query(req.message)
    return result


@app.get("/documents")
def documents():
    return {"documents": rag_engine.list_documents()}


@app.delete("/documents/{source_name}")
def delete_document(source_name: str):
    n = rag_engine.delete_document(source_name)
    return {"deleted_chunks": n}


@app.get("/health")
def health():
    return {"status": "ok"}
