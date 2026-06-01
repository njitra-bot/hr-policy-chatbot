from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import settings
from app.ingestion.embedder import get_vectorstore, ingest_documents
from app.ingestion.loader import load_documents
from app.retrieval.retriever import build_retriever
from app.chat.chain import build_chain, ask

import shutil
import tempfile
from pathlib import Path


# --------------------------------------------------------------------------- #
# App-level state: one shared chain per process (stateful memory per session  #
# is scoped to the process lifetime — fine for single-user / demo use)        #
# --------------------------------------------------------------------------- #
_chain = None


def _init_chain():
    global _chain
    vectorstore = get_vectorstore()
    retriever = build_retriever(vectorstore)
    _chain = build_chain(retriever)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_chain()
    yield


app = FastAPI(
    title="HR Policy & Compliance ChatBot",
    description="RAG-powered assistant for HR policies using Claude + ChromaDB",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# --------------------------------------------------------------------------- #
# Request / Response Models                                                    #
# --------------------------------------------------------------------------- #

class ChatRequest(BaseModel):
    message: str


class Source(BaseModel):
    source: str
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]


class IngestResponse(BaseModel):
    message: str
    chunks_indexed: int
    files_processed: int


class DocumentInfo(BaseModel):
    source: str
    file_path: Optional[str] = None


# --------------------------------------------------------------------------- #
# Routes                                                                       #
# --------------------------------------------------------------------------- #

@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.openai_model}


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if _chain is None:
        raise HTTPException(status_code=503, detail="Chat chain not initialized.")

    answer, sources = ask(_chain, request.message)
    return ChatResponse(
        answer=answer,
        sources=[Source(**s) for s in sources],
    )


@app.post("/api/ingest/directory", response_model=IngestResponse)
def ingest_from_directory():
    """Ingest all .txt and .docx files from the configured policies directory."""
    try:
        documents = load_documents(settings.policies_dir)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    unique_sources = len({d.metadata.get("source") for d in documents})
    chunks = ingest_documents(documents)

    # Rebuild the chain so it picks up the newly indexed docs
    _init_chain()

    return IngestResponse(
        message="Ingestion complete.",
        chunks_indexed=chunks,
        files_processed=unique_sources,
    )


@app.post("/api/ingest/upload", response_model=IngestResponse)
async def ingest_uploaded_files(files: List[UploadFile] = File(...)):
    """Upload and ingest .txt or .docx files directly via multipart form."""
    allowed = {".txt", ".docx"}
    with tempfile.TemporaryDirectory() as tmp_dir:
        saved = []
        for upload in files:
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in allowed:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {upload.filename}. Only .txt and .docx are allowed.",
                )
            dest = Path(tmp_dir) / upload.filename
            with dest.open("wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved.append(dest)

        try:
            documents = load_documents(tmp_dir)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        chunks = ingest_documents(documents)

    _init_chain()

    return IngestResponse(
        message="Upload and ingestion complete.",
        chunks_indexed=chunks,
        files_processed=len(saved),
    )


@app.get("/api/documents", response_model=List[str])
def list_documents():
    """List all unique document sources currently indexed in ChromaDB."""
    vectorstore = get_vectorstore()
    result = vectorstore.get()
    sources = sorted({
        meta.get("source", "unknown")
        for meta in result.get("metadatas", [])
        if meta
    })
    return sources


@app.delete("/api/documents/{source_name}")
def delete_document(source_name: str):
    """Remove a specific document from the vector store by its source filename."""
    vectorstore = get_vectorstore()
    existing = vectorstore.get(where={"source": source_name})
    if not existing or not existing.get("ids"):
        raise HTTPException(status_code=404, detail=f"Document '{source_name}' not found.")
    vectorstore.delete(ids=existing["ids"])
    _init_chain()
    return {"message": f"Deleted '{source_name}' and refreshed the index."}
