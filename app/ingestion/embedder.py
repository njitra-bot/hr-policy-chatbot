from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings


def _get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _get_vectorstore(embeddings: HuggingFaceEmbeddings) -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )


def ingest_documents(documents: List[Document]) -> int:
    """Chunk documents, embed them, and upsert into ChromaDB. Returns chunk count."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    embeddings = _get_embeddings()
    vectorstore = _get_vectorstore(embeddings)

    # Deduplicate by source so re-ingesting a file replaces rather than duplicates
    sources = {doc.metadata.get("source") for doc in documents}
    for source in sources:
        existing = vectorstore.get(where={"source": source})
        if existing and existing.get("ids"):
            vectorstore.delete(ids=existing["ids"])

    vectorstore.add_documents(chunks)
    return len(chunks)


def get_vectorstore() -> Chroma:
    """Return the persistent vectorstore for querying."""
    embeddings = _get_embeddings()
    return _get_vectorstore(embeddings)
