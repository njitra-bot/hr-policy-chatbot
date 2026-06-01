from pathlib import Path
from typing import List

from langchain_community.document_loaders import TextLoader, Docx2txtLoader
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".txt", ".docx"}


def load_documents(directory: str) -> List[Document]:
    """Load all .txt and .docx files from a directory."""
    docs: List[Document] = []
    policy_dir = Path(directory)

    if not policy_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {directory}")

    files = [f for f in policy_dir.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS]

    if not files:
        raise ValueError(f"No .txt or .docx files found in: {directory}")

    for file_path in files:
        try:
            if file_path.suffix.lower() == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
            else:
                loader = Docx2txtLoader(str(file_path))

            loaded = loader.load()
            # Attach the filename as metadata so we can cite sources later
            for doc in loaded:
                doc.metadata["source"] = file_path.name
                doc.metadata["file_path"] = str(file_path)
            docs.extend(loaded)
        except Exception as e:
            # Log but continue — one bad file shouldn't abort the whole ingest
            print(f"[loader] Skipping {file_path.name}: {e}")

    return docs
