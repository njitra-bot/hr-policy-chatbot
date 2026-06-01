from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever


def build_retriever(vectorstore: Chroma, k: int = 5) -> VectorStoreRetriever:
    """Return a retriever that fetches the top-k most relevant chunks."""
    return vectorstore.as_retriever(
        search_type="mmr",  # Max Marginal Relevance reduces redundant chunks
        search_kwargs={"k": k, "fetch_k": k * 3},
    )
