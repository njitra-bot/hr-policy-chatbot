"""Tests for chunking and ChromaDB ingestion (all external deps mocked)."""
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from app.ingestion.embedder import ingest_documents


SAMPLE_DOCS = [
    Document(
        page_content="Employees are entitled to 20 days of annual leave per year.",
        metadata={"source": "leave_policy.txt", "file_path": "/data/leave_policy.txt"},
    ),
    Document(
        page_content="Sick leave entitlement is 10 days per calendar year.",
        metadata={"source": "leave_policy.txt", "file_path": "/data/leave_policy.txt"},
    ),
]


@patch("app.ingestion.embedder.Chroma")
@patch("app.ingestion.embedder.HuggingFaceEmbeddings")
class TestIngestDocuments:
    def test_returns_chunk_count(self, mock_embeddings_cls, mock_chroma_cls):
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": []}
        mock_chroma_cls.return_value = mock_vs

        count = ingest_documents(SAMPLE_DOCS)
        assert count > 0

    def test_calls_add_documents(self, mock_embeddings_cls, mock_chroma_cls):
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": []}
        mock_chroma_cls.return_value = mock_vs

        ingest_documents(SAMPLE_DOCS)
        mock_vs.add_documents.assert_called_once()

    def test_deletes_existing_source_before_reingest(self, mock_embeddings_cls, mock_chroma_cls):
        mock_vs = MagicMock()
        # Simulate existing chunks for this source
        mock_vs.get.return_value = {"ids": ["id1", "id2"]}
        mock_chroma_cls.return_value = mock_vs

        ingest_documents(SAMPLE_DOCS)
        mock_vs.delete.assert_called_once_with(ids=["id1", "id2"])

    def test_no_delete_when_source_is_new(self, mock_embeddings_cls, mock_chroma_cls):
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": []}
        mock_chroma_cls.return_value = mock_vs

        ingest_documents(SAMPLE_DOCS)
        mock_vs.delete.assert_not_called()

    def test_chunks_are_split_from_documents(self, mock_embeddings_cls, mock_chroma_cls):
        mock_vs = MagicMock()
        mock_vs.get.return_value = {"ids": []}
        mock_chroma_cls.return_value = mock_vs

        long_doc = [Document(
            page_content="word " * 500,
            metadata={"source": "big.txt", "file_path": "/data/big.txt"},
        )]
        count = ingest_documents(long_doc)
        # A 2500-word doc should produce more than 1 chunk
        assert count >= 2
