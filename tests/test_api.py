"""Integration-style tests for FastAPI endpoints (Claude + ChromaDB mocked)."""
from unittest.mock import MagicMock, patch
import io

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, AIMessage


@pytest.fixture(scope="module")
def client():
    mock_chain = MagicMock()
    mock_chain.invoke.return_value = "You are entitled to 20 days of annual leave."

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        MagicMock(
            page_content="Employees are entitled to 20 days.",
            metadata={"source": "leave_policy.txt"},
        )
    ]

    chain_state = {"chain": mock_chain, "retriever": mock_retriever, "history": []}

    with (
        patch("app.ingestion.embedder.HuggingFaceEmbeddings"),
        patch("app.ingestion.embedder.Chroma"),
        patch("app.chat.chain.ChatOpenAI"),
        # Patch _init_chain so lifespan sets our mock chain instead of hitting real services
        patch("app.main._init_chain"),
    ):
        import app.main
        # Directly inject the mock chain state
        app.main._chain = chain_state

        with TestClient(app.main.app) as c:
            yield c


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_includes_model(self, client):
        resp = client.get("/health")
        assert "model" in resp.json()


class TestChatEndpoint:
    def test_chat_returns_answer_and_sources(self, client):
        resp = client.post("/api/chat", json={"message": "How many days of annual leave do I get?"})
        assert resp.status_code == 200
        body = resp.json()
        assert "answer" in body
        assert "sources" in body
        assert len(body["answer"]) > 0

    def test_chat_empty_message_returns_400(self, client):
        resp = client.post("/api/chat", json={"message": "   "})
        assert resp.status_code == 400

    def test_chat_missing_message_field_returns_422(self, client):
        resp = client.post("/api/chat", json={})
        assert resp.status_code == 422

    def test_sources_have_source_and_excerpt_fields(self, client):
        resp = client.post("/api/chat", json={"message": "What is the leave policy?"})
        assert resp.status_code == 200
        sources = resp.json()["sources"]
        if sources:
            assert "source" in sources[0]
            assert "excerpt" in sources[0]


class TestIngestDirectoryEndpoint:
    def test_ingest_directory_success(self, client):
        with (
            patch("app.main.load_documents") as mock_load,
            patch("app.main.ingest_documents") as mock_ingest,
        ):
            mock_load.return_value = [
                MagicMock(metadata={"source": "test_policy.txt"})
            ]
            mock_ingest.return_value = 3

            resp = client.post("/api/ingest/directory")
            assert resp.status_code == 200
            body = resp.json()
            assert body["chunks_indexed"] == 3
            assert body["files_processed"] == 1

    def test_ingest_directory_missing_dir_returns_400(self, client):
        with patch("app.main.load_documents", side_effect=FileNotFoundError("not found")):
            resp = client.post("/api/ingest/directory")
            assert resp.status_code == 400


class TestUploadEndpoint:
    def test_upload_txt_file(self, client):
        with (
            patch("app.main.load_documents") as mock_load,
            patch("app.main.ingest_documents") as mock_ingest,
        ):
            mock_load.return_value = [MagicMock(metadata={"source": "policy.txt"})]
            mock_ingest.return_value = 5

            file_content = b"HR leave policy content here."
            resp = client.post(
                "/api/ingest/upload",
                files=[("files", ("policy.txt", io.BytesIO(file_content), "text/plain"))],
            )
            assert resp.status_code == 200
            assert resp.json()["chunks_indexed"] == 5

    def test_upload_rejects_unsupported_file_type(self, client):
        resp = client.post(
            "/api/ingest/upload",
            files=[("files", ("policy.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        )
        assert resp.status_code == 400
        assert "Unsupported file type" in resp.json()["detail"]


class TestDocumentsEndpoint:
    def test_list_documents(self, client):
        with patch("app.main.get_vectorstore") as mock_vs_fn:
            mock_vs = MagicMock()
            mock_vs.get.return_value = {
                "metadatas": [
                    {"source": "leave_policy.txt"},
                    {"source": "code_of_conduct.txt"},
                ]
            }
            mock_vs_fn.return_value = mock_vs

            resp = client.get("/api/documents")
            assert resp.status_code == 200
            docs = resp.json()
            assert "leave_policy.txt" in docs
            assert "code_of_conduct.txt" in docs

    def test_delete_existing_document(self, client):
        with patch("app.main.get_vectorstore") as mock_vs_fn:
            mock_vs = MagicMock()
            mock_vs.get.return_value = {"ids": ["id1", "id2"]}
            mock_vs_fn.return_value = mock_vs

            resp = client.delete("/api/documents/leave_policy.txt")
            assert resp.status_code == 200
            mock_vs.delete.assert_called_once_with(ids=["id1", "id2"])

    def test_delete_nonexistent_document_returns_404(self, client):
        with patch("app.main.get_vectorstore") as mock_vs_fn:
            mock_vs = MagicMock()
            mock_vs.get.return_value = {"ids": []}
            mock_vs_fn.return_value = mock_vs

            resp = client.delete("/api/documents/ghost.txt")
            assert resp.status_code == 404
