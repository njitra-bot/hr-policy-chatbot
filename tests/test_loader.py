"""Tests for document loading from .txt and .docx files."""
import os
import tempfile
import pytest

from app.ingestion.loader import load_documents


def _write(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


class TestLoadDocuments:
    def test_loads_txt_file(self, tmp_path):
        _write(tmp_path / "policy.txt", "This is an HR leave policy.")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert "HR leave policy" in docs[0].page_content
        assert docs[0].metadata["source"] == "policy.txt"

    def test_loads_multiple_txt_files(self, tmp_path):
        _write(tmp_path / "a.txt", "Policy A content.")
        _write(tmp_path / "b.txt", "Policy B content.")
        docs = load_documents(str(tmp_path))
        sources = {d.metadata["source"] for d in docs}
        assert sources == {"a.txt", "b.txt"}

    def test_ignores_unsupported_extensions(self, tmp_path):
        _write(tmp_path / "valid.txt", "Valid policy.")
        _write(tmp_path / "ignore.pdf", "Should be skipped.")
        _write(tmp_path / "ignore.csv", "Also skipped.")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0].metadata["source"] == "valid.txt"

    def test_raises_if_directory_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_documents("/nonexistent/path/to/policies")

    def test_raises_if_no_supported_files(self, tmp_path):
        _write(tmp_path / "readme.md", "No policy here.")
        with pytest.raises(ValueError, match="No .txt or .docx files found"):
            load_documents(str(tmp_path))

    def test_metadata_includes_file_path(self, tmp_path):
        _write(tmp_path / "policy.txt", "Policy content.")
        docs = load_documents(str(tmp_path))
        assert "file_path" in docs[0].metadata
        assert docs[0].metadata["file_path"].endswith("policy.txt")

    def test_loads_from_subdirectories(self, tmp_path):
        subdir = tmp_path / "sub"
        subdir.mkdir()
        _write(subdir / "nested.txt", "Nested policy content.")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0].metadata["source"] == "nested.txt"
