import pytest

from langchain_core.documents import Document
from src.document_intelligence.chunker import chunk_documents


def test_documents_are_split_into_chunks():
    document = Document(
        page_content="Artificial intelligence is transforming technology. " * 30,
        metadata={"source": "sample.pdf", "page": 1},
    )

    chunks = chunk_documents(
        [document],
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.page_content) <= 100
        assert chunk.metadata["source"] == "sample.pdf"
        assert chunk.metadata["page"] == 1


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=0)


def test_invalid_chunk_overlap():
    with pytest.raises(ValueError):
        chunk_documents([], chunk_size=100, chunk_overlap=100)