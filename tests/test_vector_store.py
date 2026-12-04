from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from src.document_intelligence.vector_store import (
    build_vector_store,
    search_documents,
)


def test_empty_chunks_raise_error():
    with pytest.raises(ValueError, match="empty documents"):
        build_vector_store([], None)


@patch("src.document_intelligence.vector_store.Chroma.from_documents")
def test_build_vector_store(mock_from_documents):
    chunks = [
        Document(
            page_content="Python is a programming language.",
            metadata={"source": "sample.pdf", "page": 1},
        )
    ]

    embedding_model = object()

    build_vector_store(chunks, embedding_model)

    mock_from_documents.assert_called_once_with(
        documents=chunks,
        embedding=embedding_model,
        collection_name="document_intelligence",
        persist_directory=None,
    )


def test_search_documents():
    mock_store = type(
        "MockStore",
        (),
        {
            "similarity_search": lambda self, query, k: [
                Document(page_content="Python is useful.")
            ]
        },
    )()

    results = search_documents(mock_store, "What is Python?", k=2)

    assert len(results) == 1
    assert results[0].page_content == "Python is useful."


def test_empty_search_query():
    with pytest.raises(ValueError, match="query cannot be empty"):
        search_documents(None, "   ")


def test_invalid_search_count():
    with pytest.raises(ValueError, match="greater than zero"):
        search_documents(None, "Python", k=0)