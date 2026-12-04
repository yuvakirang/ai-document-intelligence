
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from src.document_intelligence import rag_pipeline


# =========================================================
# PDF INGESTION
# =========================================================

def test_ingest_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% test PDF")

    documents = [
        Document(
            page_content="Python is a programming language.",
            metadata={
                "source": "sample.pdf",
                "page": 1,
                "document_id": "pdf-1",
            },
        )
    ]

    chunks = documents
    mock_model = object()
    mock_store = object()

    with (
        patch.object(
            rag_pipeline,
            "load_pdf",
            return_value=documents,
        ) as mock_load,
        patch.object(
            rag_pipeline,
            "chunk_documents",
            return_value=chunks,
        ),
        patch.object(
            rag_pipeline,
            "build_vector_store",
            return_value=mock_store,
        ) as mock_build,
    ):
        result = rag_pipeline.ingest_pdf(
            pdf_path,
            persist_directory="test_db",
            embedding_model=mock_model,
            document_id="pdf-1",
        )

    assert result is mock_store

    mock_load.assert_called_once_with(
        pdf_path,
        document_id="pdf-1",
    )

    mock_build.assert_called_once_with(
        chunks=chunks,
        embedding_model=mock_model,
        persist_directory="test_db",
        collection_name="document_intelligence",
    )


def test_ingest_pdf_file_not_found():
    with pytest.raises(FileNotFoundError):
        rag_pipeline.ingest_pdf("missing_sample.pdf")


def test_ingest_pdf_empty_chunks(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% test PDF")

    with (
        patch.object(
            rag_pipeline,
            "load_pdf",
            return_value=[
                Document(
                    page_content="Some text",
                    metadata={
                        "source": "sample.pdf",
                        "page": 1,
                    },
                )
            ],
        ),
        patch.object(
            rag_pipeline,
            "chunk_documents",
            return_value=[],
        ),
    ):
        with pytest.raises(
            ValueError,
            match="No text chunks",
        ):
            rag_pipeline.ingest_pdf(
                pdf_path,
                embedding_model=Mock(),
            )


# =========================================================
# ADD ANOTHER PDF
# =========================================================

def test_add_pdf_to_store(tmp_path):
    pdf_path = tmp_path / "second.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n% test PDF")

    mock_store = Mock()

    documents = [
        Document(
            page_content="Python supports object-oriented programming.",
            metadata={
                "source": "second.pdf",
                "page": 1,
                "document_id": "pdf-2",
            },
        )
    ]

    chunks = documents

    with (
        patch.object(
            rag_pipeline,
            "load_pdf",
            return_value=documents,
        ),
        patch.object(
            rag_pipeline,
            "chunk_documents",
            return_value=chunks,
        ),
        patch.object(
            rag_pipeline,
            "add_documents_to_store",
            return_value=1,
        ) as mock_add,
    ):
        result = rag_pipeline.add_pdf_to_store(
            pdf_path,
            mock_store,
            document_id="pdf-2",
        )

    assert result == 1

    mock_add.assert_called_once_with(
        vector_store=mock_store,
        chunks=chunks,
    )


def test_add_pdf_without_vector_store():
    with pytest.raises(
        ValueError,
        match="valid vector store",
    ):
        rag_pipeline.add_pdf_to_store(
            "sample.pdf",
            None,
        )


# =========================================================
# DELETE PDF
# =========================================================

def test_delete_pdf_from_store():
    mock_store = Mock()

    rag_pipeline.delete_pdf_from_store(
        mock_store,
        "pdf-1",
    )

    mock_store.delete.assert_called_once_with(
        where={"document_id": "pdf-1"}
    )


def test_delete_pdf_without_document_id():
    with pytest.raises(
        ValueError,
        match="Document ID cannot be empty",
    ):
        rag_pipeline.delete_pdf_from_store(
            Mock(),
            "",
        )


# =========================================================
# DOCUMENT FILTER
# =========================================================

def test_build_document_filter_all_pdfs():
    result = rag_pipeline.build_document_filter(None)

    assert result is None


def test_build_document_filter_one_pdf():
    result = rag_pipeline.build_document_filter(["pdf-1"])

    assert result == {
        "document_id": "pdf-1"
    }


def test_build_document_filter_multiple_pdfs():
    result = rag_pipeline.build_document_filter(
        ["pdf-1", "pdf-2"]
    )

    assert result == {
        "document_id": {
            "$in": ["pdf-1", "pdf-2"]
        }
    }


def test_build_document_filter_removes_duplicates():
    result = rag_pipeline.build_document_filter(
        ["pdf-1", "pdf-2", "pdf-1"]
    )

    assert result == {
        "document_id": {
            "$in": ["pdf-1", "pdf-2"]
        }
    }


def test_build_document_filter_empty_selection():
    with pytest.raises(
        ValueError,
        match="select at least one PDF",
    ):
        rag_pipeline.build_document_filter([])


# =========================================================
# RETRIEVAL
# =========================================================

def test_retrieve_relevant_chunks():
    expected = [
        Document(
            page_content="Python is useful.",
            metadata={
                "source": "sample.pdf",
                "page": 1,
            },
        )
    ]

    mock_store = Mock()

    with patch.object(
        rag_pipeline,
        "search_documents",
        return_value=expected,
    ) as mock_search:

        results = rag_pipeline.retrieve_relevant_chunks(
            mock_store,
            "What is Python?",
            k=2,
        )

    assert results == expected

    mock_search.assert_called_once_with(
        vector_store=mock_store,
        query="What is Python?",
        k=8,
    )


def test_retrieve_one_selected_pdf():
    expected = [
        Document(
            page_content="Python is useful.",
            metadata={
                "source": "python.pdf",
                "page": 1,
                "document_id": "pdf-1",
            },
        )
    ]

    mock_store = Mock()
    mock_store.similarity_search.return_value = expected

    results = rag_pipeline.retrieve_relevant_chunks(
        vector_store=mock_store,
        question="What is Python?",
        document_ids=["pdf-1"],
    )

    assert results == expected

    mock_store.similarity_search.assert_called_once_with(
        query="What is Python?",
        k=16,
        filter={"document_id": "pdf-1"},
    )


def test_retrieve_multiple_selected_pdfs():
    mock_store = Mock()
    mock_store.similarity_search.return_value = []

    rag_pipeline.retrieve_relevant_chunks(
        vector_store=mock_store,
        question="Explain Python",
        document_ids=["pdf-1", "pdf-2"],
    )

    mock_store.similarity_search.assert_called_once_with(
        query="Explain Python",
        k=16,
        filter={
            "document_id": {
                "$in": ["pdf-1", "pdf-2"]
            }
        },
    )


def test_retrieve_empty_question():
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        rag_pipeline.retrieve_relevant_chunks(
            Mock(),
            "",
        )


def test_retrieve_invalid_k():
    with pytest.raises(
        ValueError,
        match="k must be greater than zero",
    ):
        rag_pipeline.retrieve_relevant_chunks(
            Mock(),
            "What is Python?",
            k=0,
        )


def test_retrieve_without_vector_store():
    with pytest.raises(
        ValueError,
        match="at least one PDF",
    ):
        rag_pipeline.retrieve_relevant_chunks(
            None,
            "What is Python?",
        )


# =========================================================
# CONTEXT FORMATTING
# =========================================================

def test_format_retrieved_context():
    chunks = [
        Document(
            page_content="Python is a programming language.",
            metadata={
                "source": "sample.pdf",
                "page": 1,
            },
        )
    ]

    context = rag_pipeline.format_retrieved_context(chunks)

    assert "sample.pdf" in context
    assert "Page: 1" in context
    assert "Python is a programming language." in context


def test_format_empty_context():
    assert rag_pipeline.format_retrieved_context([]) == ""


def test_format_multiple_document_context():
    chunks = [
        Document(
            page_content="Python is easy to learn.",
            metadata={
                "source": "python.pdf",
                "page": 1,
            },
        ),
        Document(
            page_content="Java is object-oriented.",
            metadata={
                "source": "java.pdf",
                "page": 3,
            },
        ),
    ]

    context = rag_pipeline.format_retrieved_context(chunks)

    assert "python.pdf" in context
    assert "java.pdf" in context
    assert "Page: 1" in context
    assert "Page: 3" in context


# =========================================================
# ANSWER GENERATION
# =========================================================

def test_generate_answer():
    mock_llm = Mock()
    mock_llm.invoke.return_value = Mock(
        content="Python is a programming language."
    )

    result = rag_pipeline.generate_answer(
        question="What is Python?",
        context="Python is a programming language.",
        llm=mock_llm,
    )

    assert result == "Python is a programming language."

    mock_llm.invoke.assert_called_once()


def test_generate_answer_empty_question():
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        rag_pipeline.generate_answer(
            question="",
            context="Some context",
            llm=Mock(),
        )


def test_generate_answer_empty_context():
    result = rag_pipeline.generate_answer(
        question="What is Python?",
        context="",
        llm=Mock(),
    )

    assert "couldn't find relevant information" in result


# =========================================================
# ASK DOCUMENTS
# =========================================================

def test_ask_document():
    mock_store = Mock()
    mock_llm = Mock()

    retrieved_chunks = [
        Document(
            page_content="Python is a programming language.",
            metadata={
                "source": "sample.pdf",
                "page": 1,
            },
        )
    ]

    with (
        patch.object(
            rag_pipeline,
            "retrieve_relevant_chunks",
            return_value=retrieved_chunks,
        ),
        patch.object(
            rag_pipeline,
            "generate_answer",
            return_value="Python is a programming language.",
        ) as mock_generate,
    ):
        result = rag_pipeline.ask_document(
            vector_store=mock_store,
            question="What is Python?",
            llm=mock_llm,
        )

    assert result["answer"] == "Python is a programming language."

    assert result["sources"] == [
        {
            "source": "sample.pdf",
            "page": 1,
        }
    ]

    mock_generate.assert_called_once()


def test_ask_document_with_selected_pdfs():
    mock_store = Mock()
    mock_llm = Mock()

    retrieved_chunks = [
        Document(
            page_content="Python is useful.",
            metadata={
                "source": "python.pdf",
                "page": 1,
                "document_id": "pdf-1",
            },
        )
    ]

    with (
        patch.object(
            rag_pipeline,
            "retrieve_relevant_chunks",
            return_value=retrieved_chunks,
        ) as mock_retrieve,
        patch.object(
            rag_pipeline,
            "generate_answer",
            return_value="Python is useful.",
        ),
    ):
        result = rag_pipeline.ask_document(
            vector_store=mock_store,
            question="Explain Python",
            llm=mock_llm,
            document_ids=["pdf-1"],
        )

    assert result["answer"] == "Python is useful."

    mock_retrieve.assert_called_once_with(
        vector_store=mock_store,
        question="Explain Python",
        k=4,
        document_ids=["pdf-1"],
    )

    assert result["sources"][0]["document_id"] == "pdf-1"


def test_ask_document_empty_question():
    with pytest.raises(
        ValueError,
        match="Question cannot be empty",
    ):
        rag_pipeline.ask_document(
            vector_store=Mock(),
            question="",
        )


def test_ask_document_without_vector_store():
    with pytest.raises(
        ValueError,
        match="at least one PDF",
    ):
        rag_pipeline.ask_document(
            vector_store=None,
            question="What is Python?",
        )


def test_ask_document_without_relevant_chunks():
    with patch.object(
        rag_pipeline,
        "retrieve_relevant_chunks",
        return_value=[],
    ):
        result = rag_pipeline.ask_document(
            vector_store=Mock(),
            question="What is Python?",
        )

    assert result["sources"] == []

    assert (
        "couldn't find relevant information"
        in result["answer"]
    )