from unittest.mock import Mock

import pytest

from src.document_intelligence.rag_pipeline import generate_answer


def test_generate_answer():
    mock_llm = Mock()
    mock_llm.invoke.return_value.content = (
        "Python is a programming language. [Source: sample.pdf, Page: 1]"
    )

    answer = generate_answer(
        question="What is Python?",
        context="[Source: sample.pdf, Page: 1]\nPython is a programming language.",
        llm=mock_llm,
    )

    assert "Python is a programming language" in answer
    mock_llm.invoke.assert_called_once()


def test_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generate_answer("", "Some document context.", llm=Mock())


def test_empty_context():
    answer = generate_answer(
        "What is Python?",
        "",
        llm=Mock(),
    )

    assert "couldn't find relevant information" in answer