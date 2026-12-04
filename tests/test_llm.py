import pytest
from unittest.mock import patch

from src.document_intelligence.llm import create_llm


def test_create_llm():
    with patch("src.document_intelligence.llm.ChatGroq") as mock_chat:
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}):
            create_llm()

    mock_chat.assert_called_once_with(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key="test-key",
    )


def test_missing_api_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="GROQ_API_KEY is missing"):
            create_llm()