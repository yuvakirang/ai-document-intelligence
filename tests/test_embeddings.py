from unittest.mock import patch

from src.document_intelligence.embeddings import (
    create_embedding_model,
    DEFAULT_EMBEDDING_MODEL,
)


@patch("src.document_intelligence.embeddings.HuggingFaceEmbeddings")
def test_create_embedding_model(mock_embeddings):
    create_embedding_model()

    mock_embeddings.assert_called_once_with(
        model_name=DEFAULT_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )