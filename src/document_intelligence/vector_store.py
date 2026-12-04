
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


DEFAULT_COLLECTION_NAME = "document_intelligence"


def build_vector_store(
    chunks: list[Document],
    embedding_model: Embeddings,
    persist_directory: str | None = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Create a Chroma vector store from document chunks."""

    if not chunks:
        raise ValueError(
            "Cannot create a vector store from empty documents."
        )

    if embedding_model is None:
        raise ValueError("An embedding model is required.")

    if not collection_name or not collection_name.strip():
        raise ValueError("Collection name cannot be empty.")

    return Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=persist_directory,
    )


def add_documents_to_store(
    vector_store: Chroma,
    chunks: list[Document],
) -> int:
    """Add additional PDF chunks to an existing Chroma vector store."""

    if not chunks:
        raise ValueError("Cannot add empty document chunks.")

    if vector_store is None:
        raise ValueError("A valid vector store is required.")

    vector_store.add_documents(chunks)

    return len(chunks)


def search_documents(
    vector_store: Chroma,
    query: str,
    k: int = 4,
) -> list[Document]:
    """Retrieve the most relevant chunks from the vector store."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if k <= 0:
        raise ValueError(
            "Number of results must be greater than zero."
        )

    if vector_store is None:
        raise ValueError("A valid vector store is required.")

    return vector_store.similarity_search(
        query.strip(),
        k=k,
    )