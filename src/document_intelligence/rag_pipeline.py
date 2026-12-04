
import re
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage

from .chunker import chunk_documents
from .embeddings import create_embedding_model
from .llm import create_llm
from .loader import load_pdf
from .vector_store import (
    add_documents_to_store,
    build_vector_store,
    search_documents,
)


# =========================================================
# RETRIEVAL SETTINGS
# =========================================================

DEFAULT_RETRIEVAL_K = 4
DEFAULT_CANDIDATE_MULTIPLIER = 4

MIN_RELEVANCE_SCORE = 0.15

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "can", "could", "did", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or",
    "should", "that", "the", "their", "this", "to",
    "was", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you",
    "explain", "describe", "define", "definition",
    "meaning", "tell", "me", "about", "give", "show",
    "please", "discuss", "elaborate", "write",
}

DEFINITION_PHRASES = (
    "is defined as",
    "are defined as",
    "refers to",
    "refer to",
    "can be defined as",
    "is the process of",
    "is a process of",
    "is a field of",
    "is an interdisciplinary",
    "is the study of",
    "are the study of",
    "is concerned with",
    "involves the process of",
    "is known as",
    "means",
)


# =========================================================
# COMMON RESPONSE
# =========================================================

def get_missing_information_message() -> str:
    """Return a consistent PDF-grounded missing-information response."""

    return (
        "I couldn't find relevant information "
        "in the selected PDF documents.\n\n"
        "Try asking about a topic that is covered in your "
        "uploaded documents, or select another PDF."
    )


# =========================================================
# DOCUMENT INGESTION
# =========================================================

def ingest_pdf(
    file_path: str | Path,
    persist_directory: str | Path | None = "data/chroma_db",
    embedding_model: Embeddings | None = None,
    collection_name: str = "document_intelligence",
    document_id: str | None = None,
) -> Chroma:
    """Process the first PDF and create a Chroma vector store."""

    pdf_path = Path(file_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_id = document_id or str(uuid4())

    documents = load_pdf(
        pdf_path,
        document_id=pdf_id,
    )

    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    model = (
        embedding_model
        if embedding_model is not None
        else create_embedding_model()
    )

    return build_vector_store(
        chunks=chunks,
        embedding_model=model,
        persist_directory=(
            str(persist_directory)
            if persist_directory is not None
            else None
        ),
        collection_name=collection_name,
    )


# =========================================================
# ADD ANOTHER PDF
# =========================================================

def add_pdf_to_store(
    file_path: str | Path,
    vector_store: Chroma,
    document_id: str | None = None,
) -> int:
    """Add another PDF to an existing Chroma vector store."""

    if vector_store is None:
        raise ValueError("A valid vector store is required.")

    pdf_path = Path(file_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pdf_id = document_id or str(uuid4())

    documents = load_pdf(
        pdf_path,
        document_id=pdf_id,
    )

    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError(
            "No text chunks were generated from the PDF."
        )

    return add_documents_to_store(
        vector_store=vector_store,
        chunks=chunks,
    )


# =========================================================
# DELETE ONE PDF
# =========================================================

def delete_pdf_from_store(
    vector_store: Chroma,
    document_id: str,
) -> None:
    """Delete all chunks belonging to one PDF."""

    if vector_store is None:
        raise ValueError("A valid vector store is required.")

    if not document_id or not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    vector_store.delete(
        where={"document_id": document_id}
    )


# =========================================================
# BUILD DOCUMENT FILTER
# =========================================================

def build_document_filter(
    document_ids: Sequence[str] | None,
) -> dict | None:
    """Build a Chroma metadata filter for selected PDFs."""

    if document_ids is None:
        return None

    selected_ids = list(
        dict.fromkeys(
            document_id.strip()
            for document_id in document_ids
            if isinstance(document_id, str)
            and document_id.strip()
        )
    )

    if not selected_ids:
        raise ValueError(
            "Please select at least one PDF to search."
        )

    if len(selected_ids) == 1:
        return {
            "document_id": selected_ids[0]
        }

    return {
        "document_id": {
            "$in": selected_ids
        }
    }


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def tokenize_text(text: str) -> set[str]:
    """Extract meaningful words for keyword matching."""

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text.lower(),
    )

    return {
        word
        for word in words
        if len(word) > 1 and word not in STOP_WORDS
    }


# =========================================================
# KEYWORD RELEVANCE
# =========================================================

def calculate_keyword_score(
    question: str,
    content: str,
) -> float:
    """Calculate the proportion of question keywords in a chunk."""

    question_words = tokenize_text(question)
    content_words = tokenize_text(content)

    if not question_words or not content_words:
        return 0.0

    matched_words = question_words.intersection(content_words)

    return len(matched_words) / len(question_words)


# =========================================================
# QUESTION CLASSIFICATION
# =========================================================

def is_definition_question(question: str) -> bool:
    """Check whether the user is asking for a definition."""

    normalized = question.lower().strip()

    patterns = (
        r"^what\s+is\b",
        r"^what\s+are\b",
        r"^define\b",
        r"^explain\s+what\b",
        r"^meaning\s+of\b",
        r"^definition\s+of\b",
    )

    return any(
        re.search(pattern, normalized)
        for pattern in patterns
    )


# =========================================================
# TOPIC EXTRACTION
# =========================================================

def extract_question_topic(question: str) -> str:
    """Extract the main topic from a question."""

    topic = question.lower().strip()

    prefixes = (
        "explain what is",
        "explain what are",
        "what is",
        "what are",
        "define",
        "meaning of",
        "definition of",
        "explain",
        "describe",
        "tell me about",
        "what do you mean by",
    )

    for prefix in prefixes:
        if topic.startswith(prefix + " "):
            topic = topic[len(prefix):].strip()
            break

    suffixes = (
        "in simple words",
        "in simple language",
        "in the pdf",
        "from the pdf",
        "from the document",
        "in this document",
        "in this pdf",
        "briefly",
        "in detail",
    )

    for suffix in suffixes:
        if topic.endswith(suffix):
            topic = topic[:-len(suffix)].strip()

    topic = re.sub(
        r"[?.,!;:]+$",
        "",
        topic,
    )

    return topic.strip()


# =========================================================
# EXACT PHRASE MATCHING
# =========================================================

def calculate_exact_phrase_score(
    question: str,
    content: str,
) -> float:
    """Check whether the extracted question topic appears in content."""

    topic = extract_question_topic(question)

    if not topic:
        return 0.0

    normalized_content = content.lower()

    pattern = (
        r"(?<![a-zA-Z0-9])"
        + re.escape(topic)
        + r"(?![a-zA-Z0-9])"
    )

    return float(
        re.search(pattern, normalized_content) is not None
    )


# =========================================================
# DEFINITION EVIDENCE
# =========================================================

def calculate_definition_score(content: str) -> float:
    """Identify definition-style wording in document content."""

    normalized = content.lower()

    if any(
        phrase in normalized
        for phrase in DEFINITION_PHRASES
    ):
        return 1.0

    return 0.0


def has_definition_evidence(
    question: str,
    content: str,
) -> bool:
    """
    Check whether a passage contains evidence for a definition.

    A topic heading by itself is not considered a definition.
    """

    topic = extract_question_topic(question)

    if not topic:
        return False

    normalized_content = content.lower()

    topic_pattern = (
        r"(?<![a-zA-Z0-9])"
        + re.escape(topic)
        + r"(?![a-zA-Z0-9])"
    )

    if not re.search(topic_pattern, normalized_content):
        return False

    escaped_topic = re.escape(topic)

    direct_patterns = (
        rf"{escaped_topic}\s+(?:is|are)\s+"
        rf"(?:a|an|the|the process|the study|concerned)",

        rf"{escaped_topic}\s*[:\-–—]\s+\w+",

        rf"{escaped_topic}\s+"
        rf"(?:{'|'.join(re.escape(p) for p in DEFINITION_PHRASES)})"
        rf"\s+",
    )

    return any(
        re.search(
            pattern,
            normalized_content,
        )
        for pattern in direct_patterns
    )


# =========================================================
# HYBRID RELEVANCE SCORE
# =========================================================

def calculate_relevance_score(
    question: str,
    content: str,
) -> float:
    """Calculate a lightweight local ranking score."""

    keyword_score = calculate_keyword_score(
        question,
        content,
    )

    exact_phrase_score = calculate_exact_phrase_score(
        question,
        content,
    )

    definition_score = (
        calculate_definition_score(content)
        if is_definition_question(question)
        else 0.0
    )

    return (
        keyword_score * 0.70
        + exact_phrase_score * 0.20
        + definition_score * 0.10
    )


# =========================================================
# EVIDENCE VALIDATION
# =========================================================

def has_sufficient_evidence(
    question: str,
    chunks: Sequence[Document],
) -> bool:
    """Check whether retrieved passages contain useful evidence."""

    if not chunks:
        return False

    for chunk in chunks:
        content = chunk.page_content.strip()

        if not content:
            continue

        if is_definition_question(question):
            if has_definition_evidence(
                question,
                content,
            ):
                return True

        else:
            relevance = calculate_relevance_score(
                question,
                content,
            )

            if relevance >= MIN_RELEVANCE_SCORE:
                return True

    return False


# =========================================================
# FILTER SUPPORTING EVIDENCE
# =========================================================

def select_evidence_chunks(
    question: str,
    chunks: Sequence[Document],
) -> list[Document]:
    """Select chunks that meet the evidence requirements."""

    selected = []

    for chunk in chunks:
        content = chunk.page_content.strip()

        if not content:
            continue

        if is_definition_question(question):
            if has_definition_evidence(
                question,
                content,
            ):
                selected.append(chunk)

        else:
            score = calculate_relevance_score(
                question,
                content,
            )

            if score >= MIN_RELEVANCE_SCORE:
                selected.append(chunk)

    return selected


# =========================================================
# RETRIEVAL
# =========================================================

def retrieve_relevant_chunks(
    vector_store: Chroma,
    question: str,
    k: int = DEFAULT_RETRIEVAL_K,
    document_ids: Sequence[str] | None = None,
) -> list[Document]:
    """Retrieve semantic candidates and rank them locally."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if k < 1:
        raise ValueError("k must be greater than zero.")

    if vector_store is None:
        raise ValueError(
            "Please process at least one PDF first."
        )

    metadata_filter = build_document_filter(document_ids)

    candidate_k = max(
        k,
        k * DEFAULT_CANDIDATE_MULTIPLIER,
    )

    if metadata_filter is None:
        candidates = search_documents(
            vector_store=vector_store,
            query=question.strip(),
            k=candidate_k,
        )
    else:
        candidates = vector_store.similarity_search(
            query=question.strip(),
            k=candidate_k,
            filter=metadata_filter,
        )

    ranked_chunks = sorted(
        enumerate(candidates),
        key=lambda item: (
            calculate_relevance_score(
                question,
                item[1].page_content,
            ),
            -item[0],
        ),
        reverse=True,
    )

    return [
        chunk
        for _, chunk in ranked_chunks[:k]
    ]


# =========================================================
# FORMAT DOCUMENT CONTEXT
# =========================================================

def format_retrieved_context(
    chunks: Sequence[Document],
) -> str:
    """Format retrieved chunks with filename and page number."""

    context_parts = []

    for chunk in chunks:
        metadata = chunk.metadata or {}

        source = metadata.get(
            "source",
            "Unknown source",
        )

        page = metadata.get(
            "page",
            "Unknown page",
        )

        context_parts.append(
            f"[Source: {source}, Page: {page}]\n"
            f"{chunk.page_content}"
        )

    return "\n\n".join(context_parts)


# =========================================================
# DEMO ANSWER GENERATION
# =========================================================

def generate_demo_answer(
    question: str,
    chunks: Sequence[Document],
) -> str:
    """Display PDF excerpts without calling an LLM."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not chunks:
        return get_missing_information_message()

    answer_parts = [
        "**Demo Mode — Retrieved information**",
        "",
        "The following passages were retrieved from your PDFs. "
        "They are original document excerpts, not AI-generated answers.",
        "",
    ]

    for index, chunk in enumerate(chunks[:3], start=1):
        content = chunk.page_content.strip()

        if len(content) > 900:
            content = content[:900].rsplit(" ", 1)[0] + "..."

        metadata = chunk.metadata or {}

        source = metadata.get(
            "source",
            "Unknown source",
        )

        page = metadata.get(
            "page",
            "Unknown page",
        )

        answer_parts.extend([
            f"**Retrieved excerpt {index}**",
            "",
            content,
            "",
            f"*Source: {source} — Page {page}*",
            "",
        ])

    return "\n".join(answer_parts)


# =========================================================
# LIVE ANSWER GENERATION
# =========================================================

def generate_answer(
    question: str,
    context: str,
    llm=None,
) -> str:
    """Generate a simple explanation using only supplied PDF context."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        return get_missing_information_message()

    model = llm if llm is not None else create_llm()

    messages = [
        SystemMessage(
            content=(
                "You are DocuMind AI, a PDF-grounded document "
                "understanding assistant.\n\n"
                "STRICT RULES:\n"
                "1. Use only the information in the supplied "
                "document context.\n"
                "2. Never use outside knowledge, assumptions, "
                "or information from your training data.\n"
                "3. Never invent facts, examples, definitions, "
                "steps, statistics, or explanations.\n"
                "4. If the supplied context does not contain enough "
                "information, clearly say that the answer could "
                "not be found in the selected PDFs.\n"
                "5. Explain supported information in simple, clear "
                "language without changing its meaning.\n"
                "6. Organize the answer with headings or bullet "
                "points when useful.\n"
                "7. Include source filenames and page numbers "
                "when available in the context.\n"
                "8. If the document provides only a list or heading, "
                "do not invent a detailed explanation.\n\n"
                "Your responsibility is to help users understand "
                "their uploaded documents accurately."
            )
        ),
        HumanMessage(
            content=(
                f"DOCUMENT CONTEXT:\n{context}\n\n"
                f"USER QUESTION:\n{question.strip()}\n\n"
                "Answer using only the supplied document context."
            )
        ),
    ]

    response = model.invoke(messages)

    return str(response.content)


# =========================================================
# BUILD SOURCE REFERENCES
# =========================================================

def build_source_references(
    chunks: Sequence[Document],
) -> list[dict]:
    """Build unique source references from retrieved chunks."""

    sources = []
    seen_sources = set()

    for chunk in chunks:
        metadata = chunk.metadata or {}

        source = metadata.get(
            "source",
            "Unknown source",
        )

        page = metadata.get(
            "page",
            "Unknown page",
        )

        document_id = metadata.get("document_id")

        source_key = (
            str(document_id),
            str(source),
            str(page),
        )

        if source_key in seen_sources:
            continue

        seen_sources.add(source_key)

        source_info = {
            "source": source,
            "page": page,
        }

        if document_id is not None:
            source_info["document_id"] = document_id

        sources.append(source_info)

    return sources


# =========================================================
# ASK SELECTED DOCUMENTS
# =========================================================

def ask_document(
    vector_store: Chroma,
    question: str,
    llm=None,
    k: int = DEFAULT_RETRIEVAL_K,
    document_ids: Sequence[str] | None = None,
    response_mode: str = "Live AI",
) -> dict:
    """Retrieve evidence and generate a Demo Mode or Live AI response."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if vector_store is None:
        raise ValueError(
            "Please process at least one PDF before asking questions."
        )

    if response_mode not in ("Demo Mode", "Live AI"):
        raise ValueError(
            "Invalid response mode. Choose Demo Mode or Live AI."
        )

    retrieved_chunks = retrieve_relevant_chunks(
        vector_store=vector_store,
        question=question.strip(),
        k=k,
        document_ids=document_ids,
    )

    evidence_chunks = select_evidence_chunks(
        question=question.strip(),
        chunks=retrieved_chunks,
    )

    if not has_sufficient_evidence(
        question=question.strip(),
        chunks=evidence_chunks,
    ):
        return {
            "answer": get_missing_information_message(),
            "sources": [],
        }

    sources = build_source_references(evidence_chunks)

    if response_mode == "Demo Mode":
        answer = generate_demo_answer(
            question=question.strip(),
            chunks=evidence_chunks,
        )
    else:
        context = format_retrieved_context(
            evidence_chunks
        )

        answer = generate_answer(
            question=question.strip(),
            context=context,
            llm=llm,
        )

    return {
        "answer": answer,
        "sources": sources,
    }