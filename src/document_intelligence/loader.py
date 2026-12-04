
from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(
    file_path: str | Path,
    document_id: str | None = None,
) -> list[Document]:
    """
    Extract text from a PDF.

    Each extracted page becomes a LangChain Document with:
    - source: original PDF filename
    - page: 1-based page number
    - document_id: unique identifier for the uploaded PDF
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise ValueError("The provided path is not a file.")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    # Generate one unique ID for the entire PDF.
    pdf_id = document_id or str(uuid4())

    reader = PdfReader(str(path))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append(
                Document(
                    page_content=text.strip(),
                    metadata={
                        "source": path.name,
                        "page": page_number,
                        "document_id": pdf_id,
                    },
                )
            )

    if not documents:
        raise ValueError(
            "No extractable text found in the PDF. "
            "The PDF may contain scanned images instead of selectable text."
        )

    return documents