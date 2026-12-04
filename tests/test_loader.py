import pytest

from src.document_intelligence.loader import load_pdf


def test_missing_pdf():
    with pytest.raises(FileNotFoundError):
        load_pdf("missing_document.pdf")


def test_invalid_file_extension(tmp_path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("This is not a PDF.")

    with pytest.raises(ValueError, match="Only PDF"):
        load_pdf(text_file)