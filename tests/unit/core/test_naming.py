from pathlib import PurePosixPath, PureWindowsPath

import pytest

from ocrlayer.core.naming import is_output, is_pdf, output_of


@pytest.mark.parametrize(
    "name, output",
    [
        ("book.pdf", "book_OCR.pdf"),
        ("Book.PDF", "Book_OCR.PDF"),
        ("notes.v2.pdf", "notes.v2_OCR.pdf"),
        ("Übung 3 \u2013 Lösungen.pdf", "Übung 3 \u2013 Lösungen_OCR.pdf"),
    ],
)
def test_the_output_sits_next_to_the_source_with_the_suffix(name: str, output: str) -> None:
    assert output_of(PurePosixPath("/shelf", name)) == PurePosixPath("/shelf", output)
    assert output_of(PureWindowsPath("D:/shelf", name)) == PureWindowsPath("D:/shelf", output)


@pytest.mark.parametrize("name", ["book_OCR.pdf", "book_ocr.pdf", "Book_Ocr.PDF"])
def test_an_output_is_known_as_one_whatever_its_case(name: str) -> None:
    assert is_output(PurePosixPath(name))


@pytest.mark.parametrize("name", ["book.pdf", "OCR.pdf", "book_OCR.pdf.bak", "book_OCRed.pdf"])
def test_other_names_are_no_outputs(name: str) -> None:
    assert not is_output(PurePosixPath(name))


@pytest.mark.parametrize("name, pdf", [("a.pdf", True), ("a.PDF", True), ("a.pdf.txt", False), ("pdf", False)])
def test_only_names_ending_in_pdf_are_pdfs(name: str, *, pdf: bool) -> None:
    assert is_pdf(PurePosixPath(name)) is pdf
