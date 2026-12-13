from pathlib import Path

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name

from ocrlayer.core.errors import DocumentError
from ocrlayer.pdf.draft import Draft
from ocrlayer.pdf.pages import Pages
from ocrlayer.pdf.stripping import strip_invisible_text, visible
from tests.support.pdfs import BROKEN_SECOND_PAGE, Sheet, pdf_of


def test_a_file_that_cannot_be_read_says_so(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="cannot be read"):
        _ = Draft.opened(tmp_path / "gone.pdf")
    with pytest.raises(DocumentError, match="cannot be read as a PDF"):
        _ = Pages.opened(tmp_path / "gone.pdf")


def test_a_page_that_cannot_be_loaded_names_its_number() -> None:
    with Pages.opened(BROKEN_SECOND_PAGE) as pages:
        assert len(pages) == 2
        assert pages.frame(0).area > 0
        with pytest.raises(DocumentError, match=r"page 2"):
            _ = pages.page(1)


def test_a_mode_that_is_no_number_counts_as_visible() -> None:
    raw = b"BT /Helv 12 Tf /Name Tr 72 700 Td (kept) Tj ET\nBT 3 Tr ET\n"
    with pikepdf.new() as pdf:
        kept, dropped = visible(pikepdf.parse_content_stream(pikepdf.Stream(pdf, raw)))
    assert not dropped
    assert len(kept) == 9


def test_inline_images_are_kept_while_invisible_text_goes() -> None:
    raw = b"q 10 0 0 10 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x80 EI Q\nBT 3 Tr /Helv 12 Tf 72 500 Td (old) Tj ET\n"
    with pikepdf.new() as pdf:
        stream = pikepdf.Stream(pdf, raw)
        kept, dropped = visible(pikepdf.parse_content_stream(stream))
    assert dropped
    assert any(isinstance(each, pikepdf.ContentStreamInlineImage) for each in kept)
    assert not any(str(getattr(each, "operator", "")) == "Tj" for each in kept)


def test_a_form_shared_by_pages_is_cleaned_once() -> None:
    with pikepdf.new() as pdf:
        form = pdf.make_stream(
            b"BT 3 Tr /F 12 Tf 72 700 Td (old) Tj ET\n",
            Type=Name.XObject,
            Subtype=Name.Form,
            BBox=Array([0, 0, 612, 792]),
        )
        resources = Dictionary(XObject=Dictionary({"/Old": form}))
        for _ in range(2):
            page = Dictionary(
                Type=Name.Page,
                MediaBox=Array([0, 0, 612, 792]),
                Resources=resources,
                Contents=pdf.make_stream(b"q /Old Do Q\n"),
            )
            pdf.pages.append(pikepdf.Page(page))
        assert strip_invisible_text(pdf)
        assert b"Tj" not in form.read_bytes()
        assert not strip_invisible_text(pdf)


def test_pages_without_forms_are_left_alone(tmp_path: Path) -> None:
    with pikepdf.open(pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "seen"),))])) as pdf:
        del pdf.pages[0].obj.Resources.XObject
        assert not strip_invisible_text(pdf)
