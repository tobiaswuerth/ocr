from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
import pytest
from pikepdf import Array, Dictionary, Name

from ocrlayer.core.blocks import Box
from ocrlayer.core.errors import DocumentError
from ocrlayer.core.layout import lines
from ocrlayer.pdf.draft import NOTE_KEY, Draft, PageLayer
from ocrlayer.pdf.pages import Pages
from tests.support.pdfs import Sheet, pdf_of


def text_of(source: Path | bytes) -> list[list[str]]:
    with Pages.opened(source) as pages:
        return ["".join(glyph.char for glyph in pages.page(index).glyphs).split() for index in range(len(pages))]


def written(tmp_path: Path, sheet: Sheet, text: str, box: Box) -> Path:
    source = pdf_of(tmp_path / "in.pdf", [sheet])
    target = tmp_path / "out.pdf"
    with Pages.opened(source) as pages:
        frame = pages.frame(0)
    with Draft.opened(source) as draft:
        draft.write({0: PageLayer(frame, lines(text, frame.points(box), wrap=True))}, target, "ocrlayer test")
    return target


def test_visible_text_is_read_where_it_stands(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "Hello"),))])
    with Pages.opened(source) as pages:
        page = pages.page(0)
    assert "".join(glyph.char for glyph in page.glyphs) == "Hello"
    first = page.glyphs[0]
    assert first.x == pytest.approx(0.12, abs=0.01)
    assert first.y == pytest.approx(1 - 704 / 792, abs=0.01)
    assert page.picture_share == 0


def test_glyphs_are_placed_on_the_page_as_shown_when_it_is_turned(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "Hi"),), turns=1)])
    with Pages.opened(source) as pages:
        glyph = pages.page(0).glyphs[0]
    assert glyph.x == pytest.approx(704 / 792, abs=0.01)
    assert glyph.y == pytest.approx(1 - (612 - 72) / 612, abs=0.01)


@pytest.mark.parametrize("turns, corner", [(0, (0, 0)), (1, (1, 0)), (2, (1, 1)), (3, (0, 1))])
def test_frames_agree_with_how_pages_are_drawn(tmp_path: Path, turns: int, corner: tuple[int, int]) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(turns=turns, raw=b"0 g 0 692 100 100 re f\n")])
    with Pages.opened(source) as pages:
        image = pages.render(0, 200).convert("L")
        frame = pages.frame(0)
    x, y = frame.share(10, 782)
    assert (round(x), round(y)) == corner
    pixel = (int(x * (image.width - 1)), int(y * (image.height - 1)))
    assert image.getpixel(pixel) == 0


def test_the_share_of_a_page_under_pictures_is_measured_within_the_crop_box(tmp_path: Path) -> None:
    half = Sheet(picture=(0, 0, 612, 396))
    cropped = Sheet(picture=(0, 0, 612, 396), crop=(0, 396, 612, 792))
    source = pdf_of(tmp_path / "a.pdf", [half, cropped, Sheet(size=(0, 0))])
    with Pages.opened(source) as pages:
        assert pages.page(0).picture_share == pytest.approx(0.5)
        assert pages.page(1).picture_share == 0
        assert pages.page(2).picture_share == 0


def test_a_page_is_rendered_at_the_longest_side_asked(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(shade=0), Sheet(size=(72, 36))])
    with Pages.opened(source) as pages:
        dark = pages.render(0, 300)
        small = pages.render(1, 3000)
    assert max(dark.size) == 300
    assert small.size == (400, 200)


def test_a_damaged_file_is_refused_by_both_readers(tmp_path: Path) -> None:
    damaged = tmp_path / "damaged.pdf"
    _ = damaged.write_bytes(b"%PDF-1.7\nnot really")
    with pytest.raises(DocumentError, match="damaged"):
        _ = Draft.opened(damaged)
    with pytest.raises(DocumentError, match="damaged"):
        _ = Pages.opened(b"not a pdf")


@pytest.mark.parametrize("user", ["", "secret"])
def test_an_encrypted_file_is_refused(tmp_path: Path, user: str) -> None:
    source = pdf_of(tmp_path / "locked.pdf", [Sheet()], pikepdf.Encryption(owner="owner", user=user))
    with pytest.raises(DocumentError, match="encrypted"):
        _ = Draft.opened(source)


def test_a_file_without_invisible_text_is_read_as_it_is(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "Seen"),))])
    with Draft.opened(source) as draft:
        assert draft.reading is None


@pytest.mark.parametrize("in_form", [False, True])
def test_invisible_text_of_an_earlier_ocr_is_removed(tmp_path: Path, *, in_form: bool) -> None:
    sheet = Sheet(text=((72, 700, "Seen"),), hidden=((72, 600, "Old OCR"),), hidden_in_form=in_form)
    source = pdf_of(tmp_path / "a.pdf", [sheet])
    assert text_of(source) == [["Seen", "Old", "OCR"]]
    with Draft.opened(source) as draft:
        assert draft.reading is not None
        assert text_of(draft.reading) == [["Seen"]]


def test_removed_lines_still_move_to_the_next_line(tmp_path: Path) -> None:
    raw = b"BT 3 Tr /Helv 12 Tf 14 TL 72 500 Td (a) Tj (b) ' 1 2 (c) \" 0 Tr (d) Tj ET\n"
    source = pdf_of(tmp_path / "a.pdf", [Sheet(raw=raw)])
    with Draft.opened(source) as draft:
        assert draft.reading is not None
        with Pages.opened(draft.reading) as pages:
            (glyph,) = pages.page(0).glyphs
    assert glyph.char == "d"
    assert glyph.y == pytest.approx(1 - (500 - 28 + 4) / 792, abs=0.01)


def test_the_text_layer_is_read_back_exactly_where_it_was_put(tmp_path: Path) -> None:
    text = "# Lemma 2.1\n$$\\int_0^1 x\\,dx = \\tfrac{1}{2}$$ \U0001d538 ü 中"
    target = written(tmp_path, Sheet(shade=200), text, Box(0.1, 0.2, 0.9, 0.4))
    with Pages.opened(target) as pages:
        glyphs = [glyph for glyph in pages.page(0).glyphs if not glyph.char.isspace()]
    assert "".join(glyph.char for glyph in glyphs) == "".join(text.split())
    assert all(0.1 <= glyph.x <= 0.9 and 0.2 <= glyph.y <= 0.4 for glyph in glyphs)


def test_the_text_layer_follows_a_turned_and_cropped_page(tmp_path: Path) -> None:
    sheet = Sheet(turns=1, crop=(50, 100, 562, 700))
    target = written(tmp_path, sheet, "Turned", Box(0.5, 0.1, 0.9, 0.3))
    with Pages.opened(target) as pages:
        glyphs = pages.page(0).glyphs
    assert "".join(glyph.char for glyph in glyphs) == "Turned"
    assert all(0.5 <= glyph.x <= 0.9 and 0.1 <= glyph.y <= 0.3 for glyph in glyphs)


def test_the_text_layer_cannot_be_seen(tmp_path: Path) -> None:
    sheet = Sheet(shade=180, text=((72, 700, "Seen"),))
    source = pdf_of(tmp_path / "in.pdf", [sheet])
    target = written(tmp_path, sheet, "A great deal of text\nover two lines", Box(0, 0, 1, 1))
    with Pages.opened(source) as before, Pages.opened(target) as after:
        assert before.render(0, 400).tobytes() == after.render(0, 400).tobytes()


def test_the_output_notes_what_made_it_and_keeps_the_pages(tmp_path: Path) -> None:
    target = written(tmp_path, Sheet(), "x", Box(0, 0, 1, 1))
    with pikepdf.open(target) as pdf:
        assert str(pdf.docinfo[pikepdf.Name(NOTE_KEY)]) == "ocrlayer test"
        assert len(pdf.pages) == 1


def test_a_page_without_lines_gets_no_font(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "in.pdf", [Sheet()])
    target = tmp_path / "out.pdf"
    with Pages.opened(source) as pages:
        frame = pages.frame(0)
    with Draft.opened(source) as draft:
        draft.write({0: PageLayer(frame, ())}, target, "note")
    with pikepdf.open(target) as pdf:
        assert "/OCRLayer" not in str(pdf.pages[0].resources.get("/Font", {}))


def test_a_failed_write_leaves_no_file_behind(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "in.pdf", [Sheet()])
    blocked = tmp_path / "out.pdf"
    blocked.mkdir()
    with Draft.opened(source) as draft, pytest.raises(DocumentError, match=r"cannot be written to out\.pdf"):
        draft.write({}, blocked, "note")
    assert sorted(each.name for each in tmp_path.iterdir()) == ["in.pdf", "out.pdf"]


def test_a_missing_folder_cannot_be_written_to(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "in.pdf", [Sheet()])
    with Draft.opened(source) as draft, pytest.raises(DocumentError, match="cannot be written"):
        draft.write({}, tmp_path / "gone" / "out.pdf", "note")


def test_pdfium_reads_the_layer_as_text_of_its_page(tmp_path: Path) -> None:
    target = written(tmp_path, Sheet(), "Hello layer", Box(0.1, 0.1, 0.5, 0.2))
    document = pdfium.PdfDocument(target)
    try:
        assert document[0].get_textpage().get_text_range() == "Hello layer"
    finally:
        document.close()


@pytest.mark.parametrize("crop", [(-100, -100, 712, 892), (612, 792, 0, 0), (612, 0, 0, 792)])
def test_the_frame_is_the_part_of_the_page_a_viewer_shows(tmp_path: Path, crop: tuple[float, ...]) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(crop=(crop[0], crop[1], crop[2], crop[3]))])
    with Pages.opened(source) as pages:
        frame = pages.frame(0)
        image = pages.render(0, 792)
    assert frame.crop == (0, 0, 612, 792)
    assert image.size == (612, 792)


def test_a_frame_cropped_beyond_the_media_agrees_with_how_the_page_is_drawn(tmp_path: Path) -> None:
    sheet = Sheet(crop=(-100, -100, 712, 892), raw=b"0 g 0 692 100 100 re f\n")
    with Pages.opened(pdf_of(tmp_path / "a.pdf", [sheet])) as pages:
        image = pages.render(0, 792).convert("L")
        frame = pages.frame(0)
    x, y = frame.share(50, 742)
    assert image.getpixel((int(x * image.width), int(y * image.height))) == 0


@pytest.mark.parametrize(
    "raw", [b"q 0.5 0 0 0.5 0 0 cm q\n", b"Q Q 0.5 0 0 0.5 0 0 cm\n"], ids=["unclosed", "overclosed"]
)
def test_the_text_layer_ignores_a_page_that_leaves_its_graphics_state_changed(tmp_path: Path, raw: bytes) -> None:
    target = written(tmp_path, Sheet(raw=raw), "Placed", Box(0.1, 0.1, 0.5, 0.2))
    with Pages.opened(target) as pages:
        glyphs = pages.page(0).glyphs
    assert "".join(glyph.char for glyph in glyphs) == "Placed"
    assert all(0.1 <= glyph.x <= 0.5 and 0.1 <= glyph.y <= 0.2 for glyph in glyphs)


def test_invisible_text_deep_in_a_chain_of_forms_is_removed(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "Seen"),))])
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        shape = {"Type": Name.XObject, "Subtype": Name.Form, "BBox": Array([0, 0, 612, 792])}
        form = pdf.make_stream(b"BT 3 Tr /F 12 Tf 72 600 Td (Old OCR) Tj ET", **shape)
        for _ in range(3000):
            form = pdf.make_stream(b"/F Do", Resources=Dictionary(XObject=Dictionary(F=form)), **shape)
        pdf.pages[0].obj.Resources = Dictionary(XObject=Dictionary(Deep=form))
        pdf.pages[0].contents_add(pdf.make_stream(b"/Deep Do"))
        pdf.save(source)
    with Draft.opened(source) as draft:
        assert draft.reading is not None


def test_invisible_text_in_a_form_that_contains_itself_is_removed(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "a.pdf", [Sheet(text=((72, 700, "Seen"),))])
    with pikepdf.open(source, allow_overwriting_input=True) as pdf:
        shape = {"Type": Name.XObject, "Subtype": Name.Form, "BBox": Array([0, 0, 612, 792])}
        form = pdf.make_indirect(pdf.make_stream(b"BT 3 Tr /F 12 Tf 72 600 Td (Old OCR) Tj ET", **shape))
        form.Resources = Dictionary(XObject=Dictionary(Self=form))
        pdf.pages[0].obj.Resources = Dictionary(XObject=Dictionary(Loop=form))
        pdf.pages[0].contents_add(pdf.make_stream(b"/Loop Do"))
        pdf.save(source)
    with Draft.opened(source) as draft:
        assert draft.reading is not None
