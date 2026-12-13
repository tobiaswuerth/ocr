import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import pikepdf
import pypdfium2 as pdfium
import pytest

from ocrlayer import PRODUCT, __version__
from ocrlayer.app.ports import Pages, Reader
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.phases import Phase
from ocrlayer.core.settings import Settings
from ocrlayer.inference.reader import MODEL
from ocrlayer.interfaces.cli import FAILED, INTERRUPTED, OK, USAGE, main
from ocrlayer.interfaces.terminal import COMPILING, UNCOMPILED
from ocrlayer.pdf.draft import NOTE_KEY
from tests.support.fakes import FakeReader
from tests.support.folders import refusing_new_files
from tests.support.pdfs import BROKEN_SECOND_PAGE, Sheet, pdf_of, scanned

PAGE_ONE = """![title](100,50,900,80) # Chapter One

![text](100,120,600,140) The river ran past the old stone garden.

![formula](100,320,400,340) $$E = mc^2$$

![table](100,400,500,460) <table><tr><th>Year</th><th>Count</th></tr><tr><td>2025</td><td>12</td></tr></table>

![image](100,650,500,900) A lantern by a bridge.
"""
PAGE_TWO = "![text](100,100,500,120) Second page text."
ANSWERS = {40: PAGE_ONE, 80: PAGE_TWO}
LONG_NATIVE = "A born digital page whose own text is long enough to need no reading"


@dataclass(slots=True)
class Loads:
    reader: Reader
    settings: list[Settings] = field(default_factory=list[Settings])

    def __call__(self, settings: Settings) -> Reader:
        self.settings.append(settings)
        return self.reader


@dataclass(slots=True)
class Run:
    code: int
    said: str
    loads: Loads


def run(*argv: str | Path, reader: Reader | None = None) -> Run:
    loads = Loads(reader or FakeReader(ANSWERS))
    out = io.StringIO()
    code = main([str(each) for each in argv], loads, out)
    return Run(code, out.getvalue(), loads)


def text_of(path: Path) -> list[str]:
    document = pdfium.PdfDocument(path)
    try:
        return [page.get_textpage().get_text_range().replace("\r\n", "\n") for page in document]
    finally:
        document.close()


def test_a_scanned_pdf_gets_a_sibling_with_its_text_in_reading_order(tmp_path: Path) -> None:
    source = scanned(tmp_path / "book.pdf", 40, 80)
    done = run(source)
    assert done.code == OK
    first, second = text_of(tmp_path / "book_OCR.pdf")
    assert first.split("\n") == [
        "# Chapter One",
        "The river ran past the old stone garden.",
        "$$E = mc^2$$",
        "| Year | Count |",
        "| --- | --- |",
        "| 2025 | 12 |",
        "[Image: A lantern by a bridge.]",
    ]
    assert second == "Second page text."
    assert "book.pdf: 2 pages, 2 to read" in done.said
    assert "book.pdf -> book_OCR.pdf in " in done.said
    assert done.said.endswith("1 written, 0 skipped, 0 failed\n")


def test_the_output_looks_like_the_source(tmp_path: Path) -> None:
    source = scanned(tmp_path / "book.pdf", 40, 80)
    _ = run(source)
    before, after = pdfium.PdfDocument(source), pdfium.PdfDocument(tmp_path / "book_OCR.pdf")
    try:
        assert len(before) == len(after) == 2
        for index in range(2):
            assert before[index].render().to_pil().tobytes() == after[index].render().to_pil().tobytes()
    finally:
        before.close()
        after.close()


def test_a_folder_is_searched_with_its_subfolders_and_done_files_are_skipped(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40)
    _ = scanned(tmp_path / "deep" / "deeper" / "b.pdf", 80)
    _ = scanned(tmp_path / "c.pdf", 40)
    _ = scanned(tmp_path / "c_OCR.pdf", 40)
    _ = (tmp_path / "notes.txt").write_text("not a pdf", encoding="utf-8")
    done = run(tmp_path)
    assert done.code == OK
    assert text_of(tmp_path / "a_OCR.pdf")[0].startswith("# Chapter One")
    assert text_of(tmp_path / "deep" / "deeper" / "b_OCR.pdf") == ["Second page text."]
    assert not (tmp_path / "c_OCR_OCR.pdf").exists()
    assert "skipped c.pdf: it has an OCR output already (c_OCR.pdf)" in done.said
    assert done.said.endswith("2 written, 1 skipped, 0 failed\n")


def test_a_file_with_an_output_is_skipped_and_an_output_is_never_read(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    _ = run(source)
    again = run(source, tmp_path / "a_OCR.pdf")
    assert again.code == OK
    assert "skipped a.pdf: it has an OCR output already (a_OCR.pdf)" in again.said
    assert "skipped a_OCR.pdf: it is an OCR output itself" in again.said
    assert again.loads.settings == []


def test_born_digital_pages_keep_their_text_and_need_no_model(tmp_path: Path) -> None:
    source = pdf_of(tmp_path / "paper.pdf", [Sheet(shade=40, text=((72, 700, "Native text of a born digital page"),))])
    done = run(source)
    assert done.code == OK
    assert text_of(tmp_path / "paper_OCR.pdf") == ["Native text of a born digital page"]
    assert "paper.pdf: 1 pages, all with text already" in done.said
    assert done.loads.settings == []


def test_a_picture_on_a_page_of_text_adds_only_what_the_text_lacks(tmp_path: Path) -> None:
    native = (72, 760, "The river ran past the old stone garden.")
    sheet = Sheet(shade=40, text=(native,), picture=(50, 50, 562, 400))
    answer = "![text](100,30,600,50) The river ran past the old stone garden.\n\n![image](100,500,900,900) A map."
    source = pdf_of(tmp_path / "slides.pdf", [sheet])
    done = run(source, reader=FakeReader({40: answer}))
    assert done.code == OK
    assert text_of(tmp_path / "slides_OCR.pdf") == ["The river ran past the old stone garden.\n[Image: A map.]"]


def test_an_earlier_ocr_layer_is_replaced(tmp_path: Path) -> None:
    sheet = Sheet(shade=80, picture=(0, 0, 612, 792), hidden=((72, 700, "0ld 0CR g4rbage"),))
    source = pdf_of(tmp_path / "old.pdf", [sheet])
    done = run(source)
    assert done.code == OK
    assert text_of(tmp_path / "old_OCR.pdf") == ["Second page text."]


def test_unreadable_files_fail_alone_and_the_rest_is_written(tmp_path: Path) -> None:
    _ = pdf_of(tmp_path / "locked.pdf", [Sheet()], pikepdf.Encryption(owner="owner", user=""))
    _ = (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 broken")
    _ = scanned(tmp_path / "fine.pdf", 80)
    done = run(tmp_path)
    assert done.code == FAILED
    assert "failed locked.pdf: it is encrypted: remove its encryption first" in done.said
    assert "failed broken.pdf: it cannot be opened as a PDF (unable to find trailer dictionary" in done.said
    assert str(tmp_path) not in done.said
    assert text_of(tmp_path / "fine_OCR.pdf") == ["Second page text."]
    assert sorted(each.name for each in tmp_path.iterdir()) == ["broken.pdf", "fine.pdf", "fine_OCR.pdf", "locked.pdf"]


def test_paths_that_are_no_pdfs_are_named(tmp_path: Path) -> None:
    other = tmp_path / "notes.txt"
    _ = other.write_text("x", encoding="utf-8")
    done = run(tmp_path / "missing.pdf", other)
    assert done.code == FAILED
    assert "failed missing.pdf: it does not exist" in done.said
    assert "failed notes.txt: it is not a PDF" in done.said


def test_a_file_given_twice_is_read_once(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    reader = FakeReader(ANSWERS)
    done = run(source, tmp_path, reader=reader)
    assert done.code == OK
    assert sum(reader.reads) == 1
    assert done.said.endswith("1 written, 0 skipped, 0 failed\n")


def test_every_page_of_every_file_is_read_once(tmp_path: Path) -> None:
    reader = FakeReader(ANSWERS, batch=4)
    _ = scanned(tmp_path / "a.pdf", *[40] * 6)
    _ = scanned(tmp_path / "b.pdf", *[80] * 4)
    done = run(tmp_path, reader=reader)
    assert done.code == OK
    assert sum(reader.reads) == 10
    first = text_of(tmp_path / "a_OCR.pdf")
    assert len(first) == 6
    assert len(set(first)) == 1
    assert "Chapter One" in first[0]
    assert text_of(tmp_path / "b_OCR.pdf") == ["Second page text."] * 4


def test_the_settings_reach_the_model(tmp_path: Path) -> None:
    done = run(scanned(tmp_path / "a.pdf", 40), "--device", "cpu", "--batch", "3")
    assert done.loads.settings == [Settings(device="cpu", batch=3)]
    assert "loading lightonai/LightOnOCR-3-1B (the first run downloads it)" in done.said
    assert "loaded lightonai/LightOnOCR-3-1B on fake in 0 s, reading 4 pages at a time" in done.said


@dataclass(slots=True)
class Failing:
    error: BaseException
    model: str = "failing"
    device: str = "fake"
    longest: int = 200
    batch: int = 2

    def read(self, _: Pages, /) -> None:
        raise self.error


def test_a_failing_model_stops_the_run_and_writes_nothing(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    done = run(source, reader=Failing(RuntimeError("CUDA error: device-side assert")))
    assert done.code == FAILED
    assert "failed a.pdf: it was not read: CUDA error: device-side assert" in done.said
    assert done.said.endswith("error: the OCR model failed: CUDA error: device-side assert\n")
    assert sorted(each.name for each in tmp_path.iterdir()) == ["a.pdf"]


class InterruptedWhileLoading(io.StringIO):
    """Ctrl+C reaches the main thread: here while it says the model loads."""

    @override
    def write(self, s: str, /) -> int:
        if s.startswith("loading"):
            raise KeyboardInterrupt
        return super().write(s)


def test_an_interrupted_run_leaves_no_output(tmp_path: Path) -> None:
    out = InterruptedWhileLoading()
    quits: list[int] = []
    assert main([str(scanned(tmp_path / "a.pdf", 40))], Loads(FakeReader(ANSWERS)), out, quits.append) == INTERRUPTED
    assert out.getvalue().endswith("\ninterrupted: files not finished were left as they were\n")
    assert quits == [INTERRUPTED]
    assert sorted(each.name for each in tmp_path.iterdir()) == ["a.pdf"]


def test_a_model_that_cannot_load_says_why(tmp_path: Path) -> None:
    def refuse(_: Settings) -> Reader:
        message = "PyTorch sees no CUDA GPU"
        raise ReaderError(message)

    out = io.StringIO()
    assert main([str(scanned(tmp_path / "a.pdf", 40)), "--device", "cuda"], refuse, out) == FAILED
    assert out.getvalue().endswith("error: PyTorch sees no CUDA GPU\n")


@pytest.mark.parametrize("argv", [[], ["--batch", "0"], ["--device", "tpu", "x.pdf"], ["--batch", "many", "x.pdf"]])
def test_wrong_arguments_show_the_usage(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv, Loads(FakeReader({}))) == USAGE
    assert "usage: ocr " in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, said", [(["--help"], "_OCR.pdf next to it"), (["--version"], f"{PRODUCT} {__version__}")]
)
def test_help_and_version_are_shown(argv: list[str], said: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv, Loads(FakeReader({}))) == OK
    assert said in capsys.readouterr().out


class Screen(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


def test_on_a_terminal_progress_is_shown_in_place(tmp_path: Path) -> None:
    out = Screen()
    assert main([str(scanned(tmp_path / "a.pdf", 40, 40))], Loads(FakeReader(ANSWERS)), out) == OK
    said = out.getvalue()
    assert "\r\x1b[Ka.pdf: 1/2 pages read\r\x1b[Ka.pdf: 2/2 pages read\r\x1b[Ka.pdf -> a_OCR.pdf" in said


def test_elsewhere_progress_is_logged_in_tenths(tmp_path: Path) -> None:
    done = run(scanned(tmp_path / "a.pdf", *[40] * 20), reader=FakeReader(ANSWERS, batch=20))
    assert done.said.count("pages read") == 10
    assert "a.pdf: 2/20 pages read" in done.said
    assert "a.pdf: 20/20 pages read" in done.said


def test_a_file_with_a_broken_page_fails_alone(tmp_path: Path) -> None:
    _ = (tmp_path / "broken.pdf").write_bytes(BROKEN_SECOND_PAGE)
    _ = scanned(tmp_path / "fine.pdf", 80)
    done = run(tmp_path)
    assert done.code == FAILED
    assert "failed broken.pdf: it " in done.said
    assert text_of(tmp_path / "fine_OCR.pdf") == ["Second page text."]
    assert not (tmp_path / "broken_OCR.pdf").exists()


def test_a_file_whose_output_name_is_too_long_fails_alone(tmp_path: Path) -> None:
    long = scanned(tmp_path / ("x" * 251 + ".pdf"), 40)
    _ = scanned(tmp_path / "fine.pdf", 80)
    done = run(tmp_path)
    assert done.code == FAILED
    assert f"failed {long.name}: it cannot be written to " in done.said
    assert text_of(tmp_path / "fine_OCR.pdf") == ["Second page text."]
    assert sorted(each.name for each in tmp_path.iterdir()) == sorted([long.name, "fine.pdf", "fine_OCR.pdf"])


def test_the_output_names_the_tool_and_model_that_made_it(tmp_path: Path) -> None:
    done = run(scanned(tmp_path / "a.pdf", 40))
    assert done.code == 0
    with pikepdf.open(tmp_path / "a_OCR.pdf") as pdf:
        assert str(pdf.docinfo[pikepdf.Name(NOTE_KEY)]) == f"{PRODUCT} {__version__} with {MODEL}"


def test_a_name_the_console_cannot_show_is_shown_replaced_and_the_run_goes_on(tmp_path: Path) -> None:
    for name in ("a.pdf", "notes \u2713.pdf", "z.pdf"):
        _ = pdf_of(tmp_path / name, [Sheet(text=((72, 700, LONG_NATIVE),))])
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")
    assert main([str(tmp_path)], Loads(FakeReader(ANSWERS)), out) == OK
    out.flush()
    said = raw.getvalue().decode("cp1252")
    assert "notes ?.pdf -> notes ?_OCR.pdf" in said
    assert said.endswith("3 written, 0 skipped, 0 failed\n")


def test_a_folder_that_refuses_new_files_fails_its_file_at_once(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    _ = pdf_of(locked / "a.pdf", [Sheet(text=((72, 700, LONG_NATIVE),))])
    _ = pdf_of(tmp_path / "b.pdf", [Sheet(text=((72, 700, LONG_NATIVE),))])
    with refusing_new_files(locked):
        done = run(tmp_path)
    assert done.code == FAILED
    assert (
        f"failed {Path('locked', 'a.pdf')}: it cannot be written to a_OCR.pdf ([Errno 13] Permission denied"
        in done.said
    )
    assert (tmp_path / "b_OCR.pdf").is_file()


def test_a_folder_named_like_the_output_is_no_output(tmp_path: Path) -> None:
    _ = pdf_of(tmp_path / "x.pdf", [Sheet(text=((72, 700, LONG_NATIVE),))])
    (tmp_path / "x_OCR.pdf").mkdir()
    done = run(tmp_path)
    assert done.code == FAILED
    assert re.search(r"failed x\.pdf: it cannot be written to x_OCR\.pdf \((?!None\)).+\)", done.said)


def test_compiling_the_model_is_announced_before_the_pages_it_speeds_up(tmp_path: Path) -> None:
    done = run(scanned(tmp_path / "a.pdf", 40), reader=FakeReader(ANSWERS, phases=(Phase.COMPILING, Phase.READING)))
    assert done.code == OK
    lines = done.said.splitlines()
    assert lines.index(COMPILING) < next(index for index, line in enumerate(lines) if "-> a_OCR.pdf" in line)


def test_the_summary_counts_files_written_skipped_and_failed(tmp_path: Path) -> None:
    for name in ("a", "b", "c", "d"):
        _ = scanned(tmp_path / f"{name}.pdf", 40)
    for name in ("c", "d"):
        _ = scanned(tmp_path / f"{name}_OCR.pdf", 40)
    for name in ("e", "f"):
        _ = (tmp_path / f"{name}.pdf").write_bytes(b"not a pdf")
    done = run(tmp_path)
    assert done.code == FAILED
    assert done.said.splitlines()[-1] == "2 written, 2 skipped, 2 failed"


def test_a_path_the_system_cannot_look_up_fails_alone_saying_why_once(tmp_path: Path) -> None:
    good = scanned(tmp_path / "b.pdf", 40)
    done = run(tmp_path / ("x" * 300 + ".pdf"), good)
    assert done.code == FAILED
    (failed,) = [line for line in done.said.splitlines() if line.startswith("failed ")]
    assert "it cannot be looked up (" in failed
    assert failed.count("x" * 300) == 1
    assert (tmp_path / "b_OCR.pdf").is_file()


def test_a_compile_that_failed_is_announced_and_the_pages_are_still_read(tmp_path: Path) -> None:
    reader = FakeReader(ANSWERS, phases=(Phase.COMPILING, Phase.UNCOMPILED))
    done = run(scanned(tmp_path / "a.pdf", 40), reader=reader)
    assert done.code == OK
    assert UNCOMPILED in done.said.splitlines()
    assert text_of(tmp_path / "a_OCR.pdf")[0].startswith("# Chapter One")


def test_a_pdf_that_links_to_itself_fails_alone(tmp_path: Path) -> None:
    for name in ("a.pdf", "z.pdf"):
        _ = pdf_of(tmp_path / name, [Sheet(text=((72, 700, LONG_NATIVE),))])
    loop = tmp_path / "s.pdf"
    loop.symlink_to(loop)
    done = run(tmp_path)
    assert done.code == FAILED
    assert "failed s.pdf: it cannot be looked up (" in done.said
    assert (tmp_path / "a_OCR.pdf").is_file()
    assert (tmp_path / "z_OCR.pdf").is_file()
