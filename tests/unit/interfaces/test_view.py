from html import escape
from pathlib import Path

import pytest

from ocrlayer.app.events import (
    Cancelled,
    Event,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    PageRead,
    Skipped,
    Started,
    Submitted,
    Written,
)
from ocrlayer.interfaces.ui.view import LOOKING, MOST_ROWS, NO_PDFS, devices_html, left, runs_html
from tests.support.ui import board_after

SHELF = Path("/shelf")
BOOK, NOTES, SLIDES = SHELF / "book.pdf", SHELF / "notes.pdf", SHELF / "slides.pdf"
OPENED = (Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 10, 8))
SHELVED = (Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 10, 8))
READ_TWO = (Loading("m"), Loaded("m", "cuda", 4, 1.0), PageRead(1, BOOK, 2))
CANCEL = '<button class="cancel" type="button" data-cancel="1">Cancel</button>'


def html(*events: Event, times: tuple[float, ...] = ()) -> str:
    ticks = iter(times)
    return runs_html(board_after(*events, clock=lambda: next(ticks)).snapshot())


def pill(status: str, said: str = "") -> str:
    return f'<span class="pill {status}">{said or status}</span>'


def row(path: Path, status: str, detail: str, said: str = "", inner: str = "") -> str:
    return (
        f'<li class="file {status}" title="{escape(str(path))}">'
        f'<span class="name">{escape(path.name)}</span><span class="detail">{escape(detail)}</span>'
        f"{pill(status, said)}{inner}</li>"
    )


def bar(width: str, *, waiting: bool = False) -> str:
    return (
        f'<div class="bar{" waiting" if waiting else ""}" role="progressbar" aria-valuenow="{float(width):.0f}"'
        f' aria-valuemin="0" aria-valuemax="100"><span style="width:{width}%"></span></div>'
    )


def single(status: str, count: str, end: str, *, state: str = "active") -> str:
    return (
        f'<section class="run {state} single {status}"><header><h2 title="{escape(str(BOOK))}">book.pdf</h2>'
        f'<span class="count">{escape(count)}</span>{end}</section>'
    )


def test_a_run_of_one_file_is_one_line_with_one_bar() -> None:
    shown = html(*OPENED, *READ_TWO, times=(0.0,))
    count = "2/8 pages read · 2 with text already"
    assert shown == single("reading", count, f"{pill('reading')}{CANCEL}</header>{bar('25.0')}")


def test_a_file_waiting_for_the_model_says_so_over_a_striped_bar() -> None:
    shown = html(*OPENED, Loading("m"))
    assert 'class="run active single reading waiting"' in shown
    assert f"{pill('reading waiting', 'loading model')}{CANCEL}</header>" in shown
    assert shown.endswith(f"</header>{bar('0.0', waiting=True)}</section>")


def test_a_finished_run_of_one_file_names_its_output_without_bar_or_cancel() -> None:
    shown = html(Submitted(1, (BOOK,)), Found(1, BOOK), Written(1, BOOK, SHELF / "book_OCR.pdf", 1.0), Finished(1))
    assert shown == single("done", "→ book_OCR.pdf", f"{pill('done')}</header>", state="finished")


def test_in_a_run_of_many_files_each_is_one_line_and_the_one_read_fills_its_line() -> None:
    shown = html(*SHELVED, *READ_TWO, times=(0.0,))
    detail = "2/8 pages read · 2 with text already"
    assert row(BOOK, "reading", detail, inner=bar("25.0")) in shown
    assert row(NOTES, "queued", "") in shown
    assert f"</header>{bar('25.0')}<ul>" in shown


def test_a_file_of_many_waiting_for_the_model_says_so() -> None:
    shown = html(*SHELVED, Loading("m"))
    detail = "0/8 pages read · 2 with text already"
    assert row(BOOK, "reading waiting", detail, "loading model", bar("0.0", waiting=True)) in shown
    assert f"</header>{bar('0.0', waiting=True)}<ul>" in shown


def test_a_file_read_before_any_model_event_reads_plainly() -> None:
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 8, 8))
    assert row(BOOK, "reading", "0/8 pages read", inner=bar("0.0")) in shown


def test_each_ended_or_waiting_state_has_its_own_words() -> None:
    paths = [SHELF / f"{name}.pdf" for name in ("queued", "writing", "done", "skipped", "failed", "cancelled")]
    shown = html(
        Submitted(1, (SHELF,)),
        *(Found(1, path) for path in paths),
        Started(1, paths[1], 2, 2),
        PageRead(1, paths[1], 2),
        Written(1, paths[2], SHELF / "done_OCR.pdf", 1.0),
        Skipped(1, paths[3], "has an OCR output already"),
        Failed(1, paths[4], "is encrypted"),
        Cancelled(1, paths[5]),
        times=(0.0,),
    )
    assert row(paths[0], "queued", "") in shown
    assert row(paths[1], "writing", "→ writing_OCR.pdf", inner=bar("100.0")) in shown
    assert row(paths[2], "done", "→ done_OCR.pdf") in shown
    assert row(paths[3], "skipped", "has an OCR output already") in shown
    assert row(paths[4], "failed", "is encrypted") in shown
    assert row(paths[5], "cancelled", "left as it was") in shown
    assert "</li><li" in shown


def test_an_active_run_of_many_files_counts_its_files_and_pages_and_offers_cancel() -> None:
    counted = '<span class="count">0/2 files · 0/8 pages</span>'
    assert html(*SHELVED).startswith(f'<section class="run active"><header><h2>shelf</h2>{counted}{CANCEL}</header>')


def test_a_finished_run_of_many_files_shows_no_bar_and_no_cancel() -> None:
    written = (Written(1, path, path.with_stem(f"{path.stem}_OCR"), 1.0) for path in (BOOK, NOTES))
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), *written, Finished(1))
    assert shown.startswith(
        '<section class="run finished"><header><h2>shelf</h2><span class="count">2/2 files</span></header><ul>'
    )


def test_a_run_says_while_it_looks_for_pdfs_and_when_it_found_none() -> None:
    looking, none = html(Submitted(1, (SHELF,))), html(Submitted(1, (SHELF,)), Finished(1))
    assert looking.endswith(f'<span class="count">{LOOKING}</span>{CANCEL}</header></section>')
    assert none.endswith(f'<span class="count">{NO_PDFS}</span></header></section>')


def test_a_folder_of_one_pdf_still_names_the_folder_and_its_file() -> None:
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK))
    assert shown.startswith('<section class="run active"><header><h2>shelf</h2>')
    assert row(BOOK, "queued", "") in shown


def test_runs_follow_one_another_and_a_full_page_of_rows_needs_no_more_line() -> None:
    paths = [SHELF / f"{index}.pdf" for index in range(MOST_ROWS)]
    shown = html(Submitted(1, (BOOK,)), Submitted(2, (SHELF,)), *(Found(2, path) for path in paths))
    assert "</section><section" in shown
    assert 'class="more"' not in shown


def test_the_pace_shows_from_the_second_page_read_rounded_to_a_tenth() -> None:
    shown = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), times=(0.0, 7.0))
    assert "· 8.6 pages/min · about 50 s left" in shown


def test_no_pace_shows_before_time_has_passed_or_after_the_run() -> None:
    at_once = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), times=(5.0, 5.0))
    finished = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), Finished(1), times=(0.0, 7.0))
    assert "pages/min" not in at_once
    assert "pages/min" not in finished


def test_the_time_left_counts_files_not_opened_yet_as_large_as_the_opened_ones() -> None:
    events = (
        Submitted(1, (SHELF,)),
        *(Found(1, path) for path in (BOOK, NOTES, SLIDES)),
        Started(1, BOOK, 10, 10),
        Started(1, NOTES, 6, 6),
        *(PageRead(1, BOOK, read) for read in (1, 2, 3)),
    )
    assert "· 2 pages/min · about 11 min left" in html(*events, times=(0.0, 30.0, 60.0))


def test_a_device_without_a_friendly_name_shows_its_own() -> None:
    assert devices_html(("xpu",)) == '<option value="xpu" selected>xpu</option>'


def test_a_run_whose_files_all_wait_their_turn_shows_no_bar_even_while_the_model_loads() -> None:
    queued = html(Submitted(1, (BOOK,)), Found(1, BOOK), Loading("m"))
    many = html(Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES))
    assert queued.endswith(f"{pill('queued')}{CANCEL}</header></section>")
    assert f"{CANCEL}</header><ul>" in many


@pytest.mark.parametrize(
    "seconds, said",
    [
        (25.0, "about 30 s left"),
        (60.0, "about 1 min left"),
        (3.5 * 60, "about 4 min left"),
        (7500.0, "about 2 h 5 min left"),
    ],
)
def test_the_time_left_reads_plainly(seconds: float, said: str) -> None:
    assert left(seconds) == said
