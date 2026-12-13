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
from ocrlayer.interfaces.ui.view import MOST_ROWS, devices_html, left, runs_html
from tests.support.ui import board_after

SHELF = Path("/shelf")
BOOK, NOTES, SLIDES = SHELF / "book.pdf", SHELF / "notes.pdf", SHELF / "slides.pdf"
OPENED = (Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 10, 8))


def html(*events: Event, times: tuple[float, ...] = ()) -> str:
    ticks = iter(times)
    return runs_html(board_after(*events, clock=lambda: next(ticks)).snapshot())


def row(path: Path, classes: str, pill: str, detail: str, bar: str = "") -> str:
    return (
        f'<li class="{classes}" title="{escape(str(path))}"><span class="name">{escape(path.name)}</span>'
        f'<span class="pill">{pill}</span><span class="detail">{escape(detail)}</span>{bar}</li>'
    )


def bar(width: str, *, waiting: bool = False) -> str:
    return (
        f'<div class="bar{" waiting" if waiting else ""}" role="progressbar" aria-valuenow="{float(width):.0f}"'
        f' aria-valuemin="0" aria-valuemax="100"><span style="width:{width}%"></span></div>'
    )


def test_a_file_waiting_for_the_model_says_so_over_striped_bars() -> None:
    shown = html(*OPENED, Loading("m"))
    assert (
        row(
            BOOK,
            "file reading waiting",
            "loading model",
            "0 of 8 pages read · 2 with text already",
            bar("0.0", waiting=True),
        )
        in shown
    )
    assert f"</header>{bar('0.0', waiting=True)}<ul>" in shown


def test_a_file_being_read_shows_its_share_of_pages() -> None:
    shown = html(*OPENED, Loading("m"), Loaded("m", "cuda", 4, 1.0), PageRead(1, BOOK, 2), times=(0.0,))
    assert row(BOOK, "file reading", "reading", "2 of 8 pages read · 2 with text already", bar("25.0")) in shown
    assert f"</header>{bar('25.0')}<ul>" in shown


def test_a_file_read_before_any_model_event_reads_plainly() -> None:
    shown = html(Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 8, 8))
    assert row(BOOK, "file reading", "reading", "0 of 8 pages read", bar("0.0")) in shown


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
    assert row(paths[0], "file queued", "queued", "waiting") in shown
    assert row(paths[1], "file writing", "writing", "writing", bar("100.0")) in shown
    assert row(paths[2], "file done", "done", "→ done_OCR.pdf") in shown
    assert row(paths[3], "file skipped", "skipped", "has an OCR output already") in shown
    assert row(paths[4], "file failed", "failed", "is encrypted") in shown
    assert row(paths[5], "file cancelled", "cancelled", "left as it was") in shown
    assert "</li><li" in shown


def test_an_active_run_offers_cancel_and_counts_its_files_and_pages() -> None:
    header = (
        '<section class="run active"><header><h2>book.pdf</h2>'
        '<button class="cancel" type="button" data-cancel="1">Cancel</button>'
        '<span class="count">0 of 1 files · 0 of 8 pages</span></header>'
    )
    assert html(*OPENED).startswith(header)


def test_a_finished_run_shows_no_bar_and_no_cancel() -> None:
    shown = html(Submitted(1, (BOOK,)), Found(1, BOOK), Written(1, BOOK, SHELF / "book_OCR.pdf", 1.0), Finished(1))
    assert shown.startswith(
        '<section class="run finished"><header><h2>book.pdf</h2><span class="count">1 of 1 files</span></header><ul>'
    )


def test_a_run_whose_files_are_not_found_yet_shows_an_empty_bar() -> None:
    assert html(Submitted(1, (BOOK,))).endswith(f"</header>{bar('0.0')}<ul></ul></section>")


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


def test_a_run_waiting_for_the_model_stripes_its_bar_before_any_page_is_counted() -> None:
    found = html(Submitted(1, (BOOK,)), Found(1, BOOK), Loading("m"))
    nothing_yet = html(Submitted(1, (BOOK,)), Loading("m"))
    assert f"</header>{bar('0.0', waiting=True)}<ul>" in found
    assert f"</header>{bar('0.0', waiting=True)}<ul></ul>" in nothing_yet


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
