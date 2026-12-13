import itertools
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
    Underway,
    Written,
)
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.view import LOOKING, MOST_ROWS, NO_PDFS, NONE_FOLDED, devices_html, left, runs_html
from tests.support.ui import board_after

SHELF = Path("/shelf")
BOOK, NOTES, SLIDES = SHELF / "book.pdf", SHELF / "notes.pdf", SHELF / "slides.pdf"
OPENED = (Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 10, 8))
SHELVED = (Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 10, 8))
READ_TWO = (Loading("m"), Loaded("m", "cuda", 4, 1.0), PageRead(1, BOOK, 2))
CANCEL = '<button class="cancel" type="button" data-cancel="1">Cancel</button>'
REMOVE = '<button class="remove" type="button" data-remove="1" title="Remove from the list">&times;</button>'
TOOLS_END = "Remove all</button></div>"


def html(*events: Event, times: tuple[float, ...] = (), folded: frozenset[int] = NONE_FOLDED) -> str:
    ticks = itertools.chain(times, itertools.repeat(times[-1] if times else 0.0))
    shown = runs_html(board_after(*events, clock=lambda: next(ticks)).snapshot(), folded)
    return shown.split(TOOLS_END, 1)[1] if TOOLS_END in shown else shown


def toggle(run: int, *, open_: bool = True) -> str:
    action, shown, title, sign = ("collapse", "true", "Hide", "▾") if open_ else ("expand", "false", "Show", "▸")
    return (
        f'<button class="toggle" type="button" data-{action}="{run}" aria-expanded="{shown}"'
        f' title="{title} the files">{sign}</button>'
    )


def pill(status: str, said: str = "") -> str:
    return f'<span class="pill {status}">{said or status}</span>'


def row(path: Path, status: str, detail: str, said: str = "", inner: str = "") -> str:
    return (
        f'<li class="file {status}" title="{escape(str(path))}">'
        f'<span class="name">{escape(path.name)}</span><span class="detail">{escape(detail)}</span>'
        f"{pill(status, said)}{inner}</li>"
    )


def bar(width: str, look: str = "") -> str:
    return (
        f'<div class="bar{" " + look if look else ""}" role="progressbar" aria-valuenow="{float(width):.0f}"'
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
    assert shown.endswith(f"</header>{bar('0.0', 'waiting')}</section>")


def test_a_finished_run_of_one_file_names_its_output_without_bar_or_cancel() -> None:
    shown = html(Submitted(1, (BOOK,)), Found(1, BOOK), Written(1, BOOK, SHELF / "book_OCR.pdf", 1.0), Finished(1))
    assert shown == single("done", "→ book_OCR.pdf", f"{pill('done')}{REMOVE}</header>", state="finished")


def test_in_a_run_of_many_files_each_is_one_line_and_the_one_read_fills_its_line() -> None:
    shown = html(*SHELVED, *READ_TWO, times=(0.0,))
    detail = "2/8 pages read · 2 with text already"
    assert row(BOOK, "reading", detail, inner=bar("25.0")) in shown
    assert row(NOTES, "queued", "") in shown
    assert f"</header>{bar('25.0')}<ul>" in shown


def test_a_file_of_many_waiting_for_the_model_says_so() -> None:
    shown = html(*SHELVED, Loading("m"))
    detail = "0/8 pages read · 2 with text already"
    assert row(BOOK, "reading waiting", detail, "loading model", bar("0.0", "waiting")) in shown
    assert f"</header>{bar('0.0', 'waiting')}<ul>" in shown


def test_a_file_read_before_any_model_event_reads_plainly() -> None:
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 8, 8), Underway(1, BOOK, 1))
    assert row(BOOK, "reading", "0/8 pages read · 1 being read", inner=bar("0.0", "busy")) in shown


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
    assert html(*SHELVED).startswith(
        f'<section class="run active"><header>{toggle(1)}<h2>shelf</h2>{counted}{CANCEL}</header>'
    )


def test_a_finished_run_of_many_files_shows_no_bar_and_no_cancel() -> None:
    written = (Written(1, path, path.with_stem(f"{path.stem}_OCR"), 1.0) for path in (BOOK, NOTES))
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), *written, Finished(1))
    counted = '<span class="count">2/2 files</span>'
    assert shown.startswith(
        f'<section class="run finished"><header>{toggle(1)}<h2>shelf</h2>{counted}{REMOVE}</header><ul>'
    )


def test_a_run_says_while_it_looks_for_pdfs_and_when_it_found_none() -> None:
    looking, none = html(Submitted(1, (SHELF,))), html(Submitted(1, (SHELF,)), Finished(1))
    assert looking.endswith(f'<span class="count">{LOOKING}</span>{CANCEL}</header></section>')
    assert none.endswith(f'<span class="count">{NO_PDFS}</span>{REMOVE}</header></section>')
    assert 'class="toggle"' not in looking + none


def test_a_folder_of_one_pdf_still_names_the_folder_and_its_file() -> None:
    shown = html(Submitted(1, (SHELF,)), Found(1, BOOK))
    assert shown.startswith(f'<section class="run active"><header>{toggle(1)}<h2>shelf</h2>')
    assert row(BOOK, "queued", "") in shown


def test_runs_follow_one_another_and_a_full_page_of_rows_needs_no_more_line() -> None:
    paths = [SHELF / f"{index}.pdf" for index in range(MOST_ROWS)]
    shown = html(Submitted(1, (BOOK,)), Submitted(2, (SHELF,)), *(Found(2, path) for path in paths))
    assert "</section><section" in shown
    assert 'class="more"' not in shown


def test_the_pace_counts_from_when_the_run_began_reading_rounded_to_a_tenth() -> None:
    shown = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), times=(0.0, 7.0, 14.0))
    assert "· 8.6 pages/min · about 50 s left" in shown


def test_pages_done_together_as_a_batch_ends_show_the_pace_since_reading_began() -> None:
    burst = (PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), PageRead(1, BOOK, 3))
    assert "· 9 pages/min · about 40 s left" in html(*OPENED, *burst, times=(0.0, 20.0, 20.0, 20.0))


def test_no_pace_shows_before_time_has_passed_or_after_the_run() -> None:
    at_once = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), times=(5.0,))
    finished = html(*OPENED, PageRead(1, BOOK, 1), PageRead(1, BOOK, 2), Finished(1), times=(0.0, 7.0, 14.0))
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
    assert "· 2 pages/min · about 11 min left" in html(*events, times=(0.0, 30.0, 60.0, 90.0))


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


def test_pages_being_read_are_counted_and_move_the_bar_until_one_is_done() -> None:
    reading = (*OPENED, Loading("m"), Loaded("m", "cuda", 4, 1.0), Underway(1, BOOK, 6))
    before = html(*reading)
    after = html(*reading, PageRead(1, BOOK, 2), times=(0.0,))
    assert '<span class="count">0/8 pages read · 6 being read · 2 with text already</span>' in before
    assert before.endswith(f"</header>{bar('0.0', 'busy')}</section>")
    assert after.endswith(f"</header>{bar('25.0')}</section>")


def test_a_file_of_many_with_pages_being_read_shows_them() -> None:
    shown = html(*SHELVED, Loading("m"), Loaded("m", "cuda", 4, 1.0), Underway(1, BOOK, 3))
    assert (
        row(BOOK, "reading", "0/8 pages read · 3 being read · 2 with text already", inner=bar("0.0", "busy")) in shown
    )
    assert f"</header>{bar('0.0', 'busy')}<ul>" in shown


def test_a_folded_group_shows_its_line_alone() -> None:
    shown = html(*SHELVED, folded=frozenset({1}))
    assert toggle(1, open_=False) in shown
    assert "<ul>" not in shown
    assert f"</header>{bar('0.0')}</section>" in shown


def test_above_the_runs_they_can_be_removed_the_finished_ones_once_there_are_some() -> None:
    going = runs_html(board_after(*OPENED).snapshot())
    ended = runs_html(board_after(*OPENED, Submitted(2, (NOTES,)), Finished(2)).snapshot())
    done = '<button class="clear" type="button" data-clear="done" disabled>Remove done</button>'
    every = '<button class="clear" type="button" data-clear="all" title="{}">'.format(
        "Cancel the runs still going and remove every run"
    )
    assert going.startswith(f'<div class="tools">{done}{every}{TOOLS_END}<section')
    assert '<button class="clear" type="button" data-clear="done">Remove done</button>' in ended


def test_a_file_whose_pages_wait_for_the_reader_says_so_until_one_is_taken() -> None:
    loaded = (Loading("m"), Loaded("m", "cuda", 4, 1.0))
    waiting = html(*OPENED, *loaded)
    taken = html(*OPENED, *loaded, Underway(1, BOOK, 2))
    assert '<span class="pill queued">waiting</span>' in waiting
    assert f"{pill('reading')}{CANCEL}" in taken


def test_the_pace_starts_with_the_first_file_that_has_pages_to_read() -> None:
    now = [0.0]
    board = Board(lambda: now[0])
    for event in (Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, NOTES), Started(1, BOOK, 3, 0)):
        board(event)
    now[0] = 100.0
    board(Started(1, NOTES, 4, 4))
    now[0] = 110.0
    board(PageRead(1, NOTES, 1))
    assert "· 6 pages/min ·" in runs_html(board.snapshot())


def test_a_run_with_no_page_left_to_read_shows_its_pace_and_no_time_left() -> None:
    shown = html(*OPENED, *(PageRead(1, BOOK, read) for read in range(1, 9)), times=(0.0, 60.0))
    assert "· 8 pages/min</span>" in shown
