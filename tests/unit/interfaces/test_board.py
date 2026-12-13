from pathlib import Path

from ocrlayer.app.events import (
    Cancelled,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    PageRead,
    Phased,
    Released,
    Skipped,
    Started,
    Submitted,
    Underway,
    Written,
)
from ocrlayer.core.phases import Phase
from ocrlayer.interfaces.ui.board import COMPILING, MOST_RUNS, UNCOMPILED, UNLOADED, Board, Status
from ocrlayer.interfaces.ui.view import runs_html
from tests.support.ui import board_after

SHELF = Path("/shelf")
BOOK = SHELF / "book.pdf"


def test_a_file_moves_from_queued_through_reading_to_done() -> None:
    board = board_after(Submitted(1, (SHELF,)), Found(1, BOOK))
    assert board.snapshot().runs[0].files[BOOK].status is Status.QUEUED
    board(Started(1, BOOK, 10, 8))
    board(PageRead(1, BOOK, 3))
    row = board.snapshot().runs[0].files[BOOK]
    assert (row.status, row.read, row.reading, row.pages) == (Status.READING, 3, 8, 10)
    board(PageRead(1, BOOK, 8))
    assert board.snapshot().runs[0].files[BOOK].status is Status.WRITING
    board(Written(1, BOOK, SHELF / "book_OCR.pdf", 2.0))
    board(Finished(1))
    run = board.snapshot().runs[0]
    assert (run.files[BOOK].status, run.files[BOOK].note, run.finished, run.ended) == (
        Status.DONE,
        "book_OCR.pdf",
        True,
        1,
    )


def test_a_file_with_text_on_every_page_goes_straight_to_writing() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 4, 0))
    assert board.snapshot().runs[0].files[BOOK].status is Status.WRITING


def test_skips_and_failures_keep_their_reason() -> None:
    board = board_after(
        Submitted(1, (SHELF,)),
        Skipped(1, BOOK, "has an OCR output already"),
        Failed(1, SHELF / "x.pdf", "is encrypted"),
    )
    files = board.snapshot().runs[0].files
    assert (files[BOOK].status, files[BOOK].note) == (Status.SKIPPED, "has an OCR output already")
    assert files[SHELF / "x.pdf"].status is Status.FAILED


def test_the_status_line_follows_the_model() -> None:
    board = board_after(Loading("m"))
    assert board.snapshot().status == "Loading m…"
    board(Loaded("m", "cuda", 16, 3.0))
    assert board.snapshot().status == "m on cuda"
    board.tell("Error: no GPU")
    assert board.snapshot().status == "Error: no GPU"


def test_a_snapshot_does_not_change_with_later_events() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK))
    before = board.snapshot()
    board(Started(1, BOOK, 2, 2))
    assert before.runs[0].files[BOOK].status is Status.QUEUED
    assert board.snapshot().version > before.version


def test_newest_runs_come_first() -> None:
    board = board_after(Submitted(1, (SHELF / "a",)), Submitted(2, (SHELF / "b",)))
    assert [run.number for run in board.snapshot().runs] == [2, 1]


def test_files_waiting_for_the_model_say_whether_it_loads_or_compiles() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 4, 4), Loading("m"))
    assert ">loading model<" in runs_html(board.snapshot())
    board(Loaded("m", "cuda", 8, 1.0))
    board(Underway(1, BOOK, 4))
    assert ">reading<" in runs_html(board.snapshot())
    board(Phased(Phase.COMPILING))
    snapshot = board.snapshot()
    assert ">compiling<" in runs_html(snapshot)
    assert snapshot.status == COMPILING
    board(Phased(Phase.READING))
    assert board.snapshot().status == "m on cuda"


def test_a_cancelled_run_shows_its_files_cancelled_and_offers_no_cancel() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Submitted(2, (SHELF,)), Found(2, SHELF / "b.pdf"))
    html = runs_html(board.snapshot())
    assert ('data-cancel="1"' in html, 'data-cancel="2"' in html) == (True, True)
    board(Cancelled(1, BOOK))
    board(Finished(1))
    html = runs_html(board.snapshot())
    assert board.snapshot().runs[1].files[BOOK].status is Status.CANCELLED
    assert 'data-cancel="1"' not in html
    assert '<span class="pill cancelled">cancelled</span>' in html


def test_a_new_board_says_it_is_ready() -> None:
    assert Board().snapshot().status == "Ready"


def test_only_the_latest_finished_runs_are_kept() -> None:
    board = Board()
    for run in range(1, MOST_RUNS + 3):
        board(Submitted(run, (BOOK,)))
        board(Finished(run))
    board(Submitted(MOST_RUNS + 3, (BOOK,)))
    kept = [run.number for run in board.snapshot().runs]
    assert kept == list(range(MOST_RUNS + 3, 2, -1))


def test_the_board_tells_its_version_without_a_snapshot() -> None:
    board = Board()
    first = board.version
    board.tell("x")
    assert board.version == first + 1 == board.snapshot().version


def test_a_compile_that_failed_is_noted_and_the_files_read_on() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Loaded("m", "cuda", 4, 1.0), Phased(Phase.COMPILING))
    board(Phased(Phase.UNCOMPILED))
    snapshot = board.snapshot()
    assert snapshot.status == f"m on cuda · {UNCOMPILED}"
    assert snapshot.phase == Phase.READING


def test_removed_runs_leave_the_board_their_later_events_ignored_and_those_still_going_are_named() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Submitted(2, (BOOK,)), Finished(2))
    version = board.version
    assert board.remove(lambda _: True) == [1]
    assert board.version > version
    for event in (Found(1, BOOK), Cancelled(1, BOOK), Finished(1)):
        board(event)
    assert board.snapshot().runs == ()


def test_removing_the_finished_runs_keeps_those_still_going() -> None:
    board = board_after(Submitted(1, (BOOK,)), Submitted(2, (BOOK,)), Finished(2))
    assert board.remove(lambda run: run.finished) == []
    assert [run.number for run in board.snapshot().runs] == [1]


def test_events_of_a_run_the_board_never_held_are_ignored() -> None:
    board = board_after(Found(9, BOOK), PageRead(9, BOOK, 1), Finished(9))
    assert board.snapshot().runs == ()


def test_a_model_let_go_while_idle_is_said_until_the_next_one_loads() -> None:
    board = board_after(Loading("m"), Loaded("m", "cuda", 4, 1.0), Released("m"))
    assert board.snapshot().status == UNLOADED
    board(Loading("m"))
    assert board.snapshot().status == "Loading m…"
