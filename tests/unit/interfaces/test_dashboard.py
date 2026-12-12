import threading
from collections.abc import Sequence
from pathlib import Path

import webview

from ocrlayer.app.events import (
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
from ocrlayer.interfaces.ui.board import Board, Status
from ocrlayer.interfaces.ui.view import EMPTY, MOST_ROWS, runs_html
from ocrlayer.interfaces.ui.window import OVER, PDF_FILES, Dashboard, dropped
from tests.ui import FakeSurface, dropping

SHELF = Path("/shelf")
BOOK = SHELF / "book.pdf"


def board_after(*events: Event) -> Board:
    board = Board()
    for event in events:
        board(event)
    return board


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


def test_without_runs_the_page_invites_a_drop() -> None:
    assert runs_html(Board().snapshot()) == EMPTY


def test_the_page_shows_progress_and_escapes_every_name() -> None:
    evil = SHELF / "<img src=x onerror=alert(1)>.pdf"
    board = board_after(
        Submitted(1, (SHELF, BOOK, evil, SHELF / "d")), Found(1, evil), Started(1, evil, 10, 4), PageRead(1, evil, 1)
    )
    html = runs_html(board.snapshot())
    assert "<img" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;.pdf" in html
    assert "1 of 4 pages read · 6 with text already" in html
    assert "shelf, book.pdf, &lt;img src=x onerror=alert(1)&gt;.pdf and 1 more" in html
    assert 'style="width:25.0%"' in html


def test_each_state_reads_plainly() -> None:
    names = ["queued.pdf", "writing.pdf", "done.pdf", "skipped.pdf", "failed.pdf", "all.pdf"]
    paths = [SHELF / name for name in names]
    board = board_after(
        Submitted(1, (SHELF,)),
        *(Found(1, path) for path in paths),
        Started(1, paths[1], 2, 2),
        PageRead(1, paths[1], 2),
        Written(1, paths[2], SHELF / "done_OCR.pdf", 1.0),
        Skipped(1, paths[3], "has an OCR output already"),
        Failed(1, paths[4], "is encrypted"),
        Started(1, paths[5], 3, 3),
        PageRead(1, paths[5], 3),
        Finished(1),
    )
    html = runs_html(board.snapshot())
    for said in ("waiting", "writing", "→ done_OCR.pdf", "has an OCR output already", "is encrypted", "1 failed"):
        assert said in html


def test_a_huge_run_shows_its_first_rows_and_counts_the_rest() -> None:
    board = board_after(Submitted(1, (SHELF,)), *(Found(1, SHELF / f"{at}.pdf") for at in range(MOST_ROWS + 5)))
    html = runs_html(board.snapshot())
    assert html.count('class="file ') == MOST_ROWS
    assert "and 5 more files" in html


def test_dropped_items_are_read_by_their_full_paths() -> None:
    assert dropped(dropping(BOOK, SHELF)) == [BOOK, SHELF]
    assert dropped({"dataTransfer": {"files": [{"name": "x"}]}}) == []
    assert dropped({}) == []


def dashboard(surface: FakeSurface, submitted: list[list[Path]], stopped: threading.Event | None = None) -> Dashboard:
    def submit(paths: Sequence[Path]) -> int:
        submitted.append(list(paths))
        return len(submitted)

    return Dashboard(surface, Board(), submit, stopped or threading.Event())


def test_a_drop_submits_its_paths_and_ends_the_hover() -> None:
    surface, submitted = FakeSurface(), list[list[Path]]()
    dashboard(surface, submitted).bind()
    surface.dom.document.fire("dragenter")
    assert OVER in surface.dom.body.classes.names
    surface.dom.document.fire("dragover")
    surface.dom.document.fire("dragleave")
    assert OVER not in surface.dom.body.classes.names
    surface.dom.document.fire("dragenter")
    surface.dom.document.fire("drop", dropping(BOOK))
    surface.dom.document.fire("drop", {})
    assert submitted == [[BOOK]]
    assert OVER not in surface.dom.body.classes.names


def test_the_buttons_open_dialogs_for_files_and_folders() -> None:
    surface = FakeSurface(answers=[[str(BOOK), str(SHELF / "b.pdf")], [str(SHELF)], None])
    submitted = list[list[Path]]()
    dashboard(surface, submitted).bind()
    surface.dom.elements["#add-files"].fire("click")
    surface.dom.elements["#add-folder"].fire("click")
    surface.dom.elements["#add-folder"].fire("click")
    assert submitted == [[BOOK, SHELF / "b.pdf"], [SHELF]]
    assert surface.asked == [
        (webview.FileDialog.OPEN, True, PDF_FILES),
        (webview.FileDialog.FOLDER, False, ()),
        (webview.FileDialog.FOLDER, False, ()),
    ]


def test_a_page_without_buttons_still_takes_drops() -> None:
    surface = FakeSurface()
    surface.dom.elements.clear()
    submitted: list[list[Path]] = []
    dashboard(surface, submitted).bind()
    surface.dom.document.fire("drop", dropping(BOOK))
    assert submitted == [[BOOK]]


def test_the_page_is_redrawn_only_when_something_changed() -> None:
    surface, board = FakeSurface(), Board()
    shown = Dashboard(surface, board, lambda _: 0, threading.Event())
    shown.refresh()
    shown.refresh()
    board(Loading("m"))
    shown.refresh()
    assert len(surface.scripts) == 2
    assert surface.scripts[-1].endswith("Loading m…")


def test_the_dashboard_runs_until_stopped() -> None:
    surface, stopped = FakeSurface(), threading.Event()
    stopped.set()
    dashboard(surface, [], stopped).run()
    assert "drop" in surface.dom.document.handlers
    assert surface.scripts == []


def test_a_queued_run_shows_an_empty_bar_and_no_page_count() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK))
    html = runs_html(board.snapshot())
    assert 'style="width:0.0%"' in html
    assert "0 of 1 files<" in html
    assert "pages" not in html.split("</header>")[0]


def test_a_run_of_files_with_text_already_fills_its_bar_by_files() -> None:
    other = SHELF / "other.pdf"
    board = board_after(
        Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, other), Started(1, BOOK, 2, 0), Written(1, BOOK, BOOK, 1.0)
    )
    assert 'style="width:50.0%"' in runs_html(board.snapshot())
