import threading
from pathlib import Path

import pytest
import webview

from ocrlayer.app.events import (
    Cancelled,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    PageRead,
    Phased,
    Skipped,
    Started,
    Submitted,
    Written,
)
from ocrlayer.app.inbox import Cancel, Inbox, Submit, Use
from ocrlayer.core.phases import Phase
from ocrlayer.core.settings import Devices
from ocrlayer.interfaces.ui.board import COMPILING, Board, Status
from ocrlayer.interfaces.ui.view import EMPTY, MOST_ROWS, left, runs_html
from ocrlayer.interfaces.ui.window import OVER, PDF_FILES, Dashboard, dropped
from tests.ui import FakeSurface, board_after, dropping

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


CHOICE = Devices(("cuda", "cpu"))


def dashboard(surface: FakeSurface, stopped: threading.Event | None = None, devices: Devices = CHOICE) -> Inbox:
    inbox = Inbox()
    Dashboard(surface, Board(), inbox, stopped or threading.Event(), devices).bind()
    return inbox


def submitted(inbox: Inbox) -> list[list[Path]]:
    return [list(command.paths) for command in iter(lambda: inbox.take(0), None) if isinstance(command, Submit)]


def test_a_drop_submits_its_paths_and_ends_the_hover() -> None:
    surface = FakeSurface()
    inbox = dashboard(surface)
    surface.dom.document.fire("dragenter")
    assert OVER in surface.dom.body.classes.names
    surface.dom.document.fire("dragover")
    surface.dom.document.fire("dragleave")
    assert OVER not in surface.dom.body.classes.names
    surface.dom.document.fire("dragenter")
    surface.dom.document.fire("drop", dropping(BOOK))
    surface.dom.document.fire("drop", {})
    assert submitted(inbox) == [[BOOK]]
    assert OVER not in surface.dom.body.classes.names


def test_the_buttons_open_dialogs_for_files_and_folders() -> None:
    surface = FakeSurface(answers=[[str(BOOK), str(SHELF / "b.pdf")], [str(SHELF)], None])
    inbox = dashboard(surface)
    surface.dom.elements["#add-files"].fire("click")
    surface.dom.elements["#add-folder"].fire("click")
    surface.dom.elements["#add-folder"].fire("click")
    assert submitted(inbox) == [[BOOK, SHELF / "b.pdf"], [SHELF]]
    assert surface.asked == [
        (webview.FileDialog.OPEN, True, PDF_FILES),
        (webview.FileDialog.FOLDER, False, ()),
        (webview.FileDialog.FOLDER, False, ()),
    ]


def test_a_page_without_buttons_still_takes_drops() -> None:
    surface = FakeSurface()
    surface.dom.elements.clear()
    inbox = dashboard(surface)
    surface.dom.document.fire("drop", dropping(BOOK))
    assert submitted(inbox) == [[BOOK]]


def test_the_page_is_redrawn_only_when_something_changed() -> None:
    surface, board = FakeSurface(), Board()
    shown = Dashboard(surface, board, Inbox(), threading.Event(), CHOICE)
    shown.refresh()
    shown.refresh()
    board(Loading("m"))
    shown.refresh()
    assert len(surface.scripts) == 2
    assert surface.scripts[-1].endswith("Loading m… idle")


def test_the_dashboard_runs_until_stopped() -> None:
    surface, stopped = FakeSurface(), threading.Event()
    stopped.set()
    Dashboard(surface, Board(), Inbox(), stopped, CHOICE).run()
    assert "drop" in surface.dom.document.handlers
    assert len(surface.scripts) == 1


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


def test_the_hover_holds_while_the_drag_crosses_the_parts_of_the_page() -> None:
    surface = FakeSurface()
    _ = dashboard(surface)
    document, body = surface.dom.document, surface.dom.body
    document.fire("dragenter")
    document.fire("dragenter")
    document.fire("dragleave")
    assert OVER in body.classes.names
    document.fire("dragleave")
    assert OVER not in body.classes.names
    document.fire("dragleave")
    document.fire("dragenter")
    assert OVER in body.classes.names


def test_a_click_on_a_cancel_button_cancels_its_run_and_other_clicks_do_nothing() -> None:
    surface = FakeSurface()
    inbox = dashboard(surface)
    runs = surface.dom.elements["#runs"]
    runs.fire("click", {"target": {"attributes": {"data-cancel": "3"}}})
    runs.fire("click", {"target": {"attributes": {"class": "name"}}})
    runs.fire("click", {"target": {"attributes": {"data-cancel": "x"}}})
    runs.fire("click", {})
    runs.fire("click", {"target": None})
    assert [inbox.take(0), inbox.take(0)] == [Cancel(3), None]


def test_choosing_a_device_tells_the_pipeline_and_ignores_any_other_value() -> None:
    surface = FakeSurface()
    inbox = dashboard(surface)
    device = surface.dom.elements["#device"]
    device.fire("change", {"target": {"value": "cpu"}})
    device.fire("change", {"target": {"value": "tpu"}})
    device.fire("change", {})
    device.fire("change", {"target": None})
    device.fire("change", {"target": "#device"})
    assert [inbox.take(0), inbox.take(0)] == [Use("cpu"), None]


def test_the_device_list_offers_what_pytorch_can_use_fastest_first() -> None:
    surface = FakeSurface()
    _ = dashboard(surface, devices=Devices(("cuda", "cpu"), "Reinstall <PyTorch>"))
    assert '<option value="cuda" selected>GPU (CUDA)</option><option value="cpu">CPU</option>' in surface.scripts[0]
    assert "Reinstall <PyTorch>" in surface.scripts[0]


def test_the_device_list_is_locked_while_a_run_is_active() -> None:
    surface, board = FakeSurface(), Board()
    shown = Dashboard(surface, board, Inbox(), threading.Event(), CHOICE)
    board(Submitted(1, (BOOK,)))
    shown.refresh()
    assert surface.scripts[-1].endswith(" busy")
    board(Finished(1))
    shown.refresh()
    assert surface.scripts[-1].endswith(" idle")


def test_files_waiting_for_the_model_say_whether_it_loads_or_compiles() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 4, 4), Loading("m"))
    assert ">loading model<" in runs_html(board.snapshot())
    board(Loaded("m", "cuda", 8, 1.0))
    assert ">reading<" in runs_html(board.snapshot())
    board(Phased(Phase.COMPILING))
    snapshot = board.snapshot()
    assert ">compiling<" in runs_html(snapshot)
    assert snapshot.status == COMPILING
    board(Phased(Phase.READING))
    assert board.snapshot().status == "m on cuda"


def test_a_reading_run_shows_its_pace_and_the_time_left() -> None:
    times = iter([100.0, 130.0, 160.0])
    board = Board(lambda: next(times))
    later = SHELF / "later.pdf"
    for event in (Submitted(1, (SHELF,)), Found(1, BOOK), Found(1, later), Started(1, BOOK, 10, 10)):
        board(event)
    for read in (1, 2, 3):
        board(PageRead(1, BOOK, read))
    assert "2 pages/min · about 9 min left" in runs_html(board.snapshot())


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


def test_a_cancelled_run_shows_its_files_cancelled_and_offers_no_cancel() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Submitted(2, (SHELF,)), Found(2, SHELF / "b.pdf"))
    html = runs_html(board.snapshot())
    assert ('data-cancel="1"' in html, 'data-cancel="2"' in html) == (True, True)
    board(Cancelled(1, BOOK))
    board(Finished(1))
    html = runs_html(board.snapshot())
    assert board.snapshot().runs[1].files[BOOK].status is Status.CANCELLED
    assert 'data-cancel="1"' not in html
    assert "1 cancelled" in html


def test_a_new_board_says_it_is_ready() -> None:
    assert Board().snapshot().status == "Ready"


def test_the_hover_ends_with_the_drop_and_the_next_drag_starts_afresh() -> None:
    surface = FakeSurface()
    _ = dashboard(surface)
    document, body = surface.dom.document, surface.dom.body
    document.fire("dragenter")
    document.fire("dragenter")
    document.fire("drop", {})
    document.fire("dragenter")
    document.fire("dragleave")
    assert OVER not in body.classes.names
