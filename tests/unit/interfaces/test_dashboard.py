import re
import threading
from pathlib import Path
from typing import cast

import pytest
import webview

from ocrlayer.app.events import (
    Finished,
    Found,
    Loading,
    PageRead,
    Started,
    Submitted,
    Written,
)
from ocrlayer.app.inbox import Cancel, Inbox, Submit, Use
from ocrlayer.core.settings import Devices
from ocrlayer.inference.reader import LONGEST, MODEL, loaded
from ocrlayer.interfaces.ui import window
from ocrlayer.interfaces.ui.app import PAGE, imported
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.view import EMPTY, MOST_ROWS, runs_html
from ocrlayer.interfaces.ui.window import OVER, PDF_FILES, Dashboard, dropped
from tests.support.ui import FakeSurface, board_after, dropping

SHELF = Path("/shelf")
BOOK = SHELF / "book.pdf"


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
    assert "1/4 pages read · 6 with text already" in html
    assert "shelf, book.pdf, &lt;img src=x onerror=alert(1)&gt;.pdf and 1 more" in html
    assert 'style="width:25.0%"' in html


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
    shown = Dashboard(surface, Board(), inbox, stopped or threading.Event())
    shown.bind()
    shown.offer(devices)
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
    shown = Dashboard(surface, board, Inbox(), threading.Event())
    shown.refresh()
    shown.refresh()
    board(Loading("m"))
    shown.refresh()
    assert len(surface.scripts) == 2
    assert surface.scripts[-1].endswith("Loading m… idle")


def test_the_dashboard_runs_until_stopped() -> None:
    surface, stopped = FakeSurface(), threading.Event()
    stopped.set()
    Dashboard(surface, Board(), Inbox(), stopped).run()
    assert surface.scripts == []


def test_a_queued_file_shows_no_bar_and_no_page_count() -> None:
    board = board_after(Submitted(1, (BOOK,)), Found(1, BOOK))
    html = runs_html(board.snapshot())
    assert "progressbar" not in html
    assert '<span class="pill queued">queued</span>' in html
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
    shown = Dashboard(surface, board, Inbox(), threading.Event())
    board(Submitted(1, (BOOK,)))
    shown.refresh()
    assert surface.scripts[-1].endswith(" busy")
    board(Finished(1))
    shown.refresh()
    assert surface.scripts[-1].endswith(" idle")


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


def test_a_press_on_cancel_cancels_before_a_redraw_can_swallow_the_click() -> None:
    surface = FakeSurface()
    inbox = dashboard(surface)
    surface.dom.elements["#runs"].fire("pointerdown", {"target": {"attributes": {"data-cancel": "2"}}})
    assert inbox.take(0) == Cancel(2)


@pytest.mark.parametrize(
    "event",
    [
        {"target": {"attributes": "x"}},
        {"target": {"attributes": None}},
        {"dataTransfer": "x"},
        {"dataTransfer": {"files": "x"}},
        {"dataTransfer": {"files": 5}},
        {"dataTransfer": {"files": ["x", None, {"name": "a"}]}},
    ],
)
def test_events_of_any_other_shape_are_ignored(event: dict[str, object]) -> None:
    surface = FakeSurface()
    inbox = dashboard(surface)
    surface.dom.elements["#runs"].fire("click", event)
    surface.dom.document.fire("drop", event)
    assert inbox.take(0) is None


def test_the_page_holds_every_element_the_dashboard_drives() -> None:
    page = PAGE.read_text(encoding="utf-8")
    source = Path(window.__file__).read_text(encoding="utf-8")
    patterns = (r"getElementById\('([\w-]+)'\)", r'"#([\w-]+)"')
    driven = {name for pattern in patterns for name in cast("list[str]", re.findall(pattern, source))}
    assert driven >= {"runs", "status", "device", "hint", "add-files", "add-folder"}
    assert all(f'id="{name}"' in page for name in driven)


def test_the_status_is_read_out_and_the_bars_say_how_far_they_are() -> None:
    page = PAGE.read_text(encoding="utf-8")
    assert 'id="status" class="status" aria-live="polite"' in page
    html = runs_html(board_after(Submitted(1, (BOOK,)), Found(1, BOOK), Started(1, BOOK, 4, 4)).snapshot())
    assert 'role="progressbar" aria-valuenow="0"' in html


def test_a_title_of_as_many_paths_as_are_shown_needs_no_more() -> None:
    paths = (SHELF / "a.pdf", SHELF / "b.pdf", SHELF / "c.pdf")
    assert "<h2>a.pdf, b.pdf, c.pdf</h2>" in runs_html(board_after(Submitted(1, paths)).snapshot())


def test_the_page_says_it_is_starting_until_the_model_s_libraries_are_ready() -> None:
    page = PAGE.read_text(encoding="utf-8")
    assert '<body data-state="starting">' in page
    assert '<span id="status" class="status" aria-live="polite">Starting…</span>' in page
    assert re.search(r'<select\s+id="device"[^>]*\sdisabled', page)


def test_the_model_s_parts_are_imported_by_name_behind_the_window() -> None:
    parts = imported()
    assert (parts.name, parts.longest, parts.load) == (MODEL, LONGEST, loaded)
    assert parts.devices.usable[-1] == "cpu"


def clicked(attributes: dict[str, str]) -> dict[str, object]:
    return {"target": {"attributes": attributes}}


def test_a_group_folds_and_unfolds_at_a_click() -> None:
    surface, board, inbox = FakeSurface(), board_after(Submitted(1, (SHELF,)), Found(1, BOOK)), Inbox()
    shown = Dashboard(surface, board, inbox, threading.Event())
    shown.bind()
    runs = surface.dom.elements["#runs"]
    runs.fire("pointerdown", clicked({"data-collapse": "1"}))
    runs.fire("click", clicked({"data-collapse": "1"}))
    shown.refresh()
    folded, drawn = surface.scripts[-1], len(surface.scripts)
    shown.refresh()
    assert len(surface.scripts) == drawn
    runs.fire("click", clicked({"data-expand": "1"}))
    shown.refresh()
    assert ('class="file ' in folded, 'class="file ' in surface.scripts[-1]) == (False, True)


def test_removing_a_run_still_going_cancels_it_and_clearing_takes_the_rest() -> None:
    events = (Submitted(1, (BOOK,)), Found(1, BOOK), Submitted(2, (BOOK,)), Finished(2), Submitted(3, (BOOK,)))
    surface, board, inbox = FakeSurface(), board_after(*events), Inbox()
    Dashboard(surface, board, inbox, threading.Event()).bind()
    runs = surface.dom.elements["#runs"]
    odd_ones = ({"data-clear": "some"}, {"data-remove": "all"}, {"data-cancel": "x"}, {"data-remove": "-1"})
    for odd in (*odd_ones, {"data-remove": "9" * 5000}, {"data-remove": "\u0663"}, {"data-cancel": "\uff11"}):
        runs.fire("click", clicked(odd))
    assert [run.number for run in board.snapshot().runs] == [3, 2, 1]
    runs.fire("click", clicked({"data-remove": "1"}))
    runs.fire("click", clicked({"data-clear": "done"}))
    assert [run.number for run in board.snapshot().runs] == [3]
    runs.fire("click", clicked({"data-clear": "all"}))
    assert board.snapshot().runs == ()
    assert [inbox.take(0) for _ in range(3)] == [Cancel(1), Cancel(3), None]


def test_a_press_acts_and_the_click_ending_it_acts_not_again_on_the_button_drawn_since() -> None:
    surface, board = FakeSurface(), board_after(Submitted(1, (SHELF,)), Found(1, BOOK))
    shown = Dashboard(surface, board, Inbox(), threading.Event())
    shown.bind()
    runs = surface.dom.elements["#runs"]
    runs.fire("pointerdown", clicked({"data-collapse": "1"}))
    runs.fire("click", clicked({"data-expand": "1"}))
    shown.refresh()
    folded = surface.scripts[-1]
    runs.fire("click", clicked({"data-expand": "1"}))
    shown.refresh()
    assert ('class="file ' in folded, 'class="file ' in surface.scripts[-1]) == (False, True)


def test_a_press_released_elsewhere_lets_the_next_click_on_another_button_act() -> None:
    events = (Submitted(1, (BOOK,)), Found(1, BOOK), Submitted(2, (BOOK,)), Found(2, BOOK))
    surface, inbox = FakeSurface(), Inbox()
    Dashboard(surface, board_after(*events), inbox, threading.Event()).bind()
    runs = surface.dom.elements["#runs"]
    runs.fire("pointerdown", clicked({"data-cancel": "1"}))
    runs.fire("click", clicked({"data-cancel": "2"}))
    assert [inbox.take(0) for _ in range(3)] == [Cancel(1), Cancel(2), None]
