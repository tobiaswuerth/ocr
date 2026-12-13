import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast, final

import webview
from webview.dom import DOMEventHandler

from ocrlayer.core.settings import Devices
from ocrlayer.interfaces.ui.board import Board, RunRow
from ocrlayer.interfaces.ui.view import busy, devices_html, runs_html

REFRESH_SECONDS = 0.3
PDF_FILES = ("PDF files (*.pdf)",)
OVER = "over"
FULL_PATH = "pywebviewFullPath"
CANCEL, COLLAPSE, EXPAND, REMOVE, CLEAR = "data-cancel", "data-collapse", "data-expand", "data-remove", "data-clear"
ACTIONS = (CANCEL, COLLAPSE, EXPAND, REMOVE, CLEAR)
DONE, ALL = "done", "all"
# A run's number as the page writes it; anything else, such as digits of other scripts or thousands of them, is no run.
RUN = re.compile(r"[0-9]{1,9}")
# The fold button turns into the unfold button when drawn again: both are the same button to a press and its click.
SAME_BUTTON = MappingProxyType({COLLAPSE: COLLAPSE, EXPAND: COLLAPSE})
BUSY, IDLE = "busy", "idle"
SCRIPT = (
    "document.getElementById('runs').innerHTML = {};"
    "document.getElementById('status').textContent = {};"
    "document.body.dataset.state = {};"
    "document.getElementById('device').disabled = document.body.dataset.state === 'busy';"
)
DEVICES = "document.getElementById('device').innerHTML = {};document.getElementById('hint').textContent = {};"

type Handler = Callable[[Mapping[str, object]], None]


class Classes(Protocol):
    def append(self, name: str) -> None: ...

    def remove(self, name: str) -> None: ...


class Element(Protocol):
    @property
    def classes(self) -> Classes: ...

    def on(self, event: str, callback: DOMEventHandler) -> None: ...


class Dom(Protocol):
    @property
    def body(self) -> Element: ...

    @property
    def document(self) -> Element: ...

    def get_element(self, selector: str) -> Element | None: ...


class Surface(Protocol):
    @property
    def dom(self) -> Dom: ...

    def evaluate_js(self, script: str) -> object: ...

    def create_file_dialog(
        self, dialog_type: int, *, allow_multiple: bool = False, file_types: Sequence[str] = ()
    ) -> Sequence[str] | None: ...


class Commands(Protocol):
    def submit(self, paths: Sequence[Path]) -> int: ...

    def cancel(self, run: int) -> None: ...

    def use(self, device: str) -> None: ...


def _mapping(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


def _target(event: Mapping[str, object]) -> Mapping[str, object]:
    return _mapping(event.get("target"))


def action(event: Mapping[str, object]) -> tuple[str, str] | None:
    attributes = _mapping(_target(event).get("attributes"))
    return next(((name, str(attributes[name])) for name in ACTIONS if name in attributes), None)


def _button(event: Mapping[str, object]) -> tuple[str, str] | None:
    found = action(event)
    return None if found is None else (SAME_BUTTON.get(found[0], found[0]), found[1])


@final
class Clicks:
    """What the buttons of the runs do. A mouse acts on the press: a redraw before the release would swallow the click,
    or put another button under it. The click ending a press is the same gesture; a click alone, from the keyboard,
    acts."""

    __slots__ = ("_board", "_commands", "_folded", "_lock", "_pressed", "_version")

    def __init__(self, board: Board, commands: Commands) -> None:
        self._board, self._commands = board, commands
        self._lock = threading.Lock()
        self._folded: set[int] = set()
        self._pressed: tuple[str, str] | None = None
        self._version = 0

    @property
    def folded(self) -> frozenset[int]:
        with self._lock:
            return frozenset(self._folded)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def press(self, event: Mapping[str, object]) -> None:
        pressed = _button(event)
        with self._lock:
            self._pressed = pressed
        self._act(event)

    def click(self, event: Mapping[str, object]) -> None:
        with self._lock:
            pressed, self._pressed = self._pressed, None
        if pressed != _button(event):
            self._act(event)

    def _act(self, event: Mapping[str, object]) -> None:
        with self._lock:
            self._version += 1
        match action(event):
            case (str(name), str(run)) if name != CLEAR and RUN.fullmatch(run):
                self._on_run(name, int(run))
            case (str(name), str(which)) if name == CLEAR and which in {DONE, ALL}:
                self._remove(lambda run: which == ALL or run.finished)
            case _:
                pass

    def _on_run(self, name: str, run: int) -> None:
        match name:
            case "data-cancel":
                self._commands.cancel(run)
            case "data-collapse":
                with self._lock:
                    self._folded.add(run)
            case "data-expand":
                with self._lock:
                    self._folded.discard(run)
            case _:
                self._remove(lambda row: row.number == run)

    def _remove(self, chosen: Callable[[RunRow], bool]) -> None:
        for run in self._board.remove(chosen):
            self._commands.cancel(run)


def chosen(event: Mapping[str, object], devices: Devices) -> str | None:
    value = _target(event).get("value")
    return value if isinstance(value, str) and value in devices.usable else None


def handled(callback: Handler) -> DOMEventHandler:
    return DOMEventHandler(callback, prevent_default=True, stop_propagation=True)


@final
class Hover:
    __slots__ = ("_depth", "_surface")

    def __init__(self, surface: Surface) -> None:
        self._surface, self._depth = surface, 0

    def enter(self) -> None:
        self._depth += 1
        self._surface.dom.body.classes.append(OVER)

    def leave(self) -> None:
        self._depth = max(self._depth - 1, 0)
        if not self._depth:
            self._surface.dom.body.classes.remove(OVER)

    def end(self) -> None:
        self._depth = 0
        self._surface.dom.body.classes.remove(OVER)


def dropped(event: Mapping[str, object]) -> list[Path]:
    files = _mapping(event.get("dataTransfer")).get("files")
    entries = [_mapping(each) for each in cast("Sequence[object]", files)] if isinstance(files, list) else []
    return [Path(str(each[FULL_PATH])) for each in entries if each.get(FULL_PATH)]


@final
class Dashboard:
    __slots__ = ("_board", "_clicks", "_commands", "_devices", "_hover", "_shown", "_stopped", "_surface")

    def __init__(self, surface: Surface, board: Board, commands: Commands, stopped: threading.Event) -> None:
        self._surface, self._board, self._commands, self._stopped = surface, board, commands, stopped
        self._devices, self._hover, self._clicks = Devices(()), Hover(surface), Clicks(board, commands)
        self._shown = (-1, -1)

    def _on(self, selector: str, event: str, callback: Handler) -> None:
        found = self._surface.dom.get_element(selector)
        if found is not None:
            found.on(event, handled(callback))

    def _drop(self, event: Mapping[str, object]) -> None:
        self._hover.end()
        paths = dropped(event)
        if paths:
            _ = self._commands.submit(paths)

    def _choose(self, event: Mapping[str, object]) -> None:
        device = chosen(event, self._devices)
        if device is not None:
            self._commands.use(device)

    def _ask(self, kind: int, *, many: bool) -> None:
        kinds = PDF_FILES if kind == webview.FileDialog.OPEN else ()
        picked = self._surface.create_file_dialog(kind, allow_multiple=many, file_types=kinds)
        if picked:
            _ = self._commands.submit([Path(each) for each in picked])

    def bind(self) -> None:
        document = self._surface.dom.document
        document.on("dragover", handled(lambda _: None))
        document.on("dragenter", handled(lambda _: self._hover.enter()))
        document.on("dragleave", handled(lambda _: self._hover.leave()))
        document.on("drop", handled(self._drop))
        self._on("#add-files", "click", lambda _: self._ask(webview.FileDialog.OPEN, many=True))
        self._on("#add-folder", "click", lambda _: self._ask(webview.FileDialog.FOLDER, many=False))
        self._on("#runs", "click", self._clicks.click)
        self._on("#runs", "pointerdown", self._clicks.press)
        self._on("#device", "change", self._choose)

    def offer(self, devices: Devices) -> None:
        self._devices = devices
        offered = (devices_html(devices.usable), devices.hint)
        _ = self._surface.evaluate_js(DEVICES.format(*map(json.dumps, offered)))

    def refresh(self) -> None:
        if (self._board.version, self._clicks.version) == self._shown:
            return
        clicked = self._clicks.version
        snapshot = self._board.snapshot()
        self._shown = (snapshot.version, clicked)
        drawn = runs_html(snapshot, self._clicks.folded)
        shown = (drawn, snapshot.status, BUSY if busy(snapshot) else IDLE)
        _ = self._surface.evaluate_js(SCRIPT.format(*map(json.dumps, shown)))

    def run(self) -> None:
        while not self._stopped.is_set():
            self.refresh()
            _ = self._stopped.wait(REFRESH_SECONDS)
