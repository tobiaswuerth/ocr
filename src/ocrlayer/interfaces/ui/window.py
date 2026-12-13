import json
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast, final

import webview
from webview.dom import DOMEventHandler

from ocrlayer.core.settings import Devices
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.view import busy, devices_html, runs_html

REFRESH_SECONDS = 0.3
PDF_FILES = ("PDF files (*.pdf)",)
OVER = "over"
FULL_PATH = "pywebviewFullPath"
CANCEL = "data-cancel"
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


def cancelled(event: Mapping[str, object]) -> int | None:
    run = str(_mapping(_target(event).get("attributes")).get(CANCEL, ""))
    return int(run) if run.isdecimal() else None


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
    __slots__ = ("_board", "_commands", "_devices", "_hover", "_shown", "_stopped", "_surface")

    def __init__(self, surface: Surface, board: Board, commands: Commands, stopped: threading.Event) -> None:
        self._surface, self._board, self._commands, self._stopped = surface, board, commands, stopped
        self._devices, self._hover = Devices(()), Hover(surface)
        self._shown = -1

    def _on(self, selector: str, event: str, callback: Handler) -> None:
        found = self._surface.dom.get_element(selector)
        if found is not None:
            found.on(event, handled(callback))

    def _drop(self, event: Mapping[str, object]) -> None:
        self._hover.end()
        paths = dropped(event)
        if paths:
            _ = self._commands.submit(paths)

    def _click(self, event: Mapping[str, object]) -> None:
        run = cancelled(event)
        if run is not None:
            self._commands.cancel(run)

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
        self._on("#runs", "click", self._click)
        # Pressing acts at once: a redraw between press and release would swallow the click.
        self._on("#runs", "pointerdown", self._click)
        self._on("#device", "change", self._choose)

    def offer(self, devices: Devices) -> None:
        self._devices = devices
        offered = (devices_html(devices.usable), devices.hint)
        _ = self._surface.evaluate_js(DEVICES.format(*map(json.dumps, offered)))

    def refresh(self) -> None:
        if self._board.version == self._shown:
            return
        snapshot = self._board.snapshot()
        self._shown = snapshot.version
        shown = (runs_html(snapshot), snapshot.status, BUSY if busy(snapshot) else IDLE)
        _ = self._surface.evaluate_js(SCRIPT.format(*map(json.dumps, shown)))

    def run(self) -> None:
        while not self._stopped.is_set():
            self.refresh()
            _ = self._stopped.wait(REFRESH_SECONDS)
