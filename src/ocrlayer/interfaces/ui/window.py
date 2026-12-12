import json
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast, final

import webview
from webview.dom import DOMEventHandler

from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.view import runs_html

REFRESH_SECONDS = 0.3
PDF_FILES = ("PDF files (*.pdf)",)
OVER = "over"
FULL_PATH = "pywebviewFullPath"
SCRIPT = "document.getElementById('runs').innerHTML = {};document.getElementById('status').textContent = {};"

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


def dropped(event: Mapping[str, object]) -> list[Path]:
    carried = cast("Mapping[str, object]", event.get("dataTransfer", {}))
    files = cast("Sequence[Mapping[str, object]]", carried.get("files", ()))
    return [Path(str(each[FULL_PATH])) for each in files if each.get(FULL_PATH)]


@final
class Dashboard:
    __slots__ = ("_board", "_shown", "_stopped", "_submit", "_surface")

    def __init__(
        self, surface: Surface, board: Board, submit: Callable[[Sequence[Path]], int], stopped: threading.Event
    ) -> None:
        self._surface, self._board, self._submit, self._stopped = surface, board, submit, stopped
        self._shown = -1

    def _handled(self, callback: Handler, *, prevent: bool = True) -> DOMEventHandler:
        return DOMEventHandler(callback, prevent_default=prevent, stop_propagation=prevent)

    def _on(self, selector: str, event: str, callback: Handler) -> None:
        found = self._surface.dom.get_element(selector)
        if found is not None:
            found.on(event, self._handled(callback))

    def _drop(self, event: Mapping[str, object]) -> None:
        self._surface.dom.body.classes.remove(OVER)
        paths = dropped(event)
        if paths:
            _ = self._submit(paths)

    def _ask(self, kind: int, *, many: bool) -> None:
        kinds = PDF_FILES if kind == webview.FileDialog.OPEN else ()
        chosen = self._surface.create_file_dialog(kind, allow_multiple=many, file_types=kinds)
        if chosen:
            _ = self._submit([Path(each) for each in chosen])

    def bind(self) -> None:
        document, body = self._surface.dom.document, self._surface.dom.body
        document.on("dragover", self._handled(lambda _: None))
        document.on("dragenter", self._handled(lambda _: body.classes.append(OVER)))
        document.on("dragleave", self._handled(lambda _: body.classes.remove(OVER)))
        document.on("drop", self._handled(self._drop))
        self._on("#add-files", "click", lambda _: self._ask(webview.FileDialog.OPEN, many=True))
        self._on("#add-folder", "click", lambda _: self._ask(webview.FileDialog.FOLDER, many=False))

    def refresh(self) -> None:
        snapshot = self._board.snapshot()
        if snapshot.version != self._shown:
            self._shown = snapshot.version
            _ = self._surface.evaluate_js(SCRIPT.format(json.dumps(runs_html(snapshot)), json.dumps(snapshot.status)))

    def run(self) -> None:
        self.bind()
        while not self._stopped.is_set():
            self.refresh()
            _ = self._stopped.wait(REFRESH_SECONDS)
