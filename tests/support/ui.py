import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from webview.dom import DOMEventHandler

from ocrlayer.app.events import Event
from ocrlayer.interfaces.ui.board import Board

ASSIGNED = re.compile(r'= ("(?:[^"\\]|\\.)*");')


@dataclass(slots=True)
class FakeClasses:
    names: set[str] = field(default_factory=set[str])

    def append(self, name: str) -> None:
        self.names.add(name)

    def remove(self, name: str) -> None:
        self.names.discard(name)


@dataclass(slots=True)
class FakeElement:
    classes: FakeClasses = field(default_factory=FakeClasses)
    handlers: dict[str, DOMEventHandler] = field(default_factory=dict[str, DOMEventHandler])

    def on(self, event: str, callback: DOMEventHandler) -> None:
        self.handlers[event] = callback

    def fire(self, event: str, carried: Mapping[str, object] | None = None) -> None:
        handler = self.handlers[event]
        assert handler.prevent_default
        assert handler.stop_propagation
        callback = cast("Callable[[Mapping[str, object]], None]", handler.callback)
        callback(carried or {})


@dataclass(slots=True)
class FakeDom:
    body: FakeElement = field(default_factory=FakeElement)
    document: FakeElement = field(default_factory=FakeElement)
    elements: dict[str, FakeElement] = field(
        default_factory=lambda: {name: FakeElement() for name in ("#add-files", "#add-folder", "#runs", "#device")}
    )

    def get_element(self, selector: str) -> FakeElement | None:
        return self.elements.get(selector)


@dataclass(slots=True)
class FakeSurface:
    dom: FakeDom = field(default_factory=FakeDom)
    scripts: list[str] = field(default_factory=list[str])
    answers: list[Sequence[str] | None] = field(default_factory=list[Sequence[str] | None])
    asked: list[tuple[int, bool, tuple[str, ...]]] = field(default_factory=list[tuple[int, bool, tuple[str, ...]]])

    def evaluate_js(self, script: str) -> object:
        found: list[str] = ASSIGNED.findall(script)
        decoded = [cast("object", json.loads(each)) for each in found]
        self.scripts.append(" ".join(map(str, decoded)))
        return None

    def create_file_dialog(
        self, dialog_type: int, *, allow_multiple: bool = False, file_types: Sequence[str] = ()
    ) -> Sequence[str] | None:
        self.asked.append((dialog_type, allow_multiple, tuple(file_types)))
        return self.answers.pop(0)


def dropping(*paths: Path) -> dict[str, object]:
    return {"dataTransfer": {"files": [{"name": path.name, "pywebviewFullPath": str(path)} for path in paths]}}


def board_after(*events: Event, clock: Callable[[], float] | None = None) -> Board:
    board = Board() if clock is None else Board(clock)
    for event in events:
        board(event)
    return board
