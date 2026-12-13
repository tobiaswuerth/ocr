import importlib
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol, cast

import webview

from ocrlayer.app.inbox import Inbox
from ocrlayer.app.lazy import LazyReader
from ocrlayer.app.pipeline import Pipeline
from ocrlayer.app.ports import Closable
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import Devices, Settings
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.window import Dashboard, Surface

STATIC = Path(__file__).parent / "static"
PAGE = STATIC / "index.html"
# Windows takes a window icon from an .ico file alone; GTK and Qt take a PNG.
ICON = STATIC / ("icon.ico" if sys.platform == "win32" else "icon.png")
TITLE = "OCR"
SIZE, SMALLEST = (820, 680), (520, 440)
# PyTorch and transformers take seconds to import, much longer the first time after an install: the window opens
# first, and the model's parts are imported behind it, from the module and function this names.
MODEL_PARTS = "ocrlayer.interfaces.ui.model.parts"
NOT_IMPORTED = "Error: {} (reinstall ocr-layers)"
# Seconds without work after which the model leaves memory for other programs; reloading takes a few seconds.
IDLE_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class Model:
    name: str
    longest: int
    load: Callable[[Settings], Closable]
    devices: Devices


class _Parts(Protocol):
    def parts(self) -> Model: ...


class CreateWindow(Protocol):
    def __call__(self, title: str, url: str, *, width: int, height: int, min_size: tuple[int, int]) -> object: ...


@dataclass(frozen=True, slots=True)
class Gui:
    window: Callable[[str, str], object]
    start: Callable[[Callable[[], None]], object]


@dataclass(frozen=True, slots=True)
class Process:
    quit: Callable[[int], None]
    kill_on_interrupt: Callable[[], object]


# Ctrl+C in the console ends the process at once (the default action), as closing the window does: the GUI's loop
# and the model hold threads no Python exception reaches.
PROCESS = Process(os._exit, partial(signal.signal, signal.SIGINT, signal.SIG_DFL))
WEBVIEW = Gui(
    partial(cast("CreateWindow", webview.create_window), width=SIZE[0], height=SIZE[1], min_size=SMALLEST),
    cast("Callable[[Callable[[], None]], object]", partial(webview.start, icon=str(ICON))),
)


def _serve(pipeline: Pipeline, board: Board, stopped: threading.Event) -> None:
    while not stopped.is_set():
        try:
            pipeline.run(until_idle=False)
        except ReaderError as error:
            pipeline.abandon(f"was not read: {error}")
            board.tell(f"Error: {error}")
        except Exception as error:
            # A bug, not a file's problem: say so in the window, whose pipeline cannot be trusted to go on.
            logging.getLogger(__name__).exception("the pipeline stopped")
            board.tell(f"Error: {error} (restart OCR to go on)")
            return


def imported() -> Model:
    module = cast("_Parts", cast("object", importlib.import_module(MODEL_PARTS.rpartition(".")[0])))
    return module.parts()


@dataclass(slots=True)
class _Session:
    board: Board = field(default_factory=Board)
    inbox: Inbox = field(default_factory=Inbox)
    stopped: threading.Event = field(default_factory=threading.Event)
    pipeline: Pipeline | None = None
    clock: Callable[[], float] = time.perf_counter

    def run(self, surface: Surface, model: Callable[[], Model]) -> None:
        dashboard = Dashboard(surface, self.board, self.inbox, self.stopped)
        dashboard.bind()
        try:
            found = model()
        except Exception as error:
            logging.getLogger(__name__).exception("the model's libraries could not be imported")
            self.board.tell(NOT_IMPORTED.format(error))
        else:
            reader = LazyReader(found.name, found.longest, found.load, self.inbox.tell, Settings())
            pipeline = Pipeline(reader, self.board, self.inbox, IDLE_SECONDS, self.clock)
            self.pipeline = pipeline
            serving = threading.Thread(
                target=_serve, args=(pipeline, self.board, self.stopped), name="ocrlayer-pipeline", daemon=True
            )
            serving.start()
            dashboard.offer(found.devices)
        dashboard.run()

    def stop(self) -> None:
        self.stopped.set()
        if self.pipeline is not None:
            self.pipeline.stop()


def main(
    gui: Gui = WEBVIEW,
    process: Process = PROCESS,
    model: Callable[[], Model] = imported,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    _ = process.kill_on_interrupt()
    session = _Session(clock=clock)
    surface = cast("Surface", gui.window(TITLE, str(PAGE)))
    try:
        _ = gui.start(partial(session.run, surface, model))
    finally:
        session.stop()
    # The process ends at once: closing the open documents from this thread could pull them away from under the
    # pipeline's thread and frees nothing the end of the process does not.
    process.quit(0)
    return 0
