import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, cast

import webview

from ocrlayer.app.inbox import Inbox
from ocrlayer.app.lazy import LazyReader
from ocrlayer.app.pipeline import Pipeline
from ocrlayer.app.ports import Reader
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import Devices, Settings
from ocrlayer.inference.devices import devices
from ocrlayer.inference.reader import LONGEST, MODEL, loaded
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.window import Dashboard, Surface

STATIC = Path(__file__).parent / "static"
PAGE = STATIC / "index.html"
# Windows takes a window icon from an .ico file alone; GTK and Qt take a PNG.
ICON = STATIC / ("icon.ico" if sys.platform == "win32" else "icon.png")
TITLE = "OCR"
SIZE, SMALLEST = (820, 680), (520, 440)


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


def main(
    gui: Gui = WEBVIEW,
    load: Callable[[Settings], Reader] = loaded,
    process: Process = PROCESS,
    offered: Callable[[], Devices] = devices,
) -> int:
    _ = process.kill_on_interrupt()
    board, inbox = Board(), Inbox()
    pipeline = Pipeline(LazyReader(MODEL, LONGEST, load, inbox.tell, Settings()), board, inbox)
    stopped = threading.Event()
    serving = threading.Thread(target=_serve, args=(pipeline, board, stopped), name="ocrlayer-pipeline", daemon=True)
    serving.start()
    surface = cast("Surface", gui.window(TITLE, str(PAGE)))
    try:
        _ = gui.start(Dashboard(surface, board, inbox, stopped, offered()).run)
    finally:
        stopped.set()
        pipeline.stop()
    # The process ends at once: closing the open documents from this thread could pull them away from under the
    # pipeline's thread and frees nothing the end of the process does not.
    process.quit(0)
    return 0
