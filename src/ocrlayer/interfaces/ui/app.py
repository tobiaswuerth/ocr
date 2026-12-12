import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, cast

import webview

from ocrlayer import PRODUCT
from ocrlayer.app.lazy import LazyReader
from ocrlayer.app.pipeline import Pipeline
from ocrlayer.app.ports import Reader
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import Settings
from ocrlayer.inference.reader import MODEL, loaded
from ocrlayer.interfaces.ui.board import Board
from ocrlayer.interfaces.ui.window import Dashboard, Surface

PAGE = Path(__file__).parent / "static" / "index.html"
TITLE = PRODUCT
SIZE, SMALLEST = (820, 680), (520, 440)
JOIN_SECONDS = 5.0


class CreateWindow(Protocol):
    def __call__(self, title: str, url: str, *, width: int, height: int, min_size: tuple[int, int]) -> object: ...


@dataclass(frozen=True, slots=True)
class Gui:
    window: Callable[[str, str], object]
    start: Callable[[Callable[[], None]], object]


WEBVIEW = Gui(
    partial(cast("CreateWindow", webview.create_window), width=SIZE[0], height=SIZE[1], min_size=SMALLEST),
    cast("Callable[[Callable[[], None]], object]", webview.start),
)


def _serve(pipeline: Pipeline, board: Board, stopped: threading.Event) -> None:
    while not stopped.is_set():
        try:
            pipeline.run(until_idle=False)
        except ReaderError as error:
            pipeline.abandon(f"was not read: {error}")
            board.tell(f"Error: {error}")


def main(gui: Gui = WEBVIEW, load: Callable[[Settings], Reader] = loaded) -> int:
    board = Board()
    reader = LazyReader(MODEL, lambda: load(Settings()), board)
    pipeline = Pipeline(reader, board)
    stopped = threading.Event()
    serving = threading.Thread(target=_serve, args=(pipeline, board, stopped), name="ocrlayer-pipeline", daemon=True)
    serving.start()
    surface = cast("Surface", gui.window(TITLE, str(PAGE)))
    try:
        _ = gui.start(Dashboard(surface, board, pipeline.submit, stopped).run)
    finally:
        stopped.set()
        pipeline.stop()
        serving.join(JOIN_SECONDS)
        pipeline.close()
    return 0
