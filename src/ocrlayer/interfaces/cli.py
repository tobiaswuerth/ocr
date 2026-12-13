import argparse
import io
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from ocrlayer import PRODUCT, __version__
from ocrlayer.app.inbox import Inbox
from ocrlayer.app.lazy import LazyReader
from ocrlayer.app.pipeline import Pipeline
from ocrlayer.app.ports import Closable
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import AUTO, Settings
from ocrlayer.inference.reader import DEVICES, LONGEST, MODEL, loaded
from ocrlayer.interfaces.terminal import Terminal

OK, FAILED, USAGE, INTERRUPTED = 0, 1, 2, 130
DESCRIPTION = (
    "Give PDFs a searchable text layer read by a local OCR model. Each file X.pdf gets X_OCR.pdf next to it; "
    "files that have one already are skipped. Folders are searched for PDFs, subfolders included."
)


def _batch(text: str) -> int:
    value = int(text)
    if value < 1:
        message = "the batch holds one page at least"
        raise argparse.ArgumentTypeError(message)
    return value


class Asked(argparse.Namespace):
    paths: Sequence[Path] = ()
    device: str = AUTO
    batch: int | None = None


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(prog="ocr", description=DESCRIPTION)
    _ = made.add_argument("paths", nargs="+", type=Path, metavar="PATH", help="a PDF file or a folder of them")
    _ = made.add_argument(
        "--device", choices=(AUTO, *DEVICES), default=AUTO, help="where the model runs (default: auto)"
    )
    _ = made.add_argument("--batch", type=_batch, help="pages read at once (default: as many as the device holds)")
    _ = made.add_argument("--version", action="version", version=f"{PRODUCT} {__version__}")
    return made


def main(
    argv: Sequence[str] | None = None,
    load: Callable[[Settings], Closable] = loaded,
    out: TextIO = sys.stdout,
    quit_now: Callable[[int], None] = os._exit,
) -> int:
    try:
        asked = parser().parse_args(argv, namespace=Asked())
    except SystemExit as stopped:
        return OK if stopped.code == 0 else USAGE
    settings = Settings(device=asked.device, batch=asked.batch)
    if isinstance(out, io.TextIOWrapper):
        out.reconfigure(errors="replace")
    terminal = Terminal(out, live=out.isatty(), here=Path.cwd())
    inbox = Inbox()
    pipeline = Pipeline(LazyReader(MODEL, LONGEST, load, inbox.tell, settings), terminal, inbox)
    try:
        _ = inbox.submit(asked.paths)
        pipeline.run(until_idle=True)
    except ReaderError as error:
        _ = out.write(f"error: {error}\n")
        return FAILED
    except KeyboardInterrupt:
        _ = out.write("\ninterrupted: files not finished were left as they were\n")
        out.flush()
        # The reader's thread may be deep in the model, which no Python exception reaches: end the process now.
        quit_now(INTERRUPTED)
        return INTERRUPTED
    finally:
        pipeline.close()
    return FAILED if terminal.failed else OK
