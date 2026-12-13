import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import final

from ocrlayer.app.events import (
    Cancelled,
    Event,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    PageRead,
    Phased,
    Released,
    Skipped,
    Started,
    Submitted,
    Underway,
    Written,
)
from ocrlayer.core.phases import Phase

type FileEvent = Found | Started | PageRead | Underway | Written | Skipped | Failed | Cancelled
type RunEvent = Submitted | Finished | Loading | Loaded | Phased | Released
FILE_EVENTS = (Found, Started, PageRead, Underway, Written, Skipped, Failed, Cancelled)
READY = "Ready"
COMPILING = "Compiling the model for speed, under a minute…"
UNCOMPILED = "compiling failed, reading at the usual speed"
LOADING_MODEL = "loading model"
UNLOADED = "Ready · model unloaded to free memory; the next file loads it again"
MOST_RUNS = 30


class Status(StrEnum):
    QUEUED = "queued"
    READING = "reading"
    WRITING = "writing"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"
    CANCELLED = "cancelled"


ENDED = frozenset({Status.DONE, Status.SKIPPED, Status.FAILED, Status.CANCELLED})


@dataclass(slots=True)
class FileRow:
    path: Path
    status: Status = Status.QUEUED
    pages: int = 0
    reading: int = 0
    read: int = 0
    underway: int = 0
    note: str = ""


@dataclass(slots=True)
class RunRow:
    number: int
    paths: tuple[Path, ...]
    files: dict[Path, FileRow] = field(default_factory=dict[Path, FileRow])
    finished: bool = False
    began: float | None = None
    latest: float = 0.0
    paced: int = 0

    @property
    def ended(self) -> int:
        return sum(row.status in ENDED for row in self.files.values())

    @property
    def pages(self) -> tuple[int, int]:
        return sum(row.read for row in self.files.values()), sum(row.reading for row in self.files.values())

    def row(self, path: Path) -> FileRow:
        return self.files.setdefault(path, FileRow(path))

    def pace(self, now: float) -> None:
        self.latest = now
        self.paced += 1


@dataclass(frozen=True, slots=True)
class Snapshot:
    version: int
    status: str
    runs: tuple[RunRow, ...]
    phase: str = Phase.READING


@final
class Board:
    __slots__ = ("_clock", "_lock", "_phase", "_ready", "_runs", "_status", "_version")

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._runs: dict[int, RunRow] = {}
        self._status = self._ready = READY
        self._phase: str = Phase.READING
        self._version = 0

    def tell(self, status: str) -> None:
        with self._lock:
            self._status = status
            self._version += 1

    def _filed(self, event: FileEvent) -> None:
        run = self._runs.get(event.run)
        if run is None:
            return
        row = run.row(event.source)
        match event:
            case Found():
                pass
            case Started(pages=pages, reading=reading):
                row.status, row.pages, row.reading = Status.READING if reading else Status.WRITING, pages, reading
                if reading and run.began is None:
                    run.began = self._clock()
            case PageRead(read=read):
                row.read = read
                row.status = Status.WRITING if read == row.reading else Status.READING
                run.pace(self._clock())
            case Underway(pages=pages):
                row.underway = pages
            case Written(output=output):
                row.status, row.note = Status.DONE, output.name
            case Skipped(reason=reason):
                row.status, row.note = Status.SKIPPED, reason
            case Cancelled():
                row.status = Status.CANCELLED
            case _:
                row.status, row.note = Status.FAILED, event.problem

    def _ran(self, event: RunEvent) -> None:
        match event:
            case Submitted(run=run, paths=paths):
                self._runs[run] = RunRow(run, paths)
            case Finished(run=run) if run in self._runs:
                self._runs[run].finished = True
                ended = [number for number, each in self._runs.items() if each.finished]
                for number in ended[:-MOST_RUNS]:
                    del self._runs[number]
            case Finished():
                pass
            case Released():
                self._status = UNLOADED
            case Loading(model=model):
                self._status, self._phase = f"Loading {model}…", LOADING_MODEL
            case Loaded(model=model, device=device):
                self._status = self._ready = f"{model} on {device}"
                self._phase = Phase.READING
            case Phased(phase=Phase.UNCOMPILED):
                self._phase, self._status = Phase.READING, f"{self._ready} · {UNCOMPILED}"
            case _:
                self._phase = event.phase
                self._status = COMPILING if event.phase is Phase.COMPILING else self._ready

    def _apply(self, event: Event) -> None:
        if isinstance(event, FILE_EVENTS):
            self._filed(event)
        else:
            self._ran(event)

    def __call__(self, event: Event) -> None:
        with self._lock:
            self._apply(event)
            self._version += 1

    def remove(self, chosen: Callable[[RunRow], bool]) -> list[int]:
        """Takes the chosen runs off the board, and names those still going for the caller to cancel."""
        with self._lock:
            gone = [number for number, run in self._runs.items() if chosen(run)]
            going = [number for number in gone if not self._runs[number].finished]
            for number in gone:
                del self._runs[number]
            self._version += 1
        return going

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> Snapshot:
        with self._lock:
            runs = tuple(
                replace(run, files={path: replace(row) for path, row in run.files.items()})
                for run in reversed(self._runs.values())
            )
            return Snapshot(self._version, self._status, runs, self._phase)
