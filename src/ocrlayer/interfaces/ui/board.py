import threading
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import final

from ocrlayer.app.events import (
    Event,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    PageRead,
    Skipped,
    Started,
    Submitted,
    Written,
)

type FileEvent = Found | Started | PageRead | Written | Skipped | Failed
type RunEvent = Submitted | Finished | Loading | Loaded
FILE_EVENTS = (Found, Started, PageRead, Written, Skipped, Failed)


class Status(StrEnum):
    QUEUED = "queued"
    READING = "reading"
    WRITING = "writing"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


ENDED = frozenset({Status.DONE, Status.SKIPPED, Status.FAILED})


@dataclass(slots=True)
class FileRow:
    path: Path
    status: Status = Status.QUEUED
    pages: int = 0
    reading: int = 0
    read: int = 0
    note: str = ""


@dataclass(slots=True)
class RunRow:
    number: int
    paths: tuple[Path, ...]
    files: dict[Path, FileRow] = field(default_factory=dict[Path, FileRow])
    finished: bool = False

    @property
    def ended(self) -> int:
        return sum(row.status in ENDED for row in self.files.values())

    @property
    def pages(self) -> tuple[int, int]:
        return sum(row.read for row in self.files.values()), sum(row.reading for row in self.files.values())


@dataclass(frozen=True, slots=True)
class Snapshot:
    version: int
    status: str
    runs: tuple[RunRow, ...]


@final
class Board:
    __slots__ = ("_lock", "_runs", "_status", "_version")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[int, RunRow] = {}
        self._status = "Ready"
        self._version = 0

    def tell(self, status: str) -> None:
        with self._lock:
            self._status = status
            self._version += 1

    def _row(self, run: int, path: Path) -> FileRow:
        files = self._runs[run].files
        return files.setdefault(path, FileRow(path))

    def _filed(self, event: FileEvent) -> None:
        row = self._row(event.run, event.source)
        match event:
            case Found():
                pass
            case Started(pages=pages, reading=reading):
                row.status, row.pages, row.reading = Status.READING if reading else Status.WRITING, pages, reading
            case PageRead(read=read):
                row.read = read
                row.status = Status.WRITING if read == row.reading else Status.READING
            case Written(output=output):
                row.status, row.note = Status.DONE, output.name
            case Skipped(reason=reason):
                row.status, row.note = Status.SKIPPED, reason
            case _:
                row.status, row.note = Status.FAILED, event.problem

    def _ran(self, event: RunEvent) -> None:
        match event:
            case Submitted(run=run, paths=paths):
                self._runs[run] = RunRow(run, paths)
            case Finished(run=run):
                self._runs[run].finished = True
            case Loading(model=model):
                self._status = f"Loading {model}…"
            case _:
                self._status = f"{event.model} on {event.device}"

    def _apply(self, event: Event) -> None:
        if isinstance(event, FILE_EVENTS):
            self._filed(event)
        else:
            self._ran(event)

    def __call__(self, event: Event) -> None:
        with self._lock:
            self._apply(event)
            self._version += 1

    def snapshot(self) -> Snapshot:
        with self._lock:
            runs = tuple(
                replace(run, files={path: replace(row) for path, row in run.files.items()})
                for run in reversed(self._runs.values())
            )
            return Snapshot(self._version, self._status, runs)
