from dataclasses import dataclass
from pathlib import Path

from ocrlayer.core.phases import Phase


@dataclass(frozen=True, slots=True)
class Submitted:
    run: int
    paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class Found:
    run: int
    source: Path


@dataclass(frozen=True, slots=True)
class Skipped:
    run: int
    source: Path
    reason: str


@dataclass(frozen=True, slots=True)
class Started:
    run: int
    source: Path
    pages: int
    reading: int


@dataclass(frozen=True, slots=True)
class PageRead:
    run: int
    source: Path
    read: int


@dataclass(frozen=True, slots=True)
class Written:
    run: int
    source: Path
    output: Path
    seconds: float


@dataclass(frozen=True, slots=True)
class Failed:
    run: int
    source: Path
    problem: str


@dataclass(frozen=True, slots=True)
class Cancelled:
    run: int
    source: Path


@dataclass(frozen=True, slots=True)
class Finished:
    run: int


@dataclass(frozen=True, slots=True)
class Underway:
    run: int
    source: Path
    pages: int


@dataclass(frozen=True, slots=True)
class Phased:
    phase: Phase


@dataclass(frozen=True, slots=True)
class Loading:
    model: str


@dataclass(frozen=True, slots=True)
class Released:
    model: str


@dataclass(frozen=True, slots=True)
class Loaded:
    model: str
    device: str
    batch: int
    seconds: float


type Event = (
    Submitted
    | Found
    | Skipped
    | Started
    | PageRead
    | Written
    | Failed
    | Cancelled
    | Finished
    | Underway
    | Phased
    | Loading
    | Loaded
    | Released
)
