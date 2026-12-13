from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TextIO

from ocrlayer.app.events import (
    Event,
    Failed,
    Finished,
    Loaded,
    Loading,
    PageRead,
    Phased,
    Skipped,
    Started,
    Written,
)
from ocrlayer.core.phases import Phase

TENTHS = 10
MINUTE = 60
CLEAR = "\r\x1b[K"
COMPILING = "compiling the model for speed: the pages left repay it (under a minute)"
UNCOMPILED = "compiling the model failed (the error is above): reading on at the usual speed"
SAID_OF_PHASE = MappingProxyType({Phase.COMPILING: COMPILING, Phase.UNCOMPILED: UNCOMPILED})


def shown(path: Path, here: Path) -> str:
    return str(path.relative_to(here)) if path.is_relative_to(here) else str(path)


def took(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), MINUTE)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


@dataclass(slots=True)
class Terminal:
    out: TextIO
    live: bool
    here: Path
    written: int = 0
    skipped: int = 0
    failed: int = 0
    _reading: dict[Path, int] = field(default_factory=dict[Path, int])
    _tenths: dict[Path, int] = field(default_factory=dict[Path, int])
    _open_line: bool = False

    def _line(self, text: str) -> None:
        if self._open_line:
            _ = self.out.write(CLEAR)
            self._open_line = False
        _ = self.out.write(text + "\n")
        self.out.flush()

    def _progress(self, event: PageRead) -> None:
        total = self._reading.get(event.source, 0)
        said = f"{shown(event.source, self.here)}: {event.read}/{total} pages read"
        if self.live:
            _ = self.out.write(CLEAR + said)
            self.out.flush()
            self._open_line = True
            return
        tenth = event.read * TENTHS // max(total, 1)
        if tenth > self._tenths.get(event.source, 0):
            self._tenths[event.source] = tenth
            self._line(said)

    def _started(self, event: Started) -> None:
        self._reading[event.source] = event.reading
        name = shown(event.source, self.here)
        if event.reading:
            self._line(f"{name}: {event.pages} pages, {event.reading} to read")
        else:
            self._line(f"{name}: {event.pages} pages, all with text already")

    def __call__(self, event: Event) -> None:
        match event:
            case Loading(model=model):
                self._line(f"loading {model} (the first run downloads it)")
            case Loaded(model=model, device=device, batch=batch, seconds=seconds):
                self._line(f"loaded {model} on {device} in {took(seconds)}, reading {batch} pages at a time")
            case Started():
                self._started(event)
            case PageRead():
                self._progress(event)
            case Written(source=source, output=output, seconds=seconds):
                self.written += 1
                self._line(f"{shown(source, self.here)} -> {output.name} in {took(seconds)}")
            case Skipped(source=source, reason=reason):
                self.skipped += 1
                self._line(f"skipped {shown(source, self.here)}: it {reason}")
            case Failed(source=source, problem=problem):
                self.failed += 1
                self._line(f"failed {shown(source, self.here)}: it {problem}")
            case Finished():
                self._line(f"{self.written} written, {self.skipped} skipped, {self.failed} failed")
            case Phased(phase=phase) if phase in SAID_OF_PHASE:
                self._line(SAID_OF_PHASE[phase])
            case _:
                pass
