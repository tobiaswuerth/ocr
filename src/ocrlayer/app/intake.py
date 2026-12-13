from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import final

from ocrlayer.app.discovery import Candidate, Skip, discovered
from ocrlayer.app.events import Cancelled, Event, Failed, Finished, Found, Skipped, Submitted

QUEUED = "is queued already"


@final
class Intake:
    __slots__ = ("_files", "_keys", "_left", "_notify", "_queued")

    def __init__(self, notify: Callable[[Event], None]) -> None:
        self._notify = notify
        self._files: deque[tuple[int, Path]] = deque()
        self._left: dict[int, int] = {}
        self._queued: set[Path] = set()
        self._keys: dict[Path, Path] = {}

    @property
    def pending(self) -> bool:
        return bool(self._files)

    def add(self, run: int, paths: tuple[Path, ...]) -> None:
        self._notify(Submitted(run, paths))
        self._left[run] = 0
        for found in discovered(paths):
            if isinstance(found, Candidate) and found.key in self._queued:
                self._notify(Skipped(run, found.path, QUEUED))
            elif isinstance(found, Candidate):
                self._queued.add(found.key)
                self._keys[found.path] = found.key
                self._files.append((run, found.path))
                self._left[run] += 1
                self._notify(Found(run, found.path))
            elif isinstance(found, Skip):
                self._notify(Skipped(run, found.path, found.reason))
            else:
                self._notify(Failed(run, found.path, found.problem))
        self._settled(run)

    def next_file(self) -> tuple[int, Path]:
        return self._files.popleft()

    def finish(self, run: int, source: Path) -> None:
        self._queued.discard(self._keys.pop(source))
        self._left[run] -= 1
        self._settled(run)

    def drop(self, run: int | None, problem: str | None) -> None:
        dropped = [each for each in self._files if run is None or each[0] == run]
        self._files = deque(each for each in self._files if each not in dropped)
        for each_run, source in dropped:
            self._notify(Cancelled(each_run, source) if problem is None else Failed(each_run, source, problem))
            self.finish(each_run, source)

    def _settled(self, run: int) -> None:
        if self._left[run] == 0:
            del self._left[run]
            self._notify(Finished(run))
