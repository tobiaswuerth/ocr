import itertools
import queue
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import final

from ocrlayer.app.discovery import Candidate, Skip, discovered
from ocrlayer.app.events import Event, Failed, Finished, Found, Skipped, Submitted

QUEUED = "is queued already"


@final
class Intake:
    __slots__ = ("_files", "_inbox", "_left", "_notify", "_numbers", "_queued")

    def __init__(self, notify: Callable[[Event], None]) -> None:
        self._notify = notify
        self._inbox: queue.Queue[tuple[int, tuple[Path, ...]]] = queue.Queue()
        self._numbers = itertools.count(1)
        self._files: deque[tuple[int, Path]] = deque()
        self._left: dict[int, int] = {}
        self._queued: set[Path] = set()

    def submit(self, paths: Sequence[Path]) -> int:
        run = next(self._numbers)
        self._inbox.put((run, tuple(paths)))
        return run

    @property
    def pending(self) -> bool:
        return bool(self._files)

    def take(self, timeout: float | None) -> bool:
        try:
            run, paths = self._inbox.get(timeout=timeout) if timeout else self._inbox.get_nowait()
        except queue.Empty:
            return False
        self._notify(Submitted(run, paths))
        self._left[run] = 0
        for found in discovered(paths):
            if isinstance(found, Candidate) and found.path in self._queued:
                self._notify(Skipped(run, found.path, QUEUED))
            elif isinstance(found, Candidate):
                self._queued.add(found.path)
                self._files.append((run, found.path))
                self._left[run] += 1
                self._notify(Found(run, found.path))
            elif isinstance(found, Skip):
                self._notify(Skipped(run, found.path, found.reason))
            else:
                self._notify(Failed(run, found.path, found.problem))
        self._settled(run)
        return True

    def next_file(self) -> tuple[int, Path]:
        return self._files.popleft()

    def finish(self, run: int, source: Path) -> None:
        self._queued.discard(source)
        self._left[run] -= 1
        self._settled(run)

    def drop_all(self, problem: str) -> None:
        while self._files:
            run, source = self._files.popleft()
            self._notify(Failed(run, source, problem))
            self.finish(run, source)

    def _settled(self, run: int) -> None:
        if self._left[run] == 0:
            del self._left[run]
            self._notify(Finished(run))
