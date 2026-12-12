import itertools
import queue
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import final

from ocrlayer.app.events import Event


@dataclass(frozen=True, slots=True)
class Submit:
    run: int
    paths: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class Cancel:
    run: int


@dataclass(frozen=True, slots=True)
class Use:
    device: str


@dataclass(frozen=True, slots=True)
class Tell:
    event: Event


type Command = Submit | Cancel | Use | Tell


@final
class Inbox:
    __slots__ = ("_commands", "_lock", "_numbers")

    def __init__(self) -> None:
        self._commands: queue.Queue[Command] = queue.Queue()
        self._numbers = itertools.count(1)
        self._lock = threading.Lock()

    def submit(self, paths: Sequence[Path]) -> int:
        with self._lock:
            run = next(self._numbers)
            self._commands.put(Submit(run, tuple(paths)))
        return run

    def cancel(self, run: int) -> None:
        self._commands.put(Cancel(run))

    def use(self, device: str) -> None:
        self._commands.put(Use(device))

    def tell(self, event: Event) -> None:
        self._commands.put(Tell(event))

    def take(self, timeout: float) -> Command | None:
        try:
            return self._commands.get(timeout=timeout)
        except queue.Empty:
            return None
