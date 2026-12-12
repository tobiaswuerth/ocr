import itertools
import queue
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import final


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


type Command = Submit | Cancel | Use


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

    def take(self, timeout: float) -> Command | None:
        try:
            return self._commands.get(timeout=timeout) if timeout else self._commands.get_nowait()
        except queue.Empty:
            return None
