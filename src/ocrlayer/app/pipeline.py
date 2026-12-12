import itertools
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import final

from ocrlayer import PRODUCT, __version__
from ocrlayer.app.desk import Desk
from ocrlayer.app.events import Event
from ocrlayer.app.intake import Intake
from ocrlayer.app.outlook import Outlook
from ocrlayer.app.ports import Reader
from ocrlayer.app.reading import Reading
from ocrlayer.core.errors import ReaderError

WAIT_SECONDS = 0.1


@final
class Pipeline:
    __slots__ = ("_desk", "_intake", "_orders", "_reading", "_stopped")

    def __init__(self, reader: Reader, notify: Callable[[Event], None]) -> None:
        outlook = Outlook()

        def told(event: Event) -> None:
            outlook(event)
            notify(event)

        self._intake = Intake(told)
        self._desk = Desk(told, f"{PRODUCT} {__version__} with {reader.model}", self._intake.finish)
        self._reading = Reading(reader, outlook)
        self._orders = itertools.count()
        self._stopped = threading.Event()

    def submit(self, paths: Sequence[Path]) -> int:
        return self._intake.submit(paths)

    def stop(self) -> None:
        self._stopped.set()

    def run(self, *, until_idle: bool) -> None:
        while not self._stopped.is_set():
            if self._step():
                continue
            if self._reading.busy:
                _ = self._land(WAIT_SECONDS)
            elif until_idle:
                return
            else:
                _ = self._intake.take(WAIT_SECONDS)

    def abandon(self, problem: str) -> None:
        self._reading.clear()
        self._desk.fail_all(problem)
        self._intake.drop_all(problem)

    def close(self) -> None:
        self._desk.close()
        self._reading.close()

    def _step(self) -> bool:
        return self._intake.take(None) or self._land(0) or self._reading.launch() or self._feed()

    def _land(self, wait: float) -> bool:
        try:
            landed = self._reading.landed(wait)
        except ReaderError as error:
            self._desk.fail_all(f"was not read: {error.__cause__}")
            raise
        for work, text in landed or ():
            self._desk.record(work.job, work.index, text)
        return landed is not None

    def _feed(self) -> bool:
        if self._desk.rendering and self._reading.has_room():
            self._reading.add(self._desk.render(self._reading.longest, next(self._orders)))
            return True
        if self._intake.pending and self._desk.wants_file:
            self._desk.open(*self._intake.next_file())
            return True
        return False
