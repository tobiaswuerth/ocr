import itertools
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import final

from ocrlayer import PRODUCT, __version__
from ocrlayer.app.desk import Desk
from ocrlayer.app.events import Event, Phased
from ocrlayer.app.inbox import Cancel, Command, Inbox, Submit, Tell, Use
from ocrlayer.app.intake import Intake
from ocrlayer.app.outlook import Outlook
from ocrlayer.app.ports import Switching
from ocrlayer.app.reading import Reading
from ocrlayer.core.errors import ReaderError

WAIT_SECONDS = 0.1


@dataclass(slots=True)
class _Idle:
    since: float | None = None
    released: bool = False


@final
class Pipeline:
    __slots__ = (
        "_clock",
        "_desk",
        "_idle",
        "_idle_after",
        "_inbox",
        "_intake",
        "_notify",
        "_orders",
        "_reader",
        "_reading",
        "_stopped",
        "_wanted",
    )

    def __init__(
        self,
        reader: Switching,
        notify: Callable[[Event], None],
        inbox: Inbox,
        idle_after: float = math.inf,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        outlook = Outlook()

        def told(event: Event) -> None:
            outlook(event)
            notify(event)

        self._reader, self._notify, self._inbox = reader, notify, inbox
        self._intake = Intake(told)
        self._desk = Desk(told, f"{PRODUCT} {__version__} with {reader.model}", self._intake.finish)
        self._reading = Reading(reader, outlook)
        self._orders = itertools.count()
        self._stopped = threading.Event()
        self._wanted: str | None = None
        # Since when the pipeline has had nothing to do, and whether the reader has let its model go since.
        self._idle_after, self._clock, self._idle = idle_after, clock, _Idle()

    def stop(self) -> None:
        self._stopped.set()

    def run(self, *, until_idle: bool) -> None:
        while not self._stopped.is_set():
            stepped = self._step()
            if stepped or self._reading.busy:
                self._idle = _Idle()
                if not stepped:
                    _ = self._land(WAIT_SECONDS)
            elif until_idle:
                return
            else:
                self._rest()
                _ = self._obey(self._inbox.take(WAIT_SECONDS))

    def _rest(self) -> None:
        if self._idle.released:
            return
        now = self._clock()
        if self._idle.since is None:
            self._idle.since = now
        elif now - self._idle.since >= self._idle_after:
            self._reader.release()
            self._idle.released = True

    def abandon(self, problem: str) -> None:
        self._reading.drop(None)
        self._intake.drop(None, problem)

    def close(self) -> None:
        self._desk.close()
        self._reading.close()

    def _step(self) -> bool:
        if self._wanted is not None and not self._reading.busy:
            self._reader.use(self._wanted)
            self._wanted = None
        return self._obey(self._inbox.take(0)) or self._land(0) or self._reading.launch() or self._feed()

    def _obey(self, command: Command | None) -> bool:
        match command:
            case Submit(run=run, paths=paths):
                self._intake.add(run, paths)
            case Cancel(run=run):
                self._intake.drop(run, None)
                self._reading.drop(self._desk.stop(run, None))
            case Use(device=device):
                self._wanted = device
            case Tell(event=event):
                self._notify(event)
            case _:
                return False
        return True

    def _land(self, wait: float) -> bool:
        try:
            landed = self._reading.landed(wait)
        except ReaderError as error:
            _ = self._desk.stop(None, f"was not read: {error.__cause__ or error}")
            raise
        report = self._reading.report()
        for phase in report.phases:
            self._notify(Phased(phase))
        self._desk.landed(landed or (), report.underway)
        return landed is not None

    def _feed(self) -> bool:
        if self._desk.rendering and self._reading.has_room():
            self._reading.add(self._desk.render(self._reader.longest, next(self._orders)))
            return True
        if self._intake.pending and self._desk.wants_file:
            self._desk.open(*self._intake.next_file())
            return True
        return False
