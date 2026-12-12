import itertools
import threading
from collections.abc import Callable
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


@final
class Pipeline:
    __slots__ = (
        "_desk",
        "_inbox",
        "_intake",
        "_notify",
        "_orders",
        "_reader",
        "_reading",
        "_stopped",
        "_wanted",
    )

    def __init__(self, reader: Switching, notify: Callable[[Event], None], inbox: Inbox) -> None:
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
                _ = self._obey(self._inbox.take(WAIT_SECONDS))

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
        for phase in self._reading.phases():
            self._notify(Phased(phase))
        for work, text in landed or ():
            self._desk.record(work.job, work.index, text)
        return landed is not None

    def _feed(self) -> bool:
        if self._desk.rendering and self._reading.has_room():
            self._reading.add(self._desk.render(self._reader.longest, next(self._orders)))
            return True
        if self._intake.pending and self._desk.wants_file:
            self._desk.open(*self._intake.next_file())
            return True
        return False
