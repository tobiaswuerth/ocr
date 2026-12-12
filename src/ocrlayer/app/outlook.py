from typing import TYPE_CHECKING, final

from ocrlayer.app.events import Cancelled, Event, Failed, Found, PageRead, Skipped, Started, Written

if TYPE_CHECKING:
    from pathlib import Path

QUEUED = -1


@final
class Outlook:
    __slots__ = ("_files", "_opened", "_opened_pages", "_queued", "_unread")

    def __init__(self) -> None:
        self._files: dict[tuple[int, Path], int] = {}
        self._queued = self._unread = self._opened = self._opened_pages = 0

    @property
    def expected(self) -> int:
        typical = self._opened_pages // self._opened if self._opened else 0
        return self._unread + self._queued * typical

    def __call__(self, event: Event) -> None:
        match event:
            case Found(run=run, source=source):
                self._files[run, source] = QUEUED
                self._queued += 1
            case Started(run=run, source=source, reading=reading):
                self._files[run, source] = reading
                self._queued -= 1
                self._unread += reading
                self._opened += 1
                self._opened_pages += reading
            case PageRead(run=run, source=source):
                self._files[run, source] -= 1
                self._unread -= 1
            case (
                Written(run=run, source=source)
                | Failed(run=run, source=source)
                | Skipped(run=run, source=source)
                | Cancelled(run=run, source=source)
            ):
                self._ended(self._files.pop((run, source), None))
            case _:
                pass

    def _ended(self, left: int | None) -> None:
        if left == QUEUED:
            self._queued -= 1
        elif left is not None:
            self._unread -= left
