from concurrent import futures
from dataclasses import dataclass
from typing import final

from ocrlayer.app.batching import Work, chosen
from ocrlayer.app.ports import Reader
from ocrlayer.core.errors import ReaderError

LOOKAHEAD_BATCHES = 2


@dataclass(frozen=True, slots=True)
class _Flight:
    future: futures.Future[list[str]]
    batch: list[Work]


@final
class Reading:
    __slots__ = ("_executor", "_flight", "_reader", "_waiting")

    def __init__(self, reader: Reader) -> None:
        self._reader = reader
        self._waiting: list[Work] = []
        self._flight: _Flight | None = None
        self._executor = futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocrlayer-reader")

    @property
    def busy(self) -> bool:
        return self._flight is not None

    @property
    def longest(self) -> int:
        return self._reader.longest

    def has_room(self) -> bool:
        return len(self._waiting) < LOOKAHEAD_BATCHES * self._reader.batch

    def add(self, work: Work) -> None:
        self._waiting.append(work)

    def launch(self, *, more_coming: bool) -> bool:
        if self._flight is not None or not self._waiting:
            return False
        size = self._reader.batch
        if len(self._waiting) < size and more_coming:
            return False
        batch = chosen(self._waiting, size)
        self._waiting = [work for work in self._waiting if work not in batch]
        images = [work.picture.image for work in batch]
        self._flight = _Flight(self._executor.submit(self._reader.read, images), batch)
        return True

    def landed(self, timeout: float | None) -> list[tuple[Work, str]] | None:
        flight = self._flight
        if flight is None:
            return None
        done, _ = futures.wait([flight.future], timeout=timeout)
        if not done:
            return None
        self._flight = None
        error = flight.future.exception()
        if error is not None:
            message = f"the OCR model failed: {error}"
            raise ReaderError(message) from error
        return list(zip(flight.batch, flight.future.result(), strict=True))

    def clear(self) -> None:
        self._waiting.clear()

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
