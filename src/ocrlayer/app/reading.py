import queue
import threading
from collections import Counter, deque
from collections.abc import Mapping
from concurrent import futures
from dataclasses import dataclass
from types import MappingProxyType
from typing import final

from PIL import Image

from ocrlayer.app.outlook import Outlook
from ocrlayer.app.ports import Reader
from ocrlayer.app.work import Work
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.phases import Phase

LOOKAHEAD_BATCHES = 2
FAILED = "the OCR model failed: {}"
STOPPED_EARLY = "the OCR model stopped before reading every page it took"


@dataclass(frozen=True, slots=True)
class Report:
    phases: tuple[Phase, ...]
    underway: Mapping[int, int]


@final
class _Results:
    __slots__ = ("_done",)

    def __init__(self) -> None:
        self._done: queue.SimpleQueue[tuple[Work, str] | None] = queue.SimpleQueue()

    def put(self, work: Work, text: str) -> None:
        self._done.put((work, text))

    def wake(self) -> None:
        self._done.put(None)

    def done(self, timeout: float) -> list[tuple[Work, str]]:
        try:
            found = [self._done.get(timeout=timeout)]
        except queue.Empty:
            return []
        while not self._done.empty():
            found.append(self._done.get_nowait())
        return [each for each in found if each is not None]


@final
class _Queue:
    __slots__ = ("_lock", "_outlook", "_taken", "_waiting", "halt", "results", "told")

    def __init__(self, outlook: Outlook) -> None:
        self._outlook = outlook
        self._lock = threading.Lock()
        self._waiting: deque[Work] = deque()
        self._taken: dict[int, Work] = {}
        self.halt = threading.Event()
        self.results = _Results()
        self.told: queue.SimpleQueue[Phase] = queue.SimpleQueue()

    @property
    def stopped(self) -> bool:
        return self.halt.is_set()

    @property
    def expected(self) -> int:
        return self._outlook.expected

    def held(self) -> tuple[int, Mapping[int, int]]:
        with self._lock:
            return len(self._waiting), MappingProxyType(Counter(work.job for work in self._taken.values()))

    def put(self, work: Work) -> None:
        with self._lock:
            self._waiting.append(work)

    def take(self) -> tuple[int, Image.Image] | None:
        with self._lock:
            if not self._waiting:
                return None
            work = self._waiting.popleft()
            self._taken[work.order] = work
            return work.order, work.image

    def give(self, key: int, text: str, /) -> None:
        with self._lock:
            work = self._taken.pop(key, None)
        if work is not None:
            self.results.put(work, text)

    def wanted(self, key: int, /) -> bool:
        return key in self._taken

    def tell(self, phase: Phase, /) -> None:
        self.told.put(phase)

    def dropped(self, jobs: frozenset[int] | None) -> int:
        with self._lock:
            waiting = [work for work in self._waiting if jobs is None or work.job in jobs]
            taken = [key for key, work in self._taken.items() if jobs is None or work.job in jobs]
            self._waiting = deque(work for work in self._waiting if work not in waiting)
            for key in taken:
                del self._taken[key]
        return len(waiting) + len(taken)


def _serve(reader: Reader, pages: _Queue) -> None:
    try:
        reader.read(pages)
    finally:
        pages.results.wake()


@final
class Reading:
    __slots__ = ("_executor", "_out", "_queue", "_reader", "_worker")

    def __init__(self, reader: Reader, outlook: Outlook) -> None:
        self._reader = reader
        self._queue = _Queue(outlook)
        self._out = 0
        self._worker: futures.Future[None] | None = None
        self._executor = futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-reader")

    @property
    def busy(self) -> bool:
        worker = self._worker
        return self._out > 0 or (worker is not None and not worker.done())

    def report(self) -> Report:
        told = self._queue.told
        _, underway = self._queue.held()
        return Report(tuple(told.get_nowait() for _ in range(told.qsize())), underway)

    def has_room(self) -> bool:
        waiting, _ = self._queue.held()
        return waiting < LOOKAHEAD_BATCHES * self._reader.batch

    def add(self, work: Work) -> None:
        self._queue.put(work)
        self._out += 1

    def launch(self) -> bool:
        worker = self._worker
        waiting, _ = self._queue.held()
        if not waiting or (worker is not None and (not worker.done() or worker.exception() is not None)):
            return False
        self._worker = self._executor.submit(_serve, self._reader, self._queue)
        return True

    def landed(self, timeout: float) -> list[tuple[Work, str]] | None:
        worker = self._worker
        found = self._queue.results.done(timeout if worker is not None and not worker.done() else 0)
        if found:
            self._out -= len(found)
            return found
        if worker is not None and worker.done():
            self._settle(worker)
        return None

    def _settle(self, worker: futures.Future[None]) -> None:
        error = worker.exception()
        if isinstance(error, ReaderError):
            self._worker = None
            raise error
        if error is not None:
            self._worker = None
            raise ReaderError(FAILED.format(error)) from error
        _, taken = self._queue.held()
        if taken:
            raise ReaderError(STOPPED_EARLY)

    def drop(self, jobs: frozenset[int] | None) -> None:
        self._out -= self._queue.dropped(jobs)

    def close(self) -> None:
        self._queue.halt.set()
        self._executor.shutdown(wait=False)
