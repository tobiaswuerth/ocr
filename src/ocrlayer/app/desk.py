import itertools
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import final

from ocrlayer.app.discovery import HAS_OUTPUT, has_output
from ocrlayer.app.events import Cancelled, Event, Failed, PageRead, Skipped, Started, Underway, Written
from ocrlayer.app.jobs import Job
from ocrlayer.app.work import Work
from ocrlayer.core.errors import DocumentError
from ocrlayer.core.naming import output_of

MOST_OPEN = 3


@final
class Desk:
    __slots__ = ("_finished", "_jobs", "_note", "_notify", "_numbers", "_told")

    def __init__(
        self,
        notify: Callable[[Event], None],
        note: str,
        finished: Callable[[int, Path], None],
    ) -> None:
        self._notify, self._note, self._finished = notify, note, finished
        self._jobs: dict[int, Job] = {}
        self._told: dict[int, int] = {}
        self._numbers = itertools.count()

    @property
    def rendering(self) -> bool:
        return any(job.waiting for job in self._jobs.values())

    @property
    def wants_file(self) -> bool:
        return len(self._jobs) < MOST_OPEN and not self.rendering

    def open(self, run: int, source: Path) -> None:
        if has_output(source):
            self._notify(Skipped(run, source, HAS_OUTPUT.format(output_of(source).name)))
            self._finished(run, source)
            return
        try:
            job = Job.opened(run, source)
        except DocumentError as error:
            self._notify(Failed(run, source, str(error)))
            self._finished(run, source)
            return
        key = next(self._numbers)
        self._jobs[key] = job
        self._notify(Started(run, source, job.count, job.reading))
        if job.complete:
            self._finish(key)

    def render(self, longest: int, order: int) -> Work:
        key = next(key for key, job in self._jobs.items() if job.waiting)
        index, image = self._jobs[key].render_next(longest)
        return Work(key, index, image, order)

    def landed(self, pages: Iterable[tuple[Work, str]], underway: Mapping[int, int]) -> None:
        for work, text in pages:
            job = self._jobs.get(work.job)
            if job is not None:
                job.texts[work.index] = text
                self._notify(PageRead(job.run, job.source, len(job.texts)))
                if job.complete:
                    self._finish(work.job)
        for key, job in self._jobs.items():
            held = underway.get(key, 0)
            if self._told.get(key, 0) != held:
                self._told[key] = held
                self._notify(Underway(job.run, job.source, held))

    def stop(self, run: int | None, problem: str | None) -> frozenset[int]:
        keys = frozenset(key for key, job in self._jobs.items() if run is None or job.run == run)
        for key in keys:
            self._ended(key, problem, cancelled=problem is None)
        return keys

    def close(self) -> None:
        for key in list(self._jobs):
            self._jobs.pop(key).close()

    def _finish(self, key: int) -> None:
        job = self._jobs[key]
        try:
            output = job.write(self._note)
        except DocumentError as error:
            self._ended(key, str(error))
            return
        self._notify(Written(job.run, job.source, output, time.perf_counter() - job.began))
        self._ended(key, None)

    def _ended(self, key: int, problem: str | None, *, cancelled: bool = False) -> None:
        job = self._jobs.pop(key)
        _ = self._told.pop(key, None)
        job.close()
        if cancelled:
            self._notify(Cancelled(job.run, job.source))
        elif problem is not None:
            self._notify(Failed(job.run, job.source, problem))
        self._finished(job.run, job.source)
