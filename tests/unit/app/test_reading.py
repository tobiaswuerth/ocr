import threading
from dataclasses import dataclass, field

import pytest
from PIL import Image

from ocrlayer.app.ports import Pages
from ocrlayer.app.reading import STOPPED_EARLY, Reading
from ocrlayer.app.work import Work
from ocrlayer.core.errors import ReaderError

WAIT = 5.0


def work(order: int) -> Work:
    return Work(1, order, Image.new("RGB", (4, 4)), order)


@dataclass(slots=True)
class Held:
    model: str = "held"
    device: str = "fake"
    longest: int = 200
    batch: int = 1
    started: threading.Event = field(default_factory=threading.Event)
    proceed: threading.Event = field(default_factory=threading.Event)
    saw_stopped: list[bool] = field(default_factory=list[bool])
    gives: bool = True

    def read(self, pages: Pages, /) -> None:
        taken = pages.take()
        self.started.set()
        _ = self.proceed.wait(WAIT)
        self.saw_stopped.append(pages.stopped)
        if taken is not None and self.gives:
            pages.give(taken[0], "text")


def started(reader: Held, *orders: int) -> Reading:
    reading = Reading(reader)
    for order in orders:
        reading.add(work(order))
    assert reading.launch()
    assert reader.started.wait(WAIT)
    return reading


def settled(reading: Reading) -> None:
    while reading.landed(WAIT) is None:
        pass


def test_a_reader_that_ends_before_giving_back_a_page_it_took_is_an_error() -> None:
    reader = Held(gives=False)
    reading = started(reader, 0)
    reader.proceed.set()
    with pytest.raises(ReaderError, match=STOPPED_EARLY):
        settled(reading)
    reading.clear()
    assert not reading.busy
    assert reading.landed(0) is None


def test_closing_tells_a_running_reader_to_stop() -> None:
    reader = Held()
    reading = started(reader, 0)
    reading.close()
    reader.proceed.set()
    assert reading.landed(WAIT) == [(work(0), "text")]
    assert reader.saw_stopped == [True]


def test_a_page_dropped_while_its_reader_runs_is_not_reported() -> None:
    reader = Held()
    reading = started(reader, 0, 1)
    reading.clear()
    reader.proceed.set()
    assert reading.landed(WAIT) is None
    assert not reading.busy


def test_one_reader_runs_at_a_time() -> None:
    reader = Held()
    reading = started(reader, 0, 1)
    assert not reading.launch()
    reader.proceed.set()
    assert reading.landed(WAIT) == [(work(0), "text")]
    assert reading.busy
