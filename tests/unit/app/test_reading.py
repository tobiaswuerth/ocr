import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import override

import pytest
from PIL import Image

from ocrlayer.app.events import Found, Started
from ocrlayer.app.outlook import Outlook
from ocrlayer.app.ports import Pages
from ocrlayer.app.reading import STOPPED_EARLY, Reading
from ocrlayer.app.work import Work
from ocrlayer.core.errors import ReaderError

WAIT = 5.0
SETTLE_TRIES = 3
BOOK = Path("/shelf/book.pdf")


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
    saw_expected: list[int] = field(default_factory=list[int])
    gives: bool = True

    def read(self, pages: Pages, /) -> None:
        taken = pages.take()
        self.started.set()
        _ = self.proceed.wait(WAIT)
        self.saw_stopped.append(pages.stopped)
        self.saw_expected.append(pages.expected)
        if taken is not None and self.gives:
            pages.give(taken[0], "text")


def started(reader: Held, *orders: int, outlook: Outlook | None = None) -> Reading:
    reading = Reading(reader, outlook or Outlook())
    for order in orders:
        reading.add(work(order))
    assert reading.launch()
    assert reader.started.wait(WAIT)
    return reading


def settled(reading: Reading) -> None:
    for _ in range(SETTLE_TRIES):
        if reading.landed(WAIT) is not None:
            return


def test_a_reader_that_ends_before_giving_back_a_page_it_took_is_an_error() -> None:
    reader = Held(gives=False)
    reading = started(reader, 0)
    reader.proceed.set()
    with pytest.raises(ReaderError, match=STOPPED_EARLY):
        settled(reading)
    reading.drop(None)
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
    reading.drop(None)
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


def test_the_reader_sees_how_many_pages_are_still_expected() -> None:
    outlook = Outlook()
    for event in (Found(1, BOOK), Started(1, BOOK, 9, 7)):
        outlook(event)
    reader = Held()
    reading = started(reader, 0, outlook=outlook)
    reader.proceed.set()
    assert reading.landed(WAIT) == [(work(0), "text")]
    assert reader.saw_expected == [7]


def test_dropping_a_job_takes_its_pages_back_and_leaves_the_rest() -> None:
    reader = Held()
    reading = Reading(reader, Outlook())
    reading.add(work(0))
    reading.add(Work(2, 0, Image.new("RGB", (4, 4)), 1))
    reading.drop(frozenset({1}))
    assert reading.launch()
    assert reader.started.wait(WAIT)
    reader.proceed.set()
    assert reading.landed(WAIT) == [(Work(2, 0, Image.new("RGB", (4, 4)), 1), "text")]


def test_the_reader_is_kept_two_batches_ahead() -> None:
    reading = Reading(Held(batch=2), Outlook())
    added = 0
    while reading.has_room():
        reading.add(work(added))
        added += 1
    assert added == 4


@dataclass(slots=True)
class HeldTwo(Held):
    @override
    def read(self, pages: Pages, /) -> None:
        taken = [pages.take(), pages.take()]
        self.started.set()
        _ = self.proceed.wait(WAIT)
        for each in taken:
            if each is not None:
                pages.give(each[0], "text")


def test_dropping_a_job_while_the_reader_holds_its_page_keeps_the_other_jobs_page() -> None:
    reader = HeldTwo()
    reading = Reading(reader, Outlook())
    reading.add(work(0))
    reading.add(Work(2, 0, Image.new("RGB", (4, 4)), 1))
    assert reading.launch()
    assert reader.started.wait(WAIT)
    reading.drop(frozenset({1}))
    reader.proceed.set()
    assert reading.landed(WAIT) == [(Work(2, 0, Image.new("RGB", (4, 4)), 1), "text")]


def test_the_pages_a_reader_holds_are_counted_by_their_file() -> None:
    reader = HeldTwo()
    reading = Reading(reader, Outlook())
    for each in (work(0), Work(2, 0, Image.new("RGB", (4, 4)), 1), Work(2, 1, Image.new("RGB", (4, 4)), 2)):
        reading.add(each)
    assert reading.launch()
    assert reader.started.wait(WAIT)
    assert dict(reading.report().underway) == {1: 1, 2: 1}
    reader.proceed.set()
    assert reading.landed(WAIT) is not None
    assert dict(reading.report().underway) == {}
