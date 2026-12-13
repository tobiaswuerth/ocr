import itertools
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from ocrlayer.app.events import Cancelled, Event, Finished, Loading, Started
from ocrlayer.app.inbox import Inbox
from ocrlayer.app.pipeline import Pipeline
from ocrlayer.app.ports import Pages
from tests.support.pdfs import scanned

PATIENCE_SECONDS = 5.0
ANSWER = "![text](100,100,500,120) Held text."
MARK = Loading("mark")
IDLE = 30.0
LATER = 11.0


@dataclass(slots=True)
class HoldingReader:
    model: str = "holding"
    device: str = "fake"
    longest: int = 200
    batch: int = 4
    give_back: threading.Event = field(default_factory=threading.Event)
    holding: threading.Event = field(default_factory=threading.Event)
    uses: list[str] = field(default_factory=list[str])
    expected: list[int] = field(default_factory=list[int])
    releases: int = 0

    def use(self, device: str, /) -> None:
        self.uses.append(device)

    def release(self) -> None:
        self.releases += 1

    def read(self, pages: Pages, /) -> None:
        self.expected.append(pages.expected)
        held: list[int] = []
        deadline = time.perf_counter() + PATIENCE_SECONDS
        while not pages.stopped and time.perf_counter() < deadline:
            while (taken := pages.take()) is not None:
                held.append(taken[0])
            self.holding.set()
            if self.give_back.is_set():
                for key in held:
                    pages.give(key, ANSWER)
                return
            time.sleep(0.005)


@dataclass(slots=True)
class Heard:
    events: list[Event] = field(default_factory=list[Event])
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, event: Event) -> None:
        with self.lock:
            self.events.append(event)

    def wait_for(self, wanted: Callable[[list[Event]], bool]) -> bool:
        deadline = time.perf_counter() + PATIENCE_SECONDS
        while time.perf_counter() < deadline:
            with self.lock:
                if wanted(self.events):
                    return True
            time.sleep(0.005)
        return False


@contextmanager
def running(
    reader: HoldingReader, heard: Heard, inbox: Inbox, clock: Callable[[], float] | None = None
) -> Generator[Pipeline]:
    pipeline = Pipeline(reader, heard, inbox) if clock is None else Pipeline(reader, heard, inbox, IDLE, clock)
    serving = threading.Thread(target=pipeline.run, kwargs={"until_idle": False}, daemon=True)
    serving.start()
    try:
        yield pipeline
    finally:
        pipeline.stop()
        reader.give_back.set()
        serving.join(PATIENCE_SECONDS)
        pipeline.close()


def test_cancelling_one_run_leaves_the_other_runs_open_and_queued_files_alone(tmp_path: Path) -> None:
    first = [scanned(tmp_path / "one" / f"{name}.pdf", 40, 40) for name in ("a", "b")]
    second = [scanned(tmp_path / "two" / f"{name}.pdf", 40, 40) for name in ("c", "d", "e")]
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox):
        _ = inbox.submit([tmp_path / "one"])
        _ = inbox.submit([tmp_path / "two"])
        assert heard.wait_for(lambda events: any(isinstance(each, Started) and each.run == 2 for each in events))
        inbox.cancel(1)
        assert heard.wait_for(lambda events: Finished(1) in events)
        reader.give_back.set()
        assert heard.wait_for(lambda events: Finished(2) in events)
        assert {Cancelled(1, path) for path in first} <= set(heard.events)
        assert sorted(path.name for path in (tmp_path / "one").iterdir()) == ["a.pdf", "b.pdf"]
        assert all(path.with_name(f"{path.stem}_OCR.pdf").is_file() for path in second)
        _ = inbox.submit([tmp_path / "one"])
        assert heard.wait_for(lambda events: Finished(3) in events)
    assert all(path.with_name(f"{path.stem}_OCR.pdf").is_file() for path in first)


def test_a_device_chosen_while_pages_are_out_is_used_once_they_are_back(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40, 40)
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox):
        _ = inbox.submit([tmp_path])
        assert reader.holding.wait(PATIENCE_SECONDS)
        inbox.use("cpu")
        inbox.tell(MARK)
        assert heard.wait_for(lambda events: MARK in events)
        assert reader.uses == []
        reader.give_back.set()
        assert heard.wait_for(lambda events: Finished(1) in events)
        assert heard.wait_for(lambda _: reader.uses == ["cpu"])


def test_the_reader_is_told_how_many_pages_are_expected(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40, 40, 40)
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    reader.give_back.set()
    with running(reader, heard, inbox):
        _ = inbox.submit([tmp_path])
        assert heard.wait_for(lambda events: Finished(1) in events)
    assert reader.expected[0] == 3


def test_a_device_chosen_after_a_cancel_waits_for_the_reader_still_running(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40, 40)
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox):
        _ = inbox.submit([tmp_path])
        assert reader.holding.wait(PATIENCE_SECONDS)
        inbox.cancel(1)
        assert heard.wait_for(lambda events: Finished(1) in events)
        inbox.use("cpu")
        inbox.tell(MARK)
        assert heard.wait_for(lambda events: MARK in events)
        assert reader.uses == []
        reader.give_back.set()
        assert heard.wait_for(lambda _: reader.uses == ["cpu"])


def released(reader: HoldingReader, count: int) -> bool:
    deadline = time.perf_counter() + PATIENCE_SECONDS
    while reader.releases < count and time.perf_counter() < deadline:
        time.sleep(0.005)
    return reader.releases >= count


def test_a_pipeline_idle_for_its_idle_time_lets_its_model_go_once_and_never_while_pages_are_out(
    tmp_path: Path,
) -> None:
    _ = scanned(tmp_path / "a.pdf", 40)
    _ = scanned(tmp_path / "b.pdf", 40)
    ticks = itertools.count(step=LATER)
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox, lambda: float(next(ticks))):
        _ = inbox.submit([tmp_path / "a.pdf"])
        assert reader.holding.wait(PATIENCE_SECONDS)
        for _ in range(3):
            inbox.tell(MARK)
            assert heard.wait_for(lambda events: MARK in events)
            heard.events.clear()
        out = reader.releases
        reader.give_back.set()
        assert heard.wait_for(lambda events: Finished(1) in events)
        assert released(reader, out + 1)
        for _ in range(3):
            inbox.tell(MARK)
            assert heard.wait_for(lambda events: MARK in events)
            heard.events.clear()
        assert reader.releases == out + 1
        _ = inbox.submit([tmp_path / "b.pdf"])
        assert heard.wait_for(lambda events: Finished(2) in events)
        assert released(reader, out + 2)
    assert out <= 1


@dataclass(slots=True)
class Ticking:
    step: float
    read: list[float] = field(default_factory=list[float])

    def __call__(self) -> float:
        self.read.append(len(self.read) * self.step)
        return self.read[-1]


def test_the_model_goes_as_soon_as_the_idle_time_has_passed() -> None:
    clock, reader, heard, inbox = Ticking(15.0), HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox, clock):
        assert released(reader, 1)
        inbox.tell(MARK)
        assert heard.wait_for(lambda events: MARK in events)
    assert clock.read == [0.0, 15.0, 30.0]


def test_a_pipeline_without_an_idle_time_keeps_its_model() -> None:
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox):
        for _ in range(3):
            inbox.tell(MARK)
            assert heard.wait_for(lambda events: MARK in events)
            heard.events.clear()
    assert reader.releases == 0


def test_the_model_stays_while_pages_are_out_however_long_they_take(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40)
    clock, reader, heard, inbox = Ticking(15.0), HoldingReader(), Heard(), Inbox()
    with running(reader, heard, inbox, clock):
        _ = inbox.submit([tmp_path])
        assert reader.holding.wait(PATIENCE_SECONDS)
        held = len(clock.read)
        for _ in range(5):
            inbox.tell(MARK)
            assert heard.wait_for(lambda events: MARK in events)
            heard.events.clear()
        assert (reader.releases, len(clock.read)) == (0, held)
