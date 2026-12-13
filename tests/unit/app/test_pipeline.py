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


@dataclass(slots=True)
class HoldingReader:
    model: str = "holding"
    device: str = "fake"
    longest: int = 200
    batch: int = 4
    release: threading.Event = field(default_factory=threading.Event)
    holding: threading.Event = field(default_factory=threading.Event)
    uses: list[str] = field(default_factory=list[str])
    expected: list[int] = field(default_factory=list[int])

    def use(self, device: str, /) -> None:
        self.uses.append(device)

    def read(self, pages: Pages, /) -> None:
        self.expected.append(pages.expected)
        held: list[int] = []
        deadline = time.perf_counter() + PATIENCE_SECONDS
        while not pages.stopped and time.perf_counter() < deadline:
            while (taken := pages.take()) is not None:
                held.append(taken[0])
            self.holding.set()
            if self.release.is_set():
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
def running(reader: HoldingReader, heard: Heard, inbox: Inbox) -> Generator[Pipeline]:
    pipeline = Pipeline(reader, heard, inbox)
    serving = threading.Thread(target=pipeline.run, kwargs={"until_idle": False}, daemon=True)
    serving.start()
    try:
        yield pipeline
    finally:
        pipeline.stop()
        reader.release.set()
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
        reader.release.set()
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
        reader.release.set()
        assert heard.wait_for(lambda events: Finished(1) in events)
        assert heard.wait_for(lambda _: reader.uses == ["cpu"])


def test_the_reader_is_told_how_many_pages_are_expected(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "a.pdf", 40, 40, 40)
    reader, heard, inbox = HoldingReader(), Heard(), Inbox()
    reader.release.set()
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
        reader.release.set()
        assert heard.wait_for(lambda _: reader.uses == ["cpu"])
