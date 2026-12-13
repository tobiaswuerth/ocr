import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from ocrlayer.app.desk import Desk
from ocrlayer.app.discovery import MISSING, UNLISTED, Candidate, Problem, discovered
from ocrlayer.app.events import (
    Cancelled,
    Event,
    Failed,
    Finished,
    Found,
    Loaded,
    Loading,
    Skipped,
    Submitted,
    Underway,
)
from ocrlayer.app.inbox import Cancel, Inbox, Submit, Tell, Use
from ocrlayer.app.intake import QUEUED, Intake
from ocrlayer.app.lazy import LazyReader
from ocrlayer.app.ports import Pages
from ocrlayer.app.work import Work
from ocrlayer.core.settings import Settings
from tests.support.fakes import FakeReader, ListPages
from tests.support.pdfs import scanned

BOOK = Path("/shelf/book.pdf")


def heard() -> tuple[list[Event], Callable[[Event], None]]:
    events: list[Event] = []
    return events, events.append


def test_a_file_queued_already_is_skipped_by_the_next_run(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (source,))
    intake.add(2, (source,))
    assert Skipped(2, source, QUEUED) in events
    assert Finished(2) in events
    assert Finished(1) not in events


def test_dropping_the_queue_fails_every_file_and_ends_the_run(tmp_path: Path) -> None:
    first, second = scanned(tmp_path / "a.pdf", 40), scanned(tmp_path / "b.pdf", 40)
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (tmp_path,))
    intake.drop(None, "was not read: no GPU")
    assert not intake.pending
    assert events[-3:] == [
        Failed(1, first, "was not read: no GPU"),
        Failed(1, second, "was not read: no GPU"),
        Finished(1),
    ]


def test_cancelling_a_run_drops_its_queued_files_alone(tmp_path: Path) -> None:
    first, second = scanned(tmp_path / "a" / "a.pdf", 40), scanned(tmp_path / "b" / "b.pdf", 40)
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (first.parent,))
    intake.add(2, (second.parent,))
    intake.drop(1, None)
    assert events[-2:] == [Cancelled(1, first), Finished(1)]
    assert intake.next_file() == (2, second)
    assert not intake.pending


def test_commands_come_out_in_order_and_runs_count_up() -> None:
    inbox = Inbox()
    assert (inbox.submit([BOOK]), inbox.submit([])) == (1, 2)
    inbox.cancel(1)
    inbox.use("cpu")
    taken = [inbox.take(0) for _ in range(5)]
    inbox.tell(Loading("m"))
    taken.append(inbox.take(0))
    assert taken == [Submit(1, (BOOK,)), Submit(2, ()), Cancel(1), Use("cpu"), None, Tell(Loading("m"))]
    assert inbox.take(0.01) is None


def test_an_output_that_appeared_after_discovery_skips_the_file(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    _ = scanned(tmp_path / "a_OCR.pdf", 40)
    events, notify = heard()
    finished: list[Path] = []

    def ended(_: int, path: Path) -> None:
        finished.append(path)

    Desk(notify, "note", ended).open(1, source)
    assert events == [Skipped(1, source, "has an OCR output already (a_OCR.pdf)")]
    assert finished == [source]


def test_a_result_for_a_file_no_longer_open_is_ignored() -> None:
    events, notify = heard()

    def ended(*_: object) -> None:
        pass

    Desk(notify, "note", ended).landed([(Work(7, 0, Image.new("RGB", (4, 4)), 0), "late")], {7: 1})
    assert events == []


def test_a_folder_that_cannot_be_listed_is_named(tmp_path: Path) -> None:
    def walk(folder: Path, onerror: Callable[[OSError], None]) -> Iterator[tuple[str, list[str], list[str]]]:
        yield str(folder), [], []
        onerror(PermissionError(13, "Permission denied", str(folder / "locked")))

    assert list(discovered([tmp_path], walk)) == [
        Problem(tmp_path, UNLISTED.format(PermissionError(13, "Permission denied", str(tmp_path / "locked"))))
    ]


def test_discovery_finds_pdfs_in_sorted_order(tmp_path: Path) -> None:
    for name in ("b.pdf", "a.pdf", "c.PDF"):
        _ = scanned(tmp_path / name, 40)
    assert [found.path.name for found in discovered([tmp_path]) if isinstance(found, Candidate)] == [
        "a.pdf",
        "b.pdf",
        "c.PDF",
    ]


def test_a_lazy_reader_loads_once_on_first_use_and_says_so() -> None:
    events, notify = heard()
    loads: list[Settings] = []

    def load(settings: Settings) -> FakeReader:
        loads.append(settings)
        return FakeReader({}, batch=3)

    lazy = LazyReader("m", 200, load, notify, Settings(batch=3))
    assert lazy.model == "m"
    assert loads == []
    assert (lazy.device, lazy.batch, lazy.longest) == ("fake", 3, 200)
    assert loads == [Settings(batch=3)]
    assert events[0] == Loading("m")
    assert isinstance(events[1], Loaded)
    assert (events[1].device, events[1].batch) == ("fake", 3)


def test_a_run_reports_its_submission_first(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (source,))
    assert events[:2] == [Submitted(1, (source,)), Found(1, source)]


def test_a_lazy_reader_told_another_device_loads_there_next_time() -> None:
    loads: list[Settings] = []

    def load(settings: Settings) -> FakeReader:
        loads.append(settings)
        return FakeReader({}, device=settings.device)

    lazy = LazyReader("m", 200, load, heard()[1], Settings())
    lazy.use("auto")
    assert lazy.device == "auto"
    lazy.use("auto")
    lazy.use("cpu")
    assert lazy.device == "cpu"
    assert loads == [Settings(), Settings(device="cpu")]


def test_a_lazy_reader_keeps_its_model_when_told_the_device_it_runs_on() -> None:
    loads: list[Settings] = []

    def load(settings: Settings) -> FakeReader:
        loads.append(settings)
        return FakeReader({}, device="cuda")

    lazy = LazyReader("m", 200, load, heard()[1], Settings())
    assert lazy.device == "cuda"
    lazy.use("cuda")
    assert lazy.device == "cuda"
    assert loads == [Settings()]


def test_a_lazy_reader_reads_a_page_at_a_time_until_its_model_has_loaded() -> None:
    lazy = LazyReader("m", 200, lambda _: FakeReader({}, batch=6), heard()[1], Settings())
    assert (lazy.batch, lazy.longest) == (1, 200)
    assert lazy.device == "fake"
    assert lazy.batch == 6


def test_a_device_chosen_while_the_model_loads_drops_the_model_loaded_for_the_old_one() -> None:
    loads: list[Settings] = []
    loading, release = threading.Event(), threading.Event()

    def load(settings: Settings) -> FakeReader:
        loads.append(settings)
        if len(loads) == 1:
            loading.set()
            _ = release.wait(5.0)
        return FakeReader({}, device=settings.device)

    lazy = LazyReader("m", 200, load, heard()[1], Settings())
    reading = threading.Thread(target=lazy.read, args=(ListPages([]),))
    reading.start()
    assert loading.wait(5.0)
    lazy.use("cpu")
    release.set()
    reading.join(5.0)
    assert lazy.device == "cpu"
    assert loads == [Settings(), Settings(device="cpu")]


def test_a_path_that_is_missing_fails_in_its_own_run(tmp_path: Path) -> None:
    events, notify = heard()
    Intake(notify).add(4, (tmp_path / "gone.pdf",))
    assert Failed(4, tmp_path / "gone.pdf", MISSING) in events


def test_a_file_of_a_cancelled_run_can_be_queued_again(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (source,))
    intake.drop(1, None)
    intake.add(2, (source,))
    assert Found(2, source) in events
    assert intake.next_file() == (2, source)


@dataclass(slots=True, weakref_slot=True)
class Cyclic:
    reader: FakeReader = field(default_factory=lambda: FakeReader({}, device="cuda"))
    me: list[object] = field(default_factory=list[object])
    model: str = "cyclic"
    longest: int = 200
    batch: int = 1

    @property
    def device(self) -> str:
        return self.reader.device

    def read(self, pages: Pages, /) -> None:
        self.reader.read(pages)


def test_a_model_dropped_for_another_device_is_freed_at_once() -> None:
    held: list[weakref.ref[Cyclic]] = []

    def load(_: Settings) -> Cyclic:
        made = Cyclic()
        made.me.append(made)
        held.append(weakref.ref(made))
        return made

    lazy = LazyReader("m", 200, load, heard()[1], Settings())
    assert lazy.device == "cuda"
    lazy.use("cpu")
    assert held[0]() is None


def test_a_file_queued_under_another_spelling_is_skipped_by_the_next_run(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    (tmp_path / "sub").mkdir()
    other = tmp_path / "sub" / ".." / "a.pdf"
    events, notify = heard()
    intake = Intake(notify)
    intake.add(1, (source,))
    intake.add(2, (other,))
    assert Skipped(2, other.absolute(), QUEUED) in events
    intake.finish(1, source)
    intake.add(3, (other,))
    assert Found(3, other.absolute()) in events


def test_the_desk_tells_how_many_pages_of_a_file_the_reader_holds_when_it_changes(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40, 40, 40)
    events, notify = heard()
    desk = Desk(notify, "note", lambda _, __: None)
    desk.open(1, source)
    first = desk.render(200, 0)
    desk.landed([], {first.job: 2})
    desk.landed([], {first.job: 2})
    desk.landed([(first, "text")], {first.job: 1})
    assert [each for each in events if isinstance(each, Underway)] == [Underway(1, source, 2), Underway(1, source, 1)]
