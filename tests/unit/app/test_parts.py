from collections.abc import Callable, Iterator
from pathlib import Path

from ocrlayer.app.desk import Desk
from ocrlayer.app.discovery import UNLISTED, Candidate, Problem, discovered
from ocrlayer.app.events import Cancelled, Event, Failed, Finished, Found, Loaded, Loading, Skipped, Submitted
from ocrlayer.app.inbox import Cancel, Inbox, Submit, Use
from ocrlayer.app.intake import QUEUED, Intake
from ocrlayer.app.lazy import LazyReader
from ocrlayer.core.settings import Settings
from tests.fakes import FakeReader
from tests.pdfs import scanned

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
    assert taken == [Submit(1, (BOOK,)), Submit(2, ()), Cancel(1), Use("cpu"), None]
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

    Desk(notify, "note", ended).record(7, 0, "late")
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

    lazy = LazyReader("m", load, notify, Settings(batch=3))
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

    lazy = LazyReader("m", load, heard()[1], Settings())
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

    lazy = LazyReader("m", load, heard()[1], Settings())
    assert lazy.device == "cuda"
    lazy.use("cuda")
    assert lazy.device == "cuda"
    assert loads == [Settings()]
