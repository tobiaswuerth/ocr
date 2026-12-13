import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ocrlayer.app.ports import Closable, Pages
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import Devices, Settings
from ocrlayer.inference.reader import MODEL
from ocrlayer.interfaces.ui.app import ICON, PAGE, Gui, Model, Process, main
from ocrlayer.interfaces.ui.board import UNLOADED
from tests.support.fakes import FakeReader
from tests.support.pdfs import scanned
from tests.support.ui import FakeSurface, dropping

PATIENCE_SECONDS = 20.0
ANSWER = "![text](100,100,500,120) Read from the dashboard."


def two_devices() -> Devices:
    return Devices(("cuda", "cpu"))


def parts(load: Callable[[Settings], Closable]) -> Callable[[], Model]:
    return lambda: Model(MODEL, 200, load, two_devices())


@dataclass(slots=True)
class FakeGui:
    act: Callable[[FakeSurface], None]
    surface: FakeSurface = field(default_factory=FakeSurface)
    pages: list[str] = field(default_factory=list[str])

    def window(self, title: str, page: str) -> object:
        assert title == "OCR"
        self.pages.append(page)
        return self.surface

    def start(self, work: Callable[[], None]) -> object:
        working = threading.Thread(target=work, daemon=True)
        working.start()
        assert bound(self.surface)
        self.act(self.surface)
        return None

    def gui(self) -> Gui:
        return Gui(self.window, self.start)


@dataclass(slots=True)
class FakeProcess:
    quits: list[int] = field(default_factory=list[int])
    hard_interrupts: int = 0

    def quit(self, code: int) -> None:
        self.quits.append(code)

    def kill_on_interrupt(self) -> object:
        self.hard_interrupts += 1
        return None

    def process(self) -> Process:
        return Process(self.quit, self.kill_on_interrupt)


def pipeline_ended() -> bool:
    deadline = time.perf_counter() + PATIENCE_SECONDS
    while any(each.name == "ocrlayer-pipeline" for each in threading.enumerate()):
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.01)
    return True


def bound(surface: FakeSurface) -> bool:
    deadline = time.perf_counter() + PATIENCE_SECONDS
    while "drop" not in surface.dom.document.handlers:
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.01)
    return True


def offered(surface: FakeSurface, text: str) -> bool:
    deadline = time.perf_counter() + PATIENCE_SECONDS
    while time.perf_counter() < deadline:
        if any(text in script for script in surface.scripts):
            return True
        time.sleep(0.05)
    return False


def shown(surface: FakeSurface, text: str) -> bool:
    deadline = time.perf_counter() + PATIENCE_SECONDS
    while time.perf_counter() < deadline:
        if surface.scripts and text in surface.scripts[-1]:
            return True
        time.sleep(0.05)
    return False


def test_a_dropped_folder_is_read_and_shown_done(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "notes" / "week1.pdf", 40)
    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(tmp_path / "notes"))
        seen.append(shown(surface, "→ week1_OCR.pdf"))
        seen.append(f"{MODEL} on fake" in surface.scripts[-1])
        surface.dom.document.fire("drop", dropping(tmp_path / "notes"))
        seen.append(shown(surface, "has an OCR output already"))

    gui, process = FakeGui(act), FakeProcess()
    assert main(gui.gui(), process.process(), parts(lambda _: FakeReader({40: ANSWER}))) == 0
    assert (process.quits, process.hard_interrupts) == ([0], 1)
    assert pipeline_ended()
    assert seen == [True, True, True]
    assert (tmp_path / "notes" / "week1_OCR.pdf").exists()
    assert gui.pages == [str(PAGE)]
    assert PAGE.exists()
    assert ICON.exists()
    assert all((PAGE.parent / name).exists() for name in ("style.css", "runs.css"))


def test_a_model_that_cannot_load_is_shown_and_the_next_drop_tries_again(tmp_path: Path) -> None:
    for name in ("a", "b", "c", "d"):
        _ = scanned(tmp_path / f"{name}.pdf", 40)
    loads: list[Settings] = []

    def load(settings: Settings) -> Closable:
        loads.append(settings)
        if len(loads) == 1:
            message = "PyTorch sees no CUDA GPU"
            raise ReaderError(message)
        return FakeReader({40: ANSWER})

    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(tmp_path))
        seen.append(shown(surface, "Error: PyTorch sees no CUDA GPU"))
        seen.append(surface.scripts[-1].count("was not read: PyTorch sees no CUDA GPU") == 4)
        surface.dom.document.fire("drop", dropping(tmp_path))
        seen.append(shown(surface, "→ d_OCR.pdf"))

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(load)) == 0
    assert seen == [True, True, True]
    assert len(loads) == 2


@dataclass(slots=True)
class HoldingReader:
    model: str = "holding"
    device: str = "fake"
    longest: int = 200
    batch: int = 4

    def read(self, pages: Pages, /) -> None:
        held: list[int] = []
        deadline = time.perf_counter() + PATIENCE_SECONDS
        while time.perf_counter() < deadline and not pages.stopped:
            while (taken := pages.take()) is not None:
                held.append(taken[0])
            held = [key for key in held if pages.wanted(key)]
            if not held:
                return
            time.sleep(0.01)

    def close(self) -> None:
        pass


def test_a_cancelled_run_stops_reading_and_leaves_its_files_as_they_were(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "slow" / "a.pdf", 40)
    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(tmp_path / "slow"))
        seen.append(shown(surface, ">reading<"))
        seen.append(shown(surface, "1 being read"))
        surface.dom.elements["#runs"].fire("click", {"target": {"attributes": {"data-cancel": "1"}}})
        seen.append(shown(surface, ">cancelled<"))
        seen.append('data-cancel="1"' not in surface.scripts[-1])

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(lambda _: HoldingReader())) == 0
    assert seen == [True, True, True, True]
    assert sorted(each.name for each in (tmp_path / "slow").iterdir()) == ["a.pdf"]


def test_the_chosen_device_is_where_the_model_loads(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    loads: list[Settings] = []

    def load(settings: Settings) -> Closable:
        loads.append(settings)
        return FakeReader({40: ANSWER}, device=settings.device)

    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        seen.append(offered(surface, '<option value="cuda" selected>'))
        surface.dom.elements["#device"].fire("change", {"target": {"value": "cpu"}})
        surface.dom.document.fire("drop", dropping(source))
        seen.append(shown(surface, "→ a_OCR.pdf"))
        seen.append("on cpu" in surface.scripts[-1])

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(load)) == 0
    assert seen == [True, True, True]
    assert loads == [Settings(device="cpu")]


def test_a_run_cancelled_while_the_model_loads_ends_at_once(tmp_path: Path) -> None:
    _ = scanned(tmp_path / "early" / "a.pdf", 40)
    loading, release = threading.Event(), threading.Event()
    seen: list[bool] = []

    def load(_: Settings) -> Closable:
        loading.set()
        return FakeReader({40: ANSWER} if release.wait(PATIENCE_SECONDS) else {})

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(tmp_path / "early"))
        seen.append(loading.wait(PATIENCE_SECONDS))
        surface.dom.elements["#runs"].fire("click", {"target": {"attributes": {"data-cancel": "1"}}})
        seen.append(shown(surface, ">cancelled<"))
        release.set()

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(load)) == 0
    assert seen == [True, True]
    assert sorted(each.name for each in (tmp_path / "early").iterdir()) == ["a.pdf"]


@dataclass(slots=True)
class BrokenBatch:
    model: str = "broken"
    device: str = "fake"
    longest: int = 200
    asked: list[int] = field(default_factory=list[int])

    @property
    def batch(self) -> int:
        self.asked.append(1)
        if len(self.asked) > 1:
            message = "the batch size broke"
            raise RuntimeError(message)
        return 1

    def read(self, pages: Pages, /) -> None:
        while (taken := pages.take()) is not None:
            pages.give(taken[0], ANSWER)

    def close(self) -> None:
        pass


def test_an_unexpected_error_in_the_pipeline_is_shown(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40, 40, 40)
    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(source))
        seen.append(shown(surface, "Error: the batch size broke"))

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(lambda _: BrokenBatch())) == 0
    assert seen == [True]


def test_the_window_takes_files_while_the_model_s_libraries_still_load(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    imported = threading.Event()
    seen: list[bool] = []

    def model() -> Model:
        _ = imported.wait(PATIENCE_SECONDS)
        return Model(MODEL, 200, lambda _: FakeReader({40: ANSWER}), two_devices())

    def act(surface: FakeSurface) -> None:
        seen.append(surface.scripts == [])
        surface.dom.document.fire("drop", dropping(source))
        imported.set()
        seen.append(shown(surface, "→ a_OCR.pdf"))

    assert main(FakeGui(act).gui(), FakeProcess().process(), model) == 0
    assert seen == [True, True]


def test_libraries_that_cannot_be_imported_are_named_in_the_window() -> None:
    seen: list[bool] = []

    def model() -> Model:
        message = "No module named 'torch'"
        raise ImportError(message)

    def act(surface: FakeSurface) -> None:
        seen.append(shown(surface, "Error: No module named 'torch' (reinstall ocr-layers)"))

    assert main(FakeGui(act).gui(), FakeProcess().process(), model) == 0
    assert seen == [True]


def test_an_idle_dashboard_lets_its_model_go_and_loads_it_again_for_the_next_file(tmp_path: Path) -> None:
    first, second = scanned(tmp_path / "a.pdf", 40), scanned(tmp_path / "b.pdf", 40)
    readers: list[FakeReader] = []
    ticks = itertools.count(step=11.0)

    def load(_: Settings) -> FakeReader:
        readers.append(FakeReader({40: ANSWER}))
        return readers[-1]

    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(first))
        seen.append(shown(surface, "→ a_OCR.pdf"))
        seen.append(shown(surface, UNLOADED))
        surface.dom.document.fire("drop", dropping(second))
        seen.append(shown(surface, "→ b_OCR.pdf"))

    assert main(FakeGui(act).gui(), FakeProcess().process(), parts(load), lambda: float(next(ticks))) == 0
    assert seen == [True, True, True]
    assert [reader.closed for reader in readers][:1] == [True]
    assert len(readers) == 2
