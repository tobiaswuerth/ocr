import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ocrlayer.app.ports import Reader
from ocrlayer.core.errors import ReaderError
from ocrlayer.core.settings import Settings
from ocrlayer.interfaces.ui.app import PAGE, Gui, main
from tests.fakes import FakeReader
from tests.pdfs import scanned
from tests.ui import FakeSurface, dropping

PATIENCE_SECONDS = 20.0
ANSWER = "![text](100,100,500,120) Read from the dashboard."


@dataclass(slots=True)
class FakeGui:
    act: Callable[[FakeSurface], None]
    surface: FakeSurface = field(default_factory=FakeSurface)
    pages: list[str] = field(default_factory=list[str])

    def window(self, title: str, page: str) -> object:
        assert title == "ocr-layers"
        self.pages.append(page)
        return self.surface

    def start(self, work: Callable[[], None]) -> object:
        working = threading.Thread(target=work, daemon=True)
        working.start()
        self.act(self.surface)
        return None

    def gui(self) -> Gui:
        return Gui(self.window, self.start)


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
        surface.dom.document.fire("drop", dropping(tmp_path / "notes"))
        seen.append(shown(surface, "has an OCR output already"))

    gui = FakeGui(act)
    assert main(gui.gui(), lambda _: FakeReader({40: ANSWER})) == 0
    assert seen == [True, True]
    assert (tmp_path / "notes" / "week1_OCR.pdf").exists()
    assert gui.pages == [str(PAGE)]
    assert PAGE.exists()
    assert (PAGE.parent / "style.css").exists()


def test_a_model_that_cannot_load_is_shown_and_the_next_drop_tries_again(tmp_path: Path) -> None:
    source = scanned(tmp_path / "a.pdf", 40)
    loads: list[Settings] = []

    def load(settings: Settings) -> Reader:
        loads.append(settings)
        if len(loads) == 1:
            message = "PyTorch sees no CUDA GPU"
            raise ReaderError(message)
        return FakeReader({40: ANSWER})

    seen: list[bool] = []

    def act(surface: FakeSurface) -> None:
        surface.dom.document.fire("drop", dropping(source))
        seen.append(shown(surface, "Error: PyTorch sees no CUDA GPU"))
        seen.append("was not read: PyTorch sees no CUDA GPU" in surface.scripts[-1])
        surface.dom.document.fire("drop", dropping(source))
        seen.append(shown(surface, "→ a_OCR.pdf"))

    assert main(FakeGui(act).gui(), load) == 0
    assert seen == [True, True, True]
    assert len(loads) == 2
