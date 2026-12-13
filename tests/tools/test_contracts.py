import logging
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from importlinter.cli import lint_imports

from tools.findings import ROOT

PACKAGE = "ocrlayer"
LOUD = ("importlinter", "grimp", "_rustgrimp")


@pytest.fixture(autouse=True)
def _loggers_as_they_were() -> Iterator[None]:
    """import-linter configures logging for the whole process and disables the loggers that exist."""
    known = {name: (logger.disabled, logger.level, logger.handlers[:]) for name, logger in _loggers().items()}
    yield
    for name, logger in _loggers().items():
        logger.disabled, logger.level, logger.handlers = known.get(name, (False, logging.NOTSET, []))


def _loggers() -> dict[str, logging.Logger]:
    found = {
        name: logger for name, logger in logging.Logger.manager.loggerDict.items() if isinstance(logger, logging.Logger)
    }
    return {**found, **{name: logging.getLogger(name) for name in LOUD}}


def lint(top: Path, additions: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> int:
    """Runs import-linter with the repository's own contracts on a copy of the package that holds `additions`."""
    _ = shutil.copy(ROOT / "pyproject.toml", top)
    _ = shutil.copytree(ROOT / "src", top / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for name, text in additions.items():
        with (top / "src" / PACKAGE / name).open("a", encoding="utf-8") as file:
            _ = file.write(text)
    for loaded in [each for each in sys.modules if each == PACKAGE or each.startswith(f"{PACKAGE}.")]:
        monkeypatch.delitem(sys.modules, loaded)
    monkeypatch.setattr(sys, "path", [str(top / "src"), *sys.path])
    monkeypatch.chdir(top)
    return lint_imports(no_cache=True, no_logo=True)


def test_the_package_as_it_is_keeps_every_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert lint(tmp_path, {}, monkeypatch) == 0


@pytest.mark.parametrize(
    "added, breach",
    [
        ({"pdf/render.py": "import pypdfium2\n"}, "ocrlayer.pdf.render -> pypdfium2"),
        ({"pdf/__init__.py": "import pikepdf\n"}, "ocrlayer.pdf -> pikepdf"),
        ({"pdf/content.py": "import pikepdf.models\n"}, "ocrlayer.pdf.content -> pikepdf"),
        ({"pdf/pages.py": "import pikepdf\n"}, "ocrlayer.pdf.pages -> pikepdf"),
        ({"pdf/draft.py": "import pypdfium2\n"}, "ocrlayer.pdf.draft -> pypdfium2"),
        ({"app/render.py": "import torch\n"}, "ocrlayer.app.render -> torch"),
        ({"core/blocks.py": "from transformers import AutoModel\n"}, "ocrlayer.core.blocks -> transformers"),
        (
            {"interfaces/ui/extra.py": "from webview.dom import DOMEventHandler\n"},
            "ocrlayer.interfaces.ui.extra -> webview",
        ),
        ({"interfaces/ui/__init__.py": "import webview\n"}, "ocrlayer.interfaces.ui -> webview"),
        ({"interfaces/cli.py": "import webview\n"}, "ocrlayer.interfaces.cli -> webview"),
    ],
)
def test_a_library_is_refused_to_every_module_that_does_not_own_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    added: dict[str, str],
    breach: str,
) -> None:
    assert lint(tmp_path, added, monkeypatch) == 1
    assert breach in capsys.readouterr().out


def test_a_module_added_below_an_owner_package_may_use_its_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert lint(tmp_path, {"inference/more.py": "import torch\nfrom transformers import AutoModel\n"}, monkeypatch) == 0
