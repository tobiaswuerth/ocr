import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from tools.check_package import SOURCES_HOLD, WHEEL_HOLDS, main, sources_problems, wheel_problems


def test_a_wheel_holding_what_runs_and_nothing_else_passes() -> None:
    assert wheel_problems([*WHEEL_HOLDS, "ocrlayer/__init__.py"]) == []


def test_a_wheel_missing_a_file_or_holding_tests_is_named() -> None:
    assert wheel_problems([*WHEEL_HOLDS[1:], "tests/fakes.py"]) == [
        f"the wheel lacks {WHEEL_HOLDS[0]}",
        "the wheel holds tests/fakes.py",
    ]


def test_the_sources_must_hold_the_tests_and_the_font() -> None:
    assert sources_problems([f"ocr_layers-1.0/{name}" for name in SOURCES_HOLD]) == []
    assert sources_problems([f"ocr_layers-1.0/{name}" for name in SOURCES_HOLD[1:]]) == [
        f"the sources lack {SOURCES_HOLD[0]}"
    ]


def _built(folder: Path, wheel: list[str], sources: list[str]) -> Path:
    with zipfile.ZipFile(folder / "ocr_layers-1.0-py3-none-any.whl", "w") as made:
        for name in wheel:
            made.writestr(name, "x")
    with tarfile.open(folder / "ocr_layers-1.0.tar.gz", "w:gz") as made:
        for name in sources:
            data = b"x"
            entry = tarfile.TarInfo(f"ocr_layers-1.0/{name}")
            entry.size = len(data)
            made.addfile(entry, io.BytesIO(data))
    return folder


def test_the_tool_checks_both_files_of_a_build(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(_built(tmp_path, list(WHEEL_HOLDS), list(SOURCES_HOLD)))]) == 0
    assert capsys.readouterr().err == ""


def test_the_tool_names_what_a_build_lacks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(_built(tmp_path, list(WHEEL_HOLDS[1:]), list(SOURCES_HOLD)))]) == 1
    assert capsys.readouterr().err == f"error  the wheel lacks {WHEEL_HOLDS[0]}\n"


def test_the_tool_wants_one_folder(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err
