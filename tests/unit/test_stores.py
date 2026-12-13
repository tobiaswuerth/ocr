import os
import tempfile
from pathlib import Path

import pytest

from tests.support.stores import GUARD, REAL_HOME, StoreTouchedError


def test_tests_run_in_a_home_of_their_own() -> None:
    assert Path.home() != REAL_HOME
    assert Path.home().is_relative_to(tempfile.gettempdir())


def test_a_pdf_outside_the_temporary_folders_cannot_be_opened() -> None:
    outside = REAL_HOME / "Documents" / "statement.pdf"
    with pytest.raises(StoreTouchedError):
        _ = outside.open("rb")
    assert GUARD.taken() == [f"open {outside}"]


def test_a_folder_of_the_real_home_cannot_be_listed() -> None:
    letters = REAL_HOME / "Private letters"
    with pytest.raises(StoreTouchedError):
        _ = list(letters.iterdir())
    with pytest.raises(StoreTouchedError):
        _ = next(os.walk(letters))
    assert len(GUARD.taken()) == 2


def test_the_folders_above_the_known_ones_may_be_listed_by_name() -> None:
    _ = [each.name for each in REAL_HOME.iterdir()]
    assert GUARD.taken() == []


def test_pdfs_and_folders_of_a_test_are_its_own(tmp_path: Path) -> None:
    _ = (tmp_path / "a.pdf").write_bytes(b"%PDF-1.7")
    assert [each.name for each in tmp_path.iterdir()] == ["a.pdf"]
    assert GUARD.taken() == []
