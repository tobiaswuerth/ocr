from pathlib import Path

import pytest

from tools import check_shape
from tools.findings import files, read


def test_files_are_those_under_the_roots_but_caches(tmp_path: Path) -> None:
    (tmp_path / "src" / "__pycache__").mkdir(parents=True)
    _ = (tmp_path / "src" / "kept.py").write_bytes(b"x = 1\n")
    _ = (tmp_path / "src" / "__pycache__" / "cached.py").write_bytes(b"y = 2\n")
    _ = (tmp_path / "src" / "notes.md").write_bytes(b"# notes\n")
    _ = (tmp_path / "noxfile.py").write_bytes(b"z = 3\n")
    _ = (tmp_path / "elsewhere.py").write_bytes(b"w = 4\n")
    assert files(("src", "noxfile.py"), (".py",), tmp_path) == ["noxfile.py", "src/kept.py"]
    assert read("src/kept.py", tmp_path) == "x = 1\n"


def test_roots_without_a_file_are_an_error(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    with pytest.raises(FileNotFoundError, match=r"there is no \.py file under src"):
        _ = files(("src",), (".py",), tmp_path)


def test_the_checks_read_the_repository_from_any_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert check_shape.main([]) == 0
