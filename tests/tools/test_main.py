import ast
import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

from tools.__main__ import CHECKS, main
from tools.findings import Finding, report


def test_each_check_is_run_by_its_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["shape"]) == 0
    assert main(["font"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", [[], ["nothing"]])
def test_an_unknown_check_shows_the_choices(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(argv) == 2
    assert " | ".join(CHECKS) in capsys.readouterr().err


def test_findings_are_listed_with_what_to_do(capsys: pytest.CaptureFixture[str]) -> None:
    assert report([Finding("a.py", 3, "too long")], "Split it.") == 1
    assert capsys.readouterr().out == "a.py:3: too long\n\n1 found. Split it.\n"
    assert report([], "Split it.") == 0
    assert capsys.readouterr().out == ""


def test_the_package_runs_as_a_script(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["tools", "font"])
    with pytest.raises(SystemExit) as ended:
        _ = runpy.run_path(str(Path(main.__code__.co_filename)), run_name="__main__")
    assert ended.value.code == 0


RELEASE_PATH = ("tools.__main__", "tools.release", "tools.check_package", "tools.findings")


def test_the_checks_a_release_runs_need_nothing_but_the_standard_library() -> None:
    for module in RELEASE_PATH:
        found = importlib.util.find_spec(module)
        assert found is not None
        assert found.origin is not None
        tree = ast.parse(Path(found.origin).read_text(encoding="utf-8"))
        imported = [alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names]
        imported += [
            f"{node.module}.{alias.name}" if node.module == "tools" else node.module or ""
            for node in tree.body
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        ]
        outside = [name for name in imported if name.split(".")[0] not in sys.stdlib_module_names]
        assert all(name in RELEASE_PATH for name in outside), (module, outside)
