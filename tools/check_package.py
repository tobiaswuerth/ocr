import sys
import tarfile
import zipfile
from pathlib import Path

WHEEL_HOLDS = (
    "ocrlayer/pdf/glyphless.ttf",
    "ocrlayer/interfaces/ui/static/index.html",
    "ocrlayer/interfaces/ui/static/style.css",
    "ocrlayer/interfaces/ui/static/runs.css",
    "ocrlayer/interfaces/ui/static/icon.png",
    "ocrlayer/interfaces/ui/static/icon.ico",
    "ocrlayer/interfaces/cli.py",
    "ocrlayer/py.typed",
)
SOURCES_HOLD = (
    "src/ocrlayer/pdf/glyphless.ttf",
    "src/ocrlayer/py.typed",
    "tests/scenarios/test_cli.py",
    "tools/__main__.py",
    "typings/pypdfium2/__init__.pyi",
    "LICENSE",
    "README.md",
)
NEVER = ("tests/", "tools/", ".github/", "typings/")
USAGE = "usage: python -m tools package FOLDER"


def wheel_problems(names: list[str]) -> list[str]:
    return [
        *(f"the wheel lacks {name}" for name in WHEEL_HOLDS if name not in names),
        *(f"the wheel holds {name}" for name in names if name.startswith(NEVER)),
    ]


def sources_problems(names: list[str]) -> list[str]:
    tops = {name.partition("/")[2] for name in names}
    return [f"the sources lack {name}" for name in SOURCES_HOLD if name not in tops]


def problems(folder: Path) -> list[str]:
    found: list[str] = []
    for wheel in folder.glob("*.whl"):
        with zipfile.ZipFile(wheel) as opened:
            found += wheel_problems(opened.namelist())
    for sources in folder.glob("*.tar.gz"):
        with tarfile.open(sources) as opened:
            found += sources_problems(opened.getnames())
    return found


def main(argv: list[str]) -> int:
    match argv:
        case [folder]:
            found = problems(Path(folder))
            _ = sys.stderr.write("".join(f"error  {problem}\n" for problem in found))
            return 1 if found else 0
        case _:
            _ = sys.stderr.write(f"{USAGE}\n")
            return 2
