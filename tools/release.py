import re
import sys
import tomllib
from pathlib import Path
from typing import cast

from tools.findings import read

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"
DIST = "ocr_layers"  # the name of the files uv build makes for ocr-layers
SECTION = re.compile(r"^(## \[.*)$", re.MULTILINE)
DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
LINKS = re.compile(r"^\[[^\]\n]+\]: .*\n?", re.MULTILINE)
PRE_RELEASE = re.compile(r"[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+(?:\.dev[0-9]+)?|\.dev[0-9]+)")
USAGE = "usage: python -m tools release (notes [VERSION] | prerelease VERSION | files FOLDER)"
REMEDY = "A release publishes the sources and one pure Python wheel, both built by `uv build` from the tested commit."


class RefusedError(Exception):
    pass


def project_version(pyproject: str) -> str:
    project = cast("dict[str, object]", tomllib.loads(pyproject).get("project", {}))
    return str(project.get("version", ""))


def _dated(heading: str, version: str) -> bool:
    opening = f"## [{version}] - "
    return heading.startswith(opening) and DAY.fullmatch(heading.removeprefix(opening)) is not None


def notes(changelog: str, version: str) -> str:
    parts = SECTION.split(changelog)
    found = [body for heading, body in zip(parts[1::2], parts[2::2], strict=True) if _dated(heading, version)]
    if not found:
        message = f"CHANGELOG.md has no section '## [{version}] - YYYY-MM-DD': add it, dated the day it is out"
        raise RefusedError(message)
    said = LINKS.sub("", found[0]).strip()
    if not said:
        message = f"the section of {version} in CHANGELOG.md says nothing: write what changed"
        raise RefusedError(message)
    return said + "\n"


def pre_release(version: str) -> bool:
    return PRE_RELEASE.fullmatch(version) is not None


def unpublishable(files: list[str], version: str) -> list[str]:
    expected = [f"{DIST}-{version}.tar.gz", f"{DIST}-{version}-py3-none-any.whl"]
    return [
        *(f"no {name}" for name in expected if name not in files),
        *(f"{name} is not part of a release" for name in sorted(files) if name not in expected),
    ]


def main(argv: list[str], changelog: Path = CHANGELOG) -> int:
    match argv:
        case ["notes"]:
            return main(["notes", project_version(read("pyproject.toml"))], changelog)
        case ["notes", version]:
            try:
                _ = sys.stdout.write(notes(changelog.read_text(encoding="utf-8"), version))
            except RefusedError as refused:
                _ = sys.stderr.write(f"error  {refused}\n")
                return 1
            return 0
        case ["prerelease", version]:
            _ = sys.stdout.write(f"{str(pre_release(version)).lower()}\n")
            return 0
        case ["files", folder]:
            # uv build leaves a .gitignore; the upload's dist/* glob skips dotfiles, so it is never published.
            names = [each.name for each in Path(folder).iterdir() if not each.name.startswith(".")]
            found = unpublishable(names, project_version(read("pyproject.toml")))
            _ = sys.stderr.write("".join(f"error  {problem}\n" for problem in found) + (f"{REMEDY}\n" if found else ""))
            return 1 if found else 0
        case _:
            _ = sys.stderr.write(f"{USAGE}\n")
            return 2
