from pathlib import Path

import pytest

from tools.findings import read
from tools.release import REMEDY, RefusedError, main, notes, pre_release, project_version, unpublishable

CHANGELOG = """# Changelog

Lead.

## [Unreleased]

### Added

- Next.

## [2.0.0rc1] - 2026-12-01

### Changed

- Stores are new.

## [1.15.2] - 2026-11-22

- Fixed.

[2.0.0rc1]: https://example.org/compare/v1.15.2...v2.0.0rc1
[1.15.2]: https://example.org/compare/v1.15.1...v1.15.2
"""


def test_the_notes_of_a_version_are_its_dated_section_without_heading_or_links() -> None:
    assert notes(CHANGELOG, "2.0.0rc1") == "### Changed\n\n- Stores are new.\n"
    assert notes(CHANGELOG, "1.15.2") == "- Fixed.\n"


@pytest.mark.parametrize("version", ["2.0.0", "Unreleased", "2.0.0rc", "1.15"])
def test_a_version_without_its_dated_section_is_refused_saying_what_to_add(version: str) -> None:
    with pytest.raises(RefusedError, match=rf"no section '## \[{version}\] - YYYY-MM-DD'"):
        _ = notes(CHANGELOG, version)


@pytest.mark.parametrize(
    "section", ["## [2.0.0] - 2026-12-1\n\n- Undated.\n", "## [2.0.0]\n\n- Undated.\n", "## [2.0.0] - 2026-12-01\n\n"]
)
def test_an_undated_or_empty_section_is_refused(section: str) -> None:
    with pytest.raises(RefusedError, match=r"2\.0\.0"):
        _ = notes(f"# Changelog\n\n{section}## [1.0.0] - 2026-01-01\n\n- One.\n", "2.0.0")


@pytest.mark.parametrize(
    "version, pre",
    [
        ("2.0.0a0", True),
        ("2.0.0b2", True),
        ("2.0.0rc1", True),
        ("2.0.0.dev3", True),
        ("2.0.0rc1.dev1", True),
        ("2.0.0", False),
        ("1.15.2", False),
        ("2.0.0.post1", False),
    ],
)
def test_pre_releases_are_told_from_releases(version: str, *, pre: bool) -> None:
    assert pre_release(version) is pre


def test_the_tool_prints_the_notes_or_refuses_without_printing_any(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    changelog = tmp_path / "CHANGELOG.md"
    _ = changelog.write_bytes(CHANGELOG.encode())
    assert main(["notes", "0.0.0"]) == 1
    refused = capsys.readouterr()
    assert (refused.out, refused.err.startswith("error  CHANGELOG.md has no section")) == ("", True)
    assert (main(["prerelease", "2.0.0rc1"]), capsys.readouterr().out) == (0, "true\n")
    assert main(["notes", "1.0.0", "2.0.0"]) == 2
    assert (main(["notes", "2.0.0rc1"], changelog), capsys.readouterr().out) == (0, notes(CHANGELOG, "2.0.0rc1"))


SDIST = "ocr_layers-2.0.0rc1.tar.gz"
WHEEL = "ocr_layers-2.0.0rc1-py3-none-any.whl"


def test_the_sources_and_one_pure_wheel_are_what_a_release_publishes() -> None:
    assert unpublishable([WHEEL, SDIST], "2.0.0rc1") == []


@pytest.mark.parametrize(
    "files, problem",
    [
        ([WHEEL], "no ocr_layers-2.0.0rc1.tar.gz"),
        ([SDIST], "no ocr_layers-2.0.0rc1-py3-none-any.whl"),
        (
            [WHEEL, SDIST, "ocr_layers-2.0.0rc1-cp312-cp312-win_amd64.whl"],
            "ocr_layers-2.0.0rc1-cp312-cp312-win_amd64.whl is not part of a release",
        ),
        ([WHEEL, SDIST, "notes.md"], "notes.md is not part of a release"),
    ],
)
def test_what_a_release_lacks_or_must_not_publish_is_said(files: list[str], problem: str) -> None:
    assert problem in unpublishable(files, "2.0.0rc1")


def test_the_version_is_read_from_the_project() -> None:
    assert project_version('[project]\nversion = "1.2.3"\n') == "1.2.3"
    assert project_version("[tool.x]\n") == ""


def test_the_tool_says_what_keeps_a_folder_from_being_published(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    version = project_version(read("pyproject.toml"))
    _ = (tmp_path / SDIST.replace("2.0.0rc1", version)).write_bytes(b"")
    assert main(["files", str(tmp_path)]) == 1
    said = capsys.readouterr()
    assert (said.out, said.err) == ("", f"error  no ocr_layers-{version}-py3-none-any.whl\n{REMEDY}\n")
    _ = (tmp_path / WHEEL.replace("2.0.0rc1", version)).write_bytes(b"")
    assert (main(["files", str(tmp_path)]), capsys.readouterr().err) == (0, "")


def test_the_marker_uv_build_leaves_is_no_release_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    version = project_version(read("pyproject.toml"))
    for name in (f"ocr_layers-{version}.tar.gz", f"ocr_layers-{version}-py3-none-any.whl", ".gitignore"):
        _ = (tmp_path / name).write_bytes(b"")
    assert main(["files", str(tmp_path)]) == 0
    assert capsys.readouterr().err == ""


def test_without_a_version_the_notes_are_those_of_the_project_version(tmp_path: Path) -> None:
    version = project_version(read("pyproject.toml"))
    assert main(["notes"]) == 0
    other = tmp_path / "CHANGELOG.md"
    _ = other.write_text("# Changelog\n\n## [0.0.1] - 2020-01-01\n\n- First.\n", encoding="utf-8")
    assert main(["notes"], other) == (0 if version == "0.0.1" else 1)
