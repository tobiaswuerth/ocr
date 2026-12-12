from pathlib import Path

import pytest
from fontTools.ttLib import TTFont

from tools import font


def test_the_committed_font_is_what_the_generator_makes() -> None:
    assert font.FONT.read_bytes() == font.made()


def test_every_code_draws_one_box_half_a_square_wide() -> None:
    made = TTFont(font.FONT)
    glyphs = made["glyf"]
    assert made.getGlyphOrder() == list(font.GLYPHS)
    box = [(0, font.DESCENT), (0, font.ASCENT), (font.ADVANCE, font.ASCENT), (font.ADVANCE, font.DESCENT)]
    assert [tuple(point) for point in glyphs["box"].coordinates] == box
    assert {advance for advance, _ in made["hmtx"].metrics.values()} == {font.ADVANCE}


def test_making_it_twice_gives_the_same_bytes() -> None:
    assert font.made() == font.made()


def test_the_check_passes_on_the_made_font_and_fails_on_another(tmp_path: Path) -> None:
    written = tmp_path / "glyphless.ttf"
    assert font.main(["--write"], written) == 0
    assert font.main([], written) == 0
    _ = written.write_bytes(b"other")
    assert font.main([], written) == 1


def test_unknown_arguments_show_the_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert font.main(["--other"]) == 2
    assert "usage" in capsys.readouterr().err
