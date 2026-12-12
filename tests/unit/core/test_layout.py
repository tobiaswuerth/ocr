import pytest
from hypothesis import given
from hypothesis import strategies as st

from ocrlayer.core.layout import DESCENT, GLYPH_WIDTH, Line, lines

BOX = (100.0, 200.0, 300.0, 260.0)


def test_each_line_of_text_fills_one_row_of_the_box() -> None:
    first, second, third = lines("one\ntwo words\nthree", BOX, wrap=True)
    assert [each.text for each in (first, second, third)] == ["one", "two words", "three"]
    assert {each.size for each in (first, second, third)} == {20}
    assert first.y == pytest.approx(240 + DESCENT * 20)
    assert third.y == pytest.approx(200 + DESCENT * 20)
    assert {each.x for each in (first, second, third)} == {100}


def width(line: Line) -> float:
    return len(line.text) * GLYPH_WIDTH * line.size * line.stretch / 100


def test_the_longest_line_spans_the_box_and_the_others_keep_their_length() -> None:
    long, short = lines("abcd\nab", BOX, wrap=True)
    assert width(long) == pytest.approx(200)
    assert width(short) == pytest.approx(100)


PARAGRAPH = " ".join(f"word{at}" for at in range(100))


def test_a_long_paragraph_is_wrapped_into_rows_of_about_natural_width() -> None:
    rows = lines(PARAGRAPH, (0, 0, 240, 88), wrap=True)
    assert len(rows) > 1
    assert " ".join(row.text for row in rows) == PARAGRAPH
    assert all(50 <= row.stretch <= 200 for row in rows)


def test_table_rows_and_markup_are_never_wrapped() -> None:
    table = "| " + " | ".join(f"cell{at}" for at in range(40)) + " |"
    markup = "<table><tr>" + "".join(f"<td>{at}</td>" for at in range(40)) + "</tr></table>"
    assert [row.text for row in lines(table, (0, 0, 100, 400), wrap=True)] == [table]
    assert [row.text for row in lines(markup, (0, 0, 100, 400), wrap=True)] == [markup]


def test_a_word_longer_than_a_row_stays_whole() -> None:
    word = "x" * 300
    assert [row.text for row in lines(f"a {word} b", (0, 0, 50, 400), wrap=True)] == ["a", word, "b"]


def test_a_heading_stays_on_one_row() -> None:
    heading = "# " + "long " * 40
    assert [row.text for row in lines(heading, (0, 0, 100, 400), wrap=True)] == [heading.rstrip()]


def test_unwrapped_text_keeps_its_lines_and_is_never_squeezed() -> None:
    description = "[Image: " + "a very long description " * 10 + "]"
    (row,) = lines(description, (0, 0, 100, 400), wrap=False)
    assert row.text == description
    assert row.stretch == pytest.approx(100)
    assert row.y + row.size * (1 - DESCENT) == pytest.approx(400)


def test_a_narrow_box_shrinks_the_font_instead_of_squeezing_the_letters() -> None:
    rows = lines("| 11 | 22 | 33 | 44 |\n| 55 | 66 | 77 | 88 |", (0, 0, 20, 400), wrap=True)
    assert all(row.stretch >= 100 - 1e-9 for row in rows)


def test_empty_lines_and_trailing_spaces_take_no_row() -> None:
    assert [each.text for each in lines("\n  a  \n\n\t\nb\n", BOX, wrap=True)] == ["  a", "b"]


def test_tabs_become_spaces() -> None:
    assert [each.text for each in lines("a\tb", BOX, wrap=True)] == ["a b"]


def test_text_without_any_letters_has_no_lines() -> None:
    assert lines(" \n\t", BOX, wrap=True) == ()


@given(
    rows=st.lists(st.text(st.characters(exclude_categories=("Cs", "Cc", "Zl", "Zp")), min_size=1), min_size=1),
    wrap=st.booleans(),
)
def test_lines_stay_within_the_box_at_natural_width_or_wider(rows: list[str], *, wrap: bool) -> None:
    for line in lines("\n".join(rows), BOX, wrap=wrap):
        assert line.stretch >= 100 * (1 - 1e-9)
        assert isinstance(line, Line)
        assert line.y - DESCENT * line.size + 1e-9 >= 200
        assert line.y - DESCENT * line.size + line.size <= 260 + 1e-9
        assert width(line) <= 200 * (1 + 1e-9)
