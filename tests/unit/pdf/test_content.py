import pytest

from ocrlayer.core.layout import Line
from ocrlayer.pdf.content import MOST_CODES, Codes, layer, number, to_unicode


def test_numbers_are_written_plainly_without_exponents() -> None:
    assert [number(each) for each in (0, 1, -1.5, 0.00001, 12345678.9, 1 / 3, -0.0)] == [
        "0",
        "1",
        "-1.5",
        "0",
        "12345678.9",
        "0.3333",
        "0",
    ]


def test_each_character_gets_one_code_the_first_time_it_is_seen() -> None:
    codes = Codes()
    assert codes.encoded("abca") == "0001000200030001"
    assert codes.encoded("é\U0001d538") == "00040005"
    assert codes.used == ("a", "b", "c", "é", "\U0001d538")


def test_codes_run_out_after_the_most_a_font_holds() -> None:
    codes = Codes()
    _ = codes.encoded("".join(chr(0x4E00 + each) for each in range(MOST_CODES)))
    with pytest.raises(OverflowError, match="different characters"):
        _ = codes.encoded("\U0001f600")


def test_the_unicode_map_names_every_code_in_utf_16() -> None:
    codes = Codes()
    _ = codes.encoded("a\U0001d538")
    cmap = to_unicode(codes).decode("ascii")
    assert "<0000> <FFFF>" in cmap
    assert "2 beginbfchar\n<0001> <0061>\n<0002> <D835DD38>\nendbfchar" in cmap


def test_the_unicode_map_splits_its_entries_in_hundreds() -> None:
    codes = Codes()
    _ = codes.encoded("".join(chr(0x4E00 + each) for each in range(250)))
    cmap = to_unicode(codes).decode("ascii")
    assert [line for line in cmap.splitlines() if line.endswith("beginbfchar")] == [
        "100 beginbfchar",
        "100 beginbfchar",
        "50 beginbfchar",
    ]


def test_the_layer_draws_invisible_lines_in_the_page_as_shown() -> None:
    codes = Codes()
    lines = (Line("ab", 10, 20, 8, 150), Line("b", 10, 12, 8, 300), Line("c", 10, 4, 4, 100))
    stream = layer((0, 1, -1, 0, 600, 0), lines, "/OCRLayer", codes).decode("ascii")
    assert stream == (
        "q\n0 1 -1 0 600 0 cm\nBT\n3 Tr\n"
        "/OCRLayer 8 Tf\n150 Tz\n1 0 0 1 10 20 Tm\n<00010002> Tj\n"
        "300 Tz\n1 0 0 1 10 12 Tm\n<0002> Tj\n"
        "/OCRLayer 4 Tf\n100 Tz\n1 0 0 1 10 4 Tm\n<0003> Tj\n"
        "ET\nQ\n"
    )
