from ocrlayer.core.blocks import WHOLE_PAGE, Block, Box
from ocrlayer.core.pages import FEWEST_LETTERS, LEAST_PICTURE_SHARE, Glyph, Page, added, layer_text, needs_reading

TOP = Box(0, 0, 1, 0.5)
BOTTOM = Box(0, 0.5, 1, 1)


def written(text: str, y: float = 0.25) -> tuple[Glyph, ...]:
    return tuple(Glyph(char, 0.5, y) for char in text)


def test_a_page_without_text_is_read() -> None:
    assert needs_reading(Page((), 0))


def test_a_page_of_text_is_not_read() -> None:
    assert not needs_reading(Page(written("x" * FEWEST_LETTERS), 0))


def test_a_page_with_a_few_letters_is_read() -> None:
    assert needs_reading(Page(written("x" * (FEWEST_LETTERS - 1) + "   \n"), 0))


def test_a_page_with_a_large_picture_is_read_even_with_text() -> None:
    assert needs_reading(Page(written("x" * 500), LEAST_PICTURE_SHARE))
    assert not needs_reading(Page(written("x" * 500), LEAST_PICTURE_SHARE * 0.99))


def test_a_page_of_garbled_text_is_read() -> None:
    garbled = "�\x02" * 20
    assert needs_reading(Page(written("x" * 50 + garbled), 0))


def test_without_native_text_every_block_is_added() -> None:
    blocks = (Block("text", TOP, "Hello"), Block("image", BOTTOM, "a cat"))
    assert added(blocks, Page((), 1)) == blocks


def test_a_block_the_native_text_already_holds_is_not_added_twice() -> None:
    blocks = (Block("text", TOP, "Hello world"), Block("text", BOTTOM, "Only in the picture"))
    assert added(blocks, Page(written("Hello world"), 0.5)) == (blocks[1],)


def test_a_block_with_less_than_half_its_letters_in_native_text_is_added() -> None:
    blocks = (Block("text", TOP, "abcdefghij"),)
    assert added(blocks, Page(written("abcde"), 0.5)) == ()
    assert added(blocks, Page(written("abcd"), 0.5)) == blocks


def test_native_letters_just_outside_a_box_still_count() -> None:
    blocks = (Block("text", TOP, "abc"),)
    assert added(blocks, Page(written("abc", y=0.505), 0.5)) == ()
    assert added(blocks, Page(written("abc", y=0.52), 0.5)) == blocks


def test_pictures_and_charts_are_always_added() -> None:
    blocks = (Block("image", TOP, "Hello"), Block("chart", BOTTOM, "<table><tr><td>Hello</td></tr></table>"))
    assert added(blocks, Page(written("Hello") + written("Hello", 0.75), 0.5)) == blocks


def test_table_markup_does_not_count_as_letters() -> None:
    table = "<table><tr><th>Year</th></tr><tr><td>2025</td></tr></table>"
    assert added((Block("table", TOP, table),), Page(written("Year2025"), 0.5)) == ()


def test_a_block_of_symbols_alone_adds_nothing_new() -> None:
    assert added((Block("text", TOP, "--- ***"),), Page(written("abc"), 0.5)) == ()


def test_garbled_native_text_covers_nothing() -> None:
    blocks = (Block("text", WHOLE_PAGE, "Hello"),)
    assert added(blocks, Page(written("�" * 10 + "Hello"), 0.5)) == blocks


def test_the_layer_says_what_a_picture_shows() -> None:
    assert layer_text(Block("image", TOP, "A cat.")) == "[Image: A cat.]"
    assert layer_text(Block("footer_image", TOP, "")) == "[Image]"
    assert layer_text(Block("chart", TOP, "<table><tr><td>1</td></tr></table>")) == "[Chart]\n| 1 |\n| --- |"


def test_the_layer_holds_text_with_tables_as_markdown() -> None:
    assert layer_text(Block("text", TOP, "# Title")) == "# Title"
    assert layer_text(Block("table", TOP, "<table><tr><td>1</td></tr></table>")) == "| 1 |\n| --- |"
