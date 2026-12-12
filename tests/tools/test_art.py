from pathlib import Path

from tools import art


def test_the_committed_icon_and_header_are_what_the_generator_makes() -> None:
    assert art.stale(art.ROOT) == []


def test_the_icon_is_a_rounded_tile_with_clear_corners_at_every_size() -> None:
    for size in art.SIZES:
        icon = art.drawn(size)
        assert icon.size == (size, size)
        corner, middle = icon.getpixel((0, 0)), icon.getpixel((size // 2, size // 2))
        assert isinstance(corner, tuple)
        assert isinstance(middle, tuple)
        assert (corner[3], middle[3]) == (0, 255)


def test_the_header_holds_the_icon_drawn_from_the_same_shapes() -> None:
    assert art.icon_svg() in art.header()
    assert 'points="70,40 160,40 190,70 190,216 70,216"' in art.icon_svg()


def test_the_check_passes_on_written_files_and_names_each_that_differs(tmp_path: Path) -> None:
    for folder in (art.PNG.parent, art.HEADER.parent):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    assert art.main([], tmp_path) == 1
    assert art.stale(tmp_path) == [art.PNG, art.ICO, art.HEADER]
    assert art.main(["--write"], tmp_path) == 0
    assert art.main([], tmp_path) == 0
    _ = (tmp_path / art.HEADER).write_text("other", encoding="utf-8")
    _ = (tmp_path / art.PNG).write_bytes((art.ROOT / art.ICO).read_bytes())
    assert art.stale(tmp_path) == [art.PNG, art.HEADER]
    assert art.main(["--other"], tmp_path) == 2
