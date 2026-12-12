import unicodedata
from dataclasses import dataclass

from ocrlayer.core.blocks import CHART, PICTURES, Block
from ocrlayer.core.tables import tables_as_markdown

FEWEST_LETTERS = 20
LEAST_PICTURE_SHARE = 0.1
LEAST_COVERED_SHARE = 0.5
MARGIN = 0.01
UNREADABLE_CATEGORIES = frozenset({"Co", "Cn", "Cs", "Cc"})
REPLACEMENT = "�"


@dataclass(frozen=True, slots=True)
class Glyph:
    char: str
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class Page:
    glyphs: tuple[Glyph, ...]
    picture_share: float


def _readable(char: str) -> bool:
    return char != REPLACEMENT and unicodedata.category(char) not in UNREADABLE_CATEGORIES


def _legible(page: Page) -> tuple[Glyph, ...]:
    marks = [glyph for glyph in page.glyphs if not glyph.char.isspace()]
    readable = tuple(glyph for glyph in marks if _readable(glyph.char))
    return readable if len(readable) >= len(marks) - len(readable) else ()


def needs_reading(page: Page) -> bool:
    return len(_legible(page)) < FEWEST_LETTERS or page.picture_share >= LEAST_PICTURE_SHARE


def _letters(text: str) -> int:
    return sum(char.isalnum() for char in tables_as_markdown(text))


def _covered(block: Block, legible: tuple[Glyph, ...]) -> bool:
    inside = sum(glyph.char.isalnum() and block.box.holds(glyph.x, glyph.y, MARGIN) for glyph in legible)
    return inside >= LEAST_COVERED_SHARE * _letters(block.text)


def added(blocks: tuple[Block, ...], page: Page) -> tuple[Block, ...]:
    legible = _legible(page)
    if not legible:
        return blocks
    return tuple(block for block in blocks if block.picture or not _covered(block, legible))


def layer_text(block: Block) -> str:
    text = tables_as_markdown(block.text)
    if block.label in PICTURES:
        return f"[Image: {text}]" if text else "[Image]"
    if block.label == CHART:
        return f"[Chart]\n{text}"
    return text
