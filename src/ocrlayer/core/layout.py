import math
import textwrap
from dataclasses import dataclass

from ocrlayer.core.geometry import Rectangle

GLYPH_WIDTH = 0.5
DESCENT = 0.2
FULL = 100
UNWRAPPED = ("|", "<", "#")


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    x: float
    y: float
    size: float
    stretch: float


def _logical(text: str) -> list[str]:
    return [row for row in (each.replace("\t", " ").rstrip() for each in text.splitlines()) if row.strip()]


def _wrapped(line: str, width: int) -> list[str]:
    if len(line) <= width or line.lstrip().startswith(UNWRAPPED):
        return [line]
    return textwrap.wrap(line, width, break_long_words=False, break_on_hyphens=False) or [line]


def _rows(logical: list[str], width: float, height: float) -> list[str]:
    chars = sum(map(len, logical))
    wanted = round(math.sqrt(GLYPH_WIDTH * chars * height / width))
    if wanted <= len(logical):
        return logical
    return [row for line in logical for row in _wrapped(line, math.ceil(chars / wanted))]


def lines(text: str, box: Rectangle, *, wrap: bool) -> tuple[Line, ...]:
    left, bottom, right, top = box
    logical = _logical(text)
    if not logical:
        return ()
    rows = _rows(logical, right - left, top - bottom) if wrap else logical
    longest = max(map(len, rows)) * GLYPH_WIDTH
    size = min((top - bottom) / len(rows), (right - left) / longest)
    stretch = FULL * (right - left) / (longest * size)
    return tuple(Line(row, left, top - (at + 1) * size + DESCENT * size, size, stretch) for at, row in enumerate(rows))
