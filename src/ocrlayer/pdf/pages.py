from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Self, final

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from ocrlayer.core.errors import DocumentError
from ocrlayer.core.geometry import Frame, Rectangle
from ocrlayer.core.pages import Glyph, Page

POINTS_AN_INCH = 72
MOST_DPI = 400
QUARTER_TURN = 90
INK_SIDE = 64
DARK = 128
LAST_CODE = 0x10FFFF
REPLACEMENT = "�"
COLOURS = "RGB"
GREY = "L"
DAMAGED = "cannot be read as a PDF ({}): it may be damaged"
BROKEN_PAGE = "has a page that cannot be read (page {}: {})"


@dataclass(frozen=True, slots=True)
class Picture:
    image: Image.Image
    ink: float


HIGH_SURROGATES = range(0xD800, 0xDC00)
LOW_SURROGATES = range(0xDC00, 0xE000)


def _char(code: int) -> str:
    return chr(code) if 0 < code <= LAST_CODE else REPLACEMENT


def _chars(codes: list[int]) -> list[str | None]:
    found: list[str | None] = []
    for at, code in enumerate(codes):
        following = codes[at + 1] if at + 1 < len(codes) else 0
        if code in HIGH_SURROGATES and following in LOW_SURROGATES:
            found.append(chr(0x10000 + ((code - 0xD800) << 10) + following - 0xDC00))
        elif code in LOW_SURROGATES and at and codes[at - 1] in HIGH_SURROGATES:
            found.append(None)
        else:
            found.append(_char(code))
    return found


def _area(bounds: Rectangle, crop: Rectangle) -> float:
    left, bottom, right, top = bounds
    crop_left, crop_bottom, crop_right, crop_top = crop
    width = min(right, crop_right) - max(left, crop_left)
    height = min(top, crop_top) - max(bottom, crop_bottom)
    return max(width, 0) * max(height, 0)


def _ink(image: Image.Image) -> float:
    counts = image.convert(GREY).resize((INK_SIDE, INK_SIDE)).histogram()
    return sum(counts[:DARK]) / (INK_SIDE * INK_SIDE)


@final
class Pages:
    __slots__ = ("_pdf",)

    def __init__(self, pdf: pdfium.PdfDocument) -> None:
        self._pdf = pdf

    @classmethod
    def opened(cls, source: Path | bytes) -> Self:
        try:
            return cls(pdfium.PdfDocument(source))
        except (pdfium.PdfiumError, OSError) as damaged:
            raise DocumentError(DAMAGED.format(damaged)) from damaged

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._pdf.close()

    def __len__(self) -> int:
        return len(self._pdf)

    def _page(self, index: int) -> pdfium.PdfPage:
        try:
            return self._pdf[index]
        except pdfium.PdfiumError as broken:
            raise DocumentError(BROKEN_PAGE.format(index + 1, broken)) from broken

    def frame(self, index: int) -> Frame:
        with closing(self._page(index)) as page:
            return _frame(page)

    def page(self, index: int) -> Page:
        with closing(self._page(index)) as page:
            frame = _frame(page)
            if not frame.area:
                return Page((), 0.0)
            covered = sum(_area(bounds, frame.crop) for bounds in _pictured(page))
            return Page(_glyphs(page, frame), min(covered / frame.area, 1.0))

    def render(self, index: int, longest: int) -> Picture:
        with closing(self._page(index)) as page:
            frame = _frame(page)
            scale = min(MOST_DPI / POINTS_AN_INCH, longest / max(frame.width, frame.height))
            image = page.render(scale=scale).to_pil().convert(COLOURS)
            return Picture(image, _ink(image))


def _frame(page: pdfium.PdfPage) -> Frame:
    return Frame(page.get_cropbox(), page.get_rotation() // QUARTER_TURN)


def _glyphs(page: pdfium.PdfPage, frame: Frame) -> tuple[Glyph, ...]:
    with closing(page.get_textpage()) as text:
        count = text.count_chars()
        chars = _chars([pdfium_c.FPDFText_GetUnicode(text.raw, index) for index in range(count)])
        glyphs: list[Glyph] = []
        for index, char in enumerate(chars):
            if char is not None:
                left, bottom, right, top = text.get_charbox(index)
                glyphs.append(Glyph(char, *frame.share((left + right) / 2, (bottom + top) / 2)))
        return tuple(glyphs)


def _holds_picture(page: pdfium.PdfPage, each: pdfium.PdfObject) -> bool:
    if each.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
        return True
    pictures = page.get_objects([pdfium_c.FPDF_PAGEOBJ_IMAGE], form=each)
    return each.type == pdfium_c.FPDF_PAGEOBJ_FORM and any(True for _ in pictures)


def _pictured(page: pdfium.PdfPage) -> list[Rectangle]:
    return [each.get_bounds() for each in page.get_objects(max_depth=0) if _holds_picture(page, each)]
