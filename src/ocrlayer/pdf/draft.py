import contextlib
import io
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self, final

import pikepdf
from pikepdf import Array, Dictionary, Name

from ocrlayer.core.errors import DocumentError
from ocrlayer.core.geometry import Frame
from ocrlayer.core.layout import Line
from ocrlayer.pdf.content import Codes, layer, to_unicode
from ocrlayer.pdf.stripping import strip_invisible_text

FONT_FILE = Path(__file__).parent / "glyphless.ttf"
FONT_NAME = "/OCRLayerGlyphless"
FONT_PREFIX = "OCRLayer"
NOTE_KEY = "/OCRLayer"
PARTIAL = ".partial"
ADVANCE = 500
GLYPH = b"\x00\x01"
ENCRYPTED = "is encrypted: remove its encryption first, if its owner allows (qpdf --decrypt in.pdf out.pdf)"
DAMAGED = "cannot be opened as a PDF ({}): it may be damaged or not a PDF at all"
UNWRITABLE = "cannot be written to {} ({})"
UNREADABLE = "cannot be read ({})"


@dataclass(frozen=True, slots=True)
class PageLayer:
    frame: Frame
    lines: tuple[Line, ...]


@dataclass(frozen=True, slots=True)
class _Font:
    font: pikepdf.Dictionary
    to_unicode: pikepdf.Stream
    to_glyphs: pikepdf.Stream


def _font(pdf: pikepdf.Pdf) -> _Font:
    font_file = FONT_FILE.read_bytes()
    program = pdf.make_stream(font_file)
    program.Length1 = len(font_file)
    descriptor = Dictionary(
        Type=Name.FontDescriptor,
        FontName=Name(FONT_NAME),
        Flags=4,
        FontBBox=Array([0, -200, ADVANCE, 800]),
        ItalicAngle=0,
        Ascent=800,
        Descent=-200,
        CapHeight=800,
        StemV=80,
        FontFile2=program,
    )
    to_glyphs = pdf.make_stream(b"")
    descendant = Dictionary(
        Type=Name.Font,
        Subtype=Name.CIDFontType2,
        BaseFont=Name(FONT_NAME),
        CIDSystemInfo=Dictionary(Registry=pikepdf.String("Adobe"), Ordering=pikepdf.String("Identity"), Supplement=0),
        FontDescriptor=pdf.make_indirect(descriptor),
        DW=ADVANCE,
        CIDToGIDMap=to_glyphs,
    )
    to_unicode = pdf.make_stream(b"")
    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.Type0,
        BaseFont=Name(FONT_NAME),
        Encoding=Name("/Identity-H"),
        DescendantFonts=Array([pdf.make_indirect(descendant)]),
        ToUnicode=to_unicode,
    )
    return _Font(pdf.make_indirect(font), to_unicode, to_glyphs)


def _nesting(page: pikepdf.Page) -> tuple[int, int]:
    depth = lowest = 0
    for each in pikepdf.parse_content_stream(page, "q Q"):
        depth += 1 if str(each.operator) == "q" else -1
        lowest = min(lowest, depth)
    return 1 - lowest, 1 - lowest + depth


def _unnamed(error: pikepdf.PdfError, source: Path) -> str:
    """QPDF's message without the file's path, which the file's own line names already."""
    return str(error).removeprefix(str(source)).lstrip(": ")


@final
class Draft:
    __slots__ = ("_pdf", "reading")

    def __init__(self, pdf: pikepdf.Pdf, reading: bytes | None) -> None:
        self._pdf, self.reading = pdf, reading

    @classmethod
    def opened(cls, source: Path) -> Self:
        try:
            pdf = pikepdf.open(source)
        except pikepdf.PasswordError as refused:
            raise DocumentError(ENCRYPTED) from refused
        except pikepdf.PdfError as damaged:
            raise DocumentError(DAMAGED.format(_unnamed(damaged, source))) from damaged
        except OSError as unreadable:
            raise DocumentError(UNREADABLE.format(unreadable.strerror or unreadable)) from unreadable
        if pdf.is_encrypted:
            pdf.close()
            raise DocumentError(ENCRYPTED)
        if not strip_invisible_text(pdf):
            return cls(pdf, None)
        stripped = io.BytesIO()
        pdf.save(stripped)
        return cls(pdf, stripped.getvalue())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self._pdf.close()

    def _draw(self, layers: Mapping[int, PageLayer]) -> None:
        drawn = {index: each for index, each in layers.items() if each.lines}
        if not drawn:
            return
        font, codes = _font(self._pdf), Codes()
        for index, each in sorted(drawn.items()):
            page = self._pdf.pages[index]
            name = page.add_resource(font.font, Name.Font, prefix=FONT_PREFIX)
            # Wrapped deep enough that the page's own unclosed or extra q and Q leave the layer's state alone.
            saves, restores = _nesting(page)
            page.contents_add(self._pdf.make_stream(b"q\n" * saves), prepend=True)
            drawn = layer(each.frame.to_user, each.lines, str(name), codes)
            page.contents_add(self._pdf.make_stream(b"Q\n" * restores + drawn))
        font.to_unicode.write(to_unicode(codes))
        font.to_glyphs.write(GLYPH * (len(codes.used) + 1))

    def write(self, layers: Mapping[int, PageLayer], target: Path, note: str) -> None:
        self._draw(layers)
        self._pdf.docinfo[Name(NOTE_KEY)] = note
        # One attempt with a random name: tempfile.mkstemp retries thousands of names on Windows when a folder's
        # permissions refuse new files, which takes minutes.
        temporary = target.with_name(f".{target.stem}.{secrets.token_hex(8)}{PARTIAL}")
        try:
            temporary.touch(exist_ok=False)
        except OSError as failed:
            raise DocumentError(UNWRITABLE.format(target.name, failed)) from failed
        try:
            self._pdf.save(temporary)
            _ = temporary.replace(target)
        except (OSError, pikepdf.PdfError) as failed:
            raise DocumentError(UNWRITABLE.format(target.name, failed)) from failed
        finally:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()
