from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pikepdf
from pikepdf import Array, Dictionary, Name

LETTER = (612.0, 792.0)
FONT = "/Helv"
FORM = "/Old"
IMAGE = "/Im"
LEVELS = 255

type Placed = tuple[float, float, str]


@dataclass(frozen=True, slots=True)
class Sheet:
    shade: int = 255
    text: tuple[Placed, ...] = ()
    hidden: tuple[Placed, ...] = ()
    hidden_in_form: bool = False
    picture: tuple[float, float, float, float] | None = None
    turns: int = 0
    crop: tuple[float, float, float, float] | None = None
    size: tuple[float, float] = LETTER
    raw: bytes = b""


def _escaped(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _shown(lines: tuple[Placed, ...], mode: int) -> str:
    return "".join(f"BT {mode} Tr {FONT} 12 Tf {x} {y} Td ({_escaped(text)}) Tj ET\n" for x, y, text in lines)


def _content(sheet: Sheet) -> str:
    width, height = sheet.size
    drawn = f"q {sheet.shade / LEVELS:.6f} g 0 0 {width} {height} re f Q\n"
    if sheet.picture is not None:
        left, bottom, right, top = sheet.picture
        drawn += f"q {right - left} 0 0 {top - bottom} {left} {bottom} cm {IMAGE} Do Q\n"
    drawn += _shown(sheet.text, 0)
    drawn += f"q {FORM} Do Q\n" if sheet.hidden_in_form else _shown(sheet.hidden, 3)
    return drawn + sheet.raw.decode("latin-1")


def _page(pdf: pikepdf.Pdf, sheet: Sheet) -> pikepdf.Dictionary:
    width, height = sheet.size
    helvetica = Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica, Encoding=Name.WinAnsiEncoding)
    fonts = Dictionary({FONT: pdf.make_indirect(helvetica)})
    image = pdf.make_stream(
        bytes([sheet.shade]) * 3 * 64,
        Type=Name.XObject,
        Subtype=Name.Image,
        Width=8,
        Height=8,
        ColorSpace=Name.DeviceRGB,
        BitsPerComponent=8,
    )
    form = pdf.make_stream(
        _shown(sheet.hidden, 3).encode("latin-1"),
        Type=Name.XObject,
        Subtype=Name.Form,
        BBox=Array([0, 0, width, height]),
        Resources=Dictionary(Font=fonts),
    )
    page = Dictionary(
        Type=Name.Page,
        MediaBox=Array([0, 0, width, height]),
        Resources=Dictionary(Font=fonts, XObject=Dictionary({IMAGE: image, FORM: form})),
        Contents=pdf.make_stream(_content(sheet).encode("latin-1")),
        Rotate=sheet.turns * 90,
    )
    if sheet.crop is not None:
        page.CropBox = Array(list(sheet.crop))
    return page


def pdf_of(path: Path, sheets: Sequence[Sheet], encryption: pikepdf.Encryption | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pikepdf.new() as pdf:
        for sheet in sheets:
            pdf.pages.append(pikepdf.Page(_page(pdf, sheet)))
        pdf.save(path, encryption=encryption or False)
    return path


def scanned(path: Path, *shades: int) -> Path:
    return pdf_of(path, [Sheet(shade=shade, picture=(0, 0, *LETTER)) for shade in shades])


BROKEN_SECOND_PAGE = (
    b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >> endobj\n"
    b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n"
    b"4 0 obj << /Type /Font >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"
)
