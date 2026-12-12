import io
import sys
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

FONT = Path(__file__).resolve().parents[1] / "src" / "ocrlayer" / "pdf" / "glyphless.ttf"
NAME = "OCRLayerGlyphless"
UNITS = 1000
ADVANCE = 500
ASCENT, DESCENT = 800, -200
FIXED_DAY = 3_900_000_000
GLYPHS = (".notdef", "box")
USAGE = "usage: python -m tools font [--write]"


def made() -> bytes:
    builder = FontBuilder(UNITS)
    builder.setupGlyphOrder(list(GLYPHS))
    builder.setupCharacterMap({0x20: "box"})
    pen = TTGlyphPen(None)
    pen.moveTo((0, DESCENT))
    pen.lineTo((0, ASCENT))
    pen.lineTo((ADVANCE, ASCENT))
    pen.lineTo((ADVANCE, DESCENT))
    pen.closePath()
    builder.setupGlyf({".notdef": TTGlyphPen(None).glyph(), "box": pen.glyph()})
    builder.setupHorizontalMetrics(dict.fromkeys(GLYPHS, (ADVANCE, 0)))
    builder.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT)
    builder.setupNameTable({"familyName": NAME, "styleName": "Regular"})
    builder.setupOS2(sTypoAscender=ASCENT, sTypoDescender=DESCENT, usWinAscent=ASCENT, usWinDescent=-DESCENT)
    builder.setupPost()
    builder.updateHead(created=FIXED_DAY, modified=FIXED_DAY)
    written = io.BytesIO()
    builder.save(written)
    return written.getvalue()


def main(argv: list[str], font: Path = FONT) -> int:
    match argv:
        case ["--write"]:
            _ = font.write_bytes(made())
            return 0
        case []:
            if font.read_bytes() == made():
                return 0
            _ = sys.stderr.write(f"{font} differs from what tools/font.py makes: run python -m tools font --write\n")
            return 1
        case _:
            _ = sys.stderr.write(f"{USAGE}\n")
            return 2
