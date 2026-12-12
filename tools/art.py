import functools
import io
import sys
from collections.abc import Sequence
from pathlib import Path

from PIL import IcoImagePlugin, Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path("src") / "ocrlayer" / "interfaces" / "ui" / "static"
PNG, ICO, HEADER = STATIC / "icon.png", STATIC / "icon.ico", Path("docs") / "header.svg"
USAGE = "usage: python -m tools art [--write]"
SIZES = (16, 24, 32, 48, 64, 128, 256)
UNITS = 256
# Drawn once at a size every icon size divides and on which every shape lands on whole pixels: Pillow versions
# rasterize sub-pixel corners differently.
MASTER = UNITS * 6
FIRST, LAST = (59, 110, 245), (123, 79, 240)
WHITE, FOLDED = (255, 255, 255), (217, 226, 255)
FAINT, INK, BEAM = (183, 192, 212), (29, 36, 64), (125, 249, 255)
SHADOW = (27, 20, 70)
SHADOW_ALPHA, SHADOW_DROP, SHADOW_BLUR = 0.35, 6, 7
CORNER = 56
PAGE = ((70, 40), (160, 40), (190, 70), (190, 216), (70, 216))
FOLD = ((160, 40), (160, 70), (190, 70))
FAINT_BARS = ((88, 78, 14), (106, 78, 26), (136, 78, 10), (88, 98, 22), (114, 98, 12), (130, 98, 30))
FAINT_BARS_MORE = ((164, 98, 10), (88, 118, 30), (122, 118, 16))
FAINT_HEIGHT, FAINT_ROUND = 9, 3
INK_BARS = ((88, 154, 86), (88, 173, 70), (88, 192, 80))
INK_HEIGHT, INK_ROUND = 9, 4.5
GLOW, GLOW_ALPHA = (70, 104, 190, 134), 0.45
RAY, RAY_ROUND, RAY_FADE = (46, 132, 214, 139), 3.5, 0.15
HEADER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 400" width="1280" height="400">
  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#101633"/><stop offset="0.6" stop-color="#1a1650"/>
      <stop offset="1" stop-color="#2b1460"/>
    </linearGradient>
    <linearGradient id="tile" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="{first}"/><stop offset="1" stop-color="{last}"/>
    </linearGradient>
    <linearGradient id="beam" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="{beam}" stop-opacity="0"/>
      <stop offset="0.2" stop-color="{beam}" stop-opacity="0.9"/>
      <stop offset="0.7" stop-color="{beam}" stop-opacity="0.35"/>
      <stop offset="1" stop-color="{beam}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="glow" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{beam}" stop-opacity="0"/>
      <stop offset="1" stop-color="{beam}" stop-opacity="{glow_alpha}"/>
    </linearGradient>
    <radialGradient id="halo"><stop offset="0" stop-color="#5b7cff" stop-opacity="0.45"/>
      <stop offset="1" stop-color="#5b7cff" stop-opacity="0"/></radialGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="10" stdDeviation="14" flood-color="#05040f" flood-opacity="0.55"/>
    </filter>
    <pattern id="dots" width="28" height="28" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.2" fill="#ffffff" fill-opacity="0.07"/>
    </pattern>
  </defs>
  <rect width="1280" height="400" fill="url(#sky)"/>
  <rect width="1280" height="400" fill="url(#dots)"/>
  <circle cx="250" cy="200" r="230" fill="url(#halo)"/>
  <rect x="0" y="206" width="1280" height="3" fill="url(#beam)"/>
  <g transform="translate(122 72)" filter="url(#shadow)">
{icon}
  </g>
  <g font-family="'Segoe UI', 'Helvetica Neue', Arial, sans-serif" fill="#ffffff">
    <text x="452" y="196" font-size="128" font-weight="800" letter-spacing="6">OCR</text>
    <text x="458" y="262" font-size="34" font-weight="600" fill="#c9d4ff">{lead}</text>
    <text x="458" y="306" font-size="22" fill="#8f9bd0">{tagline}</text>
  </g>
</svg>
"""

LEAD = "Scanned PDFs, readable by AI agents."
TAGLINE = "Local and private · searchable text layer · tables, formulas, figures"

type Box = tuple[float, float, float, float]


def _hex(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def _bars(bars: Sequence[tuple[int, int, int]], height: int) -> list[Box]:
    return [(x, y, x + width, y + height) for x, y, width in bars]


def _faint() -> list[Box]:
    return _bars((*FAINT_BARS, *FAINT_BARS_MORE), FAINT_HEIGHT)


def _ink() -> list[Box]:
    return _bars(INK_BARS, INK_HEIGHT)


def _scaled(box: Box, unit: float) -> Box:
    left, top, right, bottom = box
    return (left * unit, top * unit, right * unit, bottom * unit)


def _scale(factor: float) -> list[int]:
    return [round(value * factor) for value in range(256)]


def _ramp(width: int, height: int, alpha: float, *, across: bool) -> Image.Image:
    ramp = Image.linear_gradient("L")
    ramp = ramp.transpose(Image.Transpose.ROTATE_90) if across else ramp
    return ramp.resize((width, height), Image.Resampling.BILINEAR).point(_scale(alpha))


def _tile(side: int, unit: float) -> Image.Image:
    diagonal = ImageChops.add(_ramp(side, side, 1.0, across=True), _ramp(side, side, 1.0, across=False), scale=2)
    tile = Image.composite(Image.new("RGBA", (side, side), LAST), Image.new("RGBA", (side, side), FIRST), diagonal)
    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, side - 1, side - 1), radius=CORNER * unit, fill=255)
    tile.putalpha(mask)
    return tile


def _shadow(side: int, unit: float) -> Image.Image:
    mask = Image.new("L", (side, side), 0)
    ImageDraw.Draw(mask).polygon([(x * unit, (y + SHADOW_DROP) * unit) for x, y in PAGE], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(SHADOW_BLUR * unit)).point(_scale(SHADOW_ALPHA))
    shade = Image.new("RGBA", (side, side), SHADOW)
    shade.putalpha(mask)
    return shade


def _glow(side: int, unit: float) -> Image.Image:
    left, top, right, bottom = (round(each) for each in _scaled(GLOW, unit))
    layer = Image.new("RGBA", (side, side), (*BEAM, 0))
    band = Image.new("RGBA", (right - left, bottom - top), BEAM)
    band.putalpha(_ramp(right - left, bottom - top, GLOW_ALPHA, across=False))
    layer.paste(band, (left, top))
    return layer


def _ray(side: int, unit: float) -> Image.Image:
    left, top, right, bottom = (round(each) for each in _scaled(RAY, unit))
    width = right - left
    fade = [min(1.0, x / (RAY_FADE * width), (width - x) / (RAY_FADE * width)) for x in range(width)]
    profile = Image.new("L", (width, 1))
    profile.putdata([round(255 * each) for each in fade])
    shape = Image.new("L", (width, bottom - top), 0)
    ImageDraw.Draw(shape).rounded_rectangle((0, 0, width - 1, bottom - top - 1), radius=RAY_ROUND * unit, fill=255)
    layer = Image.new("RGBA", (side, side), (*BEAM, 0))
    band = Image.new("RGBA", (width, bottom - top), BEAM)
    band.putalpha(ImageChops.multiply(profile.resize((width, bottom - top)), shape))
    layer.paste(band, (left, top))
    return layer


@functools.cache
def _master() -> Image.Image:
    side, unit = MASTER, MASTER // UNITS
    image = Image.alpha_composite(_tile(side, unit), _shadow(side, unit))
    draw = ImageDraw.Draw(image)
    draw.polygon([(x * unit, y * unit) for x, y in PAGE], fill=WHITE)
    draw.polygon([(x * unit, y * unit) for x, y in FOLD], fill=FOLDED)
    for box in _faint():
        draw.rounded_rectangle(_scaled(box, unit), radius=FAINT_ROUND * unit, fill=FAINT)
    image = Image.alpha_composite(Image.alpha_composite(image, _glow(side, unit)), _ray(side, unit))
    draw = ImageDraw.Draw(image)
    for box in _ink():
        draw.rounded_rectangle(_scaled(box, unit), radius=INK_ROUND * unit, fill=INK)
    clip = _tile(side, unit).getchannel("A")
    image.putalpha(ImageChops.multiply(image.getchannel("A"), clip))
    return image


def drawn(size: int) -> Image.Image:
    return _master().resize((size, size), Image.Resampling.BOX)


def _rect(box: Box, rounding: float, fill: str) -> str:
    left, top, right, bottom = box
    return (
        f'    <rect x="{left:g}" y="{top:g}" width="{right - left:g}" height="{bottom - top:g}"'
        f' rx="{rounding:g}" fill="{fill}"/>'
    )


def icon_svg() -> str:
    page = " ".join(f"{x},{y}" for x, y in PAGE)
    fold = " ".join(f"{x},{y}" for x, y in FOLD)
    parts = [
        f'    <rect width="{UNITS}" height="{UNITS}" rx="{CORNER}" fill="url(#tile)"/>',
        f'    <polygon points="{page}" fill="{_hex(WHITE)}"/>',
        f'    <polygon points="{fold}" fill="{_hex(FOLDED)}"/>',
        *(_rect(box, FAINT_ROUND, _hex(FAINT)) for box in _faint()),
        _rect(GLOW, 0, "url(#glow)"),
        _rect(RAY, RAY_ROUND, _hex(BEAM)),
        *(_rect(box, INK_ROUND, _hex(INK)) for box in _ink()),
    ]
    return "\n".join(parts)


def header() -> str:
    return HEADER_SVG.format(
        icon=icon_svg(),
        first=_hex(FIRST),
        last=_hex(LAST),
        beam=_hex(BEAM),
        glow_alpha=f"{GLOW_ALPHA:g}",
        lead=LEAD,
        tagline=TAGLINE,
    )


def ico() -> bytes:
    images = [drawn(size) for size in SIZES]
    written = io.BytesIO()
    images[-1].save(written, format="ICO", sizes=[(size, size) for size in SIZES], append_images=images[:-1])
    return written.getvalue()


def _png() -> bytes:
    written = io.BytesIO()
    drawn(SIZES[-1]).save(written, format="PNG")
    return written.getvalue()


def _frames(path: Path) -> list[bytes]:
    with Image.open(path) as opened:
        if isinstance(opened, IcoImagePlugin.IcoImageFile):
            return [opened.ico.getimage((size, size)).convert("RGBA").tobytes() for size in SIZES]
        return [opened.convert("RGBA").tobytes()]


def stale(root: Path) -> list[Path]:
    expected = {
        PNG: [drawn(SIZES[-1]).tobytes()],
        ICO: [drawn(size).tobytes() for size in SIZES],
    }
    found = [path for path, frames in expected.items() if not (root / path).is_file() or _frames(root / path) != frames]
    header_path = root / HEADER
    if not header_path.is_file() or header_path.read_text(encoding="utf-8") != header():
        found.append(HEADER)
    return found


def main(argv: list[str], root: Path = ROOT) -> int:
    match argv:
        case ["--write"]:
            _ = (root / PNG).write_bytes(_png())
            _ = (root / ICO).write_bytes(ico())
            _ = (root / HEADER).write_text(header(), encoding="utf-8", newline="\n")
            return 0
        case []:
            for path in stale(root):
                _ = sys.stderr.write(f"{path} differs from what tools/art.py makes: run python -m tools art --write\n")
            return 1 if stale(root) else 0
        case _:
            _ = sys.stderr.write(f"{USAGE}\n")
            return 2
