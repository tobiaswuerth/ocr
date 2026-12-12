from collections.abc import Iterator
from typing import final

from ocrlayer.core.geometry import Matrix
from ocrlayer.core.layout import Line

MOST_CODES = 0xFFFF
ENTRIES_A_BLOCK = 100
INVISIBLE = 3
DIGITS = 4
CMAP_HEAD = """/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
"""
CMAP_TAIL = """endcmap
CMapName currentdict /CMap defineresource pop
end
end
"""


def number(value: float) -> str:
    written = f"{value:.4f}".rstrip("0").rstrip(".")
    return "0" if written in {"-0", ""} else written


@final
class Codes:
    __slots__ = ("_codes",)

    def __init__(self) -> None:
        self._codes: dict[str, int] = {}

    @property
    def used(self) -> tuple[str, ...]:
        return tuple(self._codes)

    def _code(self, char: str) -> int:
        found = self._codes.get(char)
        if found is None:
            if len(self._codes) >= MOST_CODES:
                message = f"the text layer holds more than {MOST_CODES} different characters"
                raise OverflowError(message)
            found = self._codes[char] = len(self._codes) + 1
        return found

    def encoded(self, text: str) -> str:
        return "".join(f"{self._code(char):0{DIGITS}X}" for char in text)


def _utf16(char: str) -> str:
    return char.encode("utf-16-be").hex().upper()


def to_unicode(codes: Codes) -> bytes:
    used = codes.used
    blocks = [used[start : start + ENTRIES_A_BLOCK] for start in range(0, len(used), ENTRIES_A_BLOCK)]
    written = [CMAP_HEAD]
    for at, block in enumerate(blocks):
        first = at * ENTRIES_A_BLOCK + 1
        entries = "".join(f"<{first + step:0{DIGITS}X}> <{_utf16(char)}>\n" for step, char in enumerate(block))
        written.append(f"{len(block)} beginbfchar\n{entries}endbfchar\n")
    written.append(CMAP_TAIL)
    return "".join(written).encode("ascii")


def _drawn(lines: tuple[Line, ...], font: str, codes: Codes) -> Iterator[str]:
    size = stretch = None
    for line in lines:
        if line.size != size:
            size = line.size
            yield f"{font} {number(size)} Tf\n"
        if line.stretch != stretch:
            stretch = line.stretch
            yield f"{number(stretch)} Tz\n"
        yield f"1 0 0 1 {number(line.x)} {number(line.y)} Tm\n<{codes.encoded(line.text)}> Tj\n"


def layer(to_user: Matrix, lines: tuple[Line, ...], font: str, codes: Codes) -> bytes:
    matrix = " ".join(map(number, to_user))
    body = "".join(_drawn(lines, font, codes))
    return f"q\n{matrix} cm\nBT\n{INVISIBLE} Tr\n{body}ET\nQ\n".encode("ascii")
