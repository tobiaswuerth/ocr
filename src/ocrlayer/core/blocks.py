import re
from dataclasses import dataclass

SCALE = 1000
LEAST_SIDE = 0.001
PICTURES = frozenset({"image", "header_image", "footer_image"})
CHART = "chart"
TEXT = "text"
MARKER = re.compile(
    r"^!\[(?P<label>[a-z_]+)\+?\]\((?P<left>\d+),(?P<top>\d+),(?P<right>\d+),(?P<bottom>\d+)\)[ \t]*",
    re.MULTILINE,
)


@dataclass(frozen=True, slots=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float

    def holds(self, x: float, y: float, margin: float) -> bool:
        return self.left - margin <= x <= self.right + margin and self.top - margin <= y <= self.bottom + margin


WHOLE_PAGE = Box(0, 0, 1, 1)


@dataclass(frozen=True, slots=True)
class Block:
    label: str
    box: Box
    text: str

    @property
    def picture(self) -> bool:
        return self.label in PICTURES or self.label == CHART


def _side(first: float, second: float) -> tuple[float, float]:
    low, high = sorted((min(max(first / SCALE, 0.0), 1.0), min(max(second / SCALE, 0.0), 1.0)))
    if high - low >= LEAST_SIDE:
        return low, high
    if low + LEAST_SIDE > 1:
        return 1 - LEAST_SIDE, 1.0
    return low, low + LEAST_SIDE


def _box(found: re.Match[str]) -> Box:
    left, right = _side(float(found["left"]), float(found["right"]))
    top, bottom = _side(float(found["top"]), float(found["bottom"]))
    return Box(left, top, right, bottom)


def _kept(block: Block) -> bool:
    return bool(block.text) or block.label in PICTURES


def blocks_of(output: str) -> tuple[Block, ...]:
    markers = list(MARKER.finditer(output))
    ends = [found.start() for found in markers[1:]] + [len(output)] * bool(markers)
    first = output[: markers[0].start()] if markers else output
    found = [Block(TEXT, WHOLE_PAGE, first.strip())]
    found += [
        Block(marker["label"], _box(marker), output[marker.end() : end].strip())
        for marker, end in zip(markers, ends, strict=True)
    ]
    return tuple(block for block in found if _kept(block))
