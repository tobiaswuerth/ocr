from dataclasses import dataclass

from ocrlayer.core.blocks import Box

TURNS = 4

type Matrix = tuple[float, float, float, float, float, float]
type Rectangle = tuple[float, float, float, float]


def _ordered(box: Rectangle) -> Rectangle:
    left, bottom, right, top = box
    return min(left, right), min(bottom, top), max(left, right), max(bottom, top)


def shown(crop: Rectangle, media: Rectangle) -> Rectangle:
    # A viewer shows the crop box clipped to the media box, whichever corners the PDF names.
    left, bottom, right, top = _ordered(crop)
    media_left, media_bottom, media_right, media_top = _ordered(media)
    return max(left, media_left), max(bottom, media_bottom), min(right, media_right), min(top, media_top)


@dataclass(frozen=True, slots=True, init=False)
class Frame:
    crop: Rectangle
    turns: int

    def __init__(self, crop: Rectangle, turns: int) -> None:
        object.__setattr__(self, "crop", crop)
        object.__setattr__(self, "turns", turns % TURNS)

    @property
    def width(self) -> float:
        left, bottom, right, top = self.crop
        return top - bottom if self.turns % 2 else right - left

    @property
    def height(self) -> float:
        left, bottom, right, top = self.crop
        return right - left if self.turns % 2 else top - bottom

    @property
    def area(self) -> float:
        return max(self.width, 0) * max(self.height, 0)

    @property
    def to_user(self) -> Matrix:
        left, bottom, right, top = self.crop
        matrices: tuple[Matrix, ...] = (
            (1, 0, 0, 1, left, bottom),
            (0, 1, -1, 0, right, bottom),
            (-1, 0, 0, -1, right, top),
            (0, -1, 1, 0, left, top),
        )
        return matrices[self.turns]

    def share(self, x: float, y: float) -> tuple[float, float]:
        a, b, c, d, e, f = self.to_user
        u = a * (x - e) + b * (y - f)
        v = c * (x - e) + d * (y - f)
        return u / self.width, 1 - v / self.height

    def points(self, box: Box) -> Rectangle:
        return (
            box.left * self.width,
            (1 - box.bottom) * self.height,
            box.right * self.width,
            (1 - box.top) * self.height,
        )
