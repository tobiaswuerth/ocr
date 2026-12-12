from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from PIL import Image

NEAR = 6
GREY = "L"


def shade_of(image: Image.Image) -> int:
    grey = image.convert(GREY)
    right, bottom = grey.width - 1, grey.height - 1
    corners = [grey.getpixel(each) for each in ((0, 0), (right, 0), (0, bottom), (right, bottom))]
    found = Counter(int(each) if isinstance(each, int | float) else 0 for each in corners)
    return found.most_common(1)[0][0]


@dataclass(slots=True)
class FakeReader:
    answers: Mapping[int, str]
    batch: int = 4
    model: str = "fake/ocr@0"
    device: str = "fake"
    longest: int = 200
    batches: list[int] = field(default_factory=list[int])

    def _answer(self, image: Image.Image) -> str:
        shade = shade_of(image)
        near = [key for key in self.answers if abs(key - shade) <= NEAR]
        return self.answers[near[0]] if near else ""

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        self.batches.append(len(images))
        return [self._answer(image) for image in images]
