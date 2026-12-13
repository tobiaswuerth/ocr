from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from PIL import Image

from ocrlayer.app.ports import Pages
from ocrlayer.core.phases import Phase
from ocrlayer.inference.engine import Runner, Step, Steps
from ocrlayer.inference.plan import Machine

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
    reads: list[int] = field(default_factory=list[int])
    phases: tuple[Phase, ...] = ()
    closed: bool = False

    def close(self) -> None:
        self.closed = True

    def _answer(self, image: Image.Image) -> str:
        shade = shade_of(image)
        near = [key for key in self.answers if abs(key - shade) <= NEAR]
        return self.answers[near[0]] if near else ""

    def read(self, pages: Pages, /) -> None:
        for phase in self.phases:
            pages.tell(phase)
        count = 0
        while (taken := pages.take()) is not None:
            key, image = taken
            pages.give(key, self._answer(image))
            count += 1
        self.reads.append(count)


@dataclass(slots=True)
class FailingReader:
    error: BaseException
    model: str = "failing"
    device: str = "fake"
    longest: int = 200
    batch: int = 2

    def read(self, _: Pages, /) -> None:
        raise self.error

    def close(self) -> None:
        pass


@dataclass(slots=True)
class ListPages:
    images: list[Image.Image]
    stopped: bool = False
    expected: int = 0
    given: dict[int, str] = field(default_factory=dict[int, str])
    taken: int = 0
    unwanted: frozenset[int] = frozenset()
    told: list[Phase] = field(default_factory=list[Phase])

    def take(self) -> tuple[int, Image.Image] | None:
        if self.taken == len(self.images):
            return None
        self.taken += 1
        return self.taken - 1, self.images[self.taken - 1]

    def give(self, key: int, text: str, /) -> None:
        self.given[key] = text

    def wanted(self, key: int, /) -> bool:
        return key not in self.unwanted

    def tell(self, phase: Phase, /) -> None:
        self.told.append(phase)


def machine(*, cuda: bool = False, mps: bool = False, mps_free: int = 0, memory: tuple[int, int] = (0, 0)) -> Machine:
    return Machine(
        cuda=lambda: cuda,
        mps=lambda: mps,
        memory=lambda: memory,
        emptied=lambda: None,
        peak_reset=lambda: None,
        allocated=lambda: 0,
        peak=lambda: 0,
        mps_budget=lambda: mps_free,
        mps_allocated=lambda: 0,
    )


@dataclass(slots=True)
class Counted:
    wrapped: list[str] = field(default_factory=list[str])

    def step(self, run: Step) -> Step:
        self.wrapped.append("step")
        return run

    def steps(self, run: Steps) -> Steps:
        self.wrapped.append("steps")
        return run

    def runner(self) -> Runner:
        return Runner(self.step, self.steps)
