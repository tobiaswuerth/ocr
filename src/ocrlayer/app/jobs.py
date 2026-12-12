import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from PIL import Image

from ocrlayer.core.compose import page_lines
from ocrlayer.core.geometry import Frame
from ocrlayer.core.naming import output_of
from ocrlayer.core.pages import Page, needs_reading
from ocrlayer.pdf.draft import Draft, PageLayer
from ocrlayer.pdf.pages import Pages


@dataclass(slots=True)
class Job:
    run: int
    source: Path
    draft: Draft
    pages: Pages
    count: int
    frames: dict[int, Frame]
    facts: dict[int, Page]
    waiting: deque[int]
    texts: dict[int, str] = field(default_factory=dict[int, str])
    began: float = field(default_factory=time.perf_counter)

    @classmethod
    def opened(cls, run: int, source: Path) -> Self:
        with ExitStack() as opening:
            draft = opening.enter_context(Draft.opened(source))
            pages = opening.enter_context(Pages.opened(draft.reading if draft.reading is not None else source))
            frames: dict[int, Frame] = {}
            facts: dict[int, Page] = {}
            for index in range(len(pages)):
                frame = pages.frame(index)
                page = pages.page(index)
                if frame.area and needs_reading(page):
                    frames[index], facts[index] = frame, page
            _ = opening.pop_all()
        return cls(run, source, draft, pages, len(pages), frames, facts, deque(sorted(facts)))

    @property
    def reading(self) -> int:
        return len(self.facts)

    @property
    def complete(self) -> bool:
        return len(self.texts) == len(self.facts)

    def render_next(self, longest: int) -> tuple[int, Image.Image]:
        index = self.waiting.popleft()
        return index, self.pages.render(index, longest)

    def write(self, note: str) -> Path:
        layers = {
            index: PageLayer(self.frames[index], page_lines(text, self.facts[index], self.frames[index]))
            for index, text in self.texts.items()
        }
        output = output_of(self.source)
        self.draft.write(layers, output, note)
        return output

    def close(self) -> None:
        self.pages.__exit__()
        self.draft.__exit__()
