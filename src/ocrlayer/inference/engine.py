from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import final

import torch
from PIL import Image

from ocrlayer.core.loops import looping, without_loop
from ocrlayer.inference.parts import Parts, embedded, prompted
from ocrlayer.inference.slots import Slots

type Step = Callable[[], torch.Tensor]
type Steps = Callable[[], None]

SMALLEST_SIDE = 28
PAPER = "white"


@dataclass(frozen=True, slots=True)
class Ends:
    stops: frozenset[int]
    special: frozenset[int]
    most_new: int
    check: int


def complete(made: Sequence[int], ends: Ends) -> bool:
    return len(made) >= ends.most_new or not ends.stops.isdisjoint(made) or looping(made)


def kept(made: Sequence[int], ends: Ends) -> list[int]:
    end = next((at for at, token in enumerate(made) if token in ends.stops), len(made))
    return [token for token in without_loop(made[:end]) if token not in ends.special]


def as_is[F: Callable[[], object]](run: F) -> F:
    return run


@dataclass(frozen=True, slots=True)
class Runner:
    step: Callable[[Step], Step]
    steps: Callable[[Steps], Steps]


EAGER = Runner(as_is, as_is)


def chosen(parts: Parts, slots: Slots, embeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    made = parts.net.model.language_model(
        inputs_embeds=embeds,
        attention_mask={"full_attention": None},
        position_ids=positions,
        use_cache=False,
        slots=slots,
    )
    return parts.net.lm_head(made.last_hidden_state[:, -1]).argmax(-1)


def _padded(image: Image.Image) -> Image.Image:
    # The model merges patches of 14 pixels two by two: a page needs two patches each way.
    width, height = image.size
    if min(width, height) >= SMALLEST_SIDE:
        return image
    canvas = Image.new(image.mode, (max(width, SMALLEST_SIDE), max(height, SMALLEST_SIDE)), PAPER)
    canvas.paste(image)
    return canvas


@final
class Engine:
    __slots__ = ("_advance", "_ends", "_history", "_keys", "_made", "_parts", "_runner", "_slots", "_tokens")

    def __init__(self, parts: Parts, slots: Slots, ends: Ends, runner: Runner) -> None:
        self._parts, self._slots, self._ends = parts, slots, ends
        count = slots.shape.count
        self._tokens = torch.zeros((count, 1), dtype=torch.long, device=parts.device)
        self._history = torch.zeros((count, ends.check), dtype=torch.long, device=parts.device)
        self._keys: list[int | None] = [None] * count
        self._made: list[list[int]] = [[] for _ in range(count)]
        self._advance: Steps = self._captured(runner)
        self._runner = runner

    @property
    def count(self) -> int:
        return self._slots.shape.count

    @property
    def active(self) -> bool:
        return any(key is not None for key in self._keys)

    def free(self) -> list[int]:
        return [slot for slot, key in enumerate(self._keys) if key is None]

    def _next(self) -> torch.Tensor:
        words = self._parts.net.get_input_embeddings()(self._tokens)
        found = chosen(self._parts, self._slots, words, self._slots.where[:, None])
        self._tokens[:, 0] = found
        _ = self._slots.where.add_(1)
        return found

    def _captured(self, runner: Runner) -> Steps:
        step = runner.step(self._next)

        def steps() -> None:
            for column in range(self._ends.check):
                self._history[:, column] = step()

        where, tokens = self._slots.where.clone(), self._tokens.clone()
        try:
            with torch.inference_mode():
                return runner.steps(steps)
        finally:
            _ = self._slots.where.copy_(where)
            _ = self._tokens.copy_(tokens)

    def switch(self, runner: Runner) -> None:
        del self._advance  # with its CUDA graph and memory pool, before the next ones are captured
        try:
            self._advance = self._captured(runner)
        except Exception:
            self._advance = self._captured(self._runner)
            raise
        self._runner = runner

    def start(self, slot: int, key: int, image: Image.Image) -> None:
        inputs = prompted(self._parts.processor, _padded(image))
        with torch.inference_mode():
            embeds = embedded(self._parts, inputs)
            size = embeds.shape[1]
            self._slots.filling = slot
            try:
                first = chosen(self._parts, self._slots, embeds, torch.arange(size, device=self._parts.device)[None])
            finally:
                self._slots.filling = None
            self._tokens[slot, 0] = first[0]
            self._slots.where[slot] = size
        self._keys[slot], self._made[slot] = key, [int(first[0])]

    def advance(self) -> list[tuple[int, str]]:
        with torch.inference_mode():
            self._advance()
            rows = [[int(token) for token in row] for row in self._history.cpu()]
        done: list[tuple[int, list[int]]] = []
        for slot, key in enumerate(self._keys):
            if key is None:
                continue
            made = self._made[slot]
            made.extend(rows[slot])
            if complete(made, self._ends):
                done.append((key, kept(made, self._ends)))
                self._keys[slot] = None
        self._slots.rest(self.free())
        texts = self._parts.processor.batch_decode([tokens for _, tokens in done], skip_special_tokens=True)
        return [(key, text) for (key, _), text in zip(done, texts, strict=True)]

    def clear(self, keep: Callable[[int], bool] = lambda _: False) -> None:
        self._keys = [key if key is not None and keep(key) else None for key in self._keys]
        self._slots.rest(self.free())
