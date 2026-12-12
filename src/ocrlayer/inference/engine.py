from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import final

import torch
from PIL import Image

from ocrlayer.core.loops import looping, without_loop
from ocrlayer.inference.parts import Parts, embedded, prompted
from ocrlayer.inference.slots import Slots

type Record = Callable[[Callable[[], None]], Callable[[], None]]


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


def eager(step: Callable[[], None]) -> Callable[[], None]:
    return step


@final
class Engine:
    __slots__ = ("_advance", "_ends", "_history", "_keys", "_made", "_parts", "_slots", "_tokens")

    def __init__(self, parts: Parts, slots: Slots, ends: Ends, record: Record) -> None:
        self._parts, self._slots, self._ends = parts, slots, ends
        count = slots.shape.count
        self._tokens = torch.zeros((count, 1), dtype=torch.long, device=parts.device)
        self._history = torch.zeros((count, ends.check), dtype=torch.long, device=parts.device)
        self._keys: list[int | None] = [None] * count
        self._made: list[list[int]] = [[] for _ in range(count)]
        with torch.inference_mode():
            self._advance = record(self._steps)
        slots.rest(list(range(count)))

    @property
    def count(self) -> int:
        return self._slots.shape.count

    @property
    def active(self) -> bool:
        return any(key is not None for key in self._keys)

    def free(self) -> list[int]:
        return [slot for slot, key in enumerate(self._keys) if key is None]

    def _chosen(self, embeds: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        language = self._parts.net.model.language_model
        slots = self._slots
        made = language(
            inputs_embeds=embeds,
            attention_mask={"full_attention": None},
            position_ids=positions,
            use_cache=False,
            slots=slots,
        )
        return self._parts.net.lm_head(made.last_hidden_state[:, -1]).argmax(-1)

    def _steps(self) -> None:
        net = self._parts.net
        for column in range(self._ends.check):
            chosen = self._chosen(net.get_input_embeddings()(self._tokens), self._slots.where[:, None])
            self._tokens[:, 0] = chosen
            self._history[:, column] = chosen
            _ = self._slots.where.add_(1)

    def start(self, slot: int, key: int, image: Image.Image) -> None:
        inputs = prompted(self._parts.processor, image)
        with torch.inference_mode():
            embeds = embedded(self._parts, inputs)
            size = embeds.shape[1]
            self._slots.filling = slot
            try:
                first = self._chosen(embeds, torch.arange(size, device=self._parts.device)[None])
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

    def clear(self) -> None:
        self._keys = [None] * self.count
        self._slots.rest(self.free())
