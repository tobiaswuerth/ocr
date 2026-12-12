from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import torch
from PIL import Image

from ocrlayer.inference.engine import Ends, Engine
from ocrlayer.inference.parts import Parts, Processor, Tokenizer, prompted
from ocrlayer.inference.plan import Layout
from ocrlayer.inference.reader import net_from, processor_from
from ocrlayer.inference.slots import ATTENTION, Kernel

EVERY_TOKEN = Ends(frozenset(), frozenset(), most_new=41, check=8)
PAGES = (Image.new("RGB", (60, 40), (200, 200, 200)), Image.new("RGB", (30, 70), (20, 20, 20)))


@dataclass(frozen=True, slots=True)
class Spelled:
    processor: Processor

    @property
    def tokenizer(self) -> Tokenizer:
        return self.processor.tokenizer

    def apply_chat_template(
        self, conversation: Sequence[Sequence[Mapping[str, object]]], **options: object
    ) -> Mapping[str, torch.Tensor]:
        return self.processor.apply_chat_template(conversation, **options)

    def batch_decode(self, ids: Sequence[Sequence[int]], *, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [" ".join(map(str, row)) for row in ids]


class Logits(Protocol):
    @property
    def logits(self) -> torch.Tensor: ...


class Forward(Protocol):
    def __call__(self, *, input_ids: torch.Tensor, pixel_values: torch.Tensor, image_sizes: torch.Tensor) -> Logits: ...


def recomputed(tiny: Path, image: Image.Image) -> str:
    net = cast("Forward", cast("object", net_from(str(tiny), None)(torch.float32).eval()))
    inputs = prompted(processor_from(str(tiny), None)(), image)
    ids, made = inputs["input_ids"], list[int]()
    with torch.inference_mode():
        for _ in range(EVERY_TOKEN.most_new):
            found = net(input_ids=ids, pixel_values=inputs["pixel_values"], image_sizes=inputs["image_sizes"])
            made.append(int(found.logits[0, -1].argmax()))
            ids = torch.cat([ids, torch.tensor([[made[-1]]])], 1)
    return " ".join(map(str, made))


def layout(tiny: Path, kernel: Kernel | None, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Layout:
    net = net_from(str(tiny), None)(dtype).to(device).eval()
    net.model.language_model.set_attn_implementation(ATTENTION)
    processor = Spelled(processor_from(str(tiny), None)())
    longest = max(prompted(processor, page)["input_ids"].shape[1] for page in PAGES)
    return Layout(Parts(net, processor, device, dtype), EVERY_TOKEN, longest, kernel)


def read_together(engine: Engine) -> dict[int, str]:
    for slot, page in enumerate(PAGES):
        engine.start(slot, slot, page)
    texts: dict[int, str] = {}
    while engine.active:
        texts.update(engine.advance())
    return texts
