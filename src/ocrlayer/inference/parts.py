from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from PIL import Image

from ocrlayer.inference.slots import Slots

PROMPT = "grounding"


class Features(Protocol):
    @property
    def pooler_output(self) -> Sequence[torch.Tensor]: ...


class TextConfig(Protocol):
    @property
    def num_hidden_layers(self) -> int: ...

    @property
    def num_key_value_heads(self) -> int: ...

    @property
    def head_dim(self) -> int: ...


class Config(Protocol):
    @property
    def image_token_id(self) -> int: ...

    @property
    def text_config(self) -> TextConfig: ...


class Embedding(Protocol):
    def __call__(self, ids: torch.Tensor, /) -> torch.Tensor: ...


class Hidden(Protocol):
    @property
    def last_hidden_state(self) -> torch.Tensor: ...


class Language(Protocol):
    def __call__(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: dict[str, None],
        position_ids: torch.Tensor,
        use_cache: bool,
        slots: Slots,
    ) -> Hidden: ...

    def set_attn_implementation(self, name: str, /) -> None: ...


class Inner(Protocol):
    @property
    def language_model(self) -> Language: ...


class Head(Protocol):
    def __call__(self, hidden: torch.Tensor, /) -> torch.Tensor: ...


class Model(Protocol):
    @property
    def config(self) -> Config: ...

    @property
    def model(self) -> Inner: ...

    @property
    def lm_head(self) -> Head: ...

    def get_image_features(
        self, *, pixel_values: torch.Tensor, image_sizes: torch.Tensor, return_dict: bool
    ) -> Features: ...

    def get_input_embeddings(self) -> Embedding: ...


class Tokenizer(Protocol):
    @property
    def all_special_ids(self) -> list[int]: ...


class Processor(Protocol):
    @property
    def tokenizer(self) -> Tokenizer: ...

    def apply_chat_template(
        self, conversation: Sequence[Sequence[Mapping[str, object]]], **options: object
    ) -> Mapping[str, torch.Tensor]: ...

    def batch_decode(self, ids: Sequence[Sequence[int]], *, skip_special_tokens: bool) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class Parts:
    net: Model
    processor: Processor
    device: str
    dtype: torch.dtype


def prompted(processor: Processor, image: Image.Image) -> Mapping[str, torch.Tensor]:
    return processor.apply_chat_template(
        [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )


def embedded(parts: Parts, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    net = parts.net
    ids = inputs["input_ids"].to(parts.device)
    features = net.get_image_features(
        pixel_values=inputs["pixel_values"].to(parts.device, parts.dtype),
        image_sizes=inputs["image_sizes"],
        return_dict=True,
    ).pooler_output[0]
    words = net.get_input_embeddings()(ids)
    return words.masked_scatter((ids == net.config.image_token_id).unsqueeze(-1), features.to(words.dtype))
