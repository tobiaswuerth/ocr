from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, cast, final, override

import torch
from PIL import Image
from transformers import (
    LightOnOcrForConditionalGeneration,
    LightOnOcrProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.utils import logging as transformers_logging

from ocrlayer.core.errors import ReaderError
from ocrlayer.core.loops import LOOP_LENGTH, looping, without_loop
from ocrlayer.core.settings import AUTO, Settings

MODEL = "lightonai/LightOnOCR-3-1B"
REVISION = "23d544085c886bbdace647bcfab91203299417e2"
PROMPT = "grounding"
LONGEST = 1540
MOST_NEW_TOKENS = 4096
LOOP_STEP = 16
CUDA, MPS, CPU = "cuda", "mps", "cpu"
DEVICES = (CUDA, MPS, CPU)
MOST_BATCH = 16
SMALL_BATCHES = MappingProxyType({MPS: 4, CPU: 2})
GIB = 2**30
MODEL_BYTES = 3 * GIB
PAGE_BYTES = GIB // 3
UNAVAILABLE = MappingProxyType(
    {
        CUDA: "PyTorch sees no CUDA GPU: install a CUDA build of PyTorch (see the README) or pass --device cpu",
        MPS: "PyTorch sees no Apple GPU (MPS): pass --device cpu",
    }
)
OUT_OF_MEMORY = "the GPU ran out of memory reading a single page: close other programs using it or pass --device cpu"
UNLOADABLE = "{} could not be loaded ({}): the first run downloads it, so it needs the internet"


class Features(Protocol):
    @property
    def pooler_output(self) -> Sequence[torch.Tensor]: ...


class Config(Protocol):
    @property
    def image_token_id(self) -> int: ...


class Embedding(Protocol):
    def __call__(self, ids: torch.Tensor, /) -> torch.Tensor: ...


class Model(Protocol):
    @property
    def config(self) -> Config: ...

    def get_image_features(
        self, *, pixel_values: torch.Tensor, image_sizes: torch.Tensor, return_dict: bool
    ) -> Features: ...

    def get_input_embeddings(self) -> Embedding: ...

    def generate(self, **inputs: object) -> torch.Tensor: ...


class Tokenizer(Protocol):
    padding_side: str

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
class Machine:
    cuda: Callable[[], bool]
    mps: Callable[[], bool]
    memory: Callable[[], tuple[int, int]]
    emptied: Callable[[], None]


MACHINE = Machine(
    torch.cuda.is_available, torch.backends.mps.is_available, torch.cuda.mem_get_info, torch.cuda.empty_cache
)


@final
class _Looped(StoppingCriteria):
    @override
    def __call__(
        self, input_ids: torch.LongTensor, scores: tuple[torch.Tensor] | None, **kwargs: object
    ) -> torch.BoolTensor:
        checked = input_ids.shape[1] % LOOP_STEP == 0
        found = [checked and looping([int(token) for token in row[-LOOP_LENGTH:]]) for row in input_ids]
        return cast("torch.BoolTensor", torch.tensor(found, dtype=torch.bool, device=input_ids.device))


def device_of(asked: str, machine: Machine) -> str:
    if asked == AUTO:
        return CUDA if machine.cuda() else MPS if machine.mps() else CPU
    available = {CUDA: machine.cuda, MPS: machine.mps}.get(asked, lambda: True)
    if not available():
        raise ReaderError(UNAVAILABLE[asked])
    return asked


def batch_for(device: str, machine: Machine) -> int:
    if device != CUDA:
        return SMALL_BATCHES[device]
    free, _ = machine.memory()
    return max(1, min(MOST_BATCH, (free - MODEL_BYTES) // PAGE_BYTES))


@dataclass(frozen=True, slots=True)
class Parts:
    net: Model
    processor: Processor
    device: str
    dtype: torch.dtype


@final
class LightOnReader:
    __slots__ = ("_dtype", "_machine", "_net", "_processor", "batch", "device")

    model = f"{MODEL}@{REVISION[:8]}"
    longest = LONGEST

    def __init__(self, parts: Parts, batch: int, machine: Machine) -> None:
        self._net, self._processor, self._dtype, self._machine = parts.net, parts.processor, parts.dtype, machine
        self.device, self.batch = parts.device, batch

    def _embedded(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        ids = inputs["input_ids"].to(self.device)
        features = [
            self._net.get_image_features(
                pixel_values=inputs["pixel_values"][at : at + 1].to(self.device, self._dtype),
                image_sizes=inputs["image_sizes"][at : at + 1],
                return_dict=True,
            ).pooler_output[0]
            for at in range(ids.shape[0])
        ]
        embedded = self._net.get_input_embeddings()(ids)
        placed = (ids == self._net.config.image_token_id).unsqueeze(-1)
        return embedded.masked_scatter(placed, torch.cat(features).to(embedded.dtype))

    def _read(self, images: Sequence[Image.Image]) -> list[str]:
        inputs = self._processor.apply_chat_template(
            [
                [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
                for image in images
            ],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
        with torch.inference_mode():
            made = self._net.generate(
                inputs_embeds=self._embedded(inputs),
                attention_mask=inputs["attention_mask"].to(self.device),
                max_new_tokens=MOST_NEW_TOKENS,
                stopping_criteria=StoppingCriteriaList([_Looped()]),
            )
        special = set(self._processor.tokenizer.all_special_ids)
        rows = [[int(token) for token in row if int(token) not in special] for row in made]
        return self._processor.batch_decode([list(without_loop(row)) for row in rows], skip_special_tokens=True)

    def read(self, images: Sequence[Image.Image]) -> list[str]:
        try:
            return self._read(images)
        except torch.OutOfMemoryError as full:
            self._machine.emptied()
            if len(images) == 1:
                raise ReaderError(OUT_OF_MEMORY) from full
        half = len(images) // 2
        self.batch = half
        return self.read(images[:half]) + self.read(images[half:])


@dataclass(frozen=True, slots=True)
class Loading:
    net: Callable[[torch.dtype], "Loadable"]
    processor: Callable[[], Processor]


class GenerationSettings(Protocol):
    do_sample: bool
    temperature: float | None
    top_p: float | None
    top_k: int | None


class Loadable(Model, Protocol):
    @property
    def generation_config(self) -> GenerationSettings: ...

    def to(self, device: str, /) -> "Loadable": ...

    def eval(self) -> "Loadable": ...


class LoadNet(Protocol):
    def __call__(self, source: str, /, *, revision: str | None, dtype: torch.dtype) -> object: ...


class LoadProcessor(Protocol):
    def __call__(self, source: str, /, *, revision: str | None) -> object: ...


def net_from(source: str, revision: str | None) -> Callable[[torch.dtype], Loadable]:
    load = cast("LoadNet", LightOnOcrForConditionalGeneration.from_pretrained)
    return lambda dtype: cast("Loadable", load(source, revision=revision, dtype=dtype))


def processor_from(source: str, revision: str | None) -> Callable[[], Processor]:
    load = cast("LoadProcessor", LightOnOcrProcessor.from_pretrained)
    return lambda: cast("Processor", load(source, revision=revision))


LOADING = Loading(net_from(MODEL, REVISION), processor_from(MODEL, REVISION))


def loaded(settings: Settings, machine: Machine = MACHINE, loading: Loading = LOADING) -> LightOnReader:
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    device = device_of(settings.device, machine)
    dtype = torch.bfloat16 if device == CUDA else torch.float32
    try:
        net, processor = loading.net(dtype), loading.processor()
    except OSError as missing:
        raise ReaderError(UNLOADABLE.format(MODEL, missing)) from missing
    settings_of = net.generation_config
    settings_of.do_sample, settings_of.temperature, settings_of.top_p, settings_of.top_k = False, None, None, None
    processor.tokenizer.padding_side = "left"
    placed = net.to(device).eval()
    return LightOnReader(Parts(placed, processor, device, dtype), settings.batch or batch_for(device, machine), machine)
