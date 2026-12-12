from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import pytest
import torch
from PIL import Image
from transformers import StoppingCriteriaList

from ocrlayer.core.errors import ReaderError
from ocrlayer.core.loops import LOOP_LENGTH
from ocrlayer.core.settings import Settings
from ocrlayer.inference.reader import (
    GIB,
    LONGEST,
    MODEL,
    MODEL_BYTES,
    MOST_BATCH,
    MOST_NEW_TOKENS,
    PAGE_BYTES,
    PROMPT,
    LightOnReader,
    Loadable,
    Loading,
    Machine,
    Parts,
    batch_for,
    device_of,
    loaded,
)

IMAGE_TOKEN, PAD, END = 9, 0, 1
PER_IMAGE, WIDTH = 2, 3


def machine(*, cuda: bool = False, mps: bool = False, free: int = 0) -> Machine:
    return Machine(lambda: cuda, lambda: mps, lambda: (free, free), lambda: None)


@dataclass(frozen=True, slots=True)
class FakeFeatures:
    pooler_output: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class FakeConfig:
    image_token_id: int = IMAGE_TOKEN


@dataclass(slots=True)
class FakeTokenizer:
    all_special_ids: list[int] = field(default_factory=lambda: [PAD, END])
    padding_side: str = "right"


@dataclass(slots=True)
class FakeProcessor:
    tokenizer: FakeTokenizer = field(default_factory=FakeTokenizer)
    asked: list[Sequence[Sequence[Mapping[str, object]]]] = field(
        default_factory=list[Sequence[Sequence[Mapping[str, object]]]]
    )

    def apply_chat_template(
        self, conversation: Sequence[Sequence[Mapping[str, object]]], **options: object
    ) -> Mapping[str, torch.Tensor]:
        assert options == {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "processor_kwargs": {"padding": True},
        }
        self.asked.append(conversation)
        count = len(conversation)
        ids = torch.tensor([[IMAGE_TOKEN] * PER_IMAGE + [5]] * count)
        sizes = torch.tensor([[2, 2]] * count)
        shades = [float(cast("Image.Image", parts[0]["image"]).tobytes()[0]) for parts in _contents(conversation)]
        pixels = torch.tensor(shades).reshape(count, 1, 1, 1).expand(count, 3, 2, 2)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pixels, "image_sizes": sizes}

    def batch_decode(self, ids: Sequence[Sequence[int]], *, skip_special_tokens: bool) -> list[str]:
        assert skip_special_tokens
        return [" ".join(f"w{token}" for token in row) for row in ids]


def _contents(conversation: Sequence[Sequence[Mapping[str, object]]]) -> list[list[dict[str, object]]]:
    return [cast("list[dict[str, object]]", messages[0]["content"]) for messages in conversation]


def _embedding(ids: torch.Tensor) -> torch.Tensor:
    return torch.zeros(*ids.shape, WIDTH)


@dataclass(slots=True)
class FakeNet:
    script: Callable[[int], list[int]]
    fits: int = 1000
    config: FakeConfig = field(default_factory=FakeConfig)
    batches: list[int] = field(default_factory=list[int])
    steps: list[int] = field(default_factory=list[int])
    placed: list[torch.Tensor] = field(default_factory=list[torch.Tensor])

    def get_image_features(
        self, *, pixel_values: torch.Tensor, image_sizes: torch.Tensor, return_dict: bool
    ) -> FakeFeatures:
        assert return_dict
        assert pixel_values.shape[0] == image_sizes.shape[0] == 1
        return FakeFeatures((torch.full((PER_IMAGE, WIDTH), float(pixel_values[0, 0, 0, 0]) + 1),))

    def get_input_embeddings(self) -> Callable[[torch.Tensor], torch.Tensor]:
        return _embedding

    def _stopped(self, made: list[list[int]], stopping: StoppingCriteriaList) -> list[bool]:
        found = stopping(cast("torch.LongTensor", torch.tensor(made)), None)
        return [bool(each) for each in found]

    def generate(self, **inputs: object) -> torch.Tensor:
        embedded = cast("torch.Tensor", inputs["inputs_embeds"])
        count = embedded.shape[0]
        self.batches.append(count)
        if count > self.fits:
            message = "CUDA out of memory"
            raise torch.OutOfMemoryError(message)
        self.placed.append(embedded[:, :PER_IMAGE, 0])
        assert inputs["max_new_tokens"] == MOST_NEW_TOKENS
        wanted = [self.script(int(embedded[row, 0, 0]) - 1) for row in range(count)]
        made: list[list[int]] = [[] for _ in range(count)]
        done = [False] * count
        while not all(done) and len(made[0]) < MOST_NEW_TOKENS:
            for row in range(count):
                step = len(made[row])
                made[row].append(PAD if done[row] else (wanted[row] + [END])[min(step, len(wanted[row]))])
                done[row] = done[row] or made[row][-1] == END
            done = [
                was or now
                for was, now in zip(
                    done, self._stopped(made, cast("StoppingCriteriaList", inputs["stopping_criteria"])), strict=True
                )
            ]
        self.steps.append(len(made[0]))
        return torch.tensor(made)


def reader(net: FakeNet, batch: int = 4) -> LightOnReader:
    return LightOnReader(Parts(net, FakeProcessor(), "cpu", torch.float32), batch, machine())


def pages(count: int) -> list[Image.Image]:
    return [Image.new("RGB", (4, 4), (shade, shade, shade)) for shade in range(count)]


def test_each_page_gets_its_own_text_without_special_tokens() -> None:
    net = FakeNet(lambda page: [10 + page, 20 + page])
    assert reader(net).read(pages(3)) == ["w10 w20", "w11 w21", "w12 w22"]
    assert [[float(each) for each in row] for row in net.placed[0]] == [[1, 1], [2, 2], [3, 3]]


def test_a_looping_page_stops_early_and_keeps_one_round() -> None:
    def script(page: int) -> list[int]:
        return [5, *([7, 8] * MOST_NEW_TOKENS)] if page == 0 else [30, 31]

    net = FakeNet(script)
    first, second = reader(net).read(pages(2))
    assert first == "w5 w7 w8"
    assert second == "w30 w31"
    assert net.steps[0] < LOOP_LENGTH * 2


def test_a_batch_too_big_for_the_gpu_is_read_in_halves_and_kept_smaller() -> None:
    net = FakeNet(lambda page: [10 + page], fits=2)
    read = reader(net, batch=5)
    assert read.read(pages(5)) == ["w10", "w11", "w12", "w13", "w14"]
    assert net.batches == [5, 2, 3, 1, 2]
    assert read.batch == 1


def test_a_single_page_too_big_for_the_gpu_says_so() -> None:
    with pytest.raises(ReaderError, match="ran out of memory reading a single page"):
        _ = reader(FakeNet(lambda _: [1], fits=0)).read(pages(1))


def test_the_prompt_asks_for_boxes_around_each_block() -> None:
    processor = FakeProcessor()
    parts = Parts(FakeNet(lambda _: [1]), processor, "cpu", torch.float32)
    _ = LightOnReader(parts, 1, machine()).read(pages(1))
    ((message,),) = processor.asked[0]
    assert cast("list[dict[str, object]]", message["content"])[1] == {"type": "text", "text": PROMPT}


def test_the_reader_names_its_model_and_resolution() -> None:
    read = reader(FakeNet(lambda _: [1]))
    assert read.model.startswith(f"{MODEL}@")
    assert read.longest == LONGEST


@pytest.mark.parametrize("cuda, mps, device", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_picks_the_fastest_device_there_is(*, cuda: bool, mps: bool, device: str) -> None:
    assert device_of("auto", machine(cuda=cuda, mps=mps)) == device


def test_asking_for_a_device_there_is_not_says_what_to_do() -> None:
    with pytest.raises(ReaderError, match="install a CUDA build"):
        _ = device_of("cuda", machine())
    with pytest.raises(ReaderError, match="Apple GPU"):
        _ = device_of("mps", machine())
    assert device_of("cpu", machine()) == "cpu"
    assert device_of("cuda", machine(cuda=True)) == "cuda"


@pytest.mark.parametrize(
    "free, batch",
    [(0, 1), (MODEL_BYTES + PAGE_BYTES * 3, 3), (MODEL_BYTES + PAGE_BYTES * 3 - 1, 2), (64 * GIB, MOST_BATCH)],
)
def test_the_batch_fits_the_free_gpu_memory(free: int, batch: int) -> None:
    assert batch_for("cuda", machine(free=free)) == batch


def test_other_devices_read_few_pages_at_once() -> None:
    assert batch_for("mps", machine()) == 4
    assert batch_for("cpu", machine()) == 2


@dataclass(slots=True)
class FakeGeneration:
    do_sample: bool = True
    temperature: float | None = 0.2
    top_p: float | None = 0.9
    top_k: int | None = 0


@dataclass(slots=True)
class Movable(FakeNet):
    moved: list[str] = field(default_factory=list[str])
    generation_config: FakeGeneration = field(default_factory=FakeGeneration)

    def to(self, device: str, /) -> "Movable":
        self.moved.append(device)
        return self

    def eval(self) -> "Movable":
        return self


def test_loading_puts_the_model_on_the_device_in_its_precision() -> None:
    net = Movable(lambda _: [1])
    dtypes: list[torch.dtype] = []

    def made(dtype: torch.dtype) -> Loadable:
        dtypes.append(dtype)
        return net

    processor = FakeProcessor()
    loading = Loading(made, lambda: processor)
    on_gpu = loaded(Settings(), machine(cuda=True, free=64 * GIB), loading)
    on_cpu = loaded(Settings(device="cpu", batch=7), machine(cuda=True), loading)
    assert (on_gpu.device, on_gpu.batch, on_cpu.device, on_cpu.batch) == ("cuda", MOST_BATCH, "cpu", 7)
    assert dtypes == [torch.bfloat16, torch.float32]
    assert net.moved == ["cuda", "cpu"]
    assert net.generation_config == FakeGeneration(do_sample=False, temperature=None, top_p=None, top_k=None)
    assert processor.tokenizer.padding_side == "left"


def test_a_model_that_cannot_be_fetched_says_it_needs_the_internet() -> None:
    def offline(_: torch.dtype) -> Loadable:
        message = "We couldn't connect to 'https://huggingface.co'"
        raise OSError(message)

    loading = Loading(offline, FakeProcessor)
    with pytest.raises(ReaderError, match="first run downloads it"):
        _ = loaded(Settings(device="cpu"), machine(), loading)
