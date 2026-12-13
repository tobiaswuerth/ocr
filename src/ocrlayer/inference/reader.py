import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, cast, final

import torch
from PIL import Image
from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
from transformers.utils import logging as transformers_logging

from ocrlayer.core.errors import ReaderError
from ocrlayer.core.phases import Phase
from ocrlayer.core.settings import AUTO, Settings
from ocrlayer.inference.cuda import CUDA_BUDGET, FASTER, GRAPHED, flash
from ocrlayer.inference.engine import EAGER, Ends, Engine, Runner
from ocrlayer.inference.parts import Model, Parts, Processor, prompted
from ocrlayer.inference.plan import CPU_BUDGET, MPS_BUDGET, Layout, Machine, slots_for, worth_compiling
from ocrlayer.inference.slots import ATTENTION, Kernel

MODEL = "lightonai/LightOnOCR-3-1B"
REVISION = "23d544085c886bbdace647bcfab91203299417e2"
LONGEST = 1540
MOST_NEW_TOKENS = 4096
CHECK = 16
CUDA, MPS, CPU = "cuda", "mps", "cpu"
DEVICES = (CUDA, MPS, CPU)
MOST_SLOTS = 64
KERNELS: MappingProxyType[str, Kernel] = MappingProxyType({CUDA: flash})
RUNNERS: MappingProxyType[str, Runner] = MappingProxyType({CUDA: GRAPHED})
# What hands a closed model's memory back to the driver, which PyTorch otherwise keeps for its own next use.
FREES: MappingProxyType[str, Callable[[], None]] = MappingProxyType(
    {CUDA: torch.cuda.empty_cache, MPS: torch.mps.empty_cache}
)
FASTER_RUNNERS: MappingProxyType[str, Runner | None] = MappingProxyType({CUDA: FASTER})
BUDGETS = MappingProxyType({CUDA: CUDA_BUDGET, MPS: MPS_BUDGET, CPU: CPU_BUDGET})
UNAVAILABLE = MappingProxyType(
    {
        CUDA: "PyTorch sees no CUDA GPU: install a CUDA build of PyTorch (see the README) or pass --device cpu",
        MPS: "PyTorch sees no Apple GPU (MPS): pass --device cpu",
    }
)
OUT_OF_MEMORY = "the GPU ran out of memory: close other programs using it, or pass a smaller --batch or --device cpu"
UNLOADABLE = "{} could not be loaded ({}): the first run downloads it, so it needs the internet"


class Pages(Protocol):
    @property
    def stopped(self) -> bool: ...

    @property
    def expected(self) -> int: ...

    def take(self) -> tuple[int, Image.Image] | None: ...

    def give(self, key: int, text: str, /) -> None: ...

    def wanted(self, key: int, /) -> bool: ...

    def tell(self, phase: Phase, /) -> None: ...


MACHINE = Machine(
    torch.cuda.is_available,
    torch.backends.mps.is_available,
    torch.cuda.mem_get_info,
    torch.cuda.empty_cache,
    torch.cuda.reset_peak_memory_stats,
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.mps.recommended_max_memory,
    torch.mps.driver_allocated_memory,
)


def _nothing() -> None:
    pass


def device_of(asked: str, machine: Machine) -> str:
    if asked == AUTO:
        return CUDA if machine.cuda() else MPS if machine.mps() else CPU
    available = {CUDA: machine.cuda, MPS: machine.mps}.get(asked, lambda: True)
    if not available():
        raise ReaderError(UNAVAILABLE[asked])
    return asked


def within_memory[T](work: Callable[[], T]) -> T:
    try:
        return work()
    except torch.OutOfMemoryError as full:
        raise ReaderError(OUT_OF_MEMORY) from full


@final
class LightOnReader:
    __slots__ = ("_clock", "_engine", "_faster", "_free", "batch", "device")

    model = f"{MODEL}@{REVISION[:8]}"
    longest = LONGEST

    def __init__(
        self, engine: Engine, device: str, faster: Runner | None, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self._engine, self.device, self.batch = engine, device, engine.count
        self._faster, self._clock = faster, clock
        self._free = FREES.get(device, _nothing)

    def read(self, pages: Pages, /) -> None:
        within_memory(lambda: self._serve(pages))

    def close(self) -> None:
        del self._engine  # with its weights, caches and CUDA graphs
        self._free()

    def _serve(self, pages: Pages) -> None:
        engine = self._engine
        began, done = self._clock(), 0
        try:
            while not pages.stopped:
                engine.clear(pages.wanted)
                for slot in engine.free():
                    taken = pages.take()
                    if taken is None:
                        break
                    engine.start(slot, *taken)
                if not engine.active:
                    return
                for key, text in engine.advance():
                    pages.give(key, text)
                    done += 1
                if done >= engine.count:
                    self._speed_up(pages, (self._clock() - began) / done)
        finally:
            engine.clear()

    def _speed_up(self, pages: Pages, seconds_per_page: float) -> None:
        if self._faster is None or not worth_compiling(pages.expected, seconds_per_page):
            return
        faster, self._faster = self._faster, None
        pages.tell(Phase.COMPILING)
        try:
            self._engine.switch(faster)
        except Exception:
            # Compiling only speeds reading up: the pages read on as before, and the log says why it failed.
            logging.getLogger(__name__).exception("compiling the model failed")
            pages.tell(Phase.UNCOMPILED)
            return
        pages.tell(Phase.READING)


@dataclass(frozen=True, slots=True)
class Loading:
    net: Callable[[torch.dtype], "Loadable"]
    processor: Callable[[], Processor]


class GenerationSettings(Protocol):
    @property
    def eos_token_id(self) -> int | list[int] | None: ...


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


def _ends(net: Loadable, processor: Processor) -> Ends:
    stops = net.generation_config.eos_token_id
    listed = [] if stops is None else [stops] if isinstance(stops, int) else stops
    return Ends(frozenset(listed), frozenset(processor.tokenizer.all_special_ids), MOST_NEW_TOKENS, CHECK)


def loaded(settings: Settings, machine: Machine = MACHINE, loading: Loading = LOADING) -> LightOnReader:
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    device = device_of(settings.device, machine)
    dtype = torch.bfloat16 if device == CUDA else torch.float32
    try:
        net, processor = loading.net(dtype), loading.processor()
    except OSError as missing:
        raise ReaderError(UNLOADABLE.format(MODEL, missing)) from missing
    placed = net.to(device).eval()
    placed.model.language_model.set_attn_implementation(ATTENTION)
    blank = Image.new("RGB", (LONGEST, LONGEST), "white")
    longest_prompt = prompted(processor, blank)["input_ids"].shape[1]
    parts = Parts(placed, processor, device, dtype)
    layout = Layout(parts, _ends(placed, processor), longest_prompt, KERNELS.get(device))
    count = within_memory(lambda: slots_for(layout, machine, BUDGETS[device], settings.batch or MOST_SLOTS, blank))
    engine = within_memory(lambda: layout.engine(count, RUNNERS.get(device, EAGER)))
    return LightOnReader(engine, device, FASTER_RUNNERS.get(device))
