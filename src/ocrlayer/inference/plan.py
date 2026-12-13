from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from ocrlayer.core.errors import ReaderError
from ocrlayer.inference.engine import Ends, Engine, Runner
from ocrlayer.inference.parts import Parts
from ocrlayer.inference.slots import Kernel, Shape, Slots

GIB = 2**30
CAPTURE_STEPS = 2
GAIN = 0.15
COMPILE_SECONDS = 35.0
CPU_SLOTS = 2
MPS_RESERVE = 4 * GIB
TOO_LITTLE_MEMORY = (
    "the GPU has {:.1f} GiB to spare, too little to read a page: close other programs using it or pass --device cpu"
)


@dataclass(frozen=True, slots=True)
class Machine:
    cuda: Callable[[], bool]
    mps: Callable[[], bool]
    memory: Callable[[], tuple[int, int]]
    emptied: Callable[[], None]
    peak_reset: Callable[[], None]
    allocated: Callable[[], int]
    peak: Callable[[], int]
    mps_budget: Callable[[], int]
    mps_allocated: Callable[[], int]


@dataclass(frozen=True, slots=True)
class Layout:
    parts: Parts
    ends: Ends
    longest_prompt: int
    kernel: Kernel | None

    def shape(self, count: int) -> Shape:
        text = self.parts.net.config.text_config
        length = self.longest_prompt + self.ends.most_new + self.ends.check * (1 + CAPTURE_STEPS) + 1
        return Shape(text.num_hidden_layers, count, length, text.num_key_value_heads, text.head_dim)

    @property
    def bytes_per_slot(self) -> int:
        return self.shape(1).bytes_per_slot(self.parts.dtype)

    def engine(self, count: int, runner: Runner) -> Engine:
        parts = self.parts
        return Engine(parts, Slots(self.shape(count), parts.device, parts.dtype, self.kernel), self.ends, runner)


@dataclass(frozen=True, slots=True)
class Budget:
    reserve: Callable[[Layout, Machine, Image.Image], int]
    free: Callable[[Layout, Machine], int]


def _no_reserve(_layout: Layout, _machine: Machine, _blank: Image.Image) -> int:
    return 0


def _cpu_free(layout: Layout, _machine: Machine) -> int:
    return CPU_SLOTS * layout.bytes_per_slot


def _mps_reserve(_layout: Layout, _machine: Machine, _blank: Image.Image) -> int:
    return MPS_RESERVE


def _mps_free(_layout: Layout, machine: Machine) -> int:
    return machine.mps_budget() - machine.mps_allocated()


CPU_BUDGET = Budget(_no_reserve, _cpu_free)
MPS_BUDGET = Budget(_mps_reserve, _mps_free)


def slots_for(layout: Layout, machine: Machine, budget: Budget, most: int, blank: Image.Image) -> int:
    reserve = budget.reserve(layout, machine, blank)
    free = budget.free(layout, machine)
    count = min(most, (free - reserve) // layout.bytes_per_slot)
    if count < 1:
        raise ReaderError(TOO_LITTLE_MEMORY.format(free / GIB))
    return count


def worth_compiling(expected_pages: int, seconds_per_page: float) -> bool:
    return expected_pages * seconds_per_page * GAIN > COMPILE_SECONDS
