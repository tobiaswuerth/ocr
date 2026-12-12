from pathlib import Path

import pytest
from PIL import Image

from ocrlayer.core.errors import ReaderError
from ocrlayer.inference.plan import CPU_BUDGET, CPU_SLOTS, GIB, MPS_BUDGET, MPS_RESERVE, slots_for
from tests.engines import EVERY_TOKEN, layout
from tests.fakes import machine

BLANK = Image.new("RGB", (8, 8))


def test_a_slot_holds_the_keys_and_values_of_the_longest_page_in_every_layer(tiny: Path) -> None:
    planned = layout(tiny, None)
    shape = planned.shape(3)
    assert (shape.count, shape.length) == (3, planned.longest_prompt + EVERY_TOKEN.most_new + EVERY_TOKEN.check + 1)
    assert planned.bytes_per_slot == 2 * shape.layers * shape.length * shape.heads * shape.dim * 4


@pytest.mark.parametrize("most, count", [(64, CPU_SLOTS), (1, 1)])
def test_the_cpu_reads_a_few_pages_at_once(tiny: Path, most: int, count: int) -> None:
    assert slots_for(layout(tiny, None), machine(), CPU_BUDGET, most, BLANK) == count


def test_an_apple_gpu_reads_as_many_pages_as_its_free_memory_holds(tiny: Path) -> None:
    planned = layout(tiny, None)
    free = MPS_RESERVE + 7 * planned.bytes_per_slot + planned.bytes_per_slot // 2
    assert slots_for(planned, machine(mps_free=free), MPS_BUDGET, 64, BLANK) == 7
    assert slots_for(planned, machine(mps_free=free), MPS_BUDGET, 5, BLANK) == 5


def test_a_gpu_without_room_for_one_page_says_so(tiny: Path) -> None:
    with pytest.raises(ReaderError, match=r"has 1\.0 GiB free, too little to read a page"):
        _ = slots_for(layout(tiny, None), machine(mps_free=GIB), MPS_BUDGET, 64, BLANK)
