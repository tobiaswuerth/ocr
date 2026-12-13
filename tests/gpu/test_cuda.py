import importlib
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils import flop_counter

from ocrlayer.core.settings import Settings
from ocrlayer.inference.cuda import COMPILED, CUDA_BUDGET, FASTER, GRAPHED, flash
from ocrlayer.inference.engine import EAGER, Runner
from ocrlayer.inference.plan import GIB, slots_for
from ocrlayer.inference.reader import LONGEST, MACHINE, loaded
from tests.support.engines import PAGES, layout, read_together
from tests.support.fakes import ListPages, machine

pytestmark = pytest.mark.gpu
LINES = ("The river ran past the old stone garden.", "Every lantern by the bridge was lit at dusk.")


@pytest.mark.parametrize("runner", [GRAPHED, COMPILED], ids=["graphed", "compiled"])
def test_the_graphed_flash_engine_reads_what_the_eager_engine_reads(tiny: Path, runner: Runner) -> None:
    fast = layout(tiny, flash, "cuda", torch.bfloat16).engine(2, runner)
    slow = layout(tiny, None, "cuda", torch.bfloat16).engine(2, EAGER)
    assert read_together(fast) == read_together(slow)


def test_compiling_is_offered_where_triton_is() -> None:
    assert FASTER is COMPILED


def test_switching_to_the_compiled_step_mid_read_changes_no_text(tiny: Path) -> None:
    engine = layout(tiny, flash, "cuda", torch.bfloat16).engine(2, GRAPHED)
    for slot, page in enumerate(PAGES):
        engine.start(slot, slot, page)
    found = dict(engine.advance())
    engine.switch(COMPILED)
    while engine.active:
        found.update(engine.advance())
    assert found == read_together(layout(tiny, None, "cuda", torch.bfloat16).engine(2, EAGER))


def test_the_gpu_reads_as_many_pages_as_its_free_memory_holds(tiny: Path) -> None:
    planned = layout(tiny, flash, "cuda", torch.bfloat16)
    count = slots_for(planned, MACHINE, CUDA_BUDGET, 1 << 20, Image.new("RGB", (56, 56), "white"))
    free, _ = torch.cuda.mem_get_info()
    assert 1 <= count <= free // planned.bytes_per_slot


def test_the_model_leaves_a_sixth_of_the_gpu_free_for_the_display_and_other_programs(tiny: Path) -> None:
    planned = layout(tiny, flash, "cuda", torch.bfloat16)
    room = CUDA_BUDGET.free(planned, machine(memory=(20 * GIB, 24 * GIB)))
    crowded = CUDA_BUDGET.free(planned, machine(memory=(3 * GIB, 24 * GIB)))
    assert (room, crowded) == (16 * GIB, 0)


def test_a_closed_reader_hands_its_gpu_memory_back() -> None:
    before = torch.cuda.memory_reserved()
    reader = loaded(Settings(batch=2))
    assert torch.cuda.memory_reserved() > before
    reader.close()
    assert torch.cuda.memory_reserved() <= before


def typed_page() -> Image.Image:
    page = Image.new("RGB", (LONGEST * 3 // 4, LONGEST), "white")
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(size=36)
    for at, line in enumerate(LINES):
        draw.text((100, 150 + 80 * at), line, fill="black", font=font)
    return page


@pytest.mark.timeout(300)
def test_the_real_model_reads_a_typed_page_with_the_gpu_full() -> None:
    reader = loaded(Settings())
    pages = ListPages([typed_page()] * 3)
    reader.read(pages)
    assert reader.batch > 1
    assert sorted(pages.given) == [0, 1, 2]
    assert all(line in pages.given[0] for line in LINES)
    assert pages.given[0] == pages.given[1] == pages.given[2]


def test_loading_the_flash_kernel_prints_no_triton_warning(caplog: pytest.LogCaptureFixture) -> None:
    _ = importlib.reload(flop_counter)
    assert [record.getMessage() for record in caplog.records if record.name == flop_counter.__name__] == []


def test_measuring_the_workspace_hands_back_every_byte_it_took(tiny: Path) -> None:
    planned = layout(tiny, flash, "cuda", torch.bfloat16)
    before = torch.cuda.memory_allocated()
    _ = CUDA_BUDGET.reserve(planned, MACHINE, Image.new("RGB", (LONGEST, LONGEST), "white"))
    assert torch.cuda.memory_allocated() == before
