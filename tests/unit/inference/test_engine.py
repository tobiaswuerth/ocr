from pathlib import Path

import pytest
from PIL import Image

from ocrlayer.core.loops import LOOP_LENGTH
from ocrlayer.inference.engine import EAGER, Ends, Runner, Steps, as_is, complete, kept
from ocrlayer.inference.slots import Kernel
from tests.support.engines import PAGES, layout, read_together, recomputed
from tests.support.fakes import Counted, ListPages
from tests.support.kernels import reference
from tests.support.tiny import NAMES, STOP

END = NAMES.index(STOP)
SPECIAL = 0
ENDS = Ends(frozenset({END}), frozenset({SPECIAL, END}), most_new=41, check=8)


def test_a_page_is_complete_at_its_end_its_length_or_a_loop() -> None:
    assert not complete([7, 8], ENDS)
    assert complete([7, END], ENDS)
    assert complete(list(range(41)), ENDS)
    assert complete([7, 8] * (LOOP_LENGTH // 2), Ends(frozenset(), frozenset(), most_new=4096, check=8))


def test_the_text_stops_at_its_end_without_special_tokens_and_keeps_one_round_of_a_loop() -> None:
    assert kept([7, SPECIAL, 8, END, 9], ENDS) == [7, 8]
    loose = Ends(frozenset(), frozenset(), most_new=4096, check=8)
    assert kept([5, *[7, 8] * (LOOP_LENGTH // 2)], loose) == [5, 7, 8]


@pytest.mark.parametrize("kernel", [None, reference], ids=["masked", "kernel"])
def test_the_engine_reads_what_a_full_recomputation_reads(tiny: Path, kernel: Kernel | None) -> None:
    engine = layout(tiny, kernel).engine(2, EAGER)
    assert read_together(engine) == {at: recomputed(tiny, page) for at, page in enumerate(PAGES)}
    assert engine.free() == [0, 1]


def test_a_freed_slot_takes_the_next_page(tiny: Path) -> None:
    engine = layout(tiny, None).engine(1, EAGER)
    pages = ListPages([*PAGES, PAGES[0]])
    while (taken := pages.take()) is not None:
        engine.start(0, *taken)
        while engine.active:
            for key, text in engine.advance():
                pages.give(key, text)
    first, second = recomputed(tiny, PAGES[0]), recomputed(tiny, PAGES[1])
    assert pages.given == {0: first, 1: second, 2: first}


def test_a_slot_without_a_page_waits(tiny: Path) -> None:
    engine = layout(tiny, None).engine(2, EAGER)
    engine.start(1, 7, PAGES[1])
    found: dict[int, str] = {}
    while engine.active:
        found.update(engine.advance())
    assert found == {7: recomputed(tiny, PAGES[1])}


def test_switching_how_steps_run_mid_read_changes_no_text(tiny: Path) -> None:
    engine = layout(tiny, None).engine(2, EAGER)
    for slot, page in enumerate(PAGES):
        engine.start(slot, slot, page)
    found = dict(engine.advance())
    counted = Counted()
    engine.switch(counted.runner())
    while engine.active:
        found.update(engine.advance())
    assert found == {at: recomputed(tiny, page) for at, page in enumerate(PAGES)}
    assert counted.wrapped == ["step", "steps"]


def test_a_switch_that_fails_mid_capture_keeps_the_steps_and_the_slots_it_had(tiny: Path) -> None:
    engine = layout(tiny, None).engine(2, EAGER)
    for slot, page in enumerate(PAGES):
        engine.start(slot, slot, page)
    found = dict(engine.advance())

    def broken(run: Steps) -> Steps:
        run()
        message = "no C compiler"
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="no C compiler"):
        engine.switch(Runner(as_is, broken))
    while engine.active:
        found.update(engine.advance())
    assert found == {at: recomputed(tiny, page) for at, page in enumerate(PAGES)}


@pytest.mark.parametrize("size", [(56, 14), (14, 56), (1, 1)])
def test_a_page_thinner_than_two_patches_is_read(tiny: Path, size: tuple[int, int]) -> None:
    engine = layout(tiny, None).engine(1, EAGER)
    engine.start(0, 0, Image.new("RGB", size, "white"))
    found: dict[int, str] = {}
    while engine.active:
        found.update(engine.advance())
    assert list(found) == [0]
