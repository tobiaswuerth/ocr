import itertools
from collections.abc import Callable
from pathlib import Path
from typing import override

import pytest
import torch
from PIL import Image

from ocrlayer.core.errors import ReaderError
from ocrlayer.core.phases import Phase
from ocrlayer.core.settings import Settings
from ocrlayer.inference.engine import EAGER, Runner, Steps, as_is
from ocrlayer.inference.plan import CPU_SLOTS
from ocrlayer.inference.reader import (
    LONGEST,
    MODEL,
    OUT_OF_MEMORY,
    LightOnReader,
    Loadable,
    Loading,
    device_of,
    loaded,
    net_from,
    processor_from,
)
from tests.support.engines import PAGES, layout
from tests.support.fakes import Counted, ListPages, machine


def tiny_loading(tiny: Path) -> Loading:
    return Loading(net_from(str(tiny), None), processor_from(str(tiny), None))


def tiny_reader(tiny: Path, batch: int | None = None) -> LightOnReader:
    return loaded(Settings(device="cpu", batch=batch), machine(), tiny_loading(tiny))


@pytest.mark.parametrize("cuda, mps, device", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_picks_the_fastest_device_there_is(*, cuda: bool, mps: bool, device: str) -> None:
    assert device_of("auto", machine(cuda=cuda, mps=mps)) == device


@pytest.mark.parametrize("asked, said", [("cuda", "PyTorch sees no CUDA GPU"), ("mps", "no Apple GPU")])
def test_asking_for_a_device_there_is_not_says_what_to_do(asked: str, said: str) -> None:
    with pytest.raises(ReaderError, match=said):
        _ = device_of(asked, machine())


def test_the_cpu_reads_a_few_pages_at_once_unless_told_fewer(tiny: Path) -> None:
    assert (tiny_reader(tiny).device, tiny_reader(tiny).batch) == ("cpu", CPU_SLOTS)
    assert tiny_reader(tiny, 1).batch == 1


def test_the_reader_names_its_model_and_resolution(tiny: Path) -> None:
    reader = tiny_reader(tiny)
    assert reader.model.startswith(f"{MODEL}@")
    assert reader.longest == LONGEST


def test_every_page_is_read_while_slots_free_up(tiny: Path) -> None:
    pages = ListPages([*PAGES, *PAGES])
    tiny_reader(tiny).read(pages)
    assert sorted(pages.given) == [0, 1, 2, 3]
    assert pages.given[0] == pages.given[2]
    assert pages.given[1] == pages.given[3]


def test_a_stopped_reader_takes_no_page(tiny: Path) -> None:
    pages = ListPages(list(PAGES), stopped=True)
    tiny_reader(tiny).read(pages)
    assert (pages.taken, pages.given) == (0, {})


class Overflowing(ListPages):
    @override
    def take(self) -> tuple[int, Image.Image] | None:
        raise torch.OutOfMemoryError


def test_running_out_of_gpu_memory_says_what_to_do(tiny: Path) -> None:
    with pytest.raises(ReaderError, match=OUT_OF_MEMORY):
        tiny_reader(tiny).read(Overflowing(list(PAGES)))


def test_a_model_that_cannot_be_fetched_says_it_needs_the_internet() -> None:
    def offline(_: torch.dtype) -> Loadable:
        message = "no connection"
        raise OSError(message)

    loading = Loading(offline, processor_from("unused", None))
    with pytest.raises(ReaderError, match=r"could not be loaded \(no connection\): the first run downloads it"):
        _ = loaded(Settings(device="cpu"), machine(), loading)


def ticking(seconds: int) -> Callable[[], float]:
    ticks = itertools.count(0, seconds)
    return lambda: float(next(ticks))


@pytest.mark.parametrize("expected, wrapped", [(10_000, ["step", "steps"]), (0, [])], ids=["many", "few"])
def test_the_reader_compiles_only_when_the_pages_expected_repay_it(
    tiny: Path, expected: int, wrapped: list[str]
) -> None:
    counted = Counted()
    reader = LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", counted.runner(), ticking(10))
    pages = ListPages([*PAGES, *PAGES, *PAGES], expected=expected)
    reader.read(pages)
    reader.read(ListPages(list(PAGES), expected=expected))
    assert sorted(pages.given) == list(range(6))
    assert counted.wrapped == wrapped
    assert pages.told == ([Phase.COMPILING, Phase.READING] if wrapped else [])


def test_a_page_no_longer_wanted_frees_its_slot_for_the_next(tiny: Path) -> None:
    every = ListPages([*PAGES, *PAGES])
    LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", None).read(every)
    pages = ListPages([*PAGES, *PAGES], unwanted=frozenset({0}))
    LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", None).read(pages)
    assert pages.given == {key: every.given[key] for key in (1, 2, 3)}
    assert all(isinstance(text, str) for text in every.given.values())


@pytest.mark.parametrize("expected, compiles", [(47, True), (46, False)])
def test_the_reader_compiles_when_seconds_a_page_times_pages_expected_repay_compiling(
    tiny: Path, *, expected: int, compiles: bool
) -> None:
    ticks = itertools.count(100, 10)
    reader = LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", Counted().runner(), lambda: float(next(ticks)))
    pages = ListPages(list(PAGES), expected=expected)
    reader.read(pages)
    assert pages.told == ([Phase.COMPILING, Phase.READING] if compiles else [])


def test_a_compile_that_fails_reads_on_uncompiled_says_so_and_is_not_tried_again(
    tiny: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(_: Steps) -> Steps:
        message = "no C compiler"
        raise RuntimeError(message)

    expected = ListPages([*PAGES, *PAGES, *PAGES])
    LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", None).read(expected)
    reader = LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", Runner(as_is, broken), ticking(10))
    pages, again = ListPages([*PAGES, *PAGES, *PAGES], expected=10_000), ListPages(list(PAGES), expected=10_000)
    reader.read(pages)
    reader.read(again)
    assert pages.given == expected.given
    assert pages.told == [Phase.COMPILING, Phase.UNCOMPILED]
    assert again.told == []
    assert "no C compiler" in caplog.text


def test_a_closed_reader_lets_its_engine_go(tiny: Path) -> None:
    reader = LightOnReader(layout(tiny, None).engine(2, EAGER), "cpu", None)
    reader.close()
    with pytest.raises(AttributeError):
        reader.read(ListPages([]))
