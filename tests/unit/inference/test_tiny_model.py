from pathlib import Path

import pytest
from PIL import Image

from ocrlayer.core.settings import Settings
from ocrlayer.inference.reader import Loading, Machine, loaded, net_from, processor_from
from tests.tiny import tiny_model

NO_GPU = Machine(lambda: False, lambda: False, lambda: (0, 0), lambda: None)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_model(tmp_path_factory.mktemp("tiny"))


def test_the_real_model_classes_read_pages_end_to_end(tiny: Path) -> None:
    loading = Loading(net_from(str(tiny), None), processor_from(str(tiny), None))
    reader = loaded(Settings(device="cpu", batch=2), NO_GPU, loading)
    pages = [Image.new("RGB", (60, 40), (200, 200, 200)), Image.new("RGB", (30, 70), (20, 20, 20))]
    first, second = reader.read(pages)
    assert isinstance(first, str)
    assert isinstance(second, str)
    assert (reader.device, reader.batch) == ("cpu", 2)


def test_one_page_reads_like_it_does_in_a_batch(tiny: Path) -> None:
    loading = Loading(net_from(str(tiny), None), processor_from(str(tiny), None))
    reader = loaded(Settings(device="cpu"), NO_GPU, loading)
    page = Image.new("RGB", (60, 40), (200, 200, 200))
    other = Image.new("RGB", (30, 70), (20, 20, 20))
    assert reader.read([page]) == reader.read([page, other])[:1]
