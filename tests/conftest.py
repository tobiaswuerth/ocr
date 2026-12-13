from collections.abc import Iterator
from pathlib import Path

import pytest
from hypothesis import settings

from tests.support.stores import GUARD
from tests.support.tiny import tiny_model

# The gate draws the same examples on every run, as Hypothesis does on CI. Before a release the property tests run once
# more on fresh examples (pytest --hypothesis-profile=fresh); a failure prints the blob that reproduces it.
settings.register_profile("fresh", settings.get_profile("ci"), derandomize=False)
settings.load_profile("ci")


@pytest.fixture(autouse=True)
def _no_store_touched() -> Iterator[None]:
    yield
    found = GUARD.taken()
    assert not found, f"the test touched what may be someone's documents: {found}"


@pytest.fixture(scope="session")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_model(tmp_path_factory.mktemp("tiny"))
