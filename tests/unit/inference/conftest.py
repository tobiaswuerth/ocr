from pathlib import Path

import pytest
import torch

from tests.tiny import tiny_model

# pytest-xdist runs a worker per core already: PyTorch's own pool of a thread per core in every worker oversubscribes
# the cores until the tiny model's tests take seconds instead of a fifth of one.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_model(tmp_path_factory.mktemp("tiny"))
