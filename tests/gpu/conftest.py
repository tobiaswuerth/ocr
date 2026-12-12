from pathlib import Path

import pytest
import torch

from tests.tiny import tiny_model

NO_GPU = "the gpu session needs an NVIDIA GPU that PyTorch can see: run it on a machine with one"


@pytest.fixture(scope="session", autouse=True)
def gpu() -> None:
    if not torch.cuda.is_available():
        pytest.fail(NO_GPU)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tiny_model(tmp_path_factory.mktemp("tiny"))
