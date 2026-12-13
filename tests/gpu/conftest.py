import pytest
import torch

NO_GPU = "the gpu session needs an NVIDIA GPU that PyTorch can see: run it on a machine with one"


@pytest.fixture(scope="session", autouse=True)
def gpu() -> None:
    if not torch.cuda.is_available():
        pytest.fail(NO_GPU)
