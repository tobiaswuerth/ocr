import shutil
from collections.abc import Callable

import torch

from ocrlayer.core.settings import Devices
from ocrlayer.inference.plan import Machine
from ocrlayer.inference.reader import CPU, CUDA, MACHINE, MPS

NO_CUDA_BUILD = (
    "This PyTorch cannot use your NVIDIA GPU: reinstall with `uv tool install ocr-layers --torch-backend auto`"
)


def nvidia_driver(which: Callable[[str], str | None] = shutil.which) -> bool:
    return which("nvidia-smi") is not None


def devices(
    machine: Machine = MACHINE,
    *,
    cuda_build: bool = torch.version.cuda is not None,
    nvidia: Callable[[], bool] = nvidia_driver,
) -> Devices:
    usable = (*(name for name, there in ((CUDA, machine.cuda), (MPS, machine.mps)) if there()), CPU)
    return Devices(usable, NO_CUDA_BUILD if not cuda_build and nvidia() else "")
