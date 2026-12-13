import pytest

from ocrlayer.core.settings import Devices
from ocrlayer.inference.devices import NO_CUDA_BUILD, devices, nvidia_driver
from tests.support.fakes import machine


@pytest.mark.parametrize(
    "cuda, mps, usable",
    [(True, False, ("cuda", "cpu")), (False, True, ("mps", "cpu")), (False, False, ("cpu",))],
)
def test_the_devices_offered_are_those_pytorch_can_use_fastest_first(
    *, cuda: bool, mps: bool, usable: tuple[str, ...]
) -> None:
    assert devices(machine(cuda=cuda, mps=mps), cuda_build=True, nvidia=lambda: True) == Devices(usable)


@pytest.mark.parametrize(
    "cuda_build, nvidia, hint", [(False, True, NO_CUDA_BUILD), (False, False, ""), (True, True, "")]
)
def test_an_nvidia_gpu_a_cpu_build_of_pytorch_cannot_use_is_pointed_out(
    *, cuda_build: bool, nvidia: bool, hint: str
) -> None:
    assert devices(machine(), cuda_build=cuda_build, nvidia=lambda: nvidia).hint == hint


def test_an_nvidia_driver_is_known_by_its_nvidia_smi_on_the_path() -> None:
    assert nvidia_driver(lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    assert not nvidia_driver(lambda _: None)
