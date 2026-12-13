import gc
import os
from collections.abc import Callable
from importlib.util import find_spec
from types import MappingProxyType
from typing import cast

import torch
from PIL import Image
from torch.nn.attention.varlen import varlen_attn

from ocrlayer.inference.engine import EAGER, Runner, Step, as_is
from ocrlayer.inference.plan import Budget, Layout, Machine
from ocrlayer.inference.slots import Spans

MARGIN = 2**29
# The model leaves one part in this many of the GPU's memory to the display and other programs: on a fuller GPU
# Windows moves memory out to the RAM, which slowed reading 25-fold on a 24 GB GPU at 97% use (at 78% and at 89%, it
# read at full speed).
SPARED = 6


def graphed(step: Callable[[], None]) -> Callable[[], None]:
    warming = torch.cuda.Stream()
    warming.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warming):
        step()
    torch.cuda.current_stream().wait_stream(warming)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    return graph.replay


def compiled(step: Step) -> Step:
    # Triton 3.9 warns on every start that its default for fusing floating-point operations will change; the
    # compiled step was measured with fusion on, the default it keeps.
    _ = os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    return torch.compile(step, dynamic=False)


def flash(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, spans: Spans, /) -> torch.Tensor:
    found = varlen_attn(
        query,
        key,
        value,
        spans.starts_q,
        spans.starts_k,
        1,
        spans.longest,
        scale=spans.scale,
        enable_gqa=True,
        seqused_k=spans.used,
    )
    return cast("torch.Tensor", found)


def _workspace(layout: Layout, machine: Machine, blank: Image.Image) -> int:
    probe = layout.engine(1, EAGER)
    machine.peak_reset()
    before = machine.allocated()
    probe.start(0, 0, blank)
    used = machine.peak() - before
    del probe
    _ = gc.collect()  # the probe engine refers to itself: free its memory before the free memory is measured
    return used + MARGIN


def _free(_layout: Layout, machine: Machine) -> int:
    machine.emptied()
    free, total = machine.memory()
    return max(0, free - total // SPARED)


CUDA_BUDGET = Budget(_workspace, _free)


# Inductor compiles through Triton: CUDA builds of PyTorch bring it on Linux, the triton-windows package on Windows.
GRAPHED = Runner(as_is, graphed)
COMPILED = Runner(compiled, graphed)
FASTER: Runner | None = MappingProxyType({True: COMPILED, False: None})[find_spec("triton") is not None]
