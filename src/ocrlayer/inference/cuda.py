from collections.abc import Callable
from typing import cast

import torch
from PIL import Image
from torch.nn.attention.varlen import varlen_attn

from ocrlayer.inference.engine import eager
from ocrlayer.inference.plan import Budget, Layout, Machine
from ocrlayer.inference.slots import Spans

MARGIN = 2**29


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
    probe = layout.engine(1, eager)
    machine.peak_reset()
    before = machine.allocated()
    probe.start(0, 0, blank)
    used = machine.peak() - before
    probe.clear()
    return used + MARGIN


def _free(_layout: Layout, machine: Machine) -> int:
    machine.emptied()
    free, _ = machine.memory()
    return free


CUDA_BUDGET = Budget(_workspace, _free)
