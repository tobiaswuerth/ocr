import torch
from torch.nn.functional import scaled_dot_product_attention

from ocrlayer.inference.slots import Spans


def reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, spans: Spans, /) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    for row in range(spans.starts_q.numel() - 1):
        start, used = int(spans.starts_k[row]), int(spans.used[row])
        keys = key[start : start + used].transpose(0, 1)[None]
        values = value[start : start + used].transpose(0, 1)[None]
        asked = query[row : row + 1].transpose(0, 1)[None]
        found = scaled_dot_product_attention(asked, keys, values, scale=spans.scale, enable_gqa=True)
        rows.append(found[0].transpose(0, 1))
    return torch.cat(rows)
