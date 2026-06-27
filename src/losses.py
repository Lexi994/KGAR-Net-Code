from __future__ import annotations

import torch
import torch.nn.functional as F


def confusable_relation_loss(prototypes: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Pull knowledge prototypes of confusable classes closer in cosine space."""
    if edge_index is None or edge_index.numel() == 0:
        return prototypes.sum() * 0.0

    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")

    src, dst = edge_index[0].long(), edge_index[1].long()
    src_proto = prototypes[src]
    dst_proto = prototypes[dst]
    cosine = F.cosine_similarity(src_proto, dst_proto, dim=-1)
    return (1.0 - cosine).mean()

