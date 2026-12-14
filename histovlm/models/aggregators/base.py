from abc import ABC, abstractmethod
from typing import NamedTuple, Optional

import torch
import torch.nn as nn


class AggregatorOutput(NamedTuple):
    """NamedTuple so DeepSpeed ZeRO-3 can traverse tensors during backward hooks."""

    sequence_features: torch.Tensor  # [B, M, D] — visual tokens for the projector
    bag_token: Optional[
        torch.Tensor
    ] = None  # [B, 1, D] — global slide token (for L_bag)
    group_features: Optional[torch.Tensor] = None  # [B, K, D] per-group summaries (IMM)
    topk_patches: Optional[torch.Tensor] = None  # [B, topk, D] top-attended patches
    # True = real token, False = padding. None means all positions are real.
    output_mask: Optional[torch.Tensor] = None  # [B, M] bool
    dmb_features: Optional[torch.Tensor] = None  # [B, mem_size, D] dynamic memory bank
    group_logits: Optional[torch.Tensor] = None  # [B, K, 1] per-group confidence


class BaseAggregator(ABC, nn.Module):
    """Common interface for all WSI patch aggregators."""

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> AggregatorOutput:
        """
        x:          [B, N, D_in=512]  — pre-extracted patch features (may be padded)
        coords:     [B, N, 2]         — spatial (row, col) coordinates (optional)
        patch_mask: [B, N] bool       — True = real patch, False = zero-padding.
                                        None means all N positions are real.
        """
        ...

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Dimensionality of sequence_features (D in the output)."""
        ...
