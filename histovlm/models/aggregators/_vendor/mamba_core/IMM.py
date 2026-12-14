"""
Intra-Group Masking Mamba (IMM)
Copied verbatim from ref_repo/GMMamba/models/IMM.py.
Import path fixed: 'mamba.mamba_ssm' → vendor shim.

Changes from original:
- BiMamba1/BiMamba2 kept as named attributes for checkpoint compatibility.
- layer > 2: extra blocks stored in extra_layers (freshly initialised).
- mask tensor created on correct device (was CPU).
- forward accepts optional lengths: [B] for padded-batch support.
- masking step is fully vectorised on GPU (no argsort loop).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from histovlm.models.aggregators._vendor.mamba_ssm import BiMamba


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


def _bimamba_block() -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(512),
        BiMamba(d_model=512, d_state=16, d_conv=4, expand=2),
    )


class IMM_block(nn.Module):
    def __init__(
        self, in_dim, n_classes, dropout, act, survival=False, layer=2, mask_ratio=0.2
    ):
        super().__init__()
        self.in_dim = in_dim
        self.norm = nn.LayerNorm(512)
        self.survival = survival
        self.n_classes = n_classes

        # Original two blocks — names kept for checkpoint compatibility
        self.BiMamba1 = _bimamba_block()
        self.BiMamba2 = _bimamba_block()

        # Additional blocks for layer > 2 (freshly initialised; not in old checkpoints)
        self.extra_layers = nn.ModuleList(
            [_bimamba_block() for _ in range(max(layer - 2, 0))]
        )

        self.mask_attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.group_ins_attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.mask_ratio = mask_ratio

        self.apply(initialize_weights)

    def _run_block(self, block: nn.Sequential, h: torch.Tensor) -> torch.Tensor:
        h_res = h
        h = block[0](h)  # LayerNorm
        h = block[1](h)  # BiMamba
        return h + h_res

    def forward(
        self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x:       [B, N, in_dim]
        lengths: [B] actual sequence lengths; positions >= lengths[i] are padding.
                 None means all positions are valid.
        returns: [B, 1, 512]
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, N, _ = x.shape
        h = x.to(self.norm.weight.dtype)

        # First block (masking pass) — loads from old checkpoint as BiMamba1
        h = self._run_block(self.BiMamba1, h)

        # Attention-based masking
        scores = self.mask_attention(self.norm(h)).squeeze(-1)  # [B, N]

        if lengths is not None:
            pad_mask = torch.arange(N, device=x.device).unsqueeze(
                0
            ) >= lengths.unsqueeze(1)
            scores = scores.masked_fill(pad_mask, float("-inf"))

        scores = F.softmax(scores, dim=-1)  # [B, N]

        if lengths is not None:
            # Clamp to [0, lengths-1]: mask 0 patches when a group has only 1 real patch
            n_to_mask = (self.mask_ratio * lengths.float()).long()
            n_to_mask = torch.min(n_to_mask, (lengths - 1).clamp(min=0)).clamp(min=0)
        else:
            n_val = min(max(1, int(self.mask_ratio * N)), N - 1)
            n_to_mask = torch.full((B,), n_val, device=x.device, dtype=torch.long)

        # Push padding positions to the highest ranks so the masking budget
        # applies only to real patches (padding score=0 would steal the budget).
        scores_for_rank = scores.clone()
        if lengths is not None:
            scores_for_rank = scores_for_rank.masked_fill(pad_mask, float("inf"))

        rank = scores_for_rank.argsort(dim=1).argsort(dim=1)  # [B, N]
        keep_mask = rank >= n_to_mask.unsqueeze(1)  # True = keep
        if lengths is not None:
            keep_mask = keep_mask & ~pad_mask

        h = h * keep_mask.unsqueeze(-1)  # zero out masked positions

        # Second block — loads from old checkpoint as BiMamba2
        h = self._run_block(self.BiMamba2, h)

        # Extra blocks for layer > 2 (not in old checkpoints)
        for block in self.extra_layers:
            h = self._run_block(block, h)

        h = self.norm(h)

        # Instance attention pooling
        A = self.group_ins_attention(h).squeeze(-1)  # [B, N]
        A = A.masked_fill(~keep_mask, float("-inf"))
        A = F.softmax(A, dim=-1).unsqueeze(1)  # [B, 1, N]
        return torch.bmm(A, h)  # [B, 1, 512]
