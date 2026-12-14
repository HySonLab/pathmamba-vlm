"""
Group Memory module.

GroupMemory is a fixed-size priority queue that stores the most confident group
representations across groups. Each new group is enriched via cross-attention
with the bank before CSS processing, addressing Mamba's cross-group forgetting.

Components:
  GroupMemory  — priority-queue memory with cross-attention read
  GroupHead    — confidence score MLP for eviction ranking
  AttentionPool — learned attention pooling (replaces mean for bag token)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupMemory(nn.Module):
    def __init__(self, dim: int = 512, mem_size: int = 3, num_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.mem_size = mem_size

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

        self._bank_feats: torch.Tensor | None = None
        self._bank_conf: torch.Tensor | None = None
        self._filled: int = 0

    def reset(self, device: torch.device, dtype: torch.dtype) -> None:
        # Use model weight dtype so bank feats always match norm/attn weights,
        # regardless of input dtype (e.g. bf16 input vs float32 aggregator).
        weight_dtype = self.norm_kv.weight.dtype
        self._bank_feats = torch.zeros(
            self.mem_size, self.dim, device=device, dtype=weight_dtype
        )
        self._bank_conf = torch.full(
            (self.mem_size,), -1.0, device=device, dtype=weight_dtype
        )
        self._filled = 0

    def read(self, f_gr: torch.Tensor) -> torch.Tensor:
        """
        f_gr: [1, dim] — current group representation
        Returns: [1, dim] — memory-enriched representation
        """
        if self._filled == 0:
            return f_gr

        wdtype = self.norm_q.weight.dtype
        # .clone() breaks the view relationship with _bank_feats so that the
        # in-place write() call later in the same loop iteration does not
        # increment the version counter of the tensor saved by LayerNorm/
        # MultiheadAttention for backward (which would raise "modified by an
        # inplace operation").
        #
        # .detach() prevents gradients from flowing through the bank back to
        # all previously-processed groups.  Without this, processing K=20
        # groups sequentially creates a K-step gradient chain through
        # cross-attention, causing grad_norm spikes (10-25x) and training
        # instability.  The bank acts as a fixed context per step — only the
        # query (current group) and cross-attn weights receive gradients.
        filled = (
            self._bank_feats[: self._filled].clone().detach().to(wdtype)
        )  # [filled, dim]
        q = self.norm_q(f_gr.to(wdtype).unsqueeze(0))  # [1, 1, dim]
        kv = self.norm_kv(filled.unsqueeze(0))  # [1, filled, dim]
        attn_out, _ = self.cross_attn(q, kv, kv)  # [1, 1, dim]
        attn_out = attn_out.squeeze(0)  # [1, dim]

        g = self.gate(torch.cat([f_gr.to(wdtype), attn_out], dim=-1))  # [1, dim]
        out = g * attn_out + (1 - g) * f_gr.to(wdtype)
        return out.to(f_gr.dtype)

    def write(self, f_cgr: torch.Tensor, confidence: float) -> None:
        stored = f_cgr.detach()
        if self._filled < self.mem_size:
            self._bank_feats[self._filled] = stored
            self._bank_conf[self._filled] = confidence
            self._filled += 1
        else:
            idx = int(self._bank_conf[: self._filled].argmin().item())
            if confidence > self._bank_conf[idx].item():
                self._bank_feats[idx] = stored
                self._bank_conf[idx] = confidence

    def final_state(self) -> torch.Tensor:
        return self._bank_feats.unsqueeze(0).clone()  # [1, mem_size, dim]


class GroupHead(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, f_cgr: torch.Tensor) -> torch.Tensor:
        # f_cgr: [1, dim] → [1, 1]
        return self.mlp(f_cgr.unsqueeze(0)).squeeze(0)


class AttentionPool(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, K, dim] → [B, 1, dim]
        w = F.softmax(self.attn(x), dim=1)  # [B, K, 1]
        return (w * x).sum(dim=1, keepdim=True)
