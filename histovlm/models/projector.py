"""
Projector models that map aggregator output → LLM embedding space.

SimpleProjector:        depth-layer MLP, works with any aggregator.
PooledProjector:        adaptive avg-pool token compression → MLP.
                        Mirrors the AdaptiveAvgPool1dLayer defined in SlideChat
                        (xtuner/model/llava.py) but properly wired in.
                        Reduces N visual tokens to a fixed num_visual_tokens
                        before the LLM, eliminating quadratic attention cost.
HierarchicalProjector:  3-stream MLP + scale embeddings.

Switch via config: projector.type = 'simple' | 'pooled' | 'hierarchical' | 'hierarchical_mem'
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def build_projector(config: dict, visual_dim: int, llm_dim: int) -> nn.Module:
    ptype = config.get("type", "hierarchical")
    depth = config.get("depth", 2)
    if ptype == "simple":
        return SimpleProjector(visual_dim, llm_dim, depth)
    elif ptype == "pooled":
        num_visual_tokens = config.get("num_visual_tokens", 256)
        return PooledProjector(visual_dim, llm_dim, num_visual_tokens, depth)
    elif ptype == "hierarchical":
        return HierarchicalProjector(visual_dim, llm_dim, depth)
    elif ptype == "hierarchical_mem":
        return HierarchicalMemProjector(visual_dim, llm_dim, depth)
    else:
        raise ValueError(f"Unknown projector type '{ptype}'")


class SimpleProjector(nn.Module):
    """
    depth=2 default:  Linear(D_in→D_llm) + GELU + Linear(D_llm→D_llm)
    Input:  [B, M, D_in]
    Output: [B, M, D_llm]
    """

    def __init__(self, visual_dim: int, llm_dim: int, depth: int = 2):
        super().__init__()
        layers = [nn.Linear(visual_dim, llm_dim), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(llm_dim, llm_dim), nn.GELU()]
        # Remove final GELU
        if layers[-1].__class__.__name__ == "GELU":
            layers = layers[:-1]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.model(x)


class PooledProjector(nn.Module):
    """
    Reduces N visual tokens to num_visual_tokens via group mean-pooling,
    then projects to the LLM embedding dimension with a depth-layer MLP.

    Uses reshape+mean instead of F.adaptive_avg_pool1d: the adaptive CUDA
    kernel hits a sharedMemPerBlock limit during backward at large reduction
    ratios (e.g. 10240→256), causing a hard crash. Reshape+mean is pure
    PyTorch tensor ops with no custom CUDA kernel.

    N is trimmed to the nearest multiple of num_visual_tokens before pooling
    (e.g. 10240 / 256 = 40 exactly — no trimming needed for the default).

    Input:  [B, N, D_in]
    Output: [B, num_visual_tokens, D_llm]
    """

    def __init__(
        self,
        visual_dim: int,
        llm_dim: int,
        num_visual_tokens: int = 256,
        depth: int = 2,
    ):
        super().__init__()
        self.num_visual_tokens = num_visual_tokens
        self.mlp = SimpleProjector(visual_dim, llm_dim, depth)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # x: [B, N, D]
        B, N, D = x.shape
        K = self.num_visual_tokens
        if N != K:
            # Trim to the nearest multiple of K, then fold and mean
            trim = (N // K) * K
            x = x[:, :trim, :].reshape(B, K, trim // K, D).mean(dim=2)
        return self.mlp(x)  # [B, K, D_llm]


class HierarchicalProjector(nn.Module):
    """
    3-stream MLP for PathMambaVLM rich output.
    Expects AggregatorOutput with sequence_features, bag_token, group_features.
    Each stream gets its own MLP + a learned scale_embedding (to distinguish streams).

    Output: [B, K+G+1, D_llm]  (patch_tokens + group_tokens + bag_token)
    """

    def __init__(self, visual_dim: int, llm_dim: int, depth: int = 2):
        super().__init__()

        def _mlp():
            layers = [nn.Linear(visual_dim, llm_dim), nn.GELU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(llm_dim, llm_dim), nn.GELU()]
            if layers[-1].__class__.__name__ == "GELU":
                layers = layers[:-1]
            return nn.Sequential(*layers)

        self.mlp_seq = _mlp()  # for sequence_features (CSS super-features)
        self.mlp_group = _mlp()  # for group_features (IMM per-group summaries)
        self.mlp_bag = _mlp()  # for bag_token

        # Learned scale position embedding: 3 streams (seq=0, group=1, bag=2)
        self.scale_embed = nn.Embedding(3, llm_dim)

    def forward(
        self,
        sequence_features: torch.Tensor,
        group_features: Optional[torch.Tensor] = None,
        bag_token: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        sequence_features: [B, M, D]
        group_features:    [B, K, D] or None → falls back to empty
        bag_token:         [B, 1, D] or None → falls back to empty
        Returns: [B, M+K+1, D_llm]
        """
        tokens = []

        proj_seq = self.mlp_seq(sequence_features) + self.scale_embed.weight[0]
        tokens.append(proj_seq)

        if group_features is not None:
            proj_group = self.mlp_group(group_features) + self.scale_embed.weight[1]
            tokens.append(proj_group)

        if bag_token is not None:
            proj_bag = self.mlp_bag(bag_token) + self.scale_embed.weight[2]
            tokens.append(proj_bag)

        return torch.cat(tokens, dim=1)


class HierarchicalMemProjector(nn.Module):
    """
    4-stream MLP for PathMambaMemAggregator output.
    Streams: sequence_features (CSS), group_features (raw IMM), bag_token, dmb_features.

    Output: [B, K + K + 1 + mem_size, D_llm]
    """

    def __init__(self, visual_dim: int, llm_dim: int, depth: int = 2):
        super().__init__()

        def _mlp():
            layers = [nn.Linear(visual_dim, llm_dim), nn.GELU()]
            for _ in range(depth - 1):
                layers += [nn.Linear(llm_dim, llm_dim), nn.GELU()]
            if layers[-1].__class__.__name__ == "GELU":
                layers = layers[:-1]
            return nn.Sequential(*layers)

        self.mlp_seq = _mlp()  # sequence_features (CSS super-features)
        self.mlp_group = _mlp()  # group_features (raw IMM per-group summaries)
        self.mlp_bag = _mlp()  # bag_token (attention-pooled global)
        self.mlp_dmb = _mlp()  # dmb_features (memory bank slots)

        # scale embeddings: seq=0, group=1, bag=2, dmb=3
        self.scale_embed = nn.Embedding(4, llm_dim)

    def forward(
        self,
        sequence_features: torch.Tensor,
        group_features: Optional[torch.Tensor] = None,
        bag_token: Optional[torch.Tensor] = None,
        dmb_features: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        sequence_features: [B, K, D]
        group_features:    [B, K, D] or None
        bag_token:         [B, 1, D] or None
        dmb_features:      [B, mem_size, D] or None
        Returns: [B, K + K + 1 + mem_size, D_llm]
        """
        tokens = []

        tokens.append(self.mlp_seq(sequence_features) + self.scale_embed.weight[0])

        if group_features is not None:
            tokens.append(self.mlp_group(group_features) + self.scale_embed.weight[1])

        if bag_token is not None:
            tokens.append(self.mlp_bag(bag_token) + self.scale_embed.weight[2])

        if dmb_features is not None:
            tokens.append(self.mlp_dmb(dmb_features) + self.scale_embed.weight[3])

        return torch.cat(tokens, dim=1)
