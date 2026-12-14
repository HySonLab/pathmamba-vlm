"""
PathMambaAggregator
===================
Wraps mamba_core (IMM_block + CSS_block) from the mamba_core vendor module.

Groups are sorted by spatial centroid (raster scan) before CSS, giving Mamba
a consistent spatially meaningful sequence to model across forward passes.

Pipeline per slide:
  x_b [N_b, 512]
    -> GPU k-means grouping into K groups
    -> sort groups by spatial centroid (raster scan)
    -> each group processed individually through IMM_block -> [K, 1, 512]
    -> CSS_block.stoken_forward([1, K, 1, 512]) -> [1, K, 512]
    -> mean-pooled bag token [1, 1, 512]

Memory-efficient design: groups are processed one-at-a-time through IMM to avoid
the padded-batch memory explosion that occurs when k-means produces imbalanced
clusters (e.g., one group with 12K out of 40K patches).

Batch support:
  Accepts x [B, N, 512] + patch_mask [B, N].  Slides are processed independently
  (k-means grouping is inherently per-slide).  Outputs are stacked -> [B, K, 512].
  output_mask is None because every output token is real (no padding in output).
"""
from __future__ import annotations

from typing import Optional

import torch

from histovlm.models.aggregators._vendor.mamba_core import CSS_block, IMM_block, Memory
from histovlm.models.aggregators.base import AggregatorOutput, BaseAggregator


class PathMambaAggregator(BaseAggregator):
    def __init__(
        self,
        in_dim: int = 512,
        num_groups: int = 10,
        mask_ratio: float = 0.3,
        act: str = "gelu",
        layer: int = 2,
        use_wikg_prepass: bool = False,
        wikg_topk: int = 6,
        kmeans_input: str = "auto",
        **kwargs,
    ):
        super().__init__()
        self.num_groups = num_groups
        self._return_rich = True

        assert kmeans_input in (
            "auto",
            "coords",
            "features",
        ), f"kmeans_input must be 'auto', 'coords', or 'features', got {kmeans_input!r}"
        self._kmeans_input = kmeans_input

        self.imm = IMM_block(
            in_dim=in_dim,
            n_classes=2,
            dropout=0,
            act=act,
            layer=layer,
            mask_ratio=mask_ratio,
        )
        self.css = CSS_block(dim=512, n_classes=2)
        self.memory = Memory()

        self._wikg = None
        if use_wikg_prepass:
            from histovlm.models.aggregators.wikg import WiKGAggregator

            self._wikg = WiKGAggregator(
                dim_in=in_dim, dim_hidden=in_dim, topk=wikg_topk
            )

    @property
    def output_dim(self) -> int:
        return 512

    # ------------------------------------------------------------------
    # GPU k-means (replaces sklearn on CPU)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _kmeans_gpu(self, x: torch.Tensor, K: int, n_iter: int = 20) -> torch.Tensor:
        """
        Lloyd's k-means fully on GPU.
        x: [N, D]
        Returns: [N] long cluster labels on same device.
        """
        N, D = x.shape
        K = min(K, N)
        x_f = x.float()

        idx = torch.randperm(N, device=x.device)[:K]
        centroids = x_f[idx].clone()  # [K, D]

        for _ in range(n_iter):
            dists = torch.cdist(x_f, centroids)  # [N, K]
            labels = dists.argmin(dim=1)  # [N]

            one_hot = torch.zeros(N, K, device=x.device)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            counts = one_hot.sum(0)  # [K] -- may contain zeros

            # Only move non-empty centroids; empty ones stay at their last
            # position so they can still attract patches in future iterations.
            # (The old code divided by clamp(min=1) which moved empty centroids
            # to the origin -- far from real features -- causing permanent collapse.)
            new_centroids = (one_hot.T @ x_f) / counts.unsqueeze(1).clamp(min=1)
            centroids = torch.where(counts.unsqueeze(1) > 0, new_centroids, centroids)

        return labels

    # ------------------------------------------------------------------
    # Per-slide pipeline
    # ------------------------------------------------------------------
    def _forward_single(
        self,
        x: torch.Tensor,  # [N, 512] -- real patches only
        coords: Optional[torch.Tensor] = None,  # [N, 2]
    ) -> AggregatorOutput:
        N, D = x.shape

        # Select K-Means input based on config
        if self._kmeans_input == "coords":
            assert coords is not None, (
                "kmeans_input='coords' but no coordinates provided. "
                "Set kmeans_input to 'features' or 'auto'."
            )
            feat_for_km = coords
        elif self._kmeans_input == "features":
            feat_for_km = x
        else:  # "auto"
            feat_for_km = coords if coords is not None else x
        labels = self._kmeans_gpu(feat_for_km, self.num_groups)  # [N]

        # Collect per-group tensors with their spatial centroids for sorting.
        # Groups are sorted by centroid coordinates (raster scan: row-first,
        # then column) so CSS receives a spatially meaningful sequence.
        groups, lengths, centroids = [], [], []
        for k in range(int(labels.max().item()) + 1):
            m = labels == k
            if m.any():
                groups.append(x[m])
                lengths.append(int(m.sum()))
                # Compute spatial centroid from coords if available, else
                # fall back to feature-space centroid.
                if coords is not None:
                    centroids.append(coords[m].float().mean(dim=0))
                else:
                    centroids.append(x[m].float().mean(dim=0))

        if not groups:
            groups, lengths = [x], [N]
            if coords is not None:
                centroids = [coords.float().mean(dim=0)]
            else:
                centroids = [x.float().mean(dim=0)]

        # Sort groups by centroid: raster scan (y then x) for spatial coords,
        # or dimension-0 then dimension-1 for feature-space fallback.
        if len(centroids) > 1:
            centroids_t = torch.stack(centroids, dim=0)  # [K, 2] or [K, D]
            sort_keys = centroids_t[:, 0] * 1e6 + centroids_t[:, 1]
            sort_idx = torch.argsort(sort_keys).tolist()
            groups = [groups[i] for i in sort_idx]
            lengths = [lengths[i] for i in sort_idx]

        K_actual = len(groups)

        # Process groups individually through IMM to avoid padded-batch OOM.
        # When k-means is imbalanced (e.g. one group has 12K / 40K patches),
        # the old padded-batch approach allocated [K, max_N_k, d_inner*2] which
        # could exceed GPU memory.  Individual processing trades a small amount
        # of batched-GPU efficiency for guaranteed O(max_group) peak memory.
        group_reps_list: list[torch.Tensor] = []
        for g in groups:
            # g: [N_k, D] -> unsqueeze to [1, N_k, D] for IMM
            rep = self.imm(g.unsqueeze(0))  # [1, 1, 512]
            group_reps_list.append(rep.squeeze(0))  # [1, 512]

        group_reps = torch.cat(group_reps_list, dim=0)  # [K_actual, 1, 512]
        K_reps = group_reps.unsqueeze(0)  # [1, K_actual, 512]

        css_input = K_reps.unsqueeze(2)  # [1, K_actual, 1, 512]
        super_features = self.css.stoken_forward(css_input)  # [1, K_actual, 512]

        # A slide with fewer real patches than num_groups produces K_actual < num_groups.
        # Pad with zeros so every slide always emits exactly num_groups tokens --
        # required for torch.cat across the batch (and across DDP ranks).
        if K_actual < self.num_groups:
            pad_k = self.num_groups - K_actual
            z = torch.zeros(1, pad_k, 512, device=x.device, dtype=super_features.dtype)
            super_features = torch.cat([super_features, z], dim=1)
            K_reps = torch.cat([K_reps, z], dim=1)

        # Mean pooling for bag token (stable baseline).
        bag_token = super_features.mean(dim=1, keepdim=True)  # [1, 1, 512]

        return AggregatorOutput(
            sequence_features=super_features,  # [1, num_groups, 512]
            bag_token=bag_token,
            group_features=K_reps if self._return_rich else None,
        )

    # ------------------------------------------------------------------
    # Batched forward
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> AggregatorOutput:
        """
        x:          [B, N, 512]
        coords:     [B, N, 2] or None
        patch_mask: [B, N] bool -- True = real patch.  None means all real.
        """
        if self._wikg is not None:
            wikg_out = self._wikg(x, coords, patch_mask=patch_mask)
            x = wikg_out.sequence_features

        B = x.shape[0]

        # First pass: compute outputs only for non-empty slides
        results: list = [None] * B
        for b in range(B):
            x_b = x[b]
            c_b = coords[b] if coords is not None else None

            if patch_mask is not None:
                m = patch_mask[b]
                x_b = x_b[m]
                if c_b is not None:
                    c_b = c_b[m]

            if x_b.shape[0] == 0:
                continue  # placeholder filled below

            results[b] = self._forward_single(x_b, c_b)

        # Determine output K from the first non-empty slide
        ref = next((r for r in results if r is not None), None)
        K = ref.sequence_features.shape[1] if ref is not None else self.num_groups
        D = 512
        dev, dt = x.device, x.dtype

        seq_list, bag_list, grp_list = [], [], []
        for b in range(B):
            if results[b] is None:
                seq_list.append(torch.zeros(1, K, D, device=dev, dtype=dt))
                bag_list.append(torch.zeros(1, 1, D, device=dev, dtype=dt))
                if self._return_rich:
                    grp_list.append(torch.zeros(1, K, D, device=dev, dtype=dt))
            else:
                out = results[b]
                seq_list.append(out.sequence_features)
                bag_list.append(out.bag_token)
                if out.group_features is not None:
                    grp_list.append(out.group_features)

        seq = torch.cat(seq_list, dim=0)  # [B, K, 512]
        bag = torch.cat(bag_list, dim=0)  # [B, 1, 512]
        grp = torch.cat(grp_list, dim=0) if grp_list else None

        # output_mask is None: every token in seq is real (no padding in output)
        return AggregatorOutput(
            sequence_features=seq,
            bag_token=bag,
            group_features=grp,
        )
