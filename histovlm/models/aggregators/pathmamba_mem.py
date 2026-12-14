"""
PathMambaMemAggregator
======================
Extends PathMambaAggregator with a Group Memory between IMM and CSS.

The key difference from PathMambaAggregator: IMM groups are processed sequentially
(not batched) so the GroupMemory can accumulate and propagate information across groups.

Groups are sorted by spatial centroid (raster scan) before the sequential loop,
ensuring deterministic memory enrichment order and spatially meaningful CSS input.

Pipeline per slide:
  x_b [N, 512]
    -> GPU k-means -> K groups
    -> sort groups by spatial centroid (raster scan)
    -> for each group: IMM -> GroupMemory.read -> GroupHead -> GroupMemory.write
    -> CSS on enriched reps -> mean-pooled bag token -> GroupMemory final state

Token count: K + 1 + mem_size (vs original K + K + 1)
"""
from __future__ import annotations

from typing import Optional

import torch

from histovlm.models.aggregators._vendor.mamba_core import CSS_block, IMM_block, Memory
from histovlm.models.aggregators.base import AggregatorOutput, BaseAggregator
from histovlm.models.aggregators.group_memory import GroupHead, GroupMemory


class PathMambaMemAggregator(BaseAggregator):
    def __init__(
        self,
        in_dim: int = 512,
        num_groups: int = 10,
        mask_ratio: float = 0.3,
        act: str = "gelu",
        layer: int = 2,
        mem_size: int = 3,
        mem_heads: int = 8,
        use_wikg_prepass: bool = False,
        wikg_topk: int = 6,
        kmeans_input: str = "auto",
        **kwargs,
    ):
        super().__init__()
        self.num_groups = num_groups
        self.mem_size = mem_size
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

        self.dmb = GroupMemory(dim=512, mem_size=mem_size, num_heads=mem_heads)
        self.group_head = GroupHead(dim=512)

        self._wikg = None
        if use_wikg_prepass:
            from histovlm.models.aggregators.wikg import WiKGAggregator

            self._wikg = WiKGAggregator(
                dim_in=in_dim, dim_hidden=in_dim, topk=wikg_topk
            )

    @property
    def output_dim(self) -> int:
        return 512

    @torch.no_grad()
    def _kmeans_gpu(self, x: torch.Tensor, K: int, n_iter: int = 20) -> torch.Tensor:
        N, D = x.shape
        K = min(K, N)
        x_f = x.float()

        idx = torch.randperm(N, device=x.device)[:K]
        centroids = x_f[idx].clone()

        for _ in range(n_iter):
            dists = torch.cdist(x_f, centroids)
            labels = dists.argmin(dim=1)

            one_hot = torch.zeros(N, K, device=x.device)
            one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
            counts = one_hot.sum(0)

            new_centroids = (one_hot.T @ x_f) / counts.unsqueeze(1).clamp(min=1)
            centroids = torch.where(counts.unsqueeze(1) > 0, new_centroids, centroids)

        return labels

    def _forward_single(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> AggregatorOutput:
        N, D = x.shape
        device, dtype = x.device, x.dtype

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
        labels = self._kmeans_gpu(feat_for_km, self.num_groups)

        # Collect per-group tensors with their spatial centroids for sorting.
        # Groups are sorted by centroid coordinates (raster scan: row-first,
        # then column) so the sequential memory loop fills the bank deterministically
        # and CSS receives a spatially meaningful sequence.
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

        self.dmb.reset(device=device, dtype=dtype)

        enriched_reps = []
        raw_reps = []
        group_logits = []

        for i, g in enumerate(groups):
            g_padded = g.unsqueeze(0)
            len_t = torch.tensor([lengths[i]], device=device, dtype=torch.long)
            f_gr = self.imm(g_padded, lengths=len_t).squeeze(1)  # [1, 512]
            raw_reps.append(f_gr)

            f_cgr = self.dmb.read(f_gr)  # [1, 512]
            conf = self.group_head(f_cgr)  # [1, 1]
            group_logits.append(conf)
            self.dmb.write(f_cgr, conf.detach().item())
            enriched_reps.append(f_cgr)

        K_reps_raw = torch.stack(raw_reps, dim=1)  # [1, K_actual, 512]
        K_reps_enr = torch.stack(enriched_reps, dim=1)  # [1, K_actual, 512]
        g_logits = torch.stack(group_logits, dim=1)  # [1, K_actual, 1]

        css_input = K_reps_enr.unsqueeze(2)  # [1, K, 1, 512]
        super_features = self.css.stoken_forward(css_input)  # [1, K, 512]

        if K_actual < self.num_groups:
            pad_k = self.num_groups - K_actual
            # Use the output tensors' dtype (bf16 after model layers), not
            # the input dtype (float32 from x_pad), to avoid a float32/bf16
            # mismatch in downstream operations.
            z = torch.zeros(1, pad_k, 512, device=device, dtype=super_features.dtype)
            super_features = torch.cat([super_features, z], dim=1)
            K_reps_raw = torch.cat(
                [
                    K_reps_raw,
                    torch.zeros(1, pad_k, 512, device=device, dtype=K_reps_raw.dtype),
                ],
                dim=1,
            )
            g_logits = torch.cat(
                [
                    g_logits,
                    torch.zeros(1, pad_k, 1, device=device, dtype=g_logits.dtype),
                ],
                dim=1,
            )

        bag_token = super_features.mean(dim=1, keepdim=True)  # [1, 1, 512]
        dmb_features = self.dmb.final_state()  # [1, mem_size, 512]

        return AggregatorOutput(
            sequence_features=super_features,
            bag_token=bag_token,
            group_features=K_reps_raw,
            dmb_features=dmb_features,
            group_logits=g_logits,
        )

    def forward(
        self,
        x: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> AggregatorOutput:
        if self._wikg is not None:
            wikg_out = self._wikg(x, coords, patch_mask=patch_mask)
            x = wikg_out.sequence_features

        B = x.shape[0]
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
                continue

            results[b] = self._forward_single(x_b, c_b)

        ref = next((r for r in results if r is not None), None)
        K = ref.sequence_features.shape[1] if ref is not None else self.num_groups
        D = 512
        dev = x.device
        # Derive dtype from model-layer outputs (bf16), not from x (which comes
        # from x_pad created without an explicit dtype and is float32).
        dt = ref.sequence_features.dtype if ref is not None else x.dtype

        seq_list, bag_list, grp_list, dmb_list, logits_list = [], [], [], [], []
        for b in range(B):
            if results[b] is None:
                seq_list.append(torch.zeros(1, K, D, device=dev, dtype=dt))
                bag_list.append(torch.zeros(1, 1, D, device=dev, dtype=dt))
                grp_list.append(torch.zeros(1, K, D, device=dev, dtype=dt))
                dmb_list.append(torch.zeros(1, self.mem_size, D, device=dev, dtype=dt))
                logits_list.append(torch.zeros(1, K, 1, device=dev, dtype=dt))
            else:
                out = results[b]
                seq_list.append(out.sequence_features)
                bag_list.append(out.bag_token)
                if out.group_features is not None:
                    grp_list.append(out.group_features)
                dmb_list.append(out.dmb_features)
                logits_list.append(out.group_logits)

        seq = torch.cat(seq_list, dim=0)
        bag = torch.cat(bag_list, dim=0)
        grp = torch.cat(grp_list, dim=0) if grp_list else None
        dmb = torch.cat(dmb_list, dim=0)
        g_logits = torch.cat(logits_list, dim=0)

        return AggregatorOutput(
            sequence_features=seq,
            bag_token=bag,
            group_features=grp,
            dmb_features=dmb,
            group_logits=g_logits,
        )
