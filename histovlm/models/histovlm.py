"""
HistoVLM — main model class.

Architecture per forward pass:
  pixel_values List[Tensor [N_i, D_feat]]
    → aggregator  → AggregatorOutput (sequence_features [B, M, D_agg])
    → projector   → visual_tokens    [B, M, D_llm]
    → mm_utils.prepare_inputs_labels_for_multimodal()
    → llm.forward()                  → CausalLMOutputWithPast
    (+ optional L_bag and L_contrast losses)
"""
from __future__ import annotations

import importlib
from typing import List, NamedTuple, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedModel

# Mirror SlideChat's SUPPORT_FLASH2 check (xtuner/model/modules/dispatch/__init__.py)
try:
    importlib.import_module("flash_attn")
    _FLASH_ATTN_AVAILABLE = True
except ImportError:
    _FLASH_ATTN_AVAILABLE = False

from histovlm.models.aggregators import build_aggregator
from histovlm.models.aggregators.base import BaseAggregator
from histovlm.models.constants import IMAGE_TOKEN_INDEX
from histovlm.models.losses import (
    compute_bag_loss,
    compute_contrast_loss,
    compute_gen_loss,
)
from histovlm.models.mm_utils import prepare_inputs_labels_for_multimodal
from histovlm.models.projector import build_projector


class HistoVLMOutput(NamedTuple):
    """NamedTuple so DeepSpeed ZeRO-3 can traverse tensors during backward hooks."""

    loss: Optional[torch.Tensor] = None
    loss_gen: Optional[torch.Tensor] = None
    loss_bag: Optional[torch.Tensor] = None
    loss_contrast: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    past_key_values: Optional[tuple] = None


class HistoVLM(nn.Module):
    """
    Whole-slide VLM: aggregator + projector + frozen-or-tuned LLM.

    Phase 1 (captioning): freeze LLM, train aggregator + projector.
    Phase 2 (SFT):        LoRA on LLM + aggregator + projector.
    """

    def __init__(
        self,
        llm: PreTrainedModel,
        aggregator: BaseAggregator,
        projector: nn.Module,
        gen_weight: float = 1.0,
        bag_weight: float = 0.0,
        contrast_weight: float = 0.0,
        n_bag_classes: int = 2,
    ):
        super().__init__()
        self.llm = llm
        self.aggregator = aggregator
        self.projector = projector

        self.gen_weight = gen_weight
        self.bag_weight = bag_weight
        self.contrast_weight = contrast_weight

        # Auxiliary slide-level classification head (used when bag_weight > 0)
        if bag_weight > 0:
            self.bag_head = nn.Linear(aggregator.output_dim, n_bag_classes)
        else:
            self.bag_head = None

        # Register IMAGE_TOKEN_INDEX so mm_utils can find it
        self._image_token_index = IMAGE_TOKEN_INDEX

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        labels: torch.LongTensor,
        pixel_values: List[torch.Tensor],
        coords: Optional[List[torch.Tensor]] = None,
        slide_labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
    ) -> HistoVLMOutput:
        """
        pixel_values : List[Tensor [N_i, D_feat]]  — one WSI per batch item
        coords       : List[Tensor [N_i, 2]]        — spatial coords (optional)
        slide_labels : [B] int64                    — for L_bag (optional)
        """
        B = input_ids.shape[0]
        device = input_ids.device
        llm_dim = self.llm.config.hidden_size

        # 1. Pad slides to the same N, build patch_mask, run aggregator once
        valid = [pv.shape[0] > 0 for pv in pixel_values]
        max_N = max((pv.shape[0] for pv in pixel_values if pv.shape[0] > 0), default=0)

        projected_tokens: List[torch.Tensor] = []
        bag_tokens: List[Optional[torch.Tensor]] = []
        group_features_list: List[Optional[torch.Tensor]] = []
        sequence_features_list: List[Optional[torch.Tensor]] = []

        if max_N == 0:
            # All slides missing — fill with zeros and short-circuit
            for _ in range(B):
                projected_tokens.append(torch.zeros((0, llm_dim), device=device))
                bag_tokens.append(None)
                group_features_list.append(None)
                sequence_features_list.append(None)
        else:
            D = next(pv for pv in pixel_values if pv.shape[0] > 0).shape[-1]
            x_pad = torch.zeros(B, max_N, D, device=device)
            pmask = torch.zeros(B, max_N, dtype=torch.bool, device=device)
            for i, pv in enumerate(pixel_values):
                n = pv.shape[0]
                if n > 0:
                    x_pad[i, :n] = pv.to(device)
                    pmask[i, :n] = True

            coords_pad = None
            if coords is not None and any(c is not None for c in coords):
                ref = next((c for c in coords if c is not None), None)
                if ref is not None:
                    C = ref.shape[-1]
                    coords_pad = torch.zeros(B, max_N, C, device=device)
                    for i, c in enumerate(coords):
                        if c is not None:
                            n = c.shape[0]
                            coords_pad[i, :n] = c.to(device)

            agg_out = self.aggregator(x_pad, coords_pad, patch_mask=pmask)
            seq_feats = agg_out.sequence_features  # [B, M, D_agg]
            out_mask = agg_out.output_mask  # [B, M] or None

            for i in range(B):
                if not valid[i]:
                    projected_tokens.append(torch.zeros((0, llm_dim), device=device))
                    bag_tokens.append(None)
                    group_features_list.append(None)
                    sequence_features_list.append(None)
                    continue

                feat_i = seq_feats[i : i + 1]  # [1, M, D_agg]

                # For aggregators whose output still contains padding positions
                # (WiKG, MambaMIL), strip before projecting
                if out_mask is not None:
                    n_real = int(out_mask[i].sum())
                    feat_i = feat_i[:, :n_real]  # [1, N_real, D_agg]

                bag_i = (
                    agg_out.bag_token[i : i + 1]
                    if agg_out.bag_token is not None
                    else None
                )
                grp_i = (
                    agg_out.group_features[i : i + 1]
                    if agg_out.group_features is not None
                    else None
                )
                dmb_i = (
                    agg_out.dmb_features[i : i + 1]
                    if agg_out.dmb_features is not None
                    else None
                )

                proj = self.projector(
                    feat_i,
                    group_features=grp_i,
                    bag_token=bag_i,
                    dmb_features=dmb_i,
                )  # [1, K+G+1, D_llm]
                projected_tokens.append(proj.squeeze(0))
                bag_tokens.append(bag_i)
                group_features_list.append(grp_i)
                sequence_features_list.append(feat_i)

        # 2. Splice visual tokens into text embeddings
        mm_inputs = prepare_inputs_labels_for_multimodal(
            llm=self.llm,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            labels=labels,
            pixel_values=projected_tokens,
        )

        # 3. LLM backbone forward — returns hidden states, never full [L, vocab] logits
        # With PEFT/LoRA, self.llm.model is the full ForCausalLM (not the backbone
        # transformer), so we unwrap one extra level when needed.
        _backbone = self.llm.model
        if hasattr(_backbone, "lm_head"):
            _backbone = _backbone.model
        lm_out = _backbone(
            input_ids=mm_inputs["input_ids"],
            position_ids=mm_inputs["position_ids"],
            attention_mask=mm_inputs["attention_mask"],
            past_key_values=mm_inputs["past_key_values"],
            inputs_embeds=mm_inputs["inputs_embeds"],
            use_cache=False,
            return_dict=True,
        )

        # 4. Compute losses
        # Filter to active positions then project: O(n_active × vocab) peak memory
        loss_gen = compute_gen_loss(
            lm_out.last_hidden_state, mm_inputs["labels"], self.llm.lm_head
        )
        loss_bag = torch.tensor(0.0, device=device)
        loss_contrast = torch.tensor(0.0, device=device)

        if (
            self.bag_weight > 0
            and slide_labels is not None
            and self.bag_head is not None
        ):
            # Stack bag tokens across batch: [B, 1, D]
            valid_bags = [bt for bt in bag_tokens if bt is not None]
            if valid_bags:
                bag_stack = torch.cat(valid_bags, dim=0)  # [B, 1, D]
                loss_bag = compute_bag_loss(
                    bag_stack, self.bag_head, slide_labels.to(device)
                )

        if self.contrast_weight > 0:
            n_contrast = 0
            for i in range(B):
                grp_f = group_features_list[i]
                seq_f = sequence_features_list[i]
                if grp_f is not None and seq_f is not None:
                    # Both seq_f and grp_f are in D_agg space (pre-projection)
                    loss_contrast = loss_contrast + compute_contrast_loss(
                        seq_f, grp_f.unsqueeze(0) if grp_f.dim() == 2 else grp_f
                    )
                    n_contrast += 1
            if n_contrast > 0:
                loss_contrast = loss_contrast / n_contrast

        total_loss = (
            self.gen_weight * loss_gen
            + self.bag_weight * loss_bag
            + self.contrast_weight * loss_contrast
        )

        return HistoVLMOutput(
            loss=total_loss,
            loss_gen=loss_gen,
            loss_bag=loss_bag,
            loss_contrast=loss_contrast,
            logits=None,
            past_key_values=None,
        )

    # ------------------------------------------------------------------
    # Gradient checkpointing support (for HuggingFace Trainer compatibility)
    # ------------------------------------------------------------------

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.llm, "gradient_checkpointing_enable"):
            self.llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )

    def gradient_checkpointing_disable(self):
        if hasattr(self.llm, "gradient_checkpointing_disable"):
            self.llm.gradient_checkpointing_disable()

    # ------------------------------------------------------------------
    # Generation helper (used by inference / vLLM fallback)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        pixel_values: List[torch.Tensor],
        coords: Optional[List[torch.Tensor]] = None,
        **generate_kwargs,
    ) -> torch.LongTensor:
        """Autoregressive generation for inference (non-vLLM path)."""
        B = input_ids.shape[0]
        device = input_ids.device
        llm_dim = self.llm.config.hidden_size

        valid = [pv.shape[0] > 0 for pv in pixel_values]
        max_N = max((pv.shape[0] for pv in pixel_values if pv.shape[0] > 0), default=0)
        projected_tokens = []

        if max_N == 0:
            for _ in range(B):
                projected_tokens.append(torch.zeros((0, llm_dim), device=device))
        else:
            D = next(pv for pv in pixel_values if pv.shape[0] > 0).shape[-1]
            x_pad = torch.zeros(B, max_N, D, device=device)
            pmask = torch.zeros(B, max_N, dtype=torch.bool, device=device)
            for i, pv in enumerate(pixel_values):
                n = pv.shape[0]
                if n > 0:
                    x_pad[i, :n] = pv.to(device)
                    pmask[i, :n] = True

            coords_pad = None
            if coords is not None and any(c is not None for c in coords):
                ref = next((c for c in coords if c is not None), None)
                if ref is not None:
                    C = ref.shape[-1]
                    coords_pad = torch.zeros(B, max_N, C, device=device)
                    for i, c in enumerate(coords):
                        if c is not None:
                            n = c.shape[0]
                            coords_pad[i, :n] = c.to(device)

            agg_out = self.aggregator(x_pad, coords_pad, patch_mask=pmask)
            seq_feats = agg_out.sequence_features
            out_mask = agg_out.output_mask

            for i in range(B):
                if not valid[i]:
                    projected_tokens.append(torch.zeros((0, llm_dim), device=device))
                    continue
                feat_i = seq_feats[i : i + 1]
                if out_mask is not None:
                    n_real = int(out_mask[i].sum())
                    feat_i = feat_i[:, :n_real]
                bag_i = (
                    agg_out.bag_token[i : i + 1]
                    if agg_out.bag_token is not None
                    else None
                )
                grp_i = (
                    agg_out.group_features[i : i + 1]
                    if agg_out.group_features is not None
                    else None
                )
                dmb_i = (
                    agg_out.dmb_features[i : i + 1]
                    if agg_out.dmb_features is not None
                    else None
                )
                proj = self.projector(
                    feat_i,
                    group_features=grp_i,
                    bag_token=bag_i,
                    dmb_features=dmb_i,
                )
                projected_tokens.append(proj.squeeze(0))

        mm_inputs = prepare_inputs_labels_for_multimodal(
            llm=self.llm,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=projected_tokens,
        )

        return self.llm.generate(
            inputs_embeds=mm_inputs["inputs_embeds"],
            attention_mask=mm_inputs["attention_mask"],
            **generate_kwargs,
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: dict) -> "HistoVLM":
        """
        Build HistoVLM from a YAML-loaded config dict.

        Expected structure (see configs/stage1_caption.yaml for full example):
          model:
            llm: {name_or_path: ..., torch_dtype: bf16}
            aggregator: {type: gmmamba, ...}
            projector: {type: simple, depth: 2}
          loss:
            gen_weight: 1.0
            bag_weight: 0.0
            contrast_weight: 0.0
        """
        model_cfg = config["model"]
        llm_cfg = model_cfg["llm"]
        loss_cfg = config.get("loss", {})

        # Resolve dtype
        dtype_str = llm_cfg.get("torch_dtype", "bf16")
        dtype_map = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

        # Load LLM — use Flash Attention 2 when available (O(N) vs O(N²) attention
        # memory), same strategy as SlideChat's dispatch_modules() call.
        attn_kwargs = (
            {"attn_implementation": "flash_attention_2"}
            if _FLASH_ATTN_AVAILABLE
            else {}
        )
        llm = AutoModelForCausalLM.from_pretrained(
            llm_cfg["name_or_path"],
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            **attn_kwargs,
        )

        # Build aggregator
        aggregator = build_aggregator(model_cfg["aggregator"])

        # Build projector
        llm_dim = llm.config.hidden_size
        projector = build_projector(
            model_cfg["projector"], aggregator.output_dim, llm_dim
        )

        model = cls(
            llm=llm,
            aggregator=aggregator,
            projector=projector,
            gen_weight=float(loss_cfg.get("gen_weight", 1.0)),
            bag_weight=float(loss_cfg.get("bag_weight", 0.0)),
            contrast_weight=float(loss_cfg.get("contrast_weight", 0.0)),
        )

        # Apply freezing directives
        freeze_cfg = model_cfg.get("freeze", {})
        if freeze_cfg.get("llm", False):
            _freeze(model.llm)
        if freeze_cfg.get("aggregator", False):
            _freeze(model.aggregator)
        if freeze_cfg.get("projector", False):
            _freeze(model.projector)

        return model


def _freeze(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)
