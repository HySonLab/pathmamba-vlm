"""
HF-only inference for HistoVLM, following SlideChat's evaluation pattern.

Uses AutoModelForCausalLM + llm.generate() directly — no vLLM dependency.
Mirrors the approach in ref_repo/SlideChat/xtuner/tools/test_full.py.

Speed optimisations vs the naive sequential approach:
  1. Flash Attention 2   — ~2x attention throughput (enabled by default).
  2. True batched generation — all slides in a batch go through llm.generate()
     in a single call with left-padded inputs_embeds, instead of N serial calls.
   3. Batched aggregator / projector — one forward pass for the whole batch when
     all slides have the same number of patches.
"""
from __future__ import annotations

import os
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from histovlm.data.loading import load_wsi_features
from histovlm.models.aggregators import build_aggregator
from histovlm.models.aggregators.base import BaseAggregator
from histovlm.models.constants import IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from histovlm.models.mm_utils import prepare_inputs_labels_for_multimodal
from histovlm.models.projector import build_projector


class HFRunner:
    """
    HistoVLM inference using plain HuggingFace generation.

    Loads the LLM with AutoModelForCausalLM, the aggregator and projector
    from a checkpoint, then runs inference with llm.generate().
    """

    def __init__(
        self,
        llm_name_or_path: str,
        aggregator_cfg: dict,
        projector_cfg: dict,
        aggregator_ckpt: str,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        compile_llm: bool = False,
        lora_cfg: Optional[dict] = None,
        dmb_k: int = -1,
    ):
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.dmb_k = dmb_k
        torch_dtype = getattr(torch, dtype, torch.bfloat16)

        # Tokenizer — left-padding required for correct batched generation
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_name_or_path, trust_remote_code=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # LLM — load on CPU first (low_cpu_mem_usage), apply PEFT + merge LoRA
        # on CPU, then dispatch across visible GPUs. Doing the merge on CPU
        # avoids meta-device no-ops that occur when device_map dispatches
        # layers to GPU before LoRA weights are merged.
        try:
            import flash_attn  # noqa: F401

            attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"
            print("[HFRunner] flash_attn not installed — falling back to sdpa")

        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_name_or_path,
            torch_dtype=torch_dtype,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            attn_implementation=attn_impl,
        ).eval()

        if compile_llm:
            print("[HFRunner] Compiling LLM with torch.compile …")
            self.llm = torch.compile(self.llm, mode="reduce-overhead")

        # Rebuild LoRA structure before loading weights so the PEFT key layout matches
        if lora_cfg:
            from peft import LoraConfig, TaskType, get_peft_model

            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_cfg.get("r", 64),
                lora_alpha=lora_cfg.get("lora_alpha", 128),
                lora_dropout=lora_cfg.get("lora_dropout", 0.05),
                target_modules=lora_cfg.get(
                    "target_modules",
                    [
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                ),
                bias=lora_cfg.get("bias", "none"),
                inference_mode=False,
            )
            self.llm = get_peft_model(self.llm, peft_cfg)
            print(f"[HFRunner] LoRA structure applied (r={peft_cfg.r})")
        self._is_lora = lora_cfg is not None

        from transformers import AutoConfig

        llm_dim = AutoConfig.from_pretrained(
            llm_name_or_path, trust_remote_code=True
        ).hidden_size

        # Aggregator + Projector
        self.aggregator: BaseAggregator = build_aggregator(aggregator_cfg).to(
            self.device, dtype=torch_dtype
        )
        visual_dim = self.aggregator.output_dim
        self.projector = build_projector(projector_cfg, visual_dim, llm_dim).to(
            self.device, dtype=torch_dtype
        )

        # Whether the aggregator needs coordinates for K-Means grouping
        self._kmeans_input = aggregator_cfg.get("kmeans_input", "auto")

        self._load_weights(aggregator_ckpt)

        # Merge LoRA adapters on CPU (safe — no meta-device no-ops),
        # then dispatch the merged model across visible GPUs.
        if self._is_lora:
            print("[HFRunner] Merging LoRA adapters on CPU ...")
            self.llm = self.llm.merge_and_unload()
            self._is_lora = False

        import torch.cuda as _cuda

        n_gpus = _cuda.device_count()
        if n_gpus > 1:
            from accelerate import dispatch_model, infer_auto_device_map

            max_memory = {i: "10GiB" for i in range(n_gpus)}
            no_split = getattr(self.llm, "_no_split_modules", None) or [
                "Qwen2DecoderLayer",
                "LlamaDecoderLayer",
            ]
            device_map = infer_auto_device_map(
                self.llm,
                max_memory=max_memory,
                no_split_module_classes=no_split,
            )
            self.llm = dispatch_model(self.llm, device_map)
            print(
                f"[HFRunner] Dispatched LLM across {n_gpus} GPUs "
                f"(no_split={no_split})"
            )
        elif n_gpus == 1:
            self.llm = self.llm.to(self.device)

        self.aggregator.eval()
        self.projector.eval()
        self.llm.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _needs_coords(self) -> bool:
        """Whether the aggregator needs coordinates for K-Means grouping."""
        return self._kmeans_input in ("coords", "auto")

    @torch.no_grad()
    def predict_from_features(
        self,
        feat_path: str,
        prompt: str,
        coord_path: Optional[str] = None,
        sample_num: Optional[int] = None,
    ) -> str:
        include_coords = self._needs_coords()
        result = load_wsi_features(
            feat_path, sample_num=sample_num, include_coords=include_coords
        )
        if include_coords:
            features, coords = result
        else:
            features, coords = result, None

        features = features.to(self.device)
        if coords is not None:
            coords = coords.to(self.device)

        visual_embeds = self._encode_wsi(features, coords)
        return self._generate_batch([visual_embeds], [prompt])[0]

    @torch.no_grad()
    def predict_batch_from_features(
        self,
        feat_paths: List[str],
        prompts: List[str],
        sample_num: Optional[int] = None,
    ) -> List[str]:
        model_dtype = next(self.aggregator.parameters()).dtype
        include_coords = self._needs_coords()

        features_list = []
        coords_list = []
        for p in feat_paths:
            result = load_wsi_features(
                p, sample_num=sample_num, include_coords=include_coords
            )
            if include_coords:
                feats, coords = result
                features_list.append(feats.to(device=self.device, dtype=model_dtype))
                coords_list.append(
                    coords.to(device=self.device, dtype=model_dtype)
                    if coords is not None
                    else None
                )
            else:
                features_list.append(result.to(device=self.device, dtype=model_dtype))

        # Single aggregator+projector forward pass when all slides share the same N
        unique_ns = {f.shape[0] for f in features_list}
        if len(unique_ns) == 1 and not include_coords:
            features_batch = torch.stack(features_list)
            agg_out = self.aggregator(features_batch, None)
            proj = self.projector(
                agg_out.sequence_features,
                group_features=agg_out.group_features,
                bag_token=agg_out.bag_token,
                dmb_features=self._apply_dmb_k(agg_out.dmb_features),
            )
            visual_embeds_list = [proj[i] for i in range(proj.shape[0])]
        else:
            visual_embeds_list = [
                self._encode_wsi(
                    f.unsqueeze(0),
                    c.unsqueeze(0) if c is not None else None,
                )
                for f, c in zip(
                    features_list,
                    coords_list if include_coords else [None] * len(features_list),
                )
            ]

        # One batched LLM generate call for all slides
        return self._generate_batch(visual_embeds_list, prompts)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_dmb_k(
        self, dmb_features: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Truncate DMB slots per self.dmb_k (-1=all, 0=disable, N=first N)."""
        if dmb_features is None:
            return None
        if self.dmb_k == 0:
            return None
        if self.dmb_k > 0:
            return dmb_features[:, : self.dmb_k, :]
        return dmb_features

    def _encode_wsi(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Aggregate → project → [M, D_llm]."""
        model_dtype = next(self.aggregator.parameters()).dtype
        if features.dim() == 2:
            features = features.unsqueeze(0)
        features = features.to(dtype=model_dtype)
        if coords is not None:
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)
            coords = coords.to(dtype=model_dtype)
        agg_out = self.aggregator(features, coords)
        proj = self.projector(
            agg_out.sequence_features,
            group_features=agg_out.group_features,
            bag_token=agg_out.bag_token,
            dmb_features=self._apply_dmb_k(agg_out.dmb_features),
        )
        return proj.squeeze(0)

    def _build_mm_inputs(
        self, visual_embeds: torch.Tensor, prompt: str, embed_device: torch.device
    ) -> dict:
        """Tokenise one prompt, splice visual tokens, return mm_inputs dict."""
        # Training data has <image> at the END of the question (after the text),
        # so evaluation must mirror that order to avoid a train/eval mismatch.
        full_prompt = (
            f"<|im_start|>user\n"
            f"{prompt}\n"
            f"{IMAGE_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        parts = full_prompt.split(IMAGE_TOKEN)
        token_ids: list[int] = []
        for i, part in enumerate(parts):
            token_ids += self.tokenizer.encode(part, add_special_tokens=False)
            if i < len(parts) - 1:
                token_ids.append(IMAGE_TOKEN_INDEX)

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=embed_device)
        visual_embeds = visual_embeds.to(embed_device)

        return prepare_inputs_labels_for_multimodal(
            llm=self.llm,
            input_ids=input_ids,
            pixel_values=[visual_embeds],
        )

    def _generate_batch(
        self, visual_embeds_list: List[torch.Tensor], prompts: List[str]
    ) -> List[str]:
        """
        Single llm.generate() call for the whole batch.

        Each sample gets its own multimodal input_embeds (text + visual tokens
        spliced together).  Sequences are left-padded to the same length so
        that all positions in the batch decode in lock-step — this is the same
        strategy used by the old VLLMRunner._hf_generate_batch.
        """
        embed_device = next(self.llm.get_input_embeddings().parameters()).device

        per_sample = [
            self._build_mm_inputs(vis, prompt, embed_device)
            for vis, prompt in zip(visual_embeds_list, prompts)
        ]

        # Left-pad to the longest sequence in the batch
        max_len = max(s["inputs_embeds"].shape[1] for s in per_sample)
        D = per_sample[0]["inputs_embeds"].shape[-1]
        dtype = per_sample[0]["inputs_embeds"].dtype
        B = len(per_sample)

        batch_embeds = torch.zeros(B, max_len, D, device=embed_device, dtype=dtype)
        batch_mask = torch.zeros(B, max_len, dtype=torch.long, device=embed_device)

        for i, sample in enumerate(per_sample):
            emb = sample["inputs_embeds"][0]  # [L, D]
            L = emb.shape[0]
            batch_embeds[i, max_len - L :] = emb
            batch_mask[i, max_len - L :] = 1

        do_sample = self.temperature > 0
        gen_config = GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=(self.tokenizer.pad_token_id or self.tokenizer.eos_token_id),
        )
        if do_sample:
            gen_config.temperature = self.temperature

        output = self.llm.generate(
            inputs_embeds=batch_embeds,
            attention_mask=batch_mask,
            generation_config=gen_config,
        )

        responses = []
        for seq in output:
            response = self.tokenizer.decode(seq, skip_special_tokens=True)
            if "<|im_start|>assistant" in response:
                response = response.split("<|im_start|>assistant")[-1].strip()
            responses.append(response)
        return responses

    def _load_weights(self, ckpt_path: str) -> None:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path!r}")

        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        agg_state = {
            k[len("aggregator.") :]: v
            for k, v in state_dict.items()
            if k.startswith("aggregator.")
        }
        proj_state = {
            k[len("projector.") :]: v
            for k, v in state_dict.items()
            if k.startswith("projector.")
        }
        llm_state = {
            k[len("llm.") :]: v for k, v in state_dict.items() if k.startswith("llm.")
        }

        if not agg_state:
            raise KeyError(
                f"No 'aggregator.*' keys found in {ckpt_path!r}. "
                f"Top-level keys: {sorted(state_dict)[:10]}"
            )
        if not proj_state:
            raise KeyError(
                f"No 'projector.*' keys found in {ckpt_path!r}. "
                f"Top-level keys: {sorted(state_dict)[:10]}"
            )

        self.aggregator.load_state_dict(agg_state, strict=True)
        self.projector.load_state_dict(proj_state, strict=True)
        print(
            f"[HFRunner] Loaded {len(agg_state)} aggregator keys and "
            f"{len(proj_state)} projector keys from {ckpt_path}"
        )

        # Stage 2: load LLM weights from checkpoint
        if llm_state:
            if self._is_lora:
                # LoRA checkpoint: only adapter weights are saved; frozen base weights
                # are absent — strict=False is correct here, unexpected keys are not.
                missing, unexpected = self.llm.load_state_dict(llm_state, strict=False)
                if unexpected:
                    raise RuntimeError(
                        f"Unexpected LLM keys in LoRA checkpoint {ckpt_path!r}: "
                        f"{unexpected[:5]}"
                    )
                print(
                    f"[HFRunner] Loaded {len(llm_state) - len(missing)} LoRA adapter "
                    f"keys into LLM ({len(missing)} frozen-base keys absent, as expected)"
                )
            else:
                # Full LLM fine-tune: every key must match exactly
                self.llm.load_state_dict(llm_state, strict=True)
                print(f"[HFRunner] Loaded {len(llm_state)} LLM keys (full fine-tune)")
        else:
            print(
                "[HFRunner] No 'llm.*' keys in checkpoint — "
                "using pretrained LLM weights (Stage 1)"
            )
