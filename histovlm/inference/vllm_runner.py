"""
vLLM-accelerated inference for HistoVLM.

Strategy
--------
vLLM currently has no native multimodal encoder API for custom visual tokens.
We use a two-step approach that keeps vLLM for its fast paged-attention KV-cache
decoding while still running our aggregator + projector in PyTorch:

  Step 1 (PyTorch): WSI features → aggregator → projector → visual_embeds [M, D_llm]
  Step 2 (vLLM):    Serve the LLM as a vLLM engine.
                    Pass inputs_embeds (not token IDs) via vLLM's embed API
                    when available, otherwise fall back to HF model.generate().

For vLLM ≥ 0.4.0 the recommended approach for custom embeddings is to run
vLLM in "embed-then-decode" mode by calling
  engine.generate(prompt=None, multi_modal_data={"embeds": inputs_embeds})
which bypasses the tokenizer embedding lookup and feeds raw embeddings to the
LLM backbone.

See also: https://docs.vllm.ai/en/latest/dev/multimodal/adding_multimodal_model.html
"""
from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from histovlm.data.loading import load_wsi_features
from histovlm.models.aggregators import build_aggregator
from histovlm.models.aggregators.base import BaseAggregator
from histovlm.models.constants import IMAGE_TOKEN_INDEX
from histovlm.models.mm_utils import prepare_inputs_labels_for_multimodal
from histovlm.models.projector import build_projector


class _EmbedWrapper:
    """Thin shim so prepare_inputs_labels_for_multimodal works without full HF model."""

    def __init__(self, embed: torch.nn.Embedding):
        self._embed = embed

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self._embed


class VLLMRunner:
    """
    Run HistoVLM inference using vLLM for fast LLM text generation.

    Parameters
    ----------
    llm_name_or_path : str
        HuggingFace model ID or local path for the LLM backbone.
    aggregator_cfg : dict
        Aggregator config (same format as the training YAML `aggregator:` block).
    projector_cfg : dict
        Projector config (same format as the training YAML `projector:` block).
    aggregator_ckpt : str | None
        Path to a model.pt checkpoint containing aggregator + projector weights.
    device : str
        Device for running the aggregator + projector (default "cuda:0").
    tensor_parallel_size : int
        Number of GPUs for vLLM tensor parallelism (default 1).
    dtype : str
        "bfloat16" | "float16" | "float32" (default "bfloat16").
    max_new_tokens : int
        Maximum tokens to generate per sample (default 512).
    temperature : float
        Sampling temperature (default 0.0 → greedy).
    runner_backend : str
        "vllm" (default) attempts vLLM and falls back to HF if unavailable.
        "hf" forces HuggingFace generation and never imports vLLM.
    """

    def __init__(
        self,
        llm_name_or_path: str,
        aggregator_cfg: dict,
        projector_cfg: dict,
        aggregator_ckpt: Optional[str] = None,
        device: str = "cuda:0",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        cpu_offload: bool = False,
        lora_cfg: Optional[dict] = None,
        runner_backend: str = "vllm",
        dmb_k: int = -1,
    ):
        self.device = torch.device(device)
        self.lora_cfg = lora_cfg
        self.llm_name_or_path = llm_name_or_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.dmb_k = dmb_k

        # ---- Tokenizer ----
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_name_or_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ---- Aggregator + Projector (run on local GPU) ----
        torch_dtype = getattr(torch, dtype, torch.bfloat16)
        self.aggregator: BaseAggregator = build_aggregator(aggregator_cfg).to(
            self.device
        )

        # Whether the aggregator needs coordinates for K-Means grouping
        self._kmeans_input = aggregator_cfg.get("kmeans_input", "auto")
        # visual_dim is resolved after aggregator is built
        visual_dim = self.aggregator.output_dim

        # We need the LLM hidden_size to build the projector.
        # Load config without weights to get hidden_size cheaply.
        from transformers import AutoConfig

        llm_config = AutoConfig.from_pretrained(
            llm_name_or_path, trust_remote_code=True
        )
        llm_dim = llm_config.hidden_size

        self.projector = build_projector(projector_cfg, visual_dim, llm_dim).to(
            self.device
        )
        self.projector = self.projector.to(torch_dtype)
        self.aggregator = self.aggregator.to(torch_dtype)

        # ---- Check for vLLM availability ----
        self._vllm_available = False
        if runner_backend == "hf":
            print(
                "[VLLMRunner] runner_backend='hf' — skipping vLLM, using HuggingFace generation."
            )
        else:
            try:
                from vllm import LLM, SamplingParams  # noqa: F401

                self._vllm_available = True
            except ImportError:
                pass

        # ---- Peek at checkpoint for LoRA adapter weights ----
        # When the checkpoint has llm.* adapter keys and vLLM will be used,
        # we must merge them into the base model BEFORE vLLM init (vLLM takes
        # a model path, not a live model).  The merged result is cached in a
        # persistent directory next to the checkpoint (e.g.
        # work_dirs/stage2/exp/.merged_llm_best_model/) so that subsequent
        # runs skip the merge entirely.  Cache is invalidated automatically
        # when the checkpoint file changes (mtime + size check).
        _lora_state: dict = {}
        if aggregator_ckpt and lora_cfg:
            _peek = torch.load(aggregator_ckpt, map_location="cpu", weights_only=True)
            if "state_dict" in _peek:
                _peek = _peek["state_dict"]
            _lora_state = {
                k[len("llm.") :]: v for k, v in _peek.items() if k.startswith("llm.")
            }
            del _peek

        # ---- Brief HF load: extract embedding table + merge LoRA for vLLM ----
        import gc

        self._lora_tmpdir: Optional[str] = None
        llm_path_for_engine = llm_name_or_path

        if _lora_state and self._vllm_available:
            # Compute a deterministic cache directory next to the checkpoint.
            _ckpt_dir = os.path.dirname(os.path.abspath(aggregator_ckpt))
            _ckpt_stem = os.path.splitext(os.path.basename(aggregator_ckpt))[0]
            _cache_dir = os.path.join(_ckpt_dir, f".merged_llm_{_ckpt_stem}")
            _metadata_path = os.path.join(_cache_dir, ".merge_metadata.json")

            # Validate existing cache against current checkpoint.
            _ckpt_mtime = os.path.getmtime(aggregator_ckpt)
            _ckpt_size = os.path.getsize(aggregator_ckpt)
            _cache_valid = False
            if os.path.isfile(_metadata_path) and os.path.isdir(_cache_dir):
                try:
                    with open(_metadata_path) as f:
                        _meta = json.load(f)
                    if (
                        _meta.get("ckpt_mtime") == _ckpt_mtime
                        and _meta.get("ckpt_size") == _ckpt_size
                        and os.path.isfile(os.path.join(_cache_dir, "config.json"))
                    ):
                        _cache_valid = True
                except (json.JSONDecodeError, KeyError):
                    pass

            if _cache_valid:
                print(f"[VLLMRunner] ✓ Reusing cached merged model → {_cache_dir}")
                llm_path_for_engine = _cache_dir
                self._lora_tmpdir = _cache_dir
                # Extract embedding table from the cached (merged) model.
                print("[VLLMRunner] Extracting embedding table from cached model...")
                _tmp = AutoModelForCausalLM.from_pretrained(
                    _cache_dir,
                    torch_dtype=torch_dtype,
                    device_map="cpu",
                    trust_remote_code=True,
                )
                _embed_weight = _tmp.model.embed_tokens.weight.detach().clone()
                del _tmp
                gc.collect()
            else:
                # Merge LoRA adapters into base model and save to persistent cache.
                print("[VLLMRunner] Merging LoRA adapters into base model for vLLM...")
                from peft import LoraConfig, TaskType, get_peft_model

                print("[VLLMRunner] Extracting embedding table from HF model...")
                _tmp = AutoModelForCausalLM.from_pretrained(
                    llm_name_or_path,
                    torch_dtype=torch_dtype,
                    device_map="cpu",
                    trust_remote_code=True,
                )
                _embed_weight = _tmp.model.embed_tokens.weight.detach().clone()

                _peft_cfg = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_cfg.get("r", 64),
                    lora_alpha=lora_cfg.get("lora_alpha", 128),
                    lora_dropout=0.0,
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
                    inference_mode=True,
                )
                _peft_model = get_peft_model(_tmp, _peft_cfg)
                _missing, _unexpected = _peft_model.load_state_dict(
                    _lora_state, strict=False
                )
                if _unexpected:
                    print(
                        f"[VLLMRunner] WARNING: unexpected LoRA keys: {_unexpected[:3]}"
                    )
                _merged = _peft_model.merge_and_unload()
                _merged.save_pretrained(_cache_dir, safe_serialization=True)
                self.tokenizer.save_pretrained(_cache_dir)
                # Write metadata for cache validation on future runs.
                with open(_metadata_path, "w") as f:
                    json.dump(
                        {"ckpt_mtime": _ckpt_mtime, "ckpt_size": _ckpt_size},
                        f,
                    )
                self._lora_tmpdir = _cache_dir
                llm_path_for_engine = _cache_dir
                del _merged, _peft_model, _peft_cfg, _lora_state
                print(f"[VLLMRunner] Merged model saved → {_cache_dir}")
                del _tmp
                gc.collect()
        else:
            # No LoRA merge needed — just extract embedding table from base model.
            print("[VLLMRunner] Extracting embedding table from HF model...")
            _tmp = AutoModelForCausalLM.from_pretrained(
                llm_name_or_path,
                torch_dtype=torch_dtype,
                device_map="cpu",
                trust_remote_code=True,
            )
            _embed_weight = _tmp.model.embed_tokens.weight.detach().clone()
            del _tmp
            gc.collect()

        self._embed_model = _EmbedWrapper(
            torch.nn.Embedding.from_pretrained(_embed_weight, freeze=True)
            .to(self.device)
            .to(torch_dtype)
        )
        print("[VLLMRunner] Embedding table loaded")

        # ---- LLM engine ----
        if self._vllm_available:
            from vllm import LLM

            self.llm_engine = LLM(
                model=llm_path_for_engine,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                dtype=dtype,
                trust_remote_code=True,
                skip_tokenizer_init=False,
                enable_prompt_embeds=True,
            )
        else:
            # Fallback: load the LLM with HuggingFace and use model.generate()
            print(
                "[VLLMRunner] vLLM not installed — falling back to HuggingFace generation."
            )
            max_memory = {0: "6GiB", "cpu": "48GiB"} if cpu_offload else None
            if cpu_offload:
                print(
                    "[VLLMRunner] CPU offload enabled — capping GPU at 6 GiB, rest on CPU."
                )

            self.llm_engine = AutoModelForCausalLM.from_pretrained(
                llm_name_or_path,
                torch_dtype=torch_dtype,
                device_map="auto",
                max_memory=max_memory,
                trust_remote_code=True,
            )
            self.llm_engine.eval()

        # Load aggregator + projector weights; merge LoRA into HF engine if needed
        if aggregator_ckpt:
            self._load_weights(aggregator_ckpt)

        self.aggregator.eval()
        self.projector.eval()

        self._llm_dim = llm_dim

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
        """
        Run inference for a single WSI given the feature CSV/H5 path.

        Parameters
        ----------
        feat_path   : Path to pre-extracted CONCH features (.csv or .h5).
        prompt      : Textual instruction / question.
        coord_path  : Optional spatial coordinates file.
        sample_num  : Max patches to subsample (None = use all).

        Returns
        -------
        Generated text string.
        """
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

        visual_embeds = self._encode_wsi(features, coords)  # [M, D_llm]
        return self._generate(visual_embeds, prompt)

    @torch.no_grad()
    def predict_batch_from_features(
        self,
        feat_paths: List[str],
        prompts: List[str],
        sample_num: Optional[int] = None,
    ) -> List[str]:
        """
        Batch inference for multiple WSIs.

        Batches aggregator + projector (single forward pass for all slides),
        then batches LLM generation via left-padded inputs_embeds.

        Parameters
        ----------
        feat_paths  : List of feature file paths (one per slide).
        prompts     : List of text prompts (one per slide).

        Returns
        -------
        List of generated strings in the same order as input.
        """
        model_dtype = next(self.aggregator.parameters()).dtype
        include_coords = self._needs_coords()

        # Load all feature tensors (and coords if needed)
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

        # Batch aggregator + projector when all slides have the same N
        unique_ns = {f.shape[0] for f in features_list}
        if len(unique_ns) == 1 and not include_coords:
            features_batch = torch.stack(features_list)  # [B, N, D_in]
            agg_out = self.aggregator(features_batch, None)
            proj = self.projector(
                agg_out.sequence_features,
                group_features=agg_out.group_features,
                bag_token=agg_out.bag_token,
                dmb_features=self._apply_dmb_k(agg_out.dmb_features),
            )  # [B, K+G+1, D_llm]
            visual_embeds_list = [proj[i] for i in range(proj.shape[0])]
        else:
            # Fallback: different N per slide or coords needed → encode individually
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

        # Build per-sample input embeds, then left-pad into a batch
        per_sample = [
            self._build_input_embeds(vis, prompt)
            for vis, prompt in zip(visual_embeds_list, prompts)
        ]  # list of ([1, L_i, D], [1, L_i])

        if self._vllm_available:
            return self._vllm_generate_batch(per_sample)

        # HF fallback: left-pad for single generate call
        max_len = max(e.shape[1] for e, _ in per_sample)
        D = per_sample[0][0].shape[-1]
        dtype = per_sample[0][0].dtype
        B = len(per_sample)

        batch_embeds = torch.zeros(B, max_len, D, device=self.device, dtype=dtype)
        batch_masks = torch.zeros(B, max_len, dtype=torch.long, device=self.device)
        for i, (emb, mask) in enumerate(per_sample):
            L = emb.shape[1]
            batch_embeds[i, max_len - L :] = emb[0]
            batch_masks[i, max_len - L :] = mask[0]
        return self._hf_generate_batch(batch_embeds, batch_masks)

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
        """Aggregate → project → returns [M, D_llm] float tensor."""
        model_dtype = next(self.aggregator.parameters()).dtype
        if features.dim() == 2:
            features = features.unsqueeze(0)  # [1, N, D]
        features = features.to(dtype=model_dtype)
        if coords is not None:
            coords = coords.to(dtype=model_dtype)
        agg_out = self.aggregator(features, coords)
        proj = self.projector(
            agg_out.sequence_features,
            group_features=agg_out.group_features,
            bag_token=agg_out.bag_token,
            dmb_features=self._apply_dmb_k(agg_out.dmb_features),
        )  # [1, K+G+1, D_llm]
        return proj.squeeze(0)  # [K+G+1, D_llm]

    def _build_input_embeds(
        self, visual_embeds: torch.Tensor, prompt: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build fused (text + visual) input embeddings for one sample.

        Prompt format matches the training JSON convention (<image> at end):
          <|im_start|>user
          {prompt}
          <image><|im_end|>
          <|im_start|>assistant

        The <image> placeholder is never tokenised as a word-piece; instead the
        text is split on it and IMAGE_TOKEN_INDEX (-200) is inserted between the
        two chunks.  prepare_inputs_labels_for_multimodal then replaces that
        sentinel with the projected visual embeddings.

        Returns (inputs_embeds [1, L+M, D], attention_mask [1, L+M]).
        """
        from histovlm.models.constants import IMAGE_TOKEN

        # Training data has <image> at the END of the question (after the text),
        # so evaluation must mirror that order to avoid a train/eval mismatch.
        full_prompt = (
            f"<|im_start|>user\n"
            f"{prompt}\n"
            f"{IMAGE_TOKEN}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        # Split on <image> and tokenise each chunk separately, then join with
        # IMAGE_TOKEN_INDEX as the visual sentinel.
        parts = full_prompt.split(IMAGE_TOKEN)
        token_ids: list[int] = []
        for i, part in enumerate(parts):
            token_ids += self.tokenizer.encode(part, add_special_tokens=False)
            if i < len(parts) - 1:
                token_ids.append(IMAGE_TOKEN_INDEX)

        input_ids = torch.tensor([token_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        # Align to the embed_tokens device.
        hf_model = self._get_hf_model()
        embed_device = next(hf_model._embed.parameters()).device
        input_ids = input_ids.to(embed_device)
        attention_mask = attention_mask.to(embed_device)
        visual_embeds = visual_embeds.to(embed_device)

        mm_inputs = prepare_inputs_labels_for_multimodal(
            llm=hf_model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=[visual_embeds],
        )
        return (
            mm_inputs["inputs_embeds"].to(self.device),
            mm_inputs["attention_mask"].to(self.device),
        )

    def _get_hf_model(self):
        """Return embedding wrapper for input construction."""
        return self._embed_model

    def _generate(self, visual_embeds: torch.Tensor, prompt: str) -> str:
        inputs_embeds, attention_mask = self._build_input_embeds(visual_embeds, prompt)
        if self._vllm_available:
            return self._vllm_generate_single(inputs_embeds, attention_mask)
        return self._hf_generate_single(inputs_embeds, attention_mask)

    def _hf_generate_single(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> str:
        return self._hf_generate_batch(inputs_embeds, attention_mask)[0]

    def _hf_generate_batch(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> List[str]:
        """Generate for a batch of left-padded inputs_embeds."""
        do_sample = self.temperature > 0
        gen_kwargs: dict = dict(
            inputs_embeds=inputs_embeds.to(self.device),
            attention_mask=attention_mask.to(self.device),
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
        out = self.llm_engine.generate(**gen_kwargs)
        return [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in out]

    def _vllm_generate_single(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor
    ) -> str:
        """Generate using vLLM's EmbedsPrompt API (vLLM ≥ 0.19)."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=1.0,
        )
        outputs = self.llm_engine.generate(
            {"prompt_embeds": inputs_embeds.cpu()},
            sampling_params=sampling_params,
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text

    def _vllm_generate_batch(
        self,
        per_sample: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> list[str]:
        """Generate batch via vLLM's EmbedsPrompt API with continuous batching."""
        from vllm import SamplingParams

        sp = SamplingParams(
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=1.0,
        )
        batch_inputs = [{"prompt_embeds": e.cpu()} for e, _ in per_sample]
        outputs = self.llm_engine.generate(
            batch_inputs, sampling_params=sp, use_tqdm=False
        )
        return [out.outputs[0].text for out in outputs]

    def _load_weights(self, ckpt_path: str) -> None:
        state_dict = torch.load(ckpt_path, map_location="cpu")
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

        if agg_state:
            self.aggregator.load_state_dict(agg_state, strict=False)
        if proj_state:
            self.projector.load_state_dict(proj_state, strict=False)

        if llm_state and self.lora_cfg is not None and not self._vllm_available:
            # HF fallback path with LoRA: apply adapter structure, load weights,
            # then merge into base model for clean inference (no PEFT overhead).
            from peft import LoraConfig, TaskType, get_peft_model

            print("[VLLMRunner] Merging LoRA adapters into HF model for inference...")
            peft_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.lora_cfg.get("r", 64),
                lora_alpha=self.lora_cfg.get("lora_alpha", 128),
                lora_dropout=0.0,
                target_modules=self.lora_cfg.get(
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
                bias=self.lora_cfg.get("bias", "none"),
                inference_mode=True,
            )
            peft_model = get_peft_model(self.llm_engine, peft_cfg)
            missing, unexpected = peft_model.load_state_dict(llm_state, strict=False)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected LLM keys in LoRA checkpoint {ckpt_path!r}: "
                    f"{unexpected[:5]}"
                )
            self.llm_engine = peft_model.merge_and_unload()
            self.llm_engine.eval()
            print(f"[VLLMRunner] LoRA merged — {len(llm_state)} adapter keys applied")
        elif llm_state and self._vllm_available:
            # vLLM path: LoRA was already merged before vLLM init (in __init__).
            pass
        elif llm_state:
            print(
                "[VLLMRunner] WARNING: llm.* keys in checkpoint but no lora_cfg provided — "
                "LLM weights skipped. Pass lora_cfg to load adapter weights."
            )

        print(f"[VLLMRunner] Loaded weights from {ckpt_path}")
