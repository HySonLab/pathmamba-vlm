"""
Training setup utilities: LoRA, QLoRA, checkpoint loading, module freezing.
"""
from __future__ import annotations

import os
from typing import List, Optional

import torch
import torch.nn as nn


def freeze_module(module: nn.Module) -> None:
    for p in module.parameters():
        p.requires_grad_(False)


def setup_lora(model, lora_cfg: dict):
    """
    Apply LoRA to model.llm using PEFT.

    lora_cfg keys:
      r, lora_alpha, lora_dropout, target_modules, bias (default 'none')
    """
    from peft import LoraConfig, get_peft_model, TaskType

    target_modules = lora_cfg.get(
        "target_modules",
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.get("r", 64),
        lora_alpha=lora_cfg.get("lora_alpha", 128),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        target_modules=target_modules,
        bias=lora_cfg.get("bias", "none"),
        inference_mode=False,
    )

    model.llm = get_peft_model(model.llm, lora_config)
    model.llm.print_trainable_parameters()
    return model


def setup_qlora(model, lora_cfg: dict, llm_name_or_path: Optional[str] = None):
    """
    Reload LLM in 4-bit NF4 quantization, then apply LoRA.

    llm_name_or_path: required when reloading from HF hub (extracted from
                      model.llm.config.name_or_path if omitted).
    """
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    name_or_path = llm_name_or_path or model.llm.config._name_or_path
    from transformers import AutoModelForCausalLM

    model.llm = AutoModelForCausalLM.from_pretrained(
        name_or_path,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.llm = prepare_model_for_kbit_training(model.llm, use_gradient_checkpointing=True)

    return setup_lora(model, lora_cfg)


def load_stage1_checkpoint(model, ckpt_path: str) -> None:
    """
    Load aggregator + projector weights from a Phase 1 checkpoint.

    The checkpoint is expected to be a state dict saved by HistoVLMTrainer
    (i.e., a flat dict of {key: tensor} where keys start with
    'aggregator.' or 'projector.').

    LLM weights are intentionally skipped — they come from the pretrained
    HuggingFace weights, not the Phase 1 snapshot.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu")

    # Support checkpoints that wrap the dict in a 'state_dict' key
    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    agg_prefix = "aggregator."
    proj_prefix = "projector."

    agg_state = {
        k[len(agg_prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(agg_prefix)
    }
    proj_state = {
        k[len(proj_prefix):]: v
        for k, v in state_dict.items()
        if k.startswith(proj_prefix)
    }

    if agg_state:
        missing, unexpected = model.aggregator.load_state_dict(agg_state, strict=False)
        if missing:
            print(f"[load_stage1] aggregator missing keys: {missing}")
        if unexpected:
            print(f"[load_stage1] aggregator unexpected keys: {unexpected}")

    if proj_state:
        missing, unexpected = model.projector.load_state_dict(proj_state, strict=False)
        if missing:
            print(f"[load_stage1] projector missing keys: {missing}")
        if unexpected:
            print(f"[load_stage1] projector unexpected keys: {unexpected}")

    print(f"[load_stage1] Loaded aggregator and projector from {ckpt_path}")
