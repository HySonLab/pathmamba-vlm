"""
HistoVLM training entry point.

Usage:
  # Phase 1 — caption alignment (single or multi-GPU via torchrun)
  python train.py --config configs/stage1_caption.yaml

  # Phase 2 — SFT with LoRA (multi-GPU)
  torchrun --nproc_per_node=2 train.py --config configs/stage2_sft.yaml

  # Dry run (build model + dataset, skip training)
  python train.py --config configs/stage1_caption.yaml --dry_run

Each run creates a uniquely named experiment directory under the config's
output_dir, e.g.:
  work_dirs/stage1/stage1_gmmamba_simple_qwen2.5-7b_nolora_20260505_143022/

The original config is copied into that directory as config.yaml so you can
always reconstruct what was trained.  An experiment.json file records the
name, source config path, and creation timestamp.

To evaluate a finished experiment:
  python evaluate.py --experiment_dir work_dirs/stage1/<exp_name> ...

To load Stage-1 weights in Stage-2, set pretrained_pth in your Stage-2
config to the path printed at the end of Stage-1 training.
"""
import argparse
import json
import os
import shutil
import time
from datetime import datetime

import torch
import yaml
from transformers import AutoTokenizer, TrainingArguments

try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

from histovlm.data import DataCollatorForWSI, WSIDataset
from histovlm.models import HistoVLM
from histovlm.profiling import count_model_flops, print_flops_report
from histovlm.training import (
    HistoVLMTrainer,
    load_stage1_checkpoint,
    setup_lora,
    setup_qlora,
)


def _build_experiment_name(config: dict) -> str:
    """Derive a human-readable, unique experiment name from key config fields."""
    model_cfg = config.get("model", {})
    stage = "stage2" if model_cfg.get("pretrained_pth") else "stage1"
    agg_cfg = model_cfg.get("aggregator", {})
    agg_type = agg_cfg.get("type", "agg")
    proj_type = model_cfg.get("projector", {}).get("type", "proj")

    # Include kmeans_input mode when it's not the default ("auto")
    kmeans_input = agg_cfg.get("kmeans_input", "auto")
    km_tag = f"_km-{kmeans_input}" if kmeans_input != "auto" else ""

    llm_path = model_cfg.get("llm", {}).get("name_or_path", "llm")
    llm_short = llm_path.split("/")[-1].lower()
    for suffix in ("-instruct", "-chat", "-it"):
        llm_short = llm_short.replace(suffix, "")

    lora_cfg = config.get("lora")
    if lora_cfg:
        prefix = "q" if lora_cfg.get("use_qlora") else ""
        lora_tag = f"{prefix}lora-r{lora_cfg.get('r', '?')}"
    else:
        lora_tag = "nolora"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stage}_{agg_type}{km_tag}_{proj_type}_{llm_short}_{lora_tag}_{ts}"


def _init_experiment_dir(output_dir: str, config_path: str, exp_name: str) -> None:
    """Create the experiment directory and snapshot the config + metadata into it."""
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy2(config_path, os.path.join(output_dir, "config.yaml"))
    meta = {
        "experiment_name": exp_name,
        "config_source": os.path.abspath(config_path),
        "created_at": datetime.now().isoformat(),
    }
    with open(os.path.join(output_dir, "experiment.json"), "w") as f:
        json.dump(meta, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Train HistoVLM")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Build model + dataset and exit without training",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="Path to a checkpoint directory to resume from",
    )
    parser.add_argument(
        "--deepspeed_config",
        default=None,
        help="Path to DeepSpeed JSON config (enables ZeRO-3 + CPU offload)",
    )
    parser.add_argument(
        "--pretrained_pth",
        default=None,
        help="Path to Stage 1 model.pt. Overrides pretrained_pth in the config.",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", 0)),
        help="Local rank for distributed training (set by torchrun)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.pretrained_pth:
        config.setdefault("model", {})["pretrained_pth"] = args.pretrained_pth
        print(f"[train] pretrained_pth override: {args.pretrained_pth}")

    # ------------------------------------------------------------------ #
    # Tokenizer
    # ------------------------------------------------------------------ #
    llm_name = config["model"]["llm"]["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ------------------------------------------------------------------ #
    # Experiment directory — unique name derived from config key fields.
    # Only local rank 0 creates the directory and writes a marker file so
    # that all ranks share the *same* experiment directory (no duplicates
    # when using torchrun with multiple processes).
    # ------------------------------------------------------------------ #
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    training_cfg = config["training"]
    base_dir = training_cfg.get("output_dir", "work_dirs/experiment")
    os.makedirs(base_dir, exist_ok=True)
    marker_path = os.path.join(base_dir, ".latest_exp_name")

    # Record when this process started so non-zero ranks can distinguish a
    # freshly-written marker from a stale one left by a previous run.
    run_start = time.time()

    if local_rank == 0:
        exp_name = _build_experiment_name(config)
        exp_dir = os.path.join(base_dir, exp_name)
        training_cfg["output_dir"] = exp_dir
        _init_experiment_dir(exp_dir, args.config, exp_name)
        # Write marker atomically so other ranks always see a complete value.
        tmp = marker_path + ".tmp"
        with open(tmp, "w") as f:
            f.write(exp_name)
        os.replace(tmp, marker_path)
        print(f"[train] Experiment : {exp_name}")
        print(f"[train] Output dir : {exp_dir}")
    else:
        # Wait for rank 0 to write a marker that is *newer* than this run's
        # start time, so we never accidentally read a stale file from a
        # previous run (up to 60 seconds).
        for _ in range(60):
            if os.path.exists(marker_path):
                mtime = os.path.getmtime(marker_path)
                # Allow 2 s of tolerance for clock skew / filesystem buffering.
                if mtime >= run_start - 2:
                    break
            time.sleep(1)
        else:
            raise RuntimeError(
                f"[train] Rank {local_rank}: timed out waiting for a fresh "
                "experiment directory marker from rank 0."
            )
        with open(marker_path) as f:
            exp_name = f.read().strip()
        exp_dir = os.path.join(base_dir, exp_name)
        training_cfg["output_dir"] = exp_dir
        print(f"[train] Experiment : {exp_name}")
        print(f"[train] Output dir : {exp_dir}")

    # ------------------------------------------------------------------ #
    # W&B — init on global rank 0 only so each run is logged once
    # ------------------------------------------------------------------ #
    is_main = int(os.environ.get("RANK", 0)) == 0
    use_wandb = _WANDB_AVAILABLE and is_main
    if use_wandb:
        wandb.init(
            project="histovlm",
            name=exp_name,
            config=config,
            dir=exp_dir,
        )
        print(f"[train] W&B run    : {wandb.run.url}")
    elif not _WANDB_AVAILABLE:
        print("[train] WARNING: wandb is not installed — skipping W&B logging.")

    # ------------------------------------------------------------------ #
    # Model
    # ------------------------------------------------------------------ #
    print(f"[train] Building HistoVLM from config: {args.config}")
    model = HistoVLM.from_config(config)

    # Apply LoRA / QLoRA
    lora_cfg = config.get("lora")
    if lora_cfg:
        if lora_cfg.get("use_qlora", False):
            model = setup_qlora(model, lora_cfg, llm_name_or_path=llm_name)
        else:
            model = setup_lora(model, lora_cfg)

    # Load Phase 1 checkpoint for Phase 2
    pretrained_pth = config["model"].get("pretrained_pth")
    if pretrained_pth:
        load_stage1_checkpoint(model, pretrained_pth)

    if args.dry_run:
        print("[train] Dry run complete — model built successfully.")
        _print_param_counts(model)
        _print_flops(model, config)
        return

    # ------------------------------------------------------------------ #
    # Dataset + collator
    # ------------------------------------------------------------------ #
    data_cfg = config.get("data", {})
    print(f"[train] Loading dataset from: {data_cfg['train_path']}")
    train_dataset = WSIDataset(
        data_path=data_cfg["train_path"],
        tokenizer=tokenizer,
        data_config=data_cfg,
    )
    print(f"[train] Dataset size: {len(train_dataset)} samples")

    collator = DataCollatorForWSI(tokenizer=tokenizer)

    # ------------------------------------------------------------------ #
    # TrainingArguments
    # ------------------------------------------------------------------ #
    if args.deepspeed_config:
        training_cfg["deepspeed"] = args.deepspeed_config
    if use_wandb:
        training_cfg["report_to"] = "wandb"
    training_args = TrainingArguments(**training_cfg)

    # ------------------------------------------------------------------ #
    # FLOPs report (before training)
    # ------------------------------------------------------------------ #
    _print_flops(model, config)

    # ------------------------------------------------------------------ #
    # Trainer
    # ------------------------------------------------------------------ #
    trainer = HistoVLMTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
    )

    print("[train] Starting training …")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()

    if use_wandb:
        wandb.finish()

    model_pt = os.path.join(exp_dir, "model.pt")
    print("\n[train] Done.")
    print(f"[train] Experiment dir : {exp_dir}")
    print(f"[train] Config snapshot: {os.path.join(exp_dir, 'config.yaml')}")
    print(f"[train] Checkpoint     : {model_pt}")
    if exp_name.startswith("stage1"):
        print("\n[train] To run Stage 2, set in your stage2 config:")
        print(f"          pretrained_pth: {model_pt}")
    print("\n[train] To evaluate:")
    print(
        f"          python evaluate.py --experiment_dir {exp_dir} --test_csv ... --feat_dir ... --output_csv ..."
    )


def _print_param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] Total params:     {total / 1e6:.1f}M")
    print(
        f"[train] Trainable params: {trainable / 1e6:.1f}M ({100 * trainable / total:.1f}%)"
    )


def _print_flops(model, config: dict) -> None:
    """Print FLOPs report for the model. Non-blocking on error."""
    try:
        data_cfg = config.get("data", {})
        num_patches = data_cfg.get("max_patches", 10000)
        seq_len = config.get("training", {}).get("max_length", 2048)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        flops = count_model_flops(
            model,
            num_patches=num_patches,
            seq_len=seq_len,
            device=device,
        )
        print_flops_report(flops, label="HistoVLM")

        if _WANDB_AVAILABLE and wandb.run is not None:
            wandb.log(
                {
                    "flops/aggregator_GFLOPs": flops["aggregator_GFLOPs"],
                    "flops/projector_GFLOPs": flops["projector_GFLOPs"],
                    "flops/llm_TFLOPs": flops["llm_TFLOPs"],
                    "flops/total_TFLOPs": flops["total_TFLOPs"],
                    "flops/training_TFLOPs_per_sample": flops[
                        "training_TFLOPs_per_sample"
                    ],
                }
            )
    except Exception as e:
        print(f"[train] WARNING: FLOPs counting failed: {e}")


if __name__ == "__main__":
    main()
