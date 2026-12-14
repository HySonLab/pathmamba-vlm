"""
Convert a DeepSpeed sharded checkpoint to the flat model.pt format used by
evaluate.py and VLLMRunner.

Training produces model.pt automatically when using torchrun.  For DeepSpeed
runs (ZeRO-2 or ZeRO-3) where the side-save in the trainer could not run
(e.g. on an older checkpoint), this script performs the conversion manually.

The output model.pt contains:
  - aggregator.*  — aggregator weights
  - projector.*  — projector weights
  - llm.*        — LoRA adapter weights (Stage 2 only, raw adapters not merged)

LoRA adapters are NOT merged here.  The merge happens at inference time inside
VLLMRunner when evaluate.py is run.

Usage
-----
# Stage 1 or Stage 2 checkpoint directory (the checkpoint-NNN folder):
python scripts/merge_checkpoint.py \\
    --checkpoint_dir work_dirs/stage1/<exp>/checkpoint-1000 \\
    --output         work_dirs/stage1/<exp>/model.pt

# Auto-discover config from sibling config.yaml (parent dir):
python scripts/merge_checkpoint.py \\
    --checkpoint_dir work_dirs/stage2/<exp>/checkpoint-2000 \\
    --output         work_dirs/stage2/<exp>/model.pt
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch
import yaml

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert a DeepSpeed checkpoint to flat model.pt for evaluate.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Path to a checkpoint-NNN directory (contains global_step*/ sub-dirs "
        "for DeepSpeed or model.pt directly for torchrun).",
    )
    p.add_argument(
        "--output",
        required=True,
        help="Output path for model.pt.",
    )
    p.add_argument(
        "--config",
        default=None,
        help="Training YAML config. Auto-discovered from <checkpoint_dir>/../config.yaml "
        "if omitted.",
    )
    p.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Cast tensors to this dtype before saving (default: bfloat16).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config discovery
# ---------------------------------------------------------------------------


def _find_config(checkpoint_dir: Path) -> Path:
    candidate = checkpoint_dir.parent / "config.yaml"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"No config.yaml found next to {checkpoint_dir}.\n" "Pass --config explicitly."
    )


# ---------------------------------------------------------------------------
# Checkpoint format detection
# ---------------------------------------------------------------------------


def detect_format(checkpoint_dir: Path) -> str:
    """Return 'model_pt', 'zero2', or 'zero3'."""
    if (checkpoint_dir / "model.pt").is_file():
        return "model_pt"

    global_step_dirs = sorted(checkpoint_dir.glob("global_step*"))
    if not global_step_dirs:
        raise FileNotFoundError(
            f"No model.pt and no global_step*/ dirs found in {checkpoint_dir}.\n"
            "This does not look like a HistoVLM checkpoint directory."
        )

    gs_dir = global_step_dirs[0]
    zero3_files = list(gs_dir.glob("zero_pp_rank_*"))
    if zero3_files:
        return "zero3"
    return "zero2"


# ---------------------------------------------------------------------------
# State dict loaders
# ---------------------------------------------------------------------------


def load_zero2_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    global_step_dirs = sorted(checkpoint_dir.glob("global_step*"))
    if not global_step_dirs:
        raise FileNotFoundError(f"No global_step*/ dir in {checkpoint_dir}")
    gs_dir = global_step_dirs[-1]  # use latest

    rank0 = gs_dir / "mp_rank_00_model_states.pt"
    if not rank0.is_file():
        raise FileNotFoundError(f"Expected {rank0} for ZeRO-2 checkpoint")

    raw = torch.load(rank0, map_location="cpu", weights_only=False)
    # DeepSpeed ZeRO-2 stores model under the 'module' key
    state = raw.get("module", raw)
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


def load_zero3_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    try:
        from deepspeed.utils.zero_to_fp32 import load_state_dict_from_zero_checkpoint
    except ImportError:
        sys.exit(
            "[merge_checkpoint] ERROR: deepspeed is required to convert ZeRO-3 "
            "checkpoints.\n  Install with: pip install deepspeed"
        )
    print(f"[merge_checkpoint] Consolidating ZeRO-3 shards from {checkpoint_dir} ...")
    return load_state_dict_from_zero_checkpoint(str(checkpoint_dir))


# ---------------------------------------------------------------------------
# Key filtering
# ---------------------------------------------------------------------------

_LORA_KEY_RE = re.compile(r"lora_(A|B|embedding_A|embedding_B)\.")


def filter_trainable(
    state: dict[str, torch.Tensor],
    config: dict,
) -> dict[str, torch.Tensor]:
    """
    Keep only the keys that should be in a HistoVLM model.pt:
      - aggregator.*  (always)
      - projector.*   (always)
      - llm.*         (only LoRA adapter keys when config has a 'lora' block)

    Frozen base LLM weights (non-adapter llm.* keys) are always dropped.
    """
    has_lora = bool(config.get("lora"))
    result: dict[str, torch.Tensor] = {}

    for k, v in state.items():
        if k.startswith("aggregator.") or k.startswith("projector."):
            result[k] = v
        elif k.startswith("llm.") and has_lora and _LORA_KEY_RE.search(k):
            result[k] = v

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir).resolve()

    if not checkpoint_dir.is_dir():
        sys.exit(f"[merge_checkpoint] ERROR: not a directory: {checkpoint_dir}")

    config_path = Path(args.config) if args.config else _find_config(checkpoint_dir)
    config = yaml.safe_load(config_path.read_text())

    fmt = detect_format(checkpoint_dir)
    print(f"[merge_checkpoint] Detected format: {fmt}")

    if fmt == "model_pt":
        print(
            "[merge_checkpoint] Checkpoint already has model.pt — "
            "re-filtering and re-casting to requested dtype."
        )
        raw = torch.load(
            checkpoint_dir / "model.pt", map_location="cpu", weights_only=True
        )
        state = raw
    elif fmt == "zero2":
        state = load_zero2_state(checkpoint_dir)
    else:
        state = load_zero3_state(checkpoint_dir)

    filtered = filter_trainable(state, config)
    print(
        f"[merge_checkpoint] Keys before filter: {len(state)} → after: {len(filtered)}"
    )

    if not filtered:
        sys.exit(
            "[merge_checkpoint] ERROR: no keys survived filtering.\n"
            "Check that the checkpoint contains aggregator.* / projector.* keys."
        )

    # Cast dtype
    target_dtype = getattr(torch, args.dtype)
    filtered = {
        k: v.to(dtype=target_dtype) if v.is_floating_point() else v
        for k, v in filtered.items()
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(filtered, output)
    print(f"[merge_checkpoint] Saved {len(filtered)} tensors → {output}")

    # Summary
    agg_keys = [k for k in filtered if k.startswith("aggregator.")]
    proj_keys = [k for k in filtered if k.startswith("projector.")]
    llm_keys = [k for k in filtered if k.startswith("llm.")]
    print(
        f"[merge_checkpoint]   aggregator: {len(agg_keys)} keys | "
        f"projector: {len(proj_keys)} keys | "
        f"llm (LoRA adapters): {len(llm_keys)} keys"
    )
    if llm_keys:
        print(
            "[merge_checkpoint] LoRA adapters saved as raw weights (not merged).\n"
            "           VLLMRunner merges them in memory at evaluation time."
        )


if __name__ == "__main__":
    main()
