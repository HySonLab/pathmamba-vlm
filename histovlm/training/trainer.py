"""
HistoVLMTrainer — HuggingFace Trainer subclass.

Overrides compute_loss() to route non-standard batch keys
(pixel_values, coords, slide_labels) to HistoVLM.forward()
without confusing the base Trainer.

Also overrides _save_checkpoint() to save only the trainable
components (aggregator + projector + any LoRA adapters),
avoiding redundant storage of the frozen base LLM weights.
"""
from __future__ import annotations

import glob
import os
import re
import time
from typing import Any, Dict, Optional

import torch
from transformers import Trainer
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from histovlm.profiling import ThroughputMonitor

# trainer_state.json — used for saving / resuming training state
_TRAINER_STATE_NAME = "trainer_state.json"


class HistoVLMTrainer(Trainer):
    """HuggingFace Trainer for HistoVLM with multimodal batch support."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._best_train_loss = float("inf")
        self._throughput = ThroughputMonitor(flops_per_sample=0.0, mode="train")
        self._step_start_time = time.perf_counter()

    def compute_loss(
        self,
        model,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[int] = None,
    ):
        # Pop multimodal-specific keys before passing to model
        pixel_values = inputs.pop("pixel_values", None)
        coords = inputs.pop("coords", None)
        slide_labels = inputs.pop("slide_labels", None)

        outputs = model(
            **inputs,
            pixel_values=pixel_values,
            coords=coords,
            slide_labels=slide_labels,
        )

        loss = outputs.loss

        # Track throughput
        now = time.perf_counter()
        batch_size = inputs.get("input_ids", inputs.get("labels")).shape[0]
        self._throughput.record_step(batch_size, now - self._step_start_time)
        self._step_start_time = now

        # Log throughput + individual loss components
        if self.state.global_step % self.args.logging_steps == 0:
            self.log(self._throughput.summary())
            if outputs.loss_gen is not None:
                self.log({"loss_gen": outputs.loss_gen.item()})
            if outputs.loss_bag is not None and outputs.loss_bag.item() != 0:
                self.log({"loss_bag": outputs.loss_bag.item()})
            if outputs.loss_contrast is not None and outputs.loss_contrast.item() != 0:
                self.log({"loss_contrast": outputs.loss_contrast.item()})

        self._step_start_time = time.perf_counter()
        return (loss, outputs) if return_outputs else loss

    def _save_checkpoint(self, model, trial, metrics=None):
        """Save aggregator + projector + LoRA weights (skip frozen LLM base weights).

        For DeepSpeed: delegates to parent Trainer for ZeRO format, then also writes
        a flat model.pt compatible with evaluate.py (same format as non-DS path).
        """
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        output_dir = os.path.join(self.args.output_dir, checkpoint_folder)

        # When DeepSpeed is active, let parent handle ZeRO-format checkpoint first,
        # then write our flat model.pt alongside it.
        if getattr(self, "deepspeed", None) is not None:
            result = super()._save_checkpoint(model, trial)
            try:
                self._save_deepspeed_model_pt(model, output_dir)
            except Exception as e:
                print(
                    f"[trainer] WARNING: could not write model.pt for DS checkpoint: {e}\n"
                    "         Run scripts/merge_checkpoint.py post-training to convert manually."
                )
            return result

        # Custom save for non-DeepSpeed training: save only trainable components
        os.makedirs(output_dir, exist_ok=True)

        trainable_state = None
        if self.args.should_save:
            # Unwrap DDP / FSDP
            unwrapped = self.accelerator.unwrap_model(model)

            # Collect trainable state dict
            trainable_state = {
                k: v
                for k, v in unwrapped.state_dict().items()
                if _is_trainable(unwrapped, k)
            }
            torch.save(trainable_state, os.path.join(output_dir, "model.pt"))

            # Save tokenizer/processor and training args
            # `processing_class` replaced `tokenizer` in transformers >= 4.46
            processor = getattr(self, "processing_class", None) or getattr(
                self, "tokenizer", None
            )
            if processor is not None:
                processor.save_pretrained(output_dir)
            # `save_to_json` renamed to `to_json_file` in transformers >= 4.46
            save_fn = getattr(self.args, "to_json_file", None) or getattr(
                self.args, "save_to_json", None
            )
            if save_fn is not None:
                save_fn(os.path.join(output_dir, "training_args.json"))

        # Optimizer, scheduler, scaler, and RNG state must be saved on every
        # rank so that resuming works correctly under DDP (each rank has its
        # own optimizer / RNG state).
        self._save_optimizer_and_scheduler(output_dir)
        self._save_scaler(output_dir)
        self._save_rng_state(output_dir)

        if self.args.should_save:
            self.state.save_to_json(os.path.join(output_dir, _TRAINER_STATE_NAME))
            self._maybe_save_best(trainable_state)
            # Rotate old checkpoints to honour save_total_limit
            self._rotate_checkpoints_custom()

    def _rotate_checkpoints_custom(self) -> None:
        """Remove the oldest checkpoint directories when they exceed *save_total_limit*.

        Mirrors the logic of ``transformers.trainer_utils.rotate_checkpoints``:
        always preserves the most-recent checkpoint and the best-model checkpoint
        (if tracked by the Trainer state).
        Only runs on the process responsible for saving (``args.should_save``).
        """
        # Only the saving process should rotate — avoids race conditions in DDP
        if not self.args.should_save:
            return

        save_limit = self.args.save_total_limit
        if save_limit is None or save_limit <= 0:
            return  # unlimited checkpoints

        import shutil as _shutil

        output_dir = self.args.output_dir
        # Find all checkpoint-* directories and sort by the step number suffix
        pattern = os.path.join(output_dir, f"{PREFIX_CHECKPOINT_DIR}-*")
        checkpoints = sorted(
            glob.glob(pattern),
            key=lambda p: self._ckpt_step(p),
        )
        if len(checkpoints) <= save_limit:
            return

        # Checkpoints that must NOT be deleted
        protected = {checkpoints[-1]}  # most recent — needed for resuming

        # Also protect the best-model checkpoint if the Trainer is tracking one
        best = getattr(self.state, "best_model_checkpoint", None)
        if best is not None:
            protected.add(os.path.normpath(best))

        # Delete oldest non-protected checkpoints until we reach save_limit
        num_to_keep = max(save_limit, len(protected))
        remaining = len(checkpoints)
        for ckpt_dir in checkpoints:
            if remaining <= num_to_keep:
                break
            if os.path.normpath(ckpt_dir) not in protected:
                print(
                    f"[trainer] Removing old checkpoint "
                    f"(save_total_limit={save_limit}): {ckpt_dir}"
                )
                _shutil.rmtree(ckpt_dir, ignore_errors=True)
                remaining -= 1

    @staticmethod
    def _ckpt_step(path: str) -> int:
        """Extract the global-step number from a checkpoint directory name."""
        m = re.search(rf"{PREFIX_CHECKPOINT_DIR}-(\d+)", os.path.basename(path))
        return int(m.group(1)) if m else 0

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None) -> None:
        """Load trainable weights from our custom ``model.pt`` checkpoint.

        The parent Trainer looks for ``pytorch_model.bin`` / ``model.safetensors``,
        which our ``_save_checkpoint`` does not write.  Instead we persist only
        the trainable parameters in ``model.pt``.  This override teaches the
        Trainer how to reload them.
        """
        if model is None:
            model = self.model

        model_pt = os.path.join(resume_from_checkpoint, "model.pt")
        if not os.path.isfile(model_pt):
            # Fall back to the standard HF loading path (e.g. adapters, safetensors)
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        print(f"[trainer] Loading trainable weights from {model_pt}")
        unwrapped = self.accelerator.unwrap_model(model)
        state_dict = torch.load(model_pt, map_location="cpu", weights_only=True)

        # Load into the unwrapped model, strict=False because the checkpoint
        # only contains trainable keys (aggregator / projector / LoRA adapters).
        missing, unexpected = unwrapped.load_state_dict(state_dict, strict=False)
        if missing:
            # Filter out non-trainable missing keys (frozen LLM params are expected)
            trainable_missing = [k for k in missing if _is_trainable(unwrapped, k)]
            if trainable_missing:
                print(
                    f"[trainer] WARNING: trainable keys missing from checkpoint: "
                    f"{trainable_missing[:5]}{'…' if len(trainable_missing) > 5 else ''}"
                )
        if unexpected:
            print(f"[trainer] WARNING: unexpected keys in checkpoint: {unexpected[:5]}")

    def _save_deepspeed_model_pt(self, model, output_dir: str) -> None:
        """Write a flat model.pt alongside the DeepSpeed checkpoint directory.

        ZeRO-2: model weights are replicated across GPUs — grab state_dict on rank 0.
        ZeRO-3: model weights are sharded — use GatheredParameters to collect on rank 0.
        Only rank 0 writes to disk; all ranks participate in the collective gather.
        """
        import torch.distributed as dist

        os.makedirs(output_dir, exist_ok=True)
        unwrapped = self.accelerator.unwrap_model(model)

        ds_cfg = getattr(self.accelerator, "deepspeed_config", None) or {}
        zero_stage = ds_cfg.get("zero_optimization", {}).get("stage", 0)

        if zero_stage >= 3:
            # ZeRO-3: must gather sharded parameters before reading
            import deepspeed

            trainable_params = [
                (n, p)
                for n, p in unwrapped.named_parameters()
                if _is_trainable(unwrapped, n)
            ]
            with deepspeed.zero.GatheredParameters(
                [p for _, p in trainable_params], modifier_rank=0
            ):
                if not dist.is_initialized() or dist.get_rank() == 0:
                    state = {n: p.detach().cpu().clone() for n, p in trainable_params}
                    torch.save(state, os.path.join(output_dir, "model.pt"))
                    self._maybe_save_best(state)
        else:
            # ZeRO-2: weights replicated, state_dict() works on rank 0
            if not dist.is_initialized() or dist.get_rank() == 0:
                trainable_state = {
                    k: v.detach().cpu()
                    for k, v in unwrapped.state_dict().items()
                    if _is_trainable(unwrapped, k)
                }
                torch.save(trainable_state, os.path.join(output_dir, "model.pt"))
                self._maybe_save_best(trainable_state)

    def _maybe_save_best(self, trainable_state: dict) -> None:
        """Write best_model.pt when the most recent logged loss improves."""
        recent_loss = next(
            (e["loss"] for e in reversed(self.state.log_history) if "loss" in e),
            None,
        )
        if recent_loss is not None and recent_loss < self._best_train_loss:
            self._best_train_loss = recent_loss
            best_path = os.path.join(self.args.output_dir, "best_model.pt")
            torch.save(trainable_state, best_path)
            self.log({"best_train_loss": recent_loss})

    def save_model(self, output_dir=None, _internal_call=False):
        """Save only trainable components (aggregator + projector + LoRA) to model.pt.

        Overrides the default Trainer.save_model() which would dump the full
        frozen LLM weights alongside the trained adapters.
        """
        out = output_dir or self.args.output_dir
        os.makedirs(out, exist_ok=True)

        if getattr(self, "deepspeed", None) is not None:
            self._save_deepspeed_model_pt(self.model, out)
        elif self.args.should_save:
            unwrapped = self.accelerator.unwrap_model(self.model)
            trainable_state = {
                k: v.detach().cpu()
                for k, v in unwrapped.state_dict().items()
                if _is_trainable(unwrapped, k)
            }
            torch.save(trainable_state, os.path.join(out, "model.pt"))

        if self.args.should_save:
            processor = getattr(self, "processing_class", None) or getattr(
                self, "tokenizer", None
            )
            if processor is not None:
                processor.save_pretrained(out)


def _is_trainable(model, key: str) -> bool:
    """Return True if the parameter requires grad or belongs to aggregator/projector."""
    # Walk the module tree to check requires_grad
    parts = key.split(".")
    obj = model
    try:
        for p in parts[:-1]:
            obj = getattr(obj, p)
        param = getattr(obj, parts[-1])
        if isinstance(param, torch.Tensor):
            return param.requires_grad
    except AttributeError:
        pass
    # Fallback: include aggregator and projector keys unconditionally
    return key.startswith("aggregator.") or key.startswith("projector.")
