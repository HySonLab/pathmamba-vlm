"""
HistoVLM profiling utilities.

Provides:
  - count_model_flops(): estimate total FLOPs for a single forward pass
  - ThroughputMonitor: track samples/sec and TFLOPS during training/inference
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch


def count_model_flops(
    model: torch.nn.Module,
    num_patches: int = 10000,
    num_visual_tokens: int = 37,
    seq_len: int = 2048,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Estimate FLOPs for one forward pass (aggregator + projector + LLM).

    Returns a dict with FLOPs breakdown:
      aggregator_flops, projector_flops, llm_flops, total_flops
      (all in units of 1e12, i.e. TFLOPs)
    """
    from fvcore.nn import FlopCountAnalysis

    model.eval()
    results = {}

    # ----------------------------------------------------------------
    # Aggregator FLOPs
    # ----------------------------------------------------------------
    agg = getattr(model, "aggregator", None)
    proj = getattr(model, "projector", None)
    llm = getattr(model, "llm", None)

    agg_flops = 0.0
    proj_flops = 0.0
    llm_flops = 0.0

    if agg is not None:
        try:
            x_dummy = torch.randn(1, num_patches, agg.output_dim, device=device)
            coords_dummy = torch.rand(1, num_patches, 2, device=device) * 1000

            with torch.no_grad():
                fc = FlopCountAnalysis(agg, (x_dummy, coords_dummy))
                fc.unsupported_ops_warnings(False)
                fc.uncalled_modules_warnings(False)
                agg_flops = float(fc.total())
        except Exception as e:
            print(f"[profiling] Could not count aggregator FLOPs: {e}")
            # Fallback: estimate from parameter count
            agg_params = sum(p.numel() for p in agg.parameters())
            agg_flops = 2 * agg_params * num_patches  # rough estimate

    if proj is not None and agg is not None:
        try:
            # Projector takes aggregator output
            with torch.no_grad():
                agg_out = agg(
                    torch.randn(1, num_patches, agg.output_dim, device=device),
                    torch.rand(1, num_patches, 2, device=device) * 1000,
                )
            # Build the input dict the projector expects
            proj_input = {
                "sequence_features": agg_out.sequence_features,
                "bag_token": agg_out.bag_token,
            }
            if agg_out.group_features is not None:
                proj_input["group_features"] = agg_out.group_features
            if agg_out.dmb_features is not None:
                proj_input["dmb_features"] = agg_out.dmb_features

            with torch.no_grad():
                fc = FlopCountAnalysis(proj, (proj_input,))
                fc.unsupported_ops_warnings(False)
                fc.uncalled_modules_warnings(False)
                proj_flops = float(fc.total())
        except Exception as e:
            print(f"[profiling] Could not count projector FLOPs: {e}")
            proj_params = sum(p.numel() for p in proj.parameters())
            proj_flops = 2 * proj_params * num_visual_tokens

    # ----------------------------------------------------------------
    # LLM FLOPs — analytical estimate
    # For a transformer: forward ≈ 2 * P * S (P=params, S=seq_len)
    # Backward ≈ 4 * P * S (gradient + optimizer)
    # Total training ≈ 6 * P * S per sample
    # ----------------------------------------------------------------
    if llm is not None:
        llm_params = sum(p.numel() for p in llm.parameters())
        llm_flops = 2 * llm_params * seq_len  # forward only
    else:
        # Estimate from model total params minus agg/proj
        total_params = sum(p.numel() for p in model.parameters())
        agg_proj_params = 0
        if agg is not None:
            agg_proj_params += sum(p.numel() for p in agg.parameters())
        if proj is not None:
            agg_proj_params += sum(p.numel() for p in proj.parameters())
        llm_params = total_params - agg_proj_params
        llm_flops = 2 * llm_params * seq_len

    total_flops = agg_flops + proj_flops + llm_flops

    results["aggregator_flops"] = agg_flops
    results["projector_flops"] = proj_flops
    results["llm_flops"] = llm_flops
    results["total_flops"] = total_flops

    # Human-readable units
    results["aggregator_GFLOPs"] = agg_flops / 1e9
    results["projector_GFLOPs"] = proj_flops / 1e9
    results["llm_TFLOPs"] = llm_flops / 1e12
    results["total_TFLOPs"] = total_flops / 1e12

    # Training cost per sample (forward + backward + optimizer ≈ 6x forward)
    results["training_TFLOPs_per_sample"] = total_flops * 6 / 1e12

    return results


def count_aggregator_flops(
    aggregator: torch.nn.Module,
    num_patches: int = 10000,
    device: str = "cuda:0",
) -> float:
    """Count FLOPs for the aggregator alone. Returns total FLOPs (scalar)."""
    from fvcore.nn import FlopCountAnalysis

    x = torch.randn(1, num_patches, aggregator.output_dim, device=device)
    coords = torch.rand(1, num_patches, 2, device=device) * 1000

    with torch.no_grad():
        fc = FlopCountAnalysis(aggregator, (x, coords))
        fc.unsupported_ops_warnings(False)
        fc.uncalled_modules_warnings(False)
        return float(fc.total())


def print_flops_report(flops: dict[str, float], label: str = "Model") -> None:
    """Print a human-readable FLOPs report."""
    print(f"\n{'='*60}")
    print(f"  {label} FLOPs Report")
    print(f"{'='*60}")
    print(f"  Aggregator   : {flops.get('aggregator_GFLOPs', 0):>10.2f} GFLOPs")
    print(f"  Projector    : {flops.get('projector_GFLOPs', 0):>10.2f} GFLOPs")
    print(f"  LLM (fwd)    : {flops.get('llm_TFLOPs', 0):>10.2f} TFLOPs")
    print(f"  Total (fwd)  : {flops.get('total_TFLOPs', 0):>10.2f} TFLOPs")
    print(
        f"  Training*    : {flops.get('training_TFLOPs_per_sample', 0):>10.2f} TFLOPs/sample"
    )
    print("  (*6x forward: fwd 2P + bwd 4P)")
    print(f"{'='*60}\n")


class ThroughputMonitor:
    """Track samples/sec and compute achieved TFLOPS.

    Usage:
        monitor = ThroughputMonitor(flops_per_sample=1.72e12)
        with monitor.track(n=4):
            model(batch)
        print(monitor.summary())
    """

    def __init__(
        self,
        flops_per_sample: float = 0.0,
        mode: str = "train",
        log_interval: int = 1,
    ):
        self.flops_per_sample = flops_per_sample
        self.mode = mode
        self.log_interval = log_interval

        self._total_samples = 0
        self._total_time = 0.0
        self._step_count = 0
        self._last_log_time = time.time()

    @contextmanager
    def track(self, n: int = 1):
        """Context manager to time a batch of n samples."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        self._total_samples += n
        self._total_time += elapsed
        self._step_count += 1

    def record_step(self, n_samples: int, elapsed_sec: float) -> None:
        """Manually record a timed step."""
        self._total_samples += n_samples
        self._total_time += elapsed_sec
        self._step_count += 1

    @property
    def samples_per_sec(self) -> float:
        if self._total_time == 0:
            return 0.0
        return self._total_samples / self._total_time

    @property
    def achieved_tflops(self) -> float:
        """Achieved TFLOPS = FLOPs_per_sample * samples/sec / 1e12."""
        if self._total_time == 0:
            return 0.0
        return self.flops_per_sample * self.samples_per_sec / 1e12

    @property
    def avg_step_time(self) -> float:
        if self._step_count == 0:
            return 0.0
        return self._total_time / self._step_count

    def summary(self) -> dict[str, float]:
        return {
            f"{self.mode}/samples_per_sec": self.samples_per_sec,
            f"{self.mode}/avg_step_time_sec": self.avg_step_time,
            f"{self.mode}/achieved_tflops": self.achieved_tflops,
            f"{self.mode}/total_samples": float(self._total_samples),
            f"{self.mode}/total_time_sec": self._total_time,
        }

    def log_summary(self, log_fn=None) -> None:
        """Print and optionally log (wandb/Trainer.log) a summary."""
        s = self.summary()
        msg = (
            f"[{self.mode}] "
            f"throughput: {self.samples_per_sec:.2f} samples/sec | "
            f"TFLOPS: {self.achieved_tflops:.2f} | "
            f"avg step: {self.avg_step_time:.3f}s | "
            f"total: {self._total_samples} samples in {self._total_time:.1f}s"
        )
        print(msg)
        if log_fn is not None:
            log_fn(s)
