# PathMambaVLM: Mamba-Driven Token Compression for Whole-Slide Pathology Vision-Language Models

**PathMambaVLM** is a Mamba-based vision-language model that compresses gigapixel whole-slide pathology images (WSIs) into a small, fixed-size set of visual tokens with linear complexity, enabling slide-level captioning and visual question answering (VQA) at low language-model cost.

<p align="center">
  <img src="./assets/overview.png" width="100%"/><br/>
  <i>
    PathMambaVLM compresses a whole-slide image into a compact set of visual tokens and passes them to a frozen large language model for question answering.
  </i>
</p>

## Pretrained Model

Weights on HuggingFace: **[tienda02/PathMambaVLM](https://huggingface.co/tienda02/PathMambaVLM)**

| Model | TCGA Overall | BCNB AVG | CPTAC Overall |
|---|---|---|---|
| PathMambaVLM | **78.05%** | 54.00% | **51.2%** |

---

## Installation

```bash
git clone https://github.com/HySonLab/pathmamba-vlm
cd pathmamba-vlm

uv python pin 3.12
uv sync                    # all deps + pre-built flash-attn wheel
uv sync --extra vllm       # add vLLM for fast batch evaluation
```

> If `uv sync` reports *"No solution found … flash-attn has no matching wheels"*, verify Python is 3.12 (`python --version`).

---

## Preparing Data

Download SlideInstruct from [HuggingFace — General-Medical-AI/SlideChat](https://huggingface.co/datasets/General-Medical-AI/SlideChat) and place the JSON files under `Data/`.

Extract patch features with [CONCH](https://github.com/mahmoodlab/CONCH) from 224×224 crops at ×20 magnification. Use [CLAM](https://github.com/mahmoodlab/CLAM) for background removal. Each slide becomes a `.csv` or `.pt` tensor of shape `(N, 512)`.

---

## Inference

```python
from huggingface_hub import hf_hub_download
from histovlm.inference import HFRunner

hf_hub_download("tienda02/PathMambaVLM", "PathMambaVLM-DGM/stage2_model.pt", local_dir="weights")

runner = HFRunner(
    llm_name_or_path="Qwen/Qwen2.5-7B-Instruct",
    aggregator_cfg={"type": "pathmamba_mem", "in_dim": 512, "num_groups": 20, "layer": 4, "mask_ratio": 0.1, "act": "gelu", "mem_size": 8},
    projector_cfg={"type": "hierarchical_mem", "depth": 2},
    aggregator_ckpt="weights/PathMambaVLM-DGM/stage2_model.pt",
    lora_cfg={"r": 128, "lora_alpha": 256},
)

answer = runner.predict_from_features(
    feat_path="path/to/slide.csv",
    prompt="What is the primary diagnosis for this slide?",
)
print(answer)
```

Full config in `configs/stage2_sft.yaml`. For faster batch inference, swap `HFRunner` for `VLLMRunner` (requires `uv sync --extra vllm`).

---

## Training

```bash
bash scripts/train_stage1.sh   # caption alignment (LLM frozen)
bash scripts/train_stage2.sh   # instruction fine-tuning (LoRA)
```

Edit `configs/stage1_caption.yaml` and `configs/stage2_sft.yaml` to change the model, data paths, or training schedule.

---

## Evaluation

```bash
bash scripts/eval_stage2.sh work_dirs/stage2/<exp_name>/model.pt
```

Scripts for Stage 1 captioning and the other VQA benchmarks live alongside under `scripts/`.

---

## Acknowledgements

This codebase builds on:

- **PathMamba** — [titizheng/GMMamba](https://github.com/titizheng/GMMamba)
- **M3amba** — Memory Mamba is All You Need for Whole Slide Image Classification, CVPR 2025
- **SlideChat / SlideInstruct** — [uni-medical/SlideChat](https://github.com/uni-medical/SlideChat)
- **CLAM** — [mahmoodlab/CLAM](https://github.com/mahmoodlab/CLAM)
- **CONCH** — [MahmoodLab/CONCH](https://github.com/mahmoodlab/CONCH)

The authors thank the UAB Research Computing team at the University of Alabama at Birmingham for access to the Cheaha high-performance computing cluster.

## Citation

```bibtex
@misc{dang2026pathmambavlmmambadriventokencompression,
      title={PathMambaVLM: Mamba-Driven Token Compression for Whole-Slide Pathology Vision-Language Models}, 
      author={Tien Dang and Truong-Son Hy},
      year={2026},
      eprint={2612.32705},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.32705}, 
}
```

If you use this codebase, please cite the relevant aggregator papers and SlideInstruct for the training data.
