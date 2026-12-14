"""DataCollatorForWSI — handles variable-length pixel_values."""
from __future__ import annotations

from typing import Any, Dict, List

import torch

IGNORE_INDEX = -100


class DataCollatorForWSI:
    """
    Collates a batch of WSIDataset items.

    - input_ids / labels / attention_mask  → right-padded to max length
    - pixel_values                         → kept as List[List[Tensor]] (variable N)
    - image_paths                          → kept as-is
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id or 0

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]

        # Right-pad text sequences
        input_ids = self._pad(input_ids, pad_value=self.pad_token_id)
        labels = self._pad(labels, pad_value=IGNORE_INDEX)
        attention_masks = self._pad(attention_masks, pad_value=0)

        # pixel_values / coords: one tensor per sample (variable N — not padded)
        pixel_values = [
            f["pixel_values"][0]
            if f["pixel_values"]
            else torch.empty((0, 512), dtype=torch.float32)
            for f in features
        ]
        coords = [
            f["coords"][0] if f.get("coords") and f["coords"][0] is not None else None
            for f in features
        ]

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_masks,
            "pixel_values": pixel_values,
            "coords": coords,
        }

    @staticmethod
    def _pad(sequences: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        max_len = max(s.shape[0] for s in sequences)
        out = torch.full((len(sequences), max_len), pad_value, dtype=sequences[0].dtype)
        for i, s in enumerate(sequences):
            out[i, : s.shape[0]] = s
        return out
