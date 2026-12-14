"""
WSIDataset — HuggingFace-compatible Dataset for SlideChat-style JSON files.

JSON format (same as SlideChat / LLaVA):
  [{"id": "train::0",
    "image": ["./BLCA/TCGA-GV-A40G-01Z-00-DX1.csv"],
    "conversations": [
      {"from": "human", "value": "{question}\n<image>"},
      {"from": "gpt",   "value": "{answer}"}
    ]}]

Prompt format (matches SlideChat qwen_chat template, no system prompt):
  <|im_start|>user
  {question}
  <image><|im_end|>
  <|im_start|>assistant
  {answer}<|im_end|>

Note: the training JSON has <image> at the END of the question value, so the
visual tokens appear after the text. Evaluation prompts must follow the same
order (question then image) to avoid a train/eval mismatch.

The <image> token is split out during tokenization: text on each side is
encoded separately and IMAGE_TOKEN_INDEX (-200) is inserted between them,
exactly as SlideChat's encode_fn does with with_image_token=True.
Labels are IGNORE_INDEX (-100) for the user turn; actual token IDs for
the assistant answer + <|im_end|> suffix.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from histovlm.data.loading import load_wsi_features
from histovlm.models.constants import IGNORE_INDEX, IMAGE_TOKEN, IMAGE_TOKEN_INDEX

# Qwen chat template strings (no system prompt — matches SlideChat SYSTEM='')
_QWEN_USER_START = "<|im_start|>user\n"
_QWEN_TURN_END = "<|im_end|>\n"
_QWEN_ASST_START = "<|im_start|>assistant\n"
_QWEN_ASST_SUFFIX = "<|im_end|>"  # appended to assistant answer; SUFFIX_AS_EOS=True


class WSIDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer,
        data_config: Dict[str, Any],
    ):
        """
        data_path   : path to JSON file with conversation data
        tokenizer   : HuggingFace tokenizer (Qwen2.5 or similar)
        data_config : dict with keys:
                        feat_dir   (str)  — base directory for feature CSVs
                        sample_num (int)  — max patches per WSI
                        max_length (int)  — max token sequence length
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.feat_dir = data_config.get("feat_dir", "")
        self.sample_num = data_config.get("sample_num", None)
        self.max_length = data_config.get("max_length", 2048)

        with open(data_path, "r") as f:
            self.data = json.load(f)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.data[idx]
        conversations = item["conversations"]
        image_paths = item.get("image", [])

        input_ids, labels = self._tokenize_conversations(conversations)

        # Truncate to max_length
        input_ids = input_ids[: self.max_length]
        labels = labels[: self.max_length]
        attention_mask = torch.ones_like(input_ids)

        # Load WSI features
        pixel_values = []
        patch_coords = []
        resolved_paths = []
        for rel_path in image_paths:
            full_path = self._resolve_path(rel_path)
            if os.path.isfile(full_path):
                feats, coords = load_wsi_features(
                    full_path, sample_num=self.sample_num, include_coords=True
                )
            else:
                feats = torch.zeros((0, 512), dtype=torch.float32)
                coords = None
            pixel_values.append(feats)
            patch_coords.append(coords)
            resolved_paths.append(full_path)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "coords": patch_coords,
            "image_paths": resolved_paths,
        }

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def _tokenize_conversations(
        self, conversations: List[Dict]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a full conversation into (input_ids, labels).

        Mirrors SlideChat's encode_fn with with_image_token=True and
        qwen_chat template (SUFFIX_AS_EOS=True, no BOS for Qwen).

        - Human turns  → labels all IGNORE_INDEX
        - Assistant turns → labels = token IDs  (loss computed here)
        - <image> is never tokenised; IMAGE_TOKEN_INDEX is inserted directly.
        """
        input_ids: list[int] = []
        labels: list[int] = []

        for turn in conversations:
            if turn["from"] == "human":
                question = turn["value"]
                # Full user turn including the assistant header (model generates after this)
                input_text = (
                    f"{_QWEN_USER_START}{question}"
                    f"{_QWEN_TURN_END}{_QWEN_ASST_START}"
                )
                ids = self._encode_with_image_token(input_text)
                input_ids += ids
                labels += [IGNORE_INDEX] * len(ids)

            elif turn["from"] == "gpt":
                answer = turn["value"]
                output_text = answer + _QWEN_ASST_SUFFIX
                ids = self.tokenizer.encode(output_text, add_special_tokens=False)
                input_ids += ids
                labels += ids  # loss on assistant tokens

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def _encode_with_image_token(self, text: str) -> list[int]:
        """
        Tokenize text, splitting on IMAGE_TOKEN and inserting
        IMAGE_TOKEN_INDEX (-200) in its place — exactly as SlideChat
        encode_fn does when with_image_token=True.
        """
        if IMAGE_TOKEN not in text:
            return self.tokenizer.encode(text, add_special_tokens=False)

        parts = text.split(IMAGE_TOKEN)
        ids: list[int] = []
        for i, part in enumerate(parts):
            ids += self.tokenizer.encode(part, add_special_tokens=False)
            if i < len(parts) - 1:
                ids.append(IMAGE_TOKEN_INDEX)
        return ids

    # ------------------------------------------------------------------
    # Path resolution
    # ------------------------------------------------------------------

    def _resolve_path(self, rel_path: str) -> str:
        """Try several path strategies to locate a feature file."""
        candidate = os.path.join(self.feat_dir, rel_path) if self.feat_dir else rel_path
        if os.path.isfile(candidate):
            return candidate
        if os.path.isfile(rel_path):
            return rel_path
        basename = os.path.basename(rel_path)
        flat = os.path.join(self.feat_dir, basename) if self.feat_dir else basename
        return flat
