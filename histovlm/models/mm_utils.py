"""
Multimodal fusion utilities — adapted from SlideChat / LLaVA.

Source: ref_repo/SlideChat/xtuner/model/utils.py
Changes:
  - Removed mmengine / XTuner / PEFT imports not needed here
  - Use local constants (IMAGE_TOKEN_INDEX, IGNORE_INDEX)
  - pixel_values is List[Tensor[M, D_llm]] (already projected visual tokens)
"""
from __future__ import annotations

from typing import List, Optional

import torch
from transformers import PreTrainedModel

from histovlm.models.constants import IMAGE_TOKEN_INDEX, IGNORE_INDEX


def prepare_inputs_labels_for_multimodal(
    llm: PreTrainedModel,
    input_ids: torch.LongTensor,
    position_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    labels: Optional[torch.LongTensor] = None,
    pixel_values: Optional[List[torch.FloatTensor]] = None,
) -> dict:
    """
    Splice projected visual tokens into the text embedding sequence.

    pixel_values: List[Tensor [M_i, D_llm]] — one entry per image token in the batch.
                  Each tensor contains M_i projected visual tokens ready for the LLM.

    Returns a dict with keys expected by HuggingFace CausalLM forward():
      input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels
    """
    if pixel_values is None:
        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "inputs_embeds": None,
            "labels": labels,
        }

    _labels = labels
    _position_ids = position_ids
    _attention_mask = attention_mask

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()

    if position_ids is None:
        position_ids = torch.arange(
            0, input_ids.shape[1], dtype=torch.long, device=input_ids.device
        )

    if labels is None:
        labels = torch.full_like(input_ids, IGNORE_INDEX)

    # Strip padding tokens using attention_mask
    input_ids_list = [
        cur[mask] for cur, mask in zip(input_ids, attention_mask)
    ]
    labels_list = [
        cur[mask] for cur, mask in zip(labels, attention_mask)
    ]

    new_inputs_embeds = []
    new_labels = []
    cur_image_idx = 0

    for batch_idx, cur_input_ids in enumerate(input_ids_list):
        num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
        cur_labels = labels_list[batch_idx]

        if num_images == 0:
            # No image tokens — still consume one pixel_values entry (pad with 0 tokens)
            cur_pv = pixel_values[cur_image_idx]
            cur_embeds = llm.get_input_embeddings()(cur_input_ids)
            cur_embeds = torch.cat([cur_embeds, cur_pv[0:0]], dim=0)
            new_inputs_embeds.append(cur_embeds)
            new_labels.append(cur_labels)
            cur_image_idx += 1
            continue

        image_token_indices = (
            [-1]
            + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist()
            + [cur_input_ids.shape[0]]
        )

        # Split text segments around image token positions
        text_chunks_ids = []
        label_chunks = []
        for i in range(len(image_token_indices) - 1):
            start = image_token_indices[i] + 1
            end = image_token_indices[i + 1]
            text_chunks_ids.append(cur_input_ids[start:end])
            label_chunks.append(cur_labels[start:end])

        split_sizes = [x.shape[0] for x in label_chunks]
        text_embeds = llm.get_input_embeddings()(torch.cat(text_chunks_ids))
        text_embeds_split = torch.split(text_embeds, split_sizes, dim=0)

        cur_new_embeds = []
        cur_new_labels = []

        for i in range(num_images + 1):
            cur_new_embeds.append(text_embeds_split[i])
            cur_new_labels.append(label_chunks[i])
            if i < num_images:
                cur_pv = pixel_values[cur_image_idx]
                cur_image_idx += 1
                cur_new_embeds.append(cur_pv)
                cur_new_labels.append(
                    torch.full(
                        (cur_pv.shape[0],),
                        IGNORE_INDEX,
                        device=cur_labels.device,
                        dtype=cur_labels.dtype,
                    )
                )

        new_inputs_embeds.append(torch.cat(cur_new_embeds))
        new_labels.append(torch.cat(cur_new_labels))

    # Pad all sequences to the same length (right-pad with zeros / IGNORE_INDEX)
    max_len = max(x.shape[0] for x in new_inputs_embeds)
    batch_size = len(new_inputs_embeds)

    inputs_embeds_padded = []
    labels_padded = torch.full(
        (batch_size, max_len),
        IGNORE_INDEX,
        dtype=new_labels[0].dtype,
        device=new_labels[0].device,
    )
    attn_mask_out = torch.zeros(
        (batch_size, max_len),
        dtype=torch.bool,
        device=input_ids.device,
    )
    pos_ids_out = torch.zeros(
        (batch_size, max_len),
        dtype=torch.long,
        device=input_ids.device,
    )

    for i, (embed, lbl) in enumerate(zip(new_inputs_embeds, new_labels)):
        cur_len = embed.shape[0]
        pad = torch.zeros(
            (max_len - cur_len, embed.shape[1]),
            dtype=embed.dtype,
            device=embed.device,
        )
        inputs_embeds_padded.append(torch.cat([embed, pad], dim=0))
        if cur_len > 0:
            labels_padded[i, :cur_len] = lbl
            attn_mask_out[i, :cur_len] = True
            pos_ids_out[i, :cur_len] = torch.arange(
                cur_len, dtype=torch.long, device=embed.device
            )

    inputs_embeds = torch.stack(inputs_embeds_padded, dim=0)

    return {
        "input_ids": None,
        "position_ids": pos_ids_out if _position_ids is not None else None,
        "attention_mask": attn_mask_out.to(
            dtype=_attention_mask.dtype if _attention_mask is not None else torch.bool
        ),
        "past_key_values": past_key_values,
        "inputs_embeds": inputs_embeds,
        "labels": labels_padded if _labels is not None else None,
    }
