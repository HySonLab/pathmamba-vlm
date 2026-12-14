"""
Loss functions for HistoVLM training.

L_gen      : standard CLM cross-entropy (always active)
L_bag      : auxiliary slide-level classification on bag_token (optional)
L_contrast : InfoNCE between patches and group summaries (optional)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100


def compute_gen_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    lm_head: nn.Module,
) -> torch.Tensor:
    """
    Causal LM cross-entropy that never materializes [L, vocab] logits.

    Standard efficient LLM training pipeline:
      1. Receive backbone hidden states [B, L, D]  (D << vocab)
      2. Shift and filter down to non-ignored positions  → [n_active, D]
      3. Project through lm_head only for those tokens  → [n_active, vocab]
      4. Cross-entropy on the small active slice

    Peak extra memory is O(n_active × vocab) where n_active is the number of
    answer tokens (typically << L), instead of O(L × vocab) for the full
    sequence.  For B=1, the shift uses contiguous views so the [L-1, D] slice
    costs nothing beyond the original hidden_states allocation.

    hidden_states : [B, L, D]   bfloat16
    labels        : [B, L]      int64  (−100 = ignored)
    lm_head       : nn.Linear(D, vocab_size, bias=False)
    """
    B, L, D = hidden_states.shape

    if B == 1:
        # hidden_states[0] is a contiguous view; [0, :-1] is also contiguous
        shift_hidden = hidden_states[0, :-1]  # [L-1, D]  — view, no copy
        shift_labels = labels[0, 1:]  # [L-1]     — view, no copy
    else:
        shift_hidden = hidden_states[:, :-1].contiguous().view(-1, D)
        shift_labels = labels[:, 1:].contiguous().view(-1)

    mask = shift_labels != IGNORE_INDEX
    if not mask.any():
        return hidden_states.new_tensor(0.0)

    active_hidden = shift_hidden[mask]  # [n_active, D]
    active_labels = shift_labels[mask]  # [n_active]

    active_logits = lm_head(active_hidden)  # [n_active, vocab]
    return F.cross_entropy(active_logits, active_labels)


def compute_bag_loss(
    bag_token: torch.Tensor,
    bag_head: nn.Module,
    slide_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Auxiliary slide-level classification loss.
    bag_token:    [B, 1, D]
    bag_head:     nn.Linear(D, n_classes) — lives on HistoVLM
    slide_labels: [B] int64
    """
    feat = bag_token.squeeze(1)  # [B, D]
    logits = bag_head(feat)  # [B, n_classes]
    return F.cross_entropy(logits, slide_labels)


def compute_contrast_loss(
    sequence_features: torch.Tensor,
    group_features: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    InfoNCE contrastive loss between patch super-features and group summaries.
    sequence_features: [B, M, D]
    group_features:    [B, K, D]
    Each group summary is the positive for all patches in that group.
    Here we use a simplified version: mean of seq as query, groups as keys.
    Returns scalar loss.
    """
    B, M, D = sequence_features.shape
    B2, K, D2 = group_features.shape
    assert B == B2 and D == D2

    q = F.normalize(sequence_features.mean(dim=1), dim=-1)  # [B, D]
    k = F.normalize(group_features, dim=-1)  # [B, K, D]

    sim = (
        torch.bmm(q.unsqueeze(1), k.transpose(1, 2)).squeeze(1) / temperature
    )  # [B, K]

    labels = sim.argmax(dim=-1).detach()
    return F.cross_entropy(sim, labels)
