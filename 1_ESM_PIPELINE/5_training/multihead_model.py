"""Combined pooled model with a shared trunk and lightweight per-protein heads.

Motivation: per-protein task-local training (D1's original design) requires
splitting each protein's own tiny dataset (10-741 rows) into train/val/test,
which is what caused the nested-CV statistical-power problems (2-sample outer
folds, degenerate AUCs). Pooling all 667 proteins into one shared-trunk model
removes the per-task data scarcity: the trunk sees ~39K original rows (or
~432K augmented), while each protein still gets its own lightweight head for
task-specific calibration -- a standard hard-parameter-sharing multi-task
design, not a fully shared single classifier (which prior pooled experiments
already showed washes out task-specific signal).

Input is now a mean-pooled per-sequence ESM-35M embedding (dim,), not a
per-residue (seq_len, dim) tensor -- the per-residue cache blew up to 623GB
across D1's ~432K augmented sequences, too large for /project, so pooling was
moved to cache-build time (build_proteingym_d1_pooled_embedding_cache.py).
The shared trunk is therefore a small MLP over the pooled vector rather than
a CNN with masked average-pooling; no lengths/masking needed anymore.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadProteinMLP(nn.Module):
    def __init__(self, in_dim: int, num_proteins: int, hidden_dim: int = 64, feature_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_shared = nn.Linear(hidden_dim, feature_dim)

        # Per-protein heads via embedding lookup: batches efficiently across
        # proteins without a Python loop or 667 separate nn.Linear modules.
        self.head_weight = nn.Embedding(num_proteins, feature_dim)
        self.head_bias = nn.Embedding(num_proteins, 1)
        nn.init.zeros_(self.head_weight.weight)
        nn.init.zeros_(self.head_bias.weight)

    def shared_features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, in_dim) mean-pooled per-sequence embedding."""
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        feat = F.relu(self.fc_shared(h))
        return feat

    def forward(self, x: torch.Tensor, protein_idx: torch.Tensor) -> torch.Tensor:
        feat = self.shared_features(x)
        w = self.head_weight(protein_idx)
        b = self.head_bias(protein_idx).squeeze(-1)
        logit = (feat * w).sum(dim=1) + b
        return logit


class MultiHeadProteinCNN(nn.Module):
    """Per-residue variant, restored for the small-protein diagnostic (see
    build_small_protein_token_embedding_cache.py): consumes (batch, in_dim,
    seq_len) per-residue embeddings and does masked global average pooling
    over the CNN's own reduced-length feature map, instead of the whole-
    sequence mean-pooling done at cache-build time for MultiHeadProteinMLP.
    Used to test whether mean-pooling (not the multi-head architecture
    itself) is what destroyed per-protein AUC on the full-D1 pooled model.
    """

    def __init__(self, in_dim: int, num_proteins: int, stem_out: int = 64, feature_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_dim, stem_out, 1)
        self.conv1 = nn.Conv1d(stem_out, 64, kernel_size=12, padding=6)
        self.pool1 = nn.MaxPool1d(3, ceil_mode=True)
        self.conv2 = nn.Conv1d(64, 32, 3, padding=1)
        self.conv3 = nn.Conv1d(32, 32, 3, padding=1)
        self.fc_shared = nn.Linear(32, feature_dim)

        self.head_weight = nn.Embedding(num_proteins, feature_dim)
        self.head_bias = nn.Embedding(num_proteins, 1)
        nn.init.zeros_(self.head_weight.weight)
        nn.init.zeros_(self.head_bias.weight)

    def shared_features(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (batch, in_dim, seq_len) zero-padded. lengths: (batch,) true residue counts."""
        h = self.stem(x)
        h = F.relu(self.conv1(h))
        h = self.pool1(h)
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))  # (batch, 32, reduced_len)

        reduced_len = h.shape[-1]
        orig_len = x.shape[-1]
        stride = max(orig_len // max(reduced_len, 1), 1)
        reduced_lengths = torch.clamp((lengths.float() / stride).ceil().long(), min=1, max=reduced_len)
        arange = torch.arange(reduced_len, device=h.device).unsqueeze(0)
        mask = (arange < reduced_lengths.unsqueeze(1)).unsqueeze(1).float()

        summed = (h * mask).sum(dim=-1)
        counts = mask.sum(dim=-1).clamp(min=1.0)
        pooled = summed / counts

        feat = F.relu(self.fc_shared(pooled))
        return feat

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, protein_idx: torch.Tensor) -> torch.Tensor:
        feat = self.shared_features(x, lengths)
        w = self.head_weight(protein_idx)
        b = self.head_bias(protein_idx).squeeze(-1)
        logit = (feat * w).sum(dim=1) + b
        return logit
