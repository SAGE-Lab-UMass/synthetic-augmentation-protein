"""Pooled multi-protein dataset for the combined multi-head model.

Reads rows from every protein's original/augmented CSV (per the chosen arm),
looks up each row's mean-pooled per-protein embedding from the pooled cache
by content hash, and returns (vector, label, protein_idx) tuples. No padding
or length tracking needed -- pooling already collapsed the sequence-length
dimension at cache-build time (build_proteingym_d1_pooled_embedding_cache.py).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()


class PooledEmbeddingCache:
    """Merged-shard reader for the mean-pooled cache: loads every
    {shard}_ids.npy / {shard}_emb.npy pair in cache_dir into one lookup."""

    def __init__(self, cache_dir: Path) -> None:
        self.lookup: dict[str, tuple[int, int]] = {}
        self.blocks: list[np.ndarray] = []
        self._dim = 0
        for ids_path in sorted(Path(cache_dir).glob("*_ids.npy")):
            emb_path = ids_path.with_name(ids_path.name.replace("_ids.npy", "_emb.npy"))
            ids = np.load(ids_path, allow_pickle=True).astype(str)
            emb = np.load(emb_path)
            bidx = len(self.blocks)
            self.blocks.append(emb)
            for ridx, sid in enumerate(ids.tolist()):
                self.lookup[sid] = (bidx, ridx)
            if self._dim <= 0 and emb.ndim == 2:
                self._dim = int(emb.shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    def __contains__(self, key: str) -> bool:
        return key in self.lookup

    def __len__(self) -> int:
        return len(self.lookup)

    def get(self, key: str) -> np.ndarray:
        bidx, ridx = self.lookup[key]
        return np.asarray(self.blocks[bidx][ridx], dtype=np.float32)


class PooledProteinDataset(Dataset):
    def __init__(self, rows_df, cache: PooledEmbeddingCache, protein_to_idx: dict[str, int]) -> None:
        self.seqs = rows_df["seq_1"].astype(str).tolist()
        self.labels = rows_df["Phenotype"].astype(np.float32).tolist()
        self.protein_ids = rows_df["protein_id"].astype(str).tolist()
        self.cache = cache
        self.protein_to_idx = protein_to_idx

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq = self.seqs[idx]
        key = seq_hash(seq)
        emb = self.cache.get(key)  # (dim,)
        label = self.labels[idx]
        protein_idx = self.protein_to_idx[self.protein_ids[idx]]
        return emb, label, protein_idx


def collate_batch(batch):
    embs, labels, protein_idxs = zip(*batch)
    x = torch.from_numpy(np.stack(embs, axis=0)).float()  # (batch, dim)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    protein_idx_t = torch.tensor(protein_idxs, dtype=torch.long)
    return x, protein_idx_t, labels_t


class TokenMemmapCache:
    """Restored for the small-protein per-residue diagnostic (see
    build_small_protein_token_embedding_cache.py): reads all *_meta.npz /
    .mmap pairs in cache_dir into one lookup, keyed by content hash."""

    def __init__(self, cache_dir: Path) -> None:
        self.blocks: list[tuple[np.ndarray, np.memmap]] = []
        self.lookup: dict[str, tuple[int, int]] = {}
        self._dim = 0
        for meta_path in sorted(Path(cache_dir).glob("*_meta.npz")):
            meta = np.load(meta_path, allow_pickle=True)
            ids = meta["identifier"].astype(str)
            shape = tuple(int(v) for v in meta["shape"])
            mmap_path = meta_path.with_name(meta_path.name.replace("_meta.npz", ".mmap"))
            mm = np.memmap(mmap_path, dtype="float16", mode="r", shape=shape)
            bidx = len(self.blocks)
            self.blocks.append((ids, mm))
            for ridx, sid in enumerate(ids.tolist()):
                self.lookup[str(sid)] = (bidx, ridx)
            if self._dim <= 0 and len(shape) == 3:
                self._dim = int(shape[2])

    @property
    def dim(self) -> int:
        return self._dim

    def __contains__(self, key: str) -> bool:
        return key in self.lookup

    def __len__(self) -> int:
        return len(self.lookup)

    def get(self, key: str, true_len: int) -> np.ndarray:
        bidx, ridx = self.lookup[key]
        _ids, mm = self.blocks[bidx]
        return np.asarray(mm[ridx, :true_len, :], dtype=np.float32)


class PerResidueProteinDataset(Dataset):
    def __init__(self, rows_df, cache: TokenMemmapCache, protein_to_idx: dict[str, int]) -> None:
        self.seqs = rows_df["seq_1"].astype(str).tolist()
        self.labels = rows_df["Phenotype"].astype(np.float32).tolist()
        self.protein_ids = rows_df["protein_id"].astype(str).tolist()
        self.cache = cache
        self.protein_to_idx = protein_to_idx

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq = self.seqs[idx]
        key = seq_hash(seq)
        emb = self.cache.get(key, len(seq))  # (seq_len, dim)
        label = self.labels[idx]
        protein_idx = self.protein_to_idx[self.protein_ids[idx]]
        return emb, label, protein_idx


def collate_batch_perresidue(batch):
    embs, labels, protein_idxs = zip(*batch)
    lengths = [e.shape[0] for e in embs]
    max_len = max(lengths)
    dim = embs[0].shape[1]
    batch_size = len(embs)

    x = torch.zeros(batch_size, dim, max_len, dtype=torch.float32)
    for i, e in enumerate(embs):
        x[i, :, : e.shape[0]] = torch.from_numpy(e).transpose(0, 1)

    lengths_t = torch.tensor(lengths, dtype=torch.long)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    protein_idx_t = torch.tensor(protein_idxs, dtype=torch.long)
    return x, lengths_t, protein_idx_t, labels_t
