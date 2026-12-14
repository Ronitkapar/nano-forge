from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class ShardedMemmapDataset(Dataset):
    """Zero-copy uint16 memmap dataset exposing non-overlapping (T+1)-token blocks."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        seq_len: int = 1024,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = seq_len
        self.block_size = seq_len + 1

        self.shard_paths = sorted(self.data_dir.glob(f"{split}_*.bin"))
        if not self.shard_paths:
            raise FileNotFoundError(
                f"No {split}_*.bin shards found in {self.data_dir}. Run prepare_shards first."
            )

        self._memmaps: list[np.memmap] = []
        self._cum_blocks: list[int] = []
        total_blocks = 0
        for p in self.shard_paths:
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            n_blocks = len(mm) // self.block_size
            if n_blocks == 0:
                continue
            self._memmaps.append(mm)
            total_blocks += n_blocks
            self._cum_blocks.append(total_blocks)

        if total_blocks == 0:
            raise ValueError(
                f"Shards in {self.data_dir} are smaller than seq_len + 1 ({self.block_size})"
            )
        self.total_blocks = total_blocks

    def __len__(self) -> int:
        return self.total_blocks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = idx % self.total_blocks
        shard_idx = bisect_right(self._cum_blocks, idx)
        prev_blocks = 0 if shard_idx == 0 else self._cum_blocks[shard_idx - 1]
        local_block = idx - prev_blocks
        start = local_block * self.block_size
        chunk = np.asarray(
            self._memmaps[shard_idx][start : start + self.block_size],
            dtype=np.int64,
        )
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class ResumablePermutationSampler(Sampler[int]):
    """Deterministic infinite/epoch-wrapping permutation sampler with exact step resume."""

    def __init__(
        self,
        num_samples: int,
        seed: int = 42,
        start_index: int = 0,
        shuffle: bool = True,
    ) -> None:
        self.num_samples = num_samples
        self.seed = seed
        self.start_index = start_index
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[int]:
        epoch = self.start_index // self.num_samples
        offset = self.start_index % self.num_samples
        while True:
            if self.shuffle:
                rng = np.random.default_rng(self.seed + epoch * 1_000_003)
                order = rng.permutation(self.num_samples)
            else:
                order = np.arange(self.num_samples)
            for idx in order[offset:]:
                yield int(idx)
            epoch += 1
            offset = 0

    def __len__(self) -> int:
        return self.num_samples


def build_pretrain_dataloader(
    data_dir: str | Path,
    split: str,
    seq_len: int,
    batch_size: int,
    seed: int = 42,
    start_sample_idx: int = 0,
    num_workers: int = 0,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = ShardedMemmapDataset(data_dir=data_dir, split=split, seq_len=seq_len)
    sampler = ResumablePermutationSampler(
        num_samples=len(dataset),
        seed=seed,
        start_index=start_sample_idx,
        shuffle=shuffle,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True,
    )
