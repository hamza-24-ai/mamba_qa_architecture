# src/dataset.py
import numpy as np
import torch


class MemmapDataset:
    def __init__(self, path, seq_len):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len - 1

    def get_batch(self, batch_size, device="cpu"):
        ix = np.random.randint(0, len(self.data) - self.seq_len - 1, size=batch_size)
        x = np.stack([self.data[i : i + self.seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + self.seq_len + 1] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)