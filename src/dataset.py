# src/dataset.py
import torch


class TokenDataset:
    def __init__(self, ids, seq_len):
        self.data = torch.tensor(ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len - 1

    def get_batch(self, batch_size, device="cpu"):
        ix = torch.randint(0, len(self.data) - self.seq_len - 1, (batch_size,))
        x = torch.stack([self.data[i : i + self.seq_len] for i in ix])
        y = torch.stack([self.data[i + 1 : i + self.seq_len + 1] for i in ix])
        return x.to(device), y.to(device)


def train_val_split(ids, val_frac=0.1):
    n = int(len(ids) * (1 - val_frac))
    return ids[:n], ids[n:]