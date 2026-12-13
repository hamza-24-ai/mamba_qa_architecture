# src/sft_dataset.py
import json
import random

import torch


class SFTDataset:
    def __init__(self, path, pad_id=0):
        self.examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                self.examples.append(json.loads(line))
        self.pad_id = pad_id

    def __len__(self):
        return len(self.examples)

    def get_batch(self, batch_size, device="cpu"):
        batch = random.sample(self.examples, batch_size)
        max_len = max(len(ex["ids"]) for ex in batch)

        x = torch.full((batch_size, max_len - 1), self.pad_id, dtype=torch.long)
        y = torch.full((batch_size, max_len - 1), -100, dtype=torch.long)

        for i, ex in enumerate(batch):
            ids = torch.tensor(ex["ids"], dtype=torch.long)
            n = len(ids) - 1
            x[i, :n] = ids[:-1]
            y[i, :n] = ids[1:]
            # prompt part ka loss ignore karein (-100)
            # target index j predicts ids[j+1]; prompt_len tak ke targets ignore
            y[i, : ex["prompt_len"] - 1] = -100

        return x.to(device), y.to(device)