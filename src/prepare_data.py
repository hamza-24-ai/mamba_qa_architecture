# src/prepare_data.py
import argparse
import os

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from src.tokenizer import TiktokenTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--name", default="sample-10BT")
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--max_tokens", type=int, default=5_000_000)
    parser.add_argument("--val_frac", type=float, default=0.01)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = TiktokenTokenizer()
    eot = tok.enc.eot_token

    ds = load_dataset(args.dataset, name=args.name, split="train", streaming=True)

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    train_f = open(train_path, "wb")
    val_f = open(val_path, "wb")

    total, val_cut = 0, args.max_tokens * (1 - args.val_frac)
    pbar = tqdm(total=args.max_tokens, desc="tokens")

    for doc in ds:
        ids = tok.encode(doc["text"]) + [eot]
        arr = np.array(ids, dtype=np.uint32)
        # pehle 99% train, baaqi val
        if total < val_cut:
            arr.tofile(train_f)
        else:
            arr.tofile(val_f)
        total += len(ids)
        pbar.update(len(ids))
        if total >= args.max_tokens:
            break

    train_f.close()
    val_f.close()
    pbar.close()
    print(f"Done. ~{total:,} tokens written.")


if __name__ == "__main__":
    main()