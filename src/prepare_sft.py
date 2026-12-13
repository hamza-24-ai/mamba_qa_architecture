# src/prepare_sft.py
import argparse
import json
import os

from datasets import load_dataset
from tqdm import tqdm

from src.tokenizer import TiktokenTokenizer

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Input:\n{context}\n\n### Response:\n"
NO_INPUT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def format_example(ex):
    if ex["context"].strip():
        prompt = PROMPT_TEMPLATE.format(instruction=ex["instruction"], context=ex["context"])
    else:
        prompt = NO_INPUT_TEMPLATE.format(instruction=ex["instruction"])
    return prompt, ex["response"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="databricks/databricks-dolly-15k")
    parser.add_argument("--out_dir", default="data/sft")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--val_frac", type=float, default=0.02)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = TiktokenTokenizer()
    eot = tok.enc.eot_token

    ds = load_dataset(args.dataset, split="train")
    ds = ds.shuffle(seed=1337)
    n_val = int(len(ds) * args.val_frac)

    kept, dropped = [], 0
    for i, ex in enumerate(tqdm(ds, desc="tokenizing")):
        prompt, response = format_example(ex)
        p_ids = tok.encode(prompt)
        r_ids = tok.encode(response) + [eot]
        ids = p_ids + r_ids
        if len(ids) > args.max_len:
            dropped += 1
            continue
        # loss_mask: 0 for prompt, 1 for response
        kept.append({"ids": ids, "prompt_len": len(p_ids)})

    n_val = int(len(kept) * args.val_frac)
    with open(os.path.join(args.out_dir, "val.jsonl"), "w", encoding="utf-8") as f:
        for r in kept[:n_val]:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out_dir, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in kept[n_val:]:
            f.write(json.dumps(r) + "\n")

    print(f"train={len(kept) - n_val} val={n_val} dropped(too long)={dropped}")


if __name__ == "__main__":
    main()