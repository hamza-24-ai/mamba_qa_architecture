# src/generate.py
import argparse

import torch
import yaml

from mamba.model import MambaLM
from src.tokenizer import TiktokenTokenizer


def load_model(ckpt_path, tokenizer_path, cfg, device):
    tokenizer = TiktokenTokenizer.load(tokenizer_path)
    m = cfg["model"]
    model = MambaLM(
        vocab_size=tokenizer.vocab_size,
        d_model=m["d_model"], n_layers=m["n_layers"],
        d_state=m["d_state"], d_conv=m["d_conv"], expand=m["expand"],
    ).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.txt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--full", action="store_true",
                        help="har step par poora sequence dobara (slow, reference)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(args.ckpt, args.tokenizer, cfg, device)

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)

    gen = model.generate if args.full else model.generate_recurrent
    out = gen(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()