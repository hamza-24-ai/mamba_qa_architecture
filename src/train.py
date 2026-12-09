# src/train.py
import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mamba.model import MambaLM
from src.dataset import MemmapDataset
from src.tokenizer import TiktokenTokenizer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step, base_lr, warmup, max_steps):
    # linear warmup, phir cosine decay
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def estimate_loss(model, dataset, batch_size, iters, device, use_amp):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = dataset.get_batch(batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, scaler, step, best_val):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_val": best_val,
    }, path)


def main(config_path):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    m, d, t = cfg["model"], cfg["data"], cfg["train"]
    lr = float(t["lr"])
    wd = float(t["weight_decay"])
    accum = int(t.get("grad_accum", 1))
    set_seed(t["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    tokenizer = TiktokenTokenizer()
    train_ds = MemmapDataset(os.path.join(d["dir"], "train.bin"), d["seq_len"])
    val_ds = MemmapDataset(os.path.join(d["dir"], "val.bin"), d["seq_len"])

    model = MambaLM(
        vocab_size=tokenizer.vocab_size,
        d_model=m["d_model"], n_layers=m["n_layers"],
        d_state=m["d_state"], d_conv=m["d_conv"], expand=m["expand"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs(t["out_dir"], exist_ok=True)
    tokenizer.save(os.path.join(t["out_dir"], "tokenizer.txt"))
    ckpt_path = os.path.join(t["out_dir"], "last.pt")
    best_path = os.path.join(t["out_dir"], "best.pt")

    start_step, best_val = 0, float("inf")
    if t["resume"] and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_step, best_val = ck["step"], ck["best_val"]
        print(f"Resumed from step {start_step}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"vocab={tokenizer.vocab_size} params={n_params:.2f}M device={device} "
          f"effective_batch={t['batch_size'] * accum}")

    model.train()
    loss = torch.tensor(0.0)
    for step in range(start_step, t["max_steps"]):
        for g in optimizer.param_groups:
            g["lr"] = get_lr(step, lr, t["warmup_steps"], t["max_steps"])

        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = train_ds.get_batch(t["batch_size"], device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            scaler.scale(loss / accum).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % 50 == 0:
            print(f"step {step+1} train_loss {loss.item():.4f}")

        if (step + 1) % t["eval_every"] == 0:
            val = estimate_loss(model, val_ds, t["batch_size"], t["eval_iters"], device, use_amp)
            print(f"step {step+1} val_loss {val:.4f}")
            if val < best_val:
                best_val = val
                save_checkpoint(best_path, model, optimizer, scaler, step + 1, best_val)

        if (step + 1) % t["save_every"] == 0:
            save_checkpoint(ckpt_path, model, optimizer, scaler, step + 1, best_val)

    save_checkpoint(ckpt_path, model, optimizer, scaler, t["max_steps"], best_val)
    print("Training done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model.yaml")
    args = parser.parse_args()
    main(args.config)