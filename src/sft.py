# src/sft.py
import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mamba.model import MambaLM
from src.sft_dataset import SFTDataset
from src.tokenizer import TiktokenTokenizer


def get_lr(step, base_lr, warmup, max_steps):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def estimate_loss(model, ds, batch_size, iters, device, use_amp):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = ds.get_batch(batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               y.reshape(-1), ignore_index=-100)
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

    m, s = cfg["model"], cfg["sft"]
    lr = float(s["lr"])
    accum = int(s.get("grad_accum", 1))
    random.seed(s["seed"]); np.random.seed(s["seed"]); torch.manual_seed(s["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    tokenizer = TiktokenTokenizer()
    train_ds = SFTDataset(os.path.join(s["data_dir"], "train.jsonl"))
    val_ds = SFTDataset(os.path.join(s["data_dir"], "val.jsonl"))

    model = MambaLM(
        vocab_size=tokenizer.vocab_size,
        d_model=m["d_model"], n_layers=m["n_layers"],
        d_state=m["d_state"], d_conv=m["d_conv"], expand=m["expand"],
    ).to(device)

    # pretrained weights load karein
    ck = torch.load(s["init_ckpt"], map_location=device)
    model.load_state_dict(ck["model"])
    print(f"Loaded pretrained weights from {s['init_ckpt']} (step {ck['step']})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(s["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = s["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "sft_last.pt")
    best_path = os.path.join(out_dir, "sft_best.pt")

    start_step, best_val = 0, float("inf")
    if s.get("resume") and os.path.exists(ckpt_path):
        ck2 = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck2["model"])
        optimizer.load_state_dict(ck2["optimizer"])
        scaler.load_state_dict(ck2["scaler"])
        start_step, best_val = ck2["step"], ck2["best_val"]
        print(f"Resumed SFT from step {start_step}")

    print(f"train={len(train_ds)} val={len(val_ds)} effective_batch={s['batch_size'] * accum}")

    model.train()
    loss = torch.tensor(0.0)
    for step in range(start_step, s["max_steps"]):
        for g in optimizer.param_groups:
            g["lr"] = get_lr(step, lr, s["warmup_steps"], s["max_steps"])

        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = train_ds.get_batch(s["batch_size"], device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                   y.reshape(-1), ignore_index=-100)
            scaler.scale(loss / accum).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), s["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % 50 == 0:
            print(f"step {step+1} train_loss {loss.item():.4f}")

        if (step + 1) % s["eval_every"] == 0:
            val = estimate_loss(model, val_ds, s["batch_size"], s["eval_iters"], device, use_amp)
            print(f"step {step+1} val_loss {val:.4f}")
            if val < best_val:
                best_val = val
                save_checkpoint(best_path, model, optimizer, scaler, step + 1, best_val)

        if (step + 1) % s["save_every"] == 0:
            save_checkpoint(ckpt_path, model, optimizer, scaler, step + 1, best_val)

    save_checkpoint(ckpt_path, model, optimizer, scaler, s["max_steps"], best_val)
    print("SFT done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model.yaml")
    args = parser.parse_args()
    main(args.config)