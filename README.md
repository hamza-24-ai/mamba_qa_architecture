# Mamba QA: Selective SSM Language Model (from scratch)

A small autoregressive language model built on the **selective State Space Model (SSM)** from the **Mamba** architecture. This project is written in pure PyTorch, without the `mamba-ssm` CUDA kernels, so that every part of the model is easy to understand and test.

> **Status:** Training in progress. So far the model has been trained for **5,000 steps on ~41M tokens** (out of a 300M token target). Training is still continuing.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Data](#data)
- [Training](#training)
- [Generation](#generation)
- [Tests](#tests)
- [Current Results](#current-results)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [References](#references)

---

## Features

- **Selective SSM (S6):** `delta`, `B`, and `C` depend on the input, so the model can selectively remember or forget information.
- **Pure PyTorch:** no CUDA kernels or custom extensions; runs on Colab and CPU.
- **Causal Conv1d:** depthwise causal convolution for short local context.
- **Recurrent generation:** constant cost per token. Each layer caches its SSM state and conv buffer, so no KV-cache is needed.
- **Mixed precision (AMP) + gradient accumulation:** large effective batch training on a T4 GPU (16 GB).
- **Resumable training:** checkpoint save/resume with `best.pt` and `last.pt`.
- **tiktoken tokenizer:** GPT-4's `cl100k_base` (vocab 100,277), no tokenizer training needed.
- **Memmap data loader:** tokenized data is streamed from a `.bin` file, so the full dataset is never loaded into RAM.
- **Tests:** causality, shapes, recurrent vs. parallel equivalence, and generation modes.

---

## Architecture

```
Input tokens
    │
    ▼
Embedding (vocab × d_model)
    │
    ▼
┌───────────────────────────────┐
│  Residual Block  × n_layers   │
│  ┌─────────────────────────┐  │
│  │ RMSNorm                 │  │
│  │ Mamba Block             │  │
│  │   in_proj → x, z        │  │
│  │   causal conv1d → SiLU  │  │
│  │   x_proj → Δ, B, C      │  │
│  │   Selective Scan (SSM)  │  │
│  │   y * SiLU(z) (gate)    │  │
│  │   out_proj              │  │
│  └─────────────────────────┘  │
│  + residual connection        │
└───────────────────────────────┘
    │
    ▼
RMSNorm → LM Head (weights tied with embedding)
    │
    ▼
Next-token logits
```

### Core idea of the selective SSM

Recurrence (ZOH discretization):

```
h_t = exp(Δ_t · A) · h_{t-1} + Δ_t · B_t · x_t
y_t = C_t · h_t + D · x_t
```

| Symbol | Meaning | How it is computed |
|---|---|---|
| `Δ` (delta) | step size: how much to reset or keep the state | from input, through `softplus` |
| `A` | state transition (negative) | learnable, `-exp(A_log)` |
| `B`, `C` | input and output projections | from input |
| `D` | skip connection | learnable |

**What selection means:** when `Δ` is small, the state persists and the current input is mostly ignored. When `Δ` is large, the state resets and the model focuses on the current input.

### Animated flow (selective scan)

```
time →   t=1      t=2      t=3      t=4
input    [a]      [noise]  [b]      [c]
Δ        small    large    small    small
state    ──────── ░░░░░░░░ ──────── ────────
          keep     reset    keep     keep
```

> With a small `Δ`, the state keeps flowing (`keep`). With a large `Δ`, the state resets and the new input takes over (`reset`). This is how the model ignores noise and remembers important tokens.

### Model configuration (current)

| Parameter | Value |
|---|---|
| `d_model` | 256 |
| `n_layers` | 8 |
| `d_state` | 16 |
| `d_conv` | 4 |
| `expand` | 2 |
| `vocab_size` | 100,277 (tiktoken cl100k_base) |
| `seq_len` | 256 |
| Total params | ~40M (target) |

---

## Project Structure

```
mamba-qa/
├── README.md
├── requirements.txt
├── configs/
│   └── model.yaml          # model, data, training hyperparameters
├── data/
│   ├── raw/                # original data (not in git)
│   └── processed/          # train.bin, val.bin (not in git)
├── mamba/
│   ├── ssm.py              # selective scan (loop version)
│   ├── block.py            # Mamba block + step() for recurrent mode
│   └── model.py            # embedding, blocks, LM head, generate()
├── src/
│   ├── tokenizer.py        # tiktoken wrapper
│   ├── dataset.py          # memmap loader
│   ├── prepare_data.py     # HF dataset -> tokenized .bin
│   ├── train.py            # training loop (AMP, grad accum, checkpoints)
│   └── generate.py         # text generation from checkpoint
├── tests/
│   ├── test_scan.py
│   ├── test_causality.py
│   ├── test_model.py
│   ├── test_recurrent.py
│   ├── test_generate.py
│   ├── test_generate_modes.py
│   ├── test_data.py
│   └── test_train_utils.py
├── checkpoints/            # best.pt, last.pt, tokenizer.txt
└── notebooks/
    └── colab_run.ipynb
```

---

## Setup

### Local (Windows / Linux / Mac)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / Mac

pip install -r requirements.txt
pytest tests/ -v
```

### requirements.txt

```
torch
numpy
pyyaml
tiktoken
datasets
tqdm
pytest
```

### Google Colab (GPU)

```python
from google.colab import drive
drive.mount('/content/drive')

%cd /content
!git clone https://github.com/<your-username>/mamba-qa.git
%cd mamba-qa
!pip install -r requirements.txt
```

---

## Data

- **Dataset:** [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (config: `sample-10BT`), educational web text.
- **Tokenizer:** tiktoken `cl100k_base`.
- **Format:** each document ends with an `<|endoftext|>` token, stored as a `uint32` binary file.
- **Split:** 99% train, 1% validation.

Prepare the data:

```bash
python src/prepare_data.py --max_tokens 300000000
```

Output:
```
data/processed/train.bin
data/processed/val.bin
```

---

## Training

Config: `configs/model.yaml`

```yaml
data:
  dir: "data/processed"
  seq_len: 256

train:
  batch_size: 8
  grad_accum: 4        # effective batch = 32
  lr: 3.0e-4
  weight_decay: 0.1
  max_steps: 5000
  warmup_steps: 200
  eval_every: 250
  eval_iters: 20
  save_every: 500
  grad_clip: 1.0
  seed: 1337
  out_dir: "checkpoints"
  resume: true
```

Run:

```bash
python src/train.py --config configs/model.yaml
```

To avoid OOM on Colab, run this in a cell before training:

```python
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

### Training techniques

| Technique | Why |
|---|---|
| Mixed precision (fp16 autocast + GradScaler) | saves memory and time; important on T4 |
| Gradient accumulation | large effective batch on a small GPU |
| Warmup + cosine LR | keeps training stable |
| Gradient clipping (1.0) | prevents exploding gradients |
| AdamW | standard optimizer with weight decay |

### Progress

| Metric | Value |
|---|---|
| Steps completed | 5,000 |
| Tokens seen (approx.) | ~41M |
| Target tokens | 300M |
| Status | Training continuing |

Add your actual loss curve here, taken from the training logs:

```
train_loss / val_loss  (step vs. loss)
  │ ╲
  │  ╲___
  │      ╲____
  │           ╲_________
  └──────────────────────── step
```

> Replace this sketch with a real plot generated from your logs.

---

## Generation

Recurrent (default, constant cost per token):

```bash
python src/generate.py --prompt "The history of science" --max_new_tokens 100 --temperature 0.8
```

Full-sequence reference (slow, for verification):

```bash
python src/generate.py --prompt "The history of science" --full
```

Generation flow:

```
prompt ──► [ process each token into SSM state ]
                    │
                    ▼
            ┌──────────────┐
            │  state h_t   │ ◄── constant size, no KV-cache
            └──────┬───────┘
                   ▼
          next token ──► append ──► repeat
```

---

## Tests

```bash
pytest tests/ -v
```

| Test | What it checks |
|---|---|
| `test_scan.py` | scan shape and finite output |
| `test_causality.py` | future input does not change past output |
| `test_model.py` | model shape, end-to-end causality, generate length |
| `test_recurrent.py` | recurrent `step()` matches parallel forward |
| `test_generate_modes.py` | full and recurrent generation match under greedy decoding |
| `test_data.py` | tokenizer round-trip, batch shift, split |
| `test_train_utils.py` | LR warmup and decay |

---

## Current Results

- Tests: all passing ✅
- Training: 5,000 steps, ~41M tokens ✅ (about 14% of the 300M target)
- Checkpoints: `best.pt` and `last.pt` saved ✅
- Generation: recurrent and full modes both working ✅

> Note: 300M tokens is still small for a 40M-parameter model. Outputs may be incoherent or repetitive at this stage, which is expected.

---

## Limitations

- **Small data and model:** general knowledge will be limited.
- **Pure PyTorch scan:** sequential loop, so training is slower than with the CUDA-based `mamba-ssm`.
- **Single GPU:** no multi-GPU support.
- **No instruction tuning:** only pretraining so far; professional tone and behaviour need fine-tuning.
- **Colab session limit:** ~12 hours; keep checkpoints on Google Drive for resuming.

---

## Roadmap

- [ ] Complete training to 300M tokens
- [ ] Loss curve and sample output report
- [ ] Parallel (chunked) selective scan for faster training
- [ ] Instruction fine-tuning (Dolly-15k / smoltalk) for professional tone
- [ ] Mamba vs. Transformer comparison (optional)
- [ ] DNA and audio experiments (long-context tests)

---

## References

- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023)
- Dao & Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (2024)
- Waleffe et al., *An Empirical Study of Mamba-based Language Models* (2024)
- Vaswani et al., *Attention Is All You Need* (2017)