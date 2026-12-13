<div align="center">

<!-- Animated Header Wave -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:3b82f6&height=200&section=header&text=Mamba-S6%20Q%26A%20Architecture&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=From-Scratch%20Selective%20State%20Space%20Model%20(13.3M%20Params)&descAlignY=60&descSize=16" width="100%" />

<!-- Animated Typing Effect -->
<a href="https://github.com/hamza-24-ai/mamba_qa_architecture">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&pause=1000&color=3B82F6&center=true&vCenter=true&width=750&lines=Built+from+Scratch+in+PyTorch+%7C+Selective+SSM+(Mamba+S6);Pre-trained+on+300M+FineWeb-Edu+Tokens;Supervised+Fine-Tuning+(SFT)+on+Dolly-15k;Research+Experiment%3A+Small+Backbone+vs.+Large+Vocab+Bottleneck" alt="Typing SVG" />
</a>

<br/>

<!-- Tech & Status Badges -->
<p>
  <img src="https://img.shields.io/badge/Architecture-Mamba%20S6%20(SSM)-3b82f6?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Parameters-13.30M-10b981?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Pre--train%20Data-300M%20Tokens-8b5cf6?style=for-the-badge&logo=huggingface&logoColor=white" />
  <img src="https://img.shields.io/badge/Tokenizer-cl100k__base%20(100k)-f59e0b?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Open%20Research%20Weights-ef4444?style=for-the-badge&logo=kaggle&logoColor=white" />
</p>

</div>

---

## 🎯 Research & Engineering Objective

An end-to-end implementation of a **Mamba (Selective State Space Model / S6)** language model built from scratch in PyTorch—covering large-scale pre-training on **300M educational tokens** (`FineWeb-Edu`), **Supervised Fine-Tuning (SFT)** with prompt-loss masking (`databricks-dolly-15k`), and autoregressive inference.

> **⚠️ Core Experimental Finding (Why Q&A Struggled):**  
> This repository documents an honest scaling trade-off: **pairing a compact 13.3M parameter Mamba-S6 backbone with a massive 100,277-token vocabulary (`cl100k_base`)**. While the model successfully mastered English grammar, punctuation, and `<|endoftext|>` termination, open-domain Q&A generation hit a **parameter-allocation bottleneck**—because **~80%+ of the entire 13.3M parameter budget was consumed by the token embedding table**, starving the Mamba-S6 sequence layers of reasoning capacity.

---

## 🏗️ End-to-End Pipeline & Parameter Bottleneck Architecture

```mermaid
flowchart LR
    subgraph Pretrain["1️⃣ Pre-Training (FineWeb-Edu)"]
        A["300M Tokens<br/>(cl100k_base)"] --> B["Binary Shards<br/>(train.bin / val.bin)"]
        B --> C["Mamba-S6 Backbone<br/>(13.30M Params)"]
        C --> D["Best Pre-train Checkpoint<br/>val_loss: 6.7567"]
    end

    subgraph SFT["2️⃣ Supervised Fine-Tuning"]
        D --> E["Dolly-15k Dataset<br/>(Prompt Masked -100)"]
        E --> F["SFT Loop (2,000 Steps)<br/>lr: 5e-5 | Cosine Decay"]
        F --> G["Best SFT Checkpoint<br/>val_loss: 6.5648"]
    end

    subgraph Bottleneck["3️⃣ Parameter Split Analysis"]
        H["Total: 13.30M Params"] --> I["~80%+ Embedding Table<br/>(100,277 × d_model)"]
        H --> J["~20% Mamba S6 Layers<br/>(Syntax Learned, Factuality Limited)"]
    end

    G --> Bottleneck

    style Pretrain fill:#0f172a,stroke:#3b82f6,stroke-width:2px,color:#f8fafc
    style SFT fill:#0f172a,stroke:#8b5cf6,stroke-width:2px,color:#f8fafc
    style Bottleneck fill:#0f172a,stroke:#f59e0b,stroke-width:2px,color:#f8fafc
```

---

## 📊 Training & Loss Progression

| Stage | Dataset | Effective Batch | Steps | Best `val_loss` | Key Behavioral Milestone |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Pre-Training** | `HuggingFaceFW/fineweb-edu` (300M tokens) | `32` | `~17,400` | **`6.7567`** | Learned English syntax, quotes, numbers & formal clauses |
| **SFT (Instruction)** | `databricks/databricks-dolly-15k` | `16` | `2,000` | **`6.5648`** | Learned `### Instruction / ### Response` & `<|endoftext|>` stop |

```text
Validation Loss Trajectory:
Start (Step 1k)   [██████████████████████████████] ~6.94+
Pre-train Best    [███████████████████████████░░░]  6.7567  (Step 16,750)
SFT Best          [████████████████████████░░░░░░]  6.5648  (Step 1,200)
```

---

## 🔬 Deep Dive: Why Small Backbone + Large Vocab Failed on Q&A

<table>
<tr>
<td width="50%" valign="top">

### ✅ What Succeeded
* **Zero-Framework Mamba-S6:** Built selective scan blocks, state projections, and causal 1D convolutions from scratch.
* **Resilient Training Loop:** Implemented FP16 mixed precision (`GradScaler`), cosine LR scheduling, gradient accumulation, and crash-resilient checkpointing.
* **Prompt-Masked SFT:** Properly masked instruction tokens (`ignore_index = -100`) so loss was computed strictly on responses + `<|endoftext|>`.

</td>
<td width="50%" valign="top">

### ❌ What Failed & Why
* **Embedding Parameter Starvation:** With `vocab_size = 100,277`, the embedding & LM head matrices consume almost the entire `13.30M` budget.
* **Fluent Hallucinations:** When asked *"What is artificial intelligence?"*, the model outputs grammatically structured English sentences and stops cleanly at `<|endoftext|>`, but lacks capacity for factual recall.
* **Lesson Learned:** Models `< 30M` params require a compact custom BPE tokenizer (`8k–16k` vocab).

</td>
</tr>
</table>

---

## 📦 Open-Source Pre-trained & SFT Checkpoints

All trained weights and tokenizer configurations are publicly hosted on Kaggle so anyone can inspect the tensors, run generation, or fine-tune on narrower domain data:

| Checkpoint | Kaggle Dataset Link | Contents |
| :--- | :--- | :--- |
| **Pre-trained (FineWeb-Edu)** | [![Kaggle](https://img.shields.io/badge/Kaggle-mamba--ckpt--20000-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/f246038muhammadhamza/mamba-ckpt-20000) | `best.pt`, `last.pt`, `tokenizer.txt` |
| **SFT (Dolly-15k)** | [![Kaggle](https://img.shields.io/badge/Kaggle-mamba--sft--ckpt-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/f246038muhammadhamza/mamba-sft-ckpt) | `sft_best.pt`, `sft_last.pt`, `tokenizer.txt` |

---

## 📁 Repository Structure

```text
mamba_qa_architecture/
├── configs/
│   └── model.yaml           # Hyperparameters for Mamba-S6, Pre-training & SFT
├── mamba/
│   └── model.py             # Selective State Space Model (Mamba S6) implementation
├── src/
│   ├── prepare_data.py      # FineWeb-Edu tokenization into binary shards
│   ├── dataset.py           # Memory-mapped pre-training batch loader
│   ├── train.py             # Pre-training loop with AMP & fault-tolerant resume
│   ├── prepare_sft.py       # Instruction formatting & EOT tokenization for Dolly-15k
│   ├── sft_dataset.py       # Prompt-masked SFT DataLoader (ignore_index = -100)
│   ├── sft.py               # Supervised Fine-Tuning script
│   ├── tokenizer.py         # Tiktoken (cl100k_base) wrapper
│   └── generate.py          # Autoregressive sampling (temperature & top-k)
└── tests/                   # Unit tests for forward pass & tensor shapes
```

---

## 🚀 Quickstart & Reproduction Steps

### 1️⃣ Clone & Install Dependencies
```bash
git clone [https://github.com/hamza-24-ai/mamba_qa_architecture.git](https://github.com/hamza-24-ai/mamba_qa_architecture.git)
cd mamba_qa_architecture
pip install torch pyyaml tiktoken datasets tqdm numpy
```

### 2️⃣ Tokenize Pre-training Corpus (`FineWeb-Edu`)
```bash
python -m src.prepare_data --config configs/model.yaml
```

### 3️⃣ Run Pre-training
```bash
python -m src.train --config configs/model.yaml
```

### 4️⃣ Prepare SFT Data & Run Fine-Tuning (`Dolly-15k`)
```bash
python -m src.prepare_sft --dataset databricks/databricks-dolly-15k --out_dir data/sft --max_len 512
python -m src.sft --config configs/model.yaml
```

### 5️⃣ Run Q&A Inference
```bash
echo "cl100k_base" > checkpoints/tokenizer.txt

python -m src.generate \
  --config configs/model.yaml \
  --ckpt checkpoints/sft_best.pt \
  --prompt $'### Instruction:\nWhat is artificial intelligence?\n\n### Response:\n' \
  --max_new_tokens 100 \
  --temperature 0.7 \
  --top_k 50
```

---

## 🔮 Next Iteration Roadmap
- [ ] Train a custom **`8,192`-token BPE tokenizer** so `>85%` of parameters sit inside the Mamba-S6 blocks instead of the embedding table.
- [ ] Re-run pre-training + SFT on a focused Q&A dataset and benchmark factual coherence against `13.3M` vs `30M` scales.

---

<div align="center">

<!-- Animated Footer Wave -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:3b82f6,50:1e3a8a,100:0f172a&height=120&section=footer" width="100%" />

</div>