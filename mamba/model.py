# mamba/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba.block import MambaBlock


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class ResidualBlock(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mixer = MambaBlock(d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class MambaLM(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_layers=4,
                 d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            ResidualBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # embedding aur head weights share karna (chhota model, kam parameters)
        self.lm_head.weight = self.embedding.weight

    def forward(self, idx):
        # idx: (b, l) token ids -> logits (b, l, vocab)
        x = self.embedding(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=50, temperature=1.0, top_k=None):
        # idx: (b, l) prompt tokens
        for _ in range(max_new_tokens):
            logits = self(idx)[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    @torch.no_grad()
    def step(self, token, caches):
        # token: (b,) ids
        x = self.embedding(token)                         # (b, d)
        new_caches = []
        for layer, cache in zip(self.layers, caches):
            out, cache = layer.mixer.step(layer.norm(x), cache)
            x = x + out
            new_caches.append(cache)
        x = self.norm_f(x)
        return self.lm_head(x), new_caches

    @torch.no_grad()
    def generate_recurrent(self, idx, max_new_tokens=50, temperature=1.0, top_k=None):
        b = idx.size(0)
        device, dtype = idx.device, self.embedding.weight.dtype
        caches = [layer.mixer.init_cache(b, device, dtype) for layer in self.layers]

        # prompt ko ek ek token karke state mein daalo
        logits = None
        for t in range(idx.size(1)):
            logits, caches = self.step(idx[:, t], caches)

        for _ in range(max_new_tokens):
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            logits, caches = self.step(next_id.squeeze(1), caches)
        return idx