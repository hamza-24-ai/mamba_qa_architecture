# mamba/block.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba.ssm import selective_scan


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank=None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = dt_rank or math.ceil(d_model / 16)

        # 1. input projection: x aur z (gate) ek saath
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # 2. causal depthwise conv (left padding se future nahi dekhta)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.d_conv = d_conv

        # 3. input-dependent projections: dt (low-rank), B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # 4. A (negative, log-space se), D (skip)
        A = torch.arange(1, d_state + 1).float().repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 5. output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):
        # u: (b, l, d_model)
        b, l, _ = u.shape

        xz = self.in_proj(u)                       # (b, l, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)                 # each (b, l, d_inner)

        # causal conv: (b, d, l+pad) -> cut to l
        x = self.conv1d(x.transpose(1, 2))[..., :l].transpose(1, 2)
        x = F.silu(x)

        # input-dependent SSM parameters
        x_dbl = self.x_proj(x)                     # (b, l, dt_rank + 2n)
        dt, B, C = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))       # (b, l, d_inner), positive
        A = -torch.exp(self.A_log)                 # (d_inner, n), negative

        y = selective_scan(x, delta, A, B, C, self.D)

        # gating
        y = y * F.silu(z)
        return self.out_proj(y)

    def init_cache(self, batch_size, device, dtype):
        conv_state = torch.zeros(batch_size, self.d_inner, self.d_conv - 1, device=device, dtype=dtype)
        ssm_state = torch.zeros(batch_size, self.d_inner, self.d_state, device=device, dtype=dtype)
        return conv_state, ssm_state

    def step(self, u_t, cache):
        # u_t: (b, d_model), ek hi token
        conv_state, ssm_state = cache

        xz = self.in_proj(u_t)                            # (b, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)                        # (b, d_inner)

        # causal conv: pichle d_conv-1 inputs + current
        window = torch.cat([conv_state, x.unsqueeze(-1)], dim=-1)   # (b, d_inner, d_conv)
        w = self.conv1d.weight.squeeze(1)                            # (d_inner, d_conv)
        x = (window * w).sum(-1) + self.conv1d.bias
        conv_state = window[:, :, 1:]                                 # buffer aage khisko
        x = F.silu(x)

        x_dbl = self.x_proj(x)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))              # (b, d_inner)
        A = -torch.exp(self.A_log)                        # (d_inner, n)

        dA = torch.exp(delta[:, :, None] * A)             # (b, d_inner, n)
        dBx = delta[:, :, None] * B[:, None, :] * x[:, :, None]
        ssm_state = dA * ssm_state + dBx
        y = (ssm_state * C[:, None, :]).sum(-1) + x * self.D

        y = y * F.silu(z)
        return self.out_proj(y), (conv_state, ssm_state)