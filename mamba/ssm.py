# mamba/ssm.py
import torch
import torch.nn.functional as F


def selective_scan(x, delta, A, B, C, D):
    """
    Selective SSM ka sequential (loop) version.

    x:     (b, l, d)   input
    delta: (b, l, d)   input-dependent step size (positive)
    A:     (d, n)      state matrix (negative values)
    B:     (b, l, n)   input-dependent
    C:     (b, l, n)   input-dependent
    D:     (d,)        skip connection
    returns y: (b, l, d)
    """
    b, l, d = x.shape
    n = A.shape[1]

    h = x.new_zeros(b, d, n)          # hidden state, shuru mein zero
    ys = []

    for t in range(l):
        # discretize: A_bar = exp(delta * A), B_bar * x = delta * B * x
        dA = torch.exp(delta[:, t, :, None] * A)              # (b, d, n)
        dBx = delta[:, t, :, None] * B[:, t, None, :] * x[:, t, :, None]  # (b, d, n)

        h = dA * h + dBx                                       # state update
        y = (h * C[:, t, None, :]).sum(-1)                     # (b, d)
        ys.append(y)

    y = torch.stack(ys, dim=1)                                 # (b, l, d)
    return y + x * D                                           # skip connection