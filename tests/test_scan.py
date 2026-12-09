# tests/test_scan.py
import torch
from mamba.ssm import selective_scan


def test_scan_shape_and_finite():
    torch.manual_seed(0)
    b, l, d, n = 2, 16, 8, 4
    x = torch.randn(b, l, d)
    delta = torch.rand(b, l, d) * 0.1 + 0.01
    A = -torch.rand(d, n) - 0.5           # negative, stable
    B = torch.randn(b, l, n)
    C = torch.randn(b, l, n)
    D = torch.ones(d)

    y = selective_scan(x, delta, A, B, C, D)

    assert y.shape == (b, l, d)
    assert torch.isfinite(y).all()


def test_scan_zero_input_gives_zero_plus_skip():
    b, l, d, n = 1, 5, 3, 2
    x = torch.zeros(b, l, d)
    delta = torch.ones(b, l, d)
    A = -torch.ones(d, n)
    B = torch.ones(b, l, n)
    C = torch.ones(b, l, n)
    D = torch.ones(d)

    y = selective_scan(x, delta, A, B, C, D)
    assert torch.allclose(y, torch.zeros_like(y))