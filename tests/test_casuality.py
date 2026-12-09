# tests/test_causality.py
import torch
from mamba.block import MambaBlock


def test_block_is_causal():
    torch.manual_seed(0)
    block = MambaBlock(d_model=16, d_state=8)
    block.eval()

    b, l, d = 1, 12, 16
    u = torch.randn(b, l, d)

    out1 = block(u)

    # future (index 7 se aage) badal do
    u2 = u.clone()
    u2[:, 7:] = torch.randn(b, l - 7, d)
    out2 = block(u2)

    # past (0..6) output same hona chahiye
    assert torch.allclose(out1[:, :7], out2[:, :7], atol=1e-6)


def test_block_output_shape():
    block = MambaBlock(d_model=16, d_state=8)
    u = torch.randn(2, 10, 16)
    assert block(u).shape == (2, 10, 16)