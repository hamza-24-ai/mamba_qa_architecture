# tests/test_model.py
import torch
from mamba.model import MambaLM


def test_model_output_shape():
    model = MambaLM(vocab_size=50, d_model=32, n_layers=2, d_state=8)
    idx = torch.randint(0, 50, (2, 10))
    logits = model(idx)
    assert logits.shape == (2, 10, 50)


def test_model_causal_end_to_end():
    torch.manual_seed(0)
    model = MambaLM(vocab_size=50, d_model=32, n_layers=2, d_state=8)
    model.eval()
    idx = torch.randint(0, 50, (1, 12))
    out1 = model(idx)
    idx2 = idx.clone()
    idx2[:, 7:] = torch.randint(0, 50, (1, 5))
    out2 = model(idx2)
    assert torch.allclose(out1[:, :7], out2[:, :7], atol=1e-5)


def test_generate_length():
    model = MambaLM(vocab_size=50, d_model=32, n_layers=2, d_state=8)
    idx = torch.randint(0, 50, (1, 4))
    out = model.generate(idx, max_new_tokens=6)
    assert out.shape == (1, 10)