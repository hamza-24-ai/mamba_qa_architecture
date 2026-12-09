# tests/test_generate_modes.py
import torch
from mamba.model import MambaLM


def test_full_and_recurrent_generation_match_greedy():
    torch.manual_seed(0)
    model = MambaLM(vocab_size=30, d_model=16, n_layers=2, d_state=4)
    model.eval()
    idx = torch.randint(0, 30, (1, 5))

    full = model.generate(idx.clone(), max_new_tokens=8, temperature=1e-6)
    rec = model.generate_recurrent(idx.clone(), max_new_tokens=8, temperature=1e-6)
    assert torch.equal(full, rec)