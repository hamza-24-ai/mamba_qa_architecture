# tests/test_recurrent.py
import torch
from mamba.model import MambaLM


def test_recurrent_matches_parallel():
    torch.manual_seed(0)
    model = MambaLM(vocab_size=30, d_model=16, n_layers=2, d_state=4)
    model.eval()
    idx = torch.randint(0, 30, (1, 10))

    parallel = model(idx)                                  # (1, 10, 30)

    caches = [layer.mixer.init_cache(1, idx.device, torch.float32) for layer in model.layers]
    steps = []
    for t in range(idx.size(1)):
        logits, caches = model.step(idx[:, t], caches)
        steps.append(logits)
    recurrent = torch.stack(steps, dim=1)

    assert torch.allclose(parallel, recurrent, atol=1e-4)