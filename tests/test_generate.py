# tests/test_generate.py
import torch
from mamba.model import MambaLM
from src.tokenizer import CharTokenizer


def test_generate_char_roundtrip(tmp_path):
    text = "abcabc"
    tok = CharTokenizer(text)
    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = CharTokenizer.load(path)
    assert tok2.chars == tok.chars

    model = MambaLM(vocab_size=tok.vocab_size, d_model=16, n_layers=1, d_state=4)
    idx = torch.tensor([tok.encode("ab")])
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 7)
    assert tok.decode(out[0].tolist())[:2] == "ab"