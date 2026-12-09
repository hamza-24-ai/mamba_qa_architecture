# tests/test_generate.py
import torch
from mamba.model import MambaLM
from src.tokenizer import TiktokenTokenizer


def test_generate_tokenizer_roundtrip(tmp_path):
    tok = TiktokenTokenizer()
    path = tmp_path / "tok.txt"
    tok.save(path)
    tok2 = TiktokenTokenizer.load(path)
    assert tok2.encoding_name == tok.encoding_name

    model = MambaLM(vocab_size=tok.vocab_size, d_model=16, n_layers=1, d_state=4)
    idx = torch.tensor([tok.encode("ab")])
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape[1] == len(tok.encode("ab")) + 5