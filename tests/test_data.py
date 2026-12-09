# tests/test_data.py
import torch
from src.tokenizer import CharTokenizer
from src.dataset import TokenDataset, train_val_split


def test_tokenizer_roundtrip():
    text = "hello mamba"
    tok = CharTokenizer(text)
    assert tok.decode(tok.encode(text)) == text


def test_batch_shift():
    ids = list(range(100))
    ds = TokenDataset(ids, seq_len=8)
    x, y = ds.get_batch(4)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # target, input se ek position aage hona chahiye
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_split_sizes():
    tr, va = train_val_split(list(range(100)), val_frac=0.2)
    assert len(tr) == 80 and len(va) == 20