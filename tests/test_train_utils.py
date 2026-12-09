# tests/test_train_utils.py
from src.train import get_lr


def test_lr_warmup_and_decay():
    base, warm, total = 1e-3, 10, 100
    assert get_lr(0, base, warm, total) < base
    assert abs(get_lr(9, base, warm, total) - base) < 1e-9
    assert get_lr(total, base, warm, total) < 1e-6