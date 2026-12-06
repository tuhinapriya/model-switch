import pytest

from engine import TokenCacheLedger


def test_exact_ledger_boundary():
    ledger = TokenCacheLedger([101, 205, 309], 3)
    assert ledger.processed_count == 3


def test_rejects_token_cache_mismatch():
    with pytest.raises(ValueError):
        TokenCacheLedger([101, 205], 1)


@pytest.mark.parametrize(
    ("suffix", "t", "expected"),
    [(0, 100, 1), (32, 100, 32), (128, 100, 100)],
)
def test_suffix_repair_count(suffix, t, expected):
    ledger = TokenCacheLedger([1] * t, t)
    assert ledger.repair_count(suffix) == expected


def test_rejects_invalid_suffix():
    ledger = TokenCacheLedger([1] * 10, 10)
    with pytest.raises(ValueError):
        ledger.repair_count(64)
