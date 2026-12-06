import pytest
import torch
from transformers import DynamicCache

from models import cache_length, cache_tensors


@torch.no_grad()
def test_dynamic_cache_identity_transfer():
    cache = DynamicCache()
    key = torch.randn(1, 8, 16, 128)
    value = torch.randn(1, 8, 16, 128)
    cache.update(key, value, 0)
    projected_key, projected_value = cache_tensors(cache, 0)
    torch.testing.assert_close(projected_key, key, rtol=0, atol=0)
    torch.testing.assert_close(projected_value, value, rtol=0, atol=0)
    assert cache_length(cache) == 16


@torch.no_grad()
def test_cache_rejects_wrong_layer():
    cache = DynamicCache()
    cache.update(torch.randn(1, 8, 4, 128), torch.randn(1, 8, 4, 128), 0)
    with pytest.raises(IndexError):
        cache_tensors(cache, 1)
