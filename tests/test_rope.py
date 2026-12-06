import torch

from rope import apply_rope, compute_rope_cos_sin, inverse_rope


@torch.no_grad()
def test_rope_round_trip_at_required_positions():
    head_dim = 128
    for position in (128, 8192, 16384):
        positions = torch.tensor([[position]], dtype=torch.long)
        cos, sin = compute_rope_cos_sin(
            head_dim, positions, 1_000_000.0, torch.float64, torch.device("cpu")
        )
        x = torch.randn(1, 8, 1, head_dim, dtype=torch.float64)
        rotated = apply_rope(x, cos, sin)
        restored = inverse_rope(rotated, cos, sin)
        torch.testing.assert_close(restored, x, rtol=1e-12, atol=1e-12)


@torch.no_grad()
def test_rope_inverse_for_sequence_positions():
    positions = torch.arange(17).unsqueeze(0)
    cos, sin = compute_rope_cos_sin(
        128, positions, 1_000_000.0, torch.float64, torch.device("cpu")
    )
    x = torch.randn(1, 8, 17, 128, dtype=torch.float64)
    restored = inverse_rope(apply_rope(x, cos, sin), cos, sin)
    torch.testing.assert_close(restored, x, rtol=1e-12, atol=1e-12)
