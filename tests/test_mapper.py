import torch

from calibrate import ProjectionMetadata, RidgeSolution
from mapper import project_full_head, project_head_local, stack_full_head_features


def _identity_solution(in_dim: int, out_dim: int) -> RidgeSolution:
    if in_dim != out_dim:
        raise ValueError("identity solution requires in_dim == out_dim")
    return RidgeSolution(
        weight=torch.eye(in_dim, dtype=torch.float32),
        bias=torch.zeros(out_dim, dtype=torch.float32),
        metadata=ProjectionMetadata(
            source_layer_indices=(0,),
            feature_order="layer_major/head_major",
            centered=True,
            l2_reg=0.0,
        ),
    )


def test_project_full_head_identity_single_layer():
    torch.manual_seed(11)
    key_layer = torch.randn(2, 8, 4, 128)
    features = stack_full_head_features([key_layer])
    solution = _identity_solution(features.shape[-1], features.shape[-1])
    projected = project_full_head([key_layer], solution, kv_heads=8, head_dim=128)
    torch.testing.assert_close(projected, key_layer, rtol=0, atol=0)


def test_project_head_local_shapes():
    torch.manual_seed(13)
    selected_layers = [torch.randn(2, 8, 6, 128), torch.randn(2, 8, 6, 128)]
    head_solutions = []
    for _ in range(8):
        in_dim = 128 * 2
        out_dim = 128
        head_solutions.append(
            RidgeSolution(
                weight=torch.randn(in_dim, out_dim),
                bias=torch.randn(out_dim),
                metadata=ProjectionMetadata(
                    source_layer_indices=(3, 5),
                    feature_order="layer_major/head_local",
                    centered=True,
                    l2_reg=1e-4,
                ),
            )
        )
    projected = project_head_local(selected_layers, head_solutions)
    assert projected.shape == (2, 8, 6, 128)
