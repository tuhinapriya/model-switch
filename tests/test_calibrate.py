import torch

from calibrate import (
    RidgeSolveConfig,
    StreamingRidgeAccumulator,
    mean_squared_error,
    predict_linear,
    select_topk_layers_by_predictive_r2,
)


def test_streaming_ridge_recovers_linear_map():
    torch.manual_seed(7)
    n = 2048
    feature_dim = 9
    target_dim = 5

    x = torch.randn(n, feature_dim)
    true_w = torch.randn(feature_dim, target_dim)
    true_b = torch.randn(target_dim)
    y = (x @ true_w) + true_b

    acc = StreamingRidgeAccumulator(feature_dim=feature_dim, target_dim=target_dim)
    for chunk in x.split(128):
        start = acc.count
        acc.update(chunk, y[start : start + chunk.shape[0]])

    solution = acc.solve(
        RidgeSolveConfig(l2_reg=1e-7, centered=True),
        source_layer_indices=(2, 6, 9, 14),
        feature_order="layer_major/head_major",
    )
    pred = predict_linear(x, solution)
    assert mean_squared_error(pred, y) < 1e-10
    assert torch.isfinite(solution.weight).all()
    assert torch.isfinite(solution.bias).all()


def test_bfloat16_solution_preserves_quality_with_tolerance():
    torch.manual_seed(19)
    x = torch.randn(512, 16)
    y = torch.randn(512, 7)
    acc = StreamingRidgeAccumulator(feature_dim=16, target_dim=7)
    acc.update(x, y)
    solution = acc.solve(
        RidgeSolveConfig(l2_reg=1e-3, centered=True),
        source_layer_indices=(0, 1, 2, 3),
        feature_order="layer_major/head_major",
    )
    pred_fp32 = predict_linear(x, solution)
    pred_bf16 = predict_linear(x, solution.to_bfloat16())
    mse_delta = mean_squared_error(pred_bf16, pred_fp32)
    assert mse_delta < 1e-4


def test_select_topk_layers_by_r2():
    torch.manual_seed(123)
    n = 1024
    target = torch.randn(n, 4)
    informative = target + 0.01 * torch.randn(n, 4)
    weak = 0.2 * target + 0.5 * torch.randn(n, 4)
    noise = torch.randn(n, 4)
    candidates = [noise, weak, informative]
    selected = select_topk_layers_by_predictive_r2(candidates, target=target, k=1)
    assert selected == [2]
