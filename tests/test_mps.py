"""Experimental MPS opt-in and actual render coverage on compatible Macs."""

import numpy as np
import pytest
import torch

from ascii_optimizer import cli
from ascii_optimizer.flow import simulate_flow, simulate_flow_loop


def test_render_mps_flag_is_explicit_and_conflicts_with_other_device_choices():
    parser = cli.make_parser()
    arguments = ["source.png", "--output", "rendered"]
    assert parser.parse_args(arguments).device == "auto"
    assert parser.parse_args([*arguments, "--use-mps"]).device == "mps"
    assert parser.parse_args([*arguments, "--device", "mps"]).device == "mps"
    with pytest.raises(SystemExit):
        parser.parse_args([*arguments, "--use-mps", "--device", "cpu"])


@pytest.mark.parametrize("animated", [False, True])
def test_mps_flow_simulation_uses_cpu_without_requiring_apple_hardware(animated):
    source = np.full((16, 16, 3), 0.4, dtype=np.float32)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        if animated:
            loop = simulate_flow_loop(source, (4, 4), frames=4, device="mps")
            fields = loop.fields
        else:
            fields = [simulate_flow(source, (4, 4), steps=2, device="mps")]
        for field in fields:
            assert field.velocity.device.type == "cpu"
            assert torch.isfinite(field.velocity).all()
    finally:
        torch.set_num_threads(previous)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Requires an available Apple MPS backend")
@pytest.mark.parametrize("style,perceptual", [("headroom", True), ("headroom", False), ("stroke", False), ("flow", True)])
def test_real_mps_render_styles_return_finite_grids(style, perceptual, tmp_path):
    from ascii_optimizer.diagnostics import SolverTrace
    from ascii_optimizer.optimizer import render_grid
    from ascii_optimizer.renderers import solve_style

    masks = np.stack((np.zeros((4, 4)), np.eye(4), np.ones((4, 4)))).astype(np.float32)
    target = np.random.default_rng(5).uniform(0.1, 0.9, (8, 8, 3)).astype(np.float32)
    trace = SolverTrace() if style == "headroom" else None
    grid = solve_style(target, masks, style=style, device="mps", steps=2,
                       perceptual_loss=perceptual, diagnostics=trace)
    assert grid.glyph.shape == (2, 2)
    assert grid.glyph.max() < len(masks)
    assert np.isfinite(grid.color).all()
    assert np.isfinite(render_grid(grid, masks)).all()
    if trace is not None:
        assert len(trace.save(tmp_path)["records"]) > 0
