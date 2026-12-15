"""Reference checks for return ratios and lifted single-rate models."""

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from diablos.api import load
from diablos.core.analysis.feedback import feedback_candidates
from diablos.core.analysis.stability import internal_stability
from diablos.core.diagram_builder import DiagramBuilder

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_pi_loop_matches_exact_discretization():
    sim = load(EXAMPLES / "discrete_pi_zoh.diablos")
    closed = sim.linearize(["step0"], ["tranfn4"], sampled=True)
    opened = sim.linearize(sampled=True, loop_break=True)
    assert opened["loop_break"] == ("sum1", 1)
    assert closed["is_stable"] and closed["sample_time"] == 0.1
    assert opened["stability"] == "marginal"
    assert not opened["is_bibo_stable"]
    plant = signal.tf2ss([2.0], [1.0, 3.0, 2.0])
    a, b, c, _, _ = signal.cont2discrete(plant, 0.1)
    expected_open = np.block([[a, b * 0.2], [np.zeros((1, 2)), np.ones((1, 1))]])
    expected_b = np.vstack([b * 1.2, [[1.0]]])
    expected_c = np.hstack([c, [[0.0]]])
    for model, expected in (
        (opened, expected_open),
        (closed, expected_open - expected_b @ expected_c),
    ):
        np.testing.assert_allclose(model["A"], expected, atol=2e-9)
        np.testing.assert_allclose(model["B"], expected_b, atol=2e-9)
        np.testing.assert_allclose(model["C"], expected_c, atol=2e-9)
        np.testing.assert_allclose(model["D"], 0.0, atol=2e-9)
    sim.set_param("zeroorderhold2", "sampling_time", 0.2)
    with pytest.raises(ValueError, match="one common"):
        sim.linearize(sampled=True)


def test_nonunity_sensor_and_subtraction(tmp_path):
    b = DiagramBuilder()
    ref = b.add_block("Constant", 0, 0, params={"value": 1.0})
    error = b.add_block("Sum", 100, 0, params={"sign": "+-"}, in_ports=2)
    plant = b.add_block("TranFn", 200, 0, params={"numerator": [2.0], "denominator": [1.0, 3.0]})
    sensor = b.add_block("Gain", 300, 0, params={"gain": 4.0})
    scope = b.add_block("Scope", 400, 0)
    for src, dst, port in (
        (ref, error, 0),
        (error, plant, 0),
        (plant, sensor, 0),
        (sensor, error, 1),
        (sensor, scope, 0),
    ):
        b.connect(src, 0, dst, port)
    path = tmp_path / "return.diablos"
    b.save(path)
    sim = load(path)
    lines = sim._dsim.line_list
    assert not feedback_candidates(
        sim._dsim.blocks_list, [line for line in lines if line.srcblock != plant]
    )
    op = sim.linearize(loop_break=True)
    np.testing.assert_allclose(op["transfer_function"]["num"], [0.0, 8.0], atol=1e-8)
    np.testing.assert_allclose(op["transfer_function"]["den"], [1.0, 3.0], atol=1e-8)
    np.testing.assert_allclose(sim.linearize()["A"], [[-11.0]])


@pytest.mark.parametrize(
    "pole,expected", [(0.7, "asymptotically_stable"), (-1.2, "unstable"), (1.0, "marginal")]
)
def test_pure_discrete(tmp_path, pole, expected):
    b = DiagramBuilder()
    ref = b.add_block("Constant", 0, 0, params={"value": 0.0})
    plant = b.add_block(
        "DiscreteTranFn",
        120,
        0,
        params={"numerator": [1.0], "denominator": [1.0, -pole], "sampling_time": 0.2},
    )
    scope = b.add_block("Scope", 280, 0)
    b.connect(ref, 0, plant, 0)
    b.connect(plant, 0, scope, 0)
    path = tmp_path / "discrete.diablos"
    b.save(path)
    sim = load(path)
    result = sim.linearize([ref], [plant], sampled=True)
    assert result["stability"] == expected
    assert result["is_bibo_stable"] == (abs(pole) < 1)
    np.testing.assert_allclose(result["A"], [[pole]])
    np.testing.assert_allclose(result["D"], 0)
    assert (
        internal_stability(np.array([[1.0, 1.0], [0.0, 1.0]]), np.ones(2), discrete=True)
        == "unstable"
    )


def test_pid_measurement_return():
    sim = load(EXAMPLES / "pid_second_order.diablos")
    sim.set_param("pid1", "sampling_time", 0.1)
    loop = sim.linearize(sampled=True, loop_break=True)
    assert loop["loop_break"] == ("pid1", 1)
    # Recurrent integral update and backward-Euler derivative filter, N=20.
    np.testing.assert_allclose(loop["A"][-2:, -2:], np.diag([1.0, 1.0 / 3]), atol=1e-9)
    np.testing.assert_allclose(loop["B"][-2:, 0], [0.1, 2.0 / 3], atol=1e-9)


def test_ambiguous_negative_returns(tmp_path):
    b = DiagramBuilder()
    ref = b.add_block("Constant", 0, 0, params={"value": 0.0})
    error = b.add_block("Sum", 100, 0, params={"sign": "+--"}, in_ports=3)
    plant = b.add_block("TranFn", 200, 0, params={"numerator": [1.0], "denominator": [1.0, 1.0]})
    sensor = b.add_block("Gain", 300, 0, params={"gain": 4.0})
    scope = b.add_block("Scope", 400, 0)
    for src, dst, port in [
        (ref, error, 0),
        (error, plant, 0),
        (plant, error, 1),
        (plant, sensor, 0),
        (sensor, error, 2),
        (sensor, scope, 0),
    ]:
        b.connect(src, 0, dst, port)
    path = tmp_path / "multi.diablos"
    b.save(path)
    sim = load(path)
    with pytest.raises(ValueError, match="Select one"):
        sim.linearize(loop_break=True)
    # Leave the unity return connected, open the gain-4 branch.
    opened = sim.linearize(loop_break=(error, 2))
    np.testing.assert_allclose(opened["transfer_function"]["den"], [1.0, 2.0])
    np.testing.assert_allclose(opened["transfer_function"]["num"], [0.0, 4.0])


def test_compiled_manual_control_values():
    sim = load(EXAMPLES / "live_controls.diablos")
    for second, command in [(True, 1.5), (False, 0.5)]:
        sim.set_param("manualswitch2", "second", second)
        run = sim.run(t=0.1)
        assert run.engine == "compiled"
        np.testing.assert_allclose(run.signals["command"], command)
        np.testing.assert_allclose(
            run.signals["response"], command * (1 - np.exp(-run.time)), atol=1e-7
        )
