"""Clocked stochastic blocks draw only at their own ticks, including t=0."""

import numpy as np
import pytest

from diablos.api import from_builder, load
from diablos.core.app_paths import resource_path
from diablos.core.diagram_builder import DiagramBuilder

pytestmark = pytest.mark.regression


def _model(source="Noise", seed=91, downstream="Integrator", **settings):
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    u = b.add_block(source, 0, 0, name="u", params={"seed": seed, "sample_time": 0.1})
    x = b.add_block(downstream, 100, 0, name="x", params=settings)
    y = b.add_block("Scope", 200, 0, name="y", params={"labels": "draw, result"}, in_ports=2)
    b.connect(u, 0, x, 0)
    b.connect(u, 0, y, 0)
    b.connect(x, 0, y, 1)
    return from_builder(b)


@pytest.mark.parametrize("method", ["RK45", "Radau", "RK4", "Euler"])
@pytest.mark.parametrize("source", ["Noise", "RandomSource"])
def test_holds_and_integral_match_independent_draws(source, method):
    # Both an off-clock grid and a grid coarser than the source clock.
    sim = _model(source)
    rng = np.random.default_rng(91)
    samples = rng.standard_normal(11) if source == "Noise" else rng.random(11)
    for dt in (0.04, 0.25):
        res = sim.run(method=method, dt=dt)
        assert res.engine == "compiled", res.fallback_reason
        assert res.diagnostics["backend"].endswith("+hybrid")
        k = np.floor(res.time * 10 + 1e-9).astype(int)
        exact = 0.1 * np.r_[0, np.cumsum(samples)][k] + (res.time - 0.1 * k) * samples[k]
        np.testing.assert_array_equal(res["draw"], samples[k])
        np.testing.assert_allclose(res["result"], exact, atol=1e-10)


def test_losses_read_fresh_upstream_sample_and_reset():
    sim = _model(downstream="PacketLoss", sample_time=0.2, loss_prob=0.4, drop_mode="zero")
    sim.set_param("x", "seed", 42)
    draws = np.random.default_rng(91).standard_normal(11)
    kept = np.random.default_rng(42).random(6) >= 0.4
    for _ in range(2):
        res = sim.run(dt=0.1)
        assert res.engine == "compiled", res.fallback_reason
        np.testing.assert_array_equal(res["result"], np.repeat(draws[::2] * kept, 2)[:11])


def test_channel_inherits_clock_and_delivers_on_first_due_tick():
    sim = _model(
        downstream="NetworkChannel", sample_time=0.0, loss_prob=0.0, min_delay=0.15, max_delay=0.15
    )
    for _ in range(2):
        res = sim.run(dt=0.05)
        assert res.engine == "compiled", res.fallback_reason
        np.testing.assert_array_equal(res["result"], np.r_[np.zeros(4), res["draw"][:-4]])


def test_seed_zero_is_new_per_run_but_shared_with_initial_state_probe():
    sim = _model(seed=0, downstream="RateLimiter")
    a, b = sim.run(), sim.run()
    for res in (a, b):
        assert res.engine == "compiled", res.fallback_reason
        assert res["draw"][0] == res["result"][0]
    assert a["draw"][0] != b["draw"][0]
    assert sim.get_param("u", "seed") == 0


def test_seeded_ensemble_with_packet_loss_repeats():
    sim = load(resource_path("examples/monte_carlo_robustness.diablos"))
    assert sim.run(t=0.5).engine == "compiled"

    def trials():
        return sim.monte_carlo(3, seed=243, t=0.5)["signals"]["measuredoutput"]["runs"]

    a, b = trials(), trials()
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[0], a[1])


@pytest.mark.parametrize("source", ["Noise", "RandomSource"])
@pytest.mark.parametrize("dt", [0.05, 0.02])
def test_interpreter_holds_initial_source_sample_until_first_tick(source, dt):
    sim = _model(source, downstream="PacketLoss", sample_time=0.2, loss_prob=0)
    fast = sim.run(dt=dt)
    slow = sim.run(dt=dt, solver="interpreter")
    assert fast.engine == "compiled" and slow.engine == "interpreter"
    for key in ("draw", "result"):
        np.testing.assert_array_equal(slow[key], fast[key])


def test_jittered_channel_matches_interpreter_on_aligned_grid():
    sim = _model(
        downstream="NetworkChannel", sample_time=0.1, loss_prob=0.25, min_delay=0.0, max_delay=0.25
    )
    sim.set_param("x", "seed", 131)
    fast = sim.run(dt=0.02)
    slow = sim.run(dt=0.02, solver="interpreter")
    assert fast.engine == "compiled" and slow.engine == "interpreter"
    assert np.any(fast["result"] != 0)
    np.testing.assert_array_equal(fast["result"], slow["result"])
