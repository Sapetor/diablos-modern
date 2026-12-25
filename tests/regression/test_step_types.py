"""Every Step type gives the same signal on the fast solver as on the interpreter."""

import numpy as np
import pytest

from diablos.core.api import from_builder
from diablos.core.diagram_builder import DiagramBuilder

pytestmark = [pytest.mark.regression, pytest.mark.usefixtures("qapp")]

DELAY = 0.3


def _run(kind, start_up=True, delay=DELAY, **kwargs):
    b = DiagramBuilder(sim_time=2.0, sim_dt=0.1)
    params = {"value": 2.0, "delay": delay, "type": kind, "pulse_start_up": start_up}
    b.add_block("Step", 0, 0, name="u", params=params)
    b.add_block("Integrator", 0, 0, name="x", params={"init_conds": 0.0})
    b.connect("u", 0, "x", 0)
    for src in ("u", "x"):
        b.add_block("Scope", 0, 0, name=f"s_{src}", params={"labels": src})
        b.connect(src, 0, f"s_{src}", 0)
    r = from_builder(b).run(**kwargs)
    return r, *(np.ravel(r.signals[k]) for k in ("u", "x"))


def _exact(kind, start_up, t, delay=DELAY):
    """Integral of the source, whose value is 2."""
    if kind == "up":
        return 2.0 * np.maximum(t - delay, 0.0)
    if kind == "down":
        return 2.0 * np.minimum(t, delay)
    if kind == "constant":
        return 2.0 * t
    periods, rest = np.divmod(t + 1e-12, 2.0 * delay)
    high = np.minimum(rest, delay) if start_up else np.maximum(rest - delay, 0.0)
    return 2.0 * (periods * delay + high)


CASES = [("up", True), ("down", True), ("constant", True), ("pulse", True), ("pulse", False)]


@pytest.mark.parametrize("method", ["RK45", "LSODA", "BDF"])
@pytest.mark.parametrize("delay", [0.3, 0.37])
@pytest.mark.parametrize("kind, start_up", CASES)
def test_integral_is_exact(method, kind, start_up, delay):
    r, _, x = _run(kind, start_up, delay, method=method, rtol=1e-10, atol=1e-12)
    assert r.engine == "compiled"
    np.testing.assert_allclose(x, _exact(kind, start_up, r.time, delay), rtol=0, atol=1e-7)


@pytest.mark.parametrize("kind, start_up", CASES)
def test_signal_matches_the_interpreter(kind, start_up):
    """Off the grid, so that no sample falls on an edge."""
    r, u, _ = _run(kind, start_up, 0.37)
    assert r.engine == "compiled"
    _, expected, _ = _run(kind, start_up, 0.37, solver="interpreter")
    np.testing.assert_array_equal(u, expected)


def test_a_pulse_without_a_positive_half_period_is_refused():
    with pytest.raises(Exception, match="half-period"):
        _run("pulse", delay=0.0)
