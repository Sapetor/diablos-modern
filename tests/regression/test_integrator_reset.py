"""Event-triggered state reset of the Integrator.

The reference values are closed forms or hand-written difference equations:

* Ball dropped from height h with restitution e: impacts at
  ``t1 = sqrt(2h/g)``, ``t[n+1] = t[n] + 2 e^n t1``, rebound speed
  ``e^n sqrt(2 g h)``, and accumulation at ``t1 (1 + e) / (1 - e)``.
* A constant input u gives the ramp ``x0 + u (t - t_reset)`` between resets.

The compiled solver locates the edge. The interpreter sees it at the next grid
point, so its resets are late by up to one step.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from diablos.core.api import SimulationError, from_builder, load
from diablos.core.diagram_builder import DiagramBuilder

pytestmark = pytest.mark.regression

EXAMPLES = Path(__file__).parent.parent.parent / "examples"
G = 9.81
ADAPTIVE = ("RK45", "LSODA", "BDF", "Radau")


# ---------------------------------------------------------------- diagrams


def _integrator(b, name, u, trigger=None, x0=None, **params):
    """An Integrator wired to ``u`` and, when given, ``trigger`` and ``x0``."""
    if x0 is not None:
        params["reset_to"] = "input"
    ports = [p for p in (u, trigger, x0) if p is not None]
    b.add_block("Integrator", 200, 0, name=name, params=params, in_ports=len(ports))
    for i, src in enumerate(ports):
        b.connect(src, 0, name, i)


def _constant(b, name, value):
    b.add_block("Constant", 0, 0, name=name, params={"value": value})


def _sine(b, name, omega, phase=0.0):
    b.add_block(
        "Sine", 0, 0, name=name, params={"amplitude": 1.0, "omega": omega, "init_angle": phase}
    )


def _scope(b, *names):
    """One Scope per signal, named ``s_<signal>``."""
    for name in names:
        b.add_block("Scope", 400, 0, name=f"s_{name}")
        b.connect(name, 0, f"s_{name}", 0)


def _ball(e=0.8, reset_position=True):
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "gravity", -G)
    b.add_block("Gain", 0, 0, name="rebound", params={"gain": -e})
    b.add_block(
        "Integrator",
        0,
        0,
        name="v",
        params={"init_conds": 0.0, "reset": "falling", "reset_to": "input"},
        in_ports=3,
    )
    if reset_position:
        b.add_block(
            "Integrator",
            0,
            0,
            name="x",
            params={"init_conds": 1.0, "reset": "falling", "reset_to": "input"},
            in_ports=3,
        )
        _constant(b, "floor", 0.0)
        b.connect("x", 0, "x", 1)
        b.connect("floor", 0, "x", 2)
    else:
        b.add_block("Integrator", 0, 0, name="x", params={"init_conds": 1.0})
    b.connect("gravity", 0, "v", 0)
    b.connect("x", 0, "v", 1)
    b.connect("rebound", 0, "v", 2)
    b.connect("v", 0, "rebound", 0)
    b.connect("v", 0, "x", 0)
    _scope(b, "x", "v")
    return b


def _ramp(reset, x0=None, u=1.0, omega=np.pi, source="Sine", **params):
    """x' = u with a sine (or named) trigger."""
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "u", u)
    _sine(b, "trig", omega)
    if x0 is not None:
        _constant(b, "x0", x0)
    params.setdefault("init_conds", 0.0)
    _integrator(b, "x", "u", "trig", "x0" if x0 is not None else None, reset=reset, **params)
    _scope(b, "x")
    return b


# ----------------------------------------------------------------- oracles


def _impacts(e, n, h=1.0):
    t1 = np.sqrt(2 * h / G)
    times = [t1]
    for k in range(1, n):
        times.append(times[-1] + 2 * e**k * t1)
    return np.array(times)


def _ball_exact(t, e, h=1.0):
    """(x, v) of the ball at the times ``t``, piecewise parabola."""
    t1 = np.sqrt(2 * h / G)
    impacts = _impacts(e, 60, h)
    n = np.searchsorted(impacts, t, side="left")  # impacts strictly before t
    start = np.where(n > 0, impacts[np.maximum(n - 1, 0)], 0.0)
    speed = np.where(n > 0, e**n * G * t1, 0.0)
    height = np.where(n > 0, 0.0, h)
    tau = t - start
    return height + speed * tau - 0.5 * G * tau**2, speed - G * tau


def _ramp_exact(t, resets, x0=0.0, start=0.0, u=1.0):
    """Ramp from ``start``, restarted from ``x0`` at each time in ``resets``.

    A grid point on a reset shows the value before it.
    """
    out = start + u * t
    for r in resets:
        out = np.where(t > r + 1e-9, x0 + u * (t - r), out)
    return out


def _events(result, block):
    """Times of the resets of ``block`` in the run's event log."""
    log = result.diagnostics["zero_crossing"]["first_events"]
    return np.array([t for t, labels in log if f"{block}:reset" in labels])


def _trace(result, name):
    """The signal on Scope ``s_<name>``: (samples,), or (samples, elements)."""
    columns = [
        np.asarray(value).reshape(len(result.time), -1)
        for key, value in sorted(result.signals.items())
        if key.startswith(f"s_{name}")
    ]
    out = np.hstack(columns)
    return out[:, 0] if out.shape[1] == 1 else out


# ------------------------------------------------------------ bouncing ball


@pytest.mark.parametrize("reset_position", [True, False])
@pytest.mark.parametrize("method", ADAPTIVE)
def test_ball_matches_the_analytic_bounces(method, reset_position):
    e, tol = 0.8, 1e-8
    r = from_builder(_ball(e, reset_position)).run(t=3.5, method=method)
    assert r.engine == "compiled"

    impacts = _impacts(e, 9)
    assert impacts[7] < 3.5
    times = _events(r, "v")
    assert len(times) >= 6
    np.testing.assert_allclose(times[:6], impacts[:6], rtol=0, atol=tol)

    x, v = _ball_exact(r.time, e)
    away = np.min(np.abs(r.time[:, None] - _impacts(e, 30)), axis=1) > 1e-6
    np.testing.assert_allclose(_trace(r, "x")[away], x[away], rtol=0, atol=20 * tol)
    np.testing.assert_allclose(_trace(r, "v")[away], v[away], rtol=0, atol=20 * tol)

    # Rebound speeds, extrapolated back from the first sample after each impact.
    for n, t_n in enumerate(impacts[:6], start=1):
        k = np.searchsorted(r.time, t_n + 1e-6)
        speed = _trace(r, "v")[k] + G * (r.time[k] - t_n)
        assert speed == pytest.approx(e**n * np.sqrt(2 * G), abs=1e-6)


@pytest.mark.parametrize("reset_position", [True, False])
def test_interpreter_ball_converges_at_first_order(reset_position):
    e = 0.8
    errors = []
    for dt in (0.01, 0.00125):
        r = from_builder(_ball(e, reset_position)).run(t=2.0, dt=dt, solver="interpreter")
        assert r.engine == "interpreter"
        v = _trace(r, "v")
        k = np.flatnonzero(np.diff(v) > 0.5)
        errors.append(np.max(np.abs(r.time[k][:3] - _impacts(e, 3))))
        assert _trace(r, "x").min() > -7 * dt
    # dt drops by 8.
    assert 4.0 < errors[0] / errors[1] < 14.0
    assert errors[1] < 0.02


@pytest.mark.parametrize("e", [0.8, 0.1, 0.001])
@pytest.mark.parametrize("reset_position", [True, False])
@pytest.mark.parametrize("method", ADAPTIVE)
def test_accumulating_impacts_stop_with_a_diagnostic(method, reset_position, e):
    t_zeno = np.sqrt(2 / G) * (1 + e) / (1 - e)
    d = from_builder(_ball(e, reset_position))
    with pytest.raises(SimulationError, match="state resets of v.* accumulate near t=") as info:
        d.run(t=1.3 * t_zeno, method=method)
    reported = float(str(info.value).split("t=")[1].split()[0])
    assert reported == pytest.approx(t_zeno, abs=2e-3)
    engine = d.dsim.engine
    assert engine.error_block in ("v", "x")
    # The interpreter did not run instead, and no trace is left behind.
    assert engine.compiled_run_rejected is True
    assert engine.last_solver_diagnostics["failure_stage"] == "exception"

    # The same diagram still runs when it ends before the accumulation.
    assert d.run(t=0.9 * t_zeno, method=method).engine == "compiled"


def test_interactive_run_reports_accumulation_and_skips_the_interpreter():
    dsim = from_builder(_ball(0.5)).dsim
    dsim.sim_time, dsim.sim_dt = 2.0, 0.01
    dsim.execution_time = 2.0
    assert dsim.execution_init(ask=False), dsim.error_msg
    dsim.execution_batch()
    assert "accumulate near t=1.35457" in dsim.error_msg
    assert dsim.last_solver_type.startswith("Fast")
    assert dsim.execution_initialized is False


# -------------------------------------------------------- edges and values


@pytest.mark.parametrize(
    "reset, edges",
    [
        # sin(pi t) starts at zero and turns positive at once, a rising edge.
        ("rising", [0.0, 2.0]),
        ("falling", [1.0, 3.0]),
        ("either", [0.0, 1.0, 2.0, 3.0]),
    ],
)
@pytest.mark.parametrize("to", ["init_conds", "input"])
def test_reset_edges_against_the_closed_form(reset, edges, to):
    x0 = -2.5 if to == "input" else None
    r = from_builder(_ramp(reset, x0=x0, init_conds=0.75)).run(t=3.95)
    assert r.engine == "compiled"
    np.testing.assert_allclose(_events(r, "x"), edges, rtol=0, atol=1e-9)
    want = _ramp_exact(r.time, edges, x0=0.75 if x0 is None else x0, start=0.75)
    off = np.min(np.abs(r.time[:, None] - np.array(edges)), axis=1) > 1e-6
    np.testing.assert_allclose(_trace(r, "x")[off], want[off], rtol=0, atol=1e-8)


def test_a_trigger_that_starts_at_zero_and_falls_has_no_falling_edge():
    b = _ramp("falling", omega=-np.pi)  # -sin(pi t)
    r = from_builder(b).run(t=2.5)
    np.testing.assert_allclose(_events(r, "x"), [2.0], rtol=0, atol=1e-9)


def test_time_varying_reset_value():
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _sine(b, "trig", np.pi)
    _sine(b, "x0", 0.7)
    _integrator(b, "x", "u", "trig", "x0", reset="falling", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(t=3.95)
    t = r.time
    want = np.where(t <= 1.0, t, np.sin(0.7) + t - 1.0)
    want = np.where(t > 3.0, np.sin(2.1) + t - 3.0, want)
    off = np.min(np.abs(t[:, None] - np.array([1.0, 3.0])), axis=1) > 1e-6
    np.testing.assert_allclose(_trace(r, "x")[off], want[off], rtol=0, atol=1e-8)


def test_vector_states_reset_together():
    b = _ramp("falling", x0=[5.0, -1.0], u=[1.0, -2.0], init_conds=[0.0, 3.0])
    r = from_builder(b).run(t=2.5)
    x = _trace(r, "x")
    t = r.time
    off = np.abs(t - 1.0) > 1e-6
    for i, (start, u, x0) in enumerate([(0.0, 1.0, 5.0), (3.0, -2.0, -1.0)]):
        want = _ramp_exact(t, [1.0], x0=x0, start=start, u=u)
        np.testing.assert_allclose(x[off, i], want[off], rtol=0, atol=1e-8)


def test_vector_states_that_swap_read_the_values_before_the_reset():
    """x and z take each other's state at the edge: both reads are pre-event."""
    b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
    _constant(b, "zero", [0.0, 0.0])
    _sine(b, "trig", np.pi)
    for name, start in (("x", [1.0, 2.0]), ("z", [3.0, 4.0])):
        b.add_block(
            "Integrator",
            0,
            0,
            name=name,
            params={"init_conds": start, "reset": "falling", "reset_to": "input"},
            in_ports=3,
        )
        b.connect("zero", 0, name, 0)
        b.connect("trig", 0, name, 1)
    b.connect("z", 0, "x", 2)
    b.connect("x", 0, "z", 2)
    _scope(b, "x", "z")
    r = from_builder(b).run(t=1.5)
    assert r.engine == "compiled"
    np.testing.assert_allclose(_trace(r, "x")[-1], [3.0, 4.0], atol=1e-12)
    np.testing.assert_allclose(_trace(r, "z")[-1], [1.0, 2.0], atol=1e-12)


# ------------------------------------------- edges between solver segments


def test_two_integrators_on_one_trigger_reset_at_the_same_instant():
    """scipy reports only one of two events with the same root."""
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "one", 1.0)
    _constant(b, "two", 2.0)
    b.add_block("Sum", 0, 0, name="trig", params={"sign": "+-"}, in_ports=2)
    b.add_block("Integrator", 0, 0, name="a", params={"reset": "rising"}, in_ports=2)
    b.add_block("Integrator", 0, 0, name="b", params={"reset": "rising"}, in_ports=2)
    b.connect("a", 0, "trig", 0)
    b.connect("one", 0, "trig", 1)
    for name, u in (("a", "one"), ("b", "two")):
        b.connect(u, 0, name, 0)
        b.connect("trig", 0, name, 1)
    _scope(b, "a", "b")
    r = from_builder(b).run(t=3.95)
    np.testing.assert_allclose(_events(r, "a"), [1, 2, 3], atol=1e-9)
    np.testing.assert_allclose(_events(r, "b"), [1, 2, 3], atol=1e-9)
    off = np.abs(r.time - np.round(r.time)) > 1e-6
    np.testing.assert_allclose(_trace(r, "a")[off], (r.time % 1.0)[off], atol=1e-8)
    np.testing.assert_allclose(_trace(r, "b")[off], 2 * (r.time % 1.0)[off], atol=1e-8)


@pytest.mark.parametrize("reset, edges", [("rising", [2.0]), ("falling", [1.0, 3.0])])
def test_square_wave_trigger(reset, edges):
    """The trigger jumps, so the edge falls between two segments."""
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block(
        "WaveGenerator",
        0,
        0,
        name="trig",
        params={"waveform": "Square", "amplitude": 1.0, "frequency": 0.5},
        in_ports=0,
    )
    _integrator(b, "x", "u", "trig", reset=reset, init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(t=3.95)
    np.testing.assert_allclose(_events(r, "x"), edges, atol=1e-9)
    off = np.min(np.abs(r.time[:, None] - np.array(edges)), axis=1) > 1e-6
    want = _ramp_exact(r.time, edges)
    np.testing.assert_allclose(_trace(r, "x")[off], want[off], atol=1e-8)


@pytest.mark.parametrize("step_zero_crossing", ["auto", "off"])
def test_step_from_zero_to_one_is_a_rising_edge(step_zero_crossing):
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block(
        "Step",
        0,
        0,
        name="trig",
        params={"value": 1.0, "delay": 1.505, "zero_crossing": step_zero_crossing},
    )
    _integrator(b, "x", "u", "trig", reset="rising", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(t=3.0)
    np.testing.assert_allclose(_events(r, "x"), [1.505], atol=1e-9)
    np.testing.assert_allclose(_trace(r, "x"), _ramp_exact(r.time, [1.505]), atol=1e-8)


def test_sampled_trigger_resets_at_the_sample_instant():
    """sin(pi t / 0.95) held at 0.1 s: first non-positive samples 1.0 and 2.9."""
    b = DiagramBuilder(sim_time=3.5, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _sine(b, "trig", np.pi / 0.95)
    b.add_block("ZeroOrderHold", 0, 0, name="held", params={"sampling_time": 0.1})
    b.connect("trig", 0, "held", 0)
    _integrator(b, "x", "u", "held", reset="falling", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(t=3.5)
    assert r.engine == "compiled"
    off = np.min(np.abs(r.time[:, None] - np.array([1.0, 2.9])), axis=1) > 1e-6
    want = _ramp_exact(r.time, [1.0, 2.9])
    np.testing.assert_allclose(_trace(r, "x")[off], want[off], atol=1e-8)


def _hold(b, src, name, ts):
    b.add_block("ZeroOrderHold", 0, 0, name=name, params={"sampling_time": ts})
    b.connect(src, 0, name, 0)


@pytest.mark.parametrize("delay", [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5])
@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_a_sample_at_the_reset_instant_takes_the_value_before_it(delay, solver):
    """The located edge may be a rounding error before or after the sample instant."""
    b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block("Step", 0, 0, name="trig", params={"value": 1.0, "delay": delay})
    _integrator(b, "x", "u", "trig", reset="rising", init_conds=0.0)
    _hold(b, "x", "held", 0.1)
    _scope(b, "x", "held")
    r = from_builder(b).run(solver=solver)
    assert r.engine == solver
    # On the interpreter the state after the edge lags by up to two steps.
    tol = 0.021 if solver == "interpreter" else 1e-8
    assert _trace(r, "x")[int(round(delay / 0.01))] == pytest.approx(delay, abs=1e-8)
    want = _ramp_exact(0.1 * np.arange(20), [delay])
    np.testing.assert_allclose(_trace(r, "held")[5::10], want, rtol=0, atol=tol)


@pytest.mark.parametrize("period, ts", [(0.7, 0.1), (0.3, 0.1), (0.3, 0.05)])
def test_samples_of_a_free_running_sawtooth_at_its_resets(period, ts):
    b = DiagramBuilder(sim_time=6.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _constant(b, "top", period)
    b.add_block("Sum", 0, 0, name="trig", params={"sign": "+-"}, in_ports=2)
    b.connect("x", 0, "trig", 0)
    b.connect("top", 0, "trig", 1)
    _integrator(b, "x", "u", "trig", reset="rising", init_conds=0.0)
    _hold(b, "x", "held", ts)
    _scope(b, "x", "held")
    r = from_builder(b).run()
    assert r.engine == "compiled"
    n = np.arange(1, int(6.0 / period))
    at = np.round(n * period / 0.01).astype(int)
    np.testing.assert_allclose(_trace(r, "held")[at], period, rtol=0, atol=1e-8)
    np.testing.assert_allclose(_trace(r, "x")[at], period, rtol=0, atol=1e-8)


@pytest.mark.parametrize("dt", [0.01, 0.001])
def test_integrate_and_dump(dt):
    b = DiagramBuilder(sim_time=4.5, sim_dt=dt)
    _sine(b, "u", 2.0)
    b.add_block(
        "WaveGenerator",
        0,
        0,
        name="clock",
        params={"waveform": "Square", "amplitude": 1.0, "frequency": 1.0},
        in_ports=0,
    )
    _integrator(b, "x", "u", "clock", reset="rising", init_conds=0.0)
    _hold(b, "x", "held", 1.0)
    _scope(b, "held")
    r = from_builder(b).run()
    assert r.engine == "compiled"
    edges = np.arange(5.0)
    want = 0.5 * (np.cos(2 * edges[:-1]) - np.cos(2 * edges[1:]))
    held = _trace(r, "held")[np.round((edges[1:] + 0.25) / dt).astype(int)]
    np.testing.assert_allclose(held, want, rtol=0, atol=1e-8)


def test_a_sample_at_the_reset_instant_can_give_the_reset_value():
    """x0 = held/2 reads the sample taken at the reset: x falls to half its value."""
    b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block("Step", 0, 0, name="trig", params={"value": 1.0, "delay": 0.7})
    _hold(b, "x", "held", 0.1)
    b.add_block("Gain", 0, 0, name="half", params={"gain": 0.5})
    b.connect("held", 0, "half", 0)
    _integrator(b, "x", "u", "trig", "half", reset="rising", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run()
    want = _ramp_exact(r.time, [0.7], x0=0.35)
    np.testing.assert_allclose(_trace(r, "x"), want, rtol=0, atol=1e-8)


def test_a_reset_that_moves_another_trigger_sets_it_off():
    """a is a sawtooth; a - 0.5 falls through zero only when a itself jumps."""
    b = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
    _constant(b, "one", 1.0)
    _constant(b, "half", 0.5)
    for name, level in (("ta", "one"), ("tb", "half")):
        b.add_block("Sum", 0, 0, name=name, params={"sign": "+-"}, in_ports=2)
        b.connect(level, 0, name, 1)
    b.add_block("Integrator", 0, 0, name="a", params={"reset": "rising"}, in_ports=2)
    b.add_block("Integrator", 0, 0, name="b", params={"reset": "falling"}, in_ports=2)
    for name, trig in (("a", "ta"), ("b", "tb")):
        b.connect("a", 0, trig, 0)
        b.connect("one", 0, name, 0)
        b.connect(trig, 0, name, 1)
    _scope(b, "b")
    r = from_builder(b).run(t=3.95)
    np.testing.assert_allclose(_events(r, "b"), [1, 2, 3], atol=1e-9)
    off = np.abs(r.time - np.round(r.time)) > 1e-6
    np.testing.assert_allclose(_trace(r, "b")[off], (r.time % 1.0)[off], atol=1e-8)


@pytest.mark.parametrize("method", ADAPTIVE)
@pytest.mark.parametrize("start, slope, ts", [(1.0, 2.0, 0.5), (0.0, 4.0, 0.25), (1.5, 0.5, 0.5)])
def test_an_edge_exactly_on_an_unrelated_sample_instant(method, start, slope, ts):
    """The ramp reaches its threshold where a segment ends, so rounding decides
    on which side the end point lies. No reset may be lost there."""
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", slope)
    _constant(b, "limit", 2.0)
    b.add_block("Sum", 0, 0, name="gap", params={"sign": "+-"}, in_ports=2)
    _integrator(b, "x", "u", trigger="gap", init_conds=start, reset="rising")
    b.connect("x", 0, "gap", 0)
    b.connect("limit", 0, "gap", 1)
    _sine(b, "other", 1.0)
    _hold(b, "other", "held", ts)
    _scope(b, "x", "held")
    result = from_builder(b).run(t=3.3, dt=0.01, method=method)
    period = (2.0 - start) / slope
    resets = period * np.arange(1, int(3.3 / period) + 1)
    np.testing.assert_allclose(_events(result, "x"), resets, atol=1e-7)
    inside = np.abs(result.time[:, None] - resets).min(axis=1) > 1e-6
    exact = start + slope * (result.time - period * np.floor(result.time / period + 1e-9))
    np.testing.assert_allclose(_trace(result, "x")[inside], exact[inside], atol=1e-6)


@pytest.mark.parametrize("method", ADAPTIVE)
@pytest.mark.parametrize("reset, sign", [("rising", 1.0), ("falling", -1.0)])
def test_an_edge_at_every_sample_after_a_crossing_the_other_way(method, reset, sign):
    """The trigger held(t) + 0.05 - t leaves its level halfway through each
    period, which is no edge of this reset, and each new sample brings it back."""
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.02)
    _constant(b, "one", 1.0)
    _constant(b, "offset", 0.05)
    b.add_block("Ramp", 0, 0, name="t", params={"slope": 1.0, "delay": 0.0})
    _hold(b, "t", "held", 0.1)
    b.add_block("Sum", 0, 0, name="sum", params={"sign": "++-"}, in_ports=3)
    for port, src in enumerate(("held", "offset", "t")):
        b.connect(src, 0, "sum", port)
    b.add_block("Gain", 0, 0, name="trig", params={"gain": sign})
    b.connect("sum", 0, "trig", 0)
    _integrator(b, "x", "one", "trig", reset=reset, init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(method=method)
    np.testing.assert_allclose(_events(r, "x")[:9], 0.1 * np.arange(1, 10), atol=1e-9)
    assert _trace(r, "x").max() == pytest.approx(0.1, abs=1e-8)


@pytest.mark.parametrize("method", ["RK45", "LSODA"])
@pytest.mark.parametrize("reset, kind", [("rising", "up"), ("falling", "down")])
@pytest.mark.parametrize("delay", [0.3, 0.7])
def test_x0_that_steps_with_the_trigger_is_read_before_the_step(method, reset, kind, delay):
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block("Step", 0, 0, name="trig", params={"value": 1.0, "delay": delay, "type": kind})
    b.add_block("Step", 0, 0, name="jump", params={"value": 3.0, "delay": delay, "type": "up"})
    _constant(b, "two", 2.0)
    b.add_block("Sum", 0, 0, name="x0", params={"sign": "++"}, in_ports=2)
    b.connect("jump", 0, "x0", 0)
    b.connect("two", 0, "x0", 1)
    _integrator(b, "x", "u", "trig", "x0", reset=reset, init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(method=method)
    np.testing.assert_allclose(_trace(r, "x"), _ramp_exact(r.time, [delay], x0=2.0), atol=1e-8)


def test_resets_that_retrigger_themselves_at_one_instant_raise():
    """x -> -2x - 0.1 maps zero to -0.1, 0.1, -0.3, 0.5, ...: a new edge every time."""
    b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
    _constant(b, "one", 1.0)
    _constant(b, "c", 0.1)
    b.add_block("Gain", 0, 0, name="g", params={"gain": -2.0})
    b.add_block("Sum", 0, 0, name="x0", params={"sign": "+-"}, in_ports=2)
    b.add_block(
        "Integrator",
        0,
        0,
        name="x",
        params={"init_conds": -0.5, "reset": "either", "reset_to": "input"},
        in_ports=3,
    )
    for src, dst, port in (
        ("one", "x", 0),
        ("x", "x", 1),
        ("x0", "x", 2),
        ("x", "g", 0),
        ("g", "x0", 0),
        ("c", "x0", 1),
    ):
        b.connect(src, 0, dst, port)
    _scope(b, "x")
    with pytest.raises(SimulationError, match=r"resets of x set each other off .* t=0\.5 s"):
        from_builder(b).run()


def test_external_trigger_is_not_mistaken_for_accumulation():
    """The sine stays negative after each falling edge, over 200 periods."""
    r = from_builder(_ramp("falling", omega=2 * np.pi * 50)).run(t=4.0, dt=0.001)
    assert r.diagnostics["zero_crossing"]["n_events"] == 200
    period = 0.02
    t = r.time
    phase = (t - 0.01) % period
    off = (t > 0.011) & (phase > 1e-6) & (phase < period - 1e-6)
    np.testing.assert_allclose(_trace(r, "x")[off], phase[off], atol=1e-8)


@pytest.mark.parametrize("reset, edges", [("either", 3), ("rising", 2)])
def test_a_narrow_external_pulse_is_not_accumulation(reset, edges):
    """High from 5 s to 500 s and again from 500.0005 s, in a run of 1000 s."""
    b = DiagramBuilder(sim_time=1000.0, sim_dt=1.0)
    _constant(b, "u", 1.0)
    b.add_block("Sum", 0, 0, name="trig", params={"sign": "+-+"}, in_ports=3)
    for i, delay in enumerate((5.0, 500.0, 500.0005)):
        b.add_block("Step", 0, 0, name=f"s{i}", params={"value": 1.0, "delay": delay})
        b.connect(f"s{i}", 0, "trig", i)
    _integrator(b, "x", "u", "trig", reset=reset, init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run()
    assert r.engine == "compiled"
    assert len(_events(r, "x")) == edges
    assert _trace(r, "x")[-1] == pytest.approx(1000.0 - 500.0005, abs=1e-6)


def test_external_pulses_that_get_closer_are_not_accumulation():
    """Rising edges at 5, 500 and 500.0004 s: two shrinking intervals, no feedback."""
    b = DiagramBuilder(sim_time=1000.0, sim_dt=1.0)
    _constant(b, "u", 1.0)
    b.add_block("Sum", 0, 0, name="trig", params={"sign": "+-+-+"}, in_ports=5)
    for i, delay in enumerate((5.0, 400.0, 500.0, 500.0002, 500.0004)):
        b.add_block("Step", 0, 0, name=f"s{i}", params={"value": 1.0, "delay": delay})
        b.connect(f"s{i}", 0, "trig", i)
    _integrator(b, "x", "u", "trig", reset="rising", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run()
    assert _trace(r, "x")[-1] == pytest.approx(1000.0 - 500.0004, abs=1e-6)


@pytest.mark.parametrize("method, h, e", [("BDF", 1e-3, 0.05), ("LSODA", 1.0, 0.01)])
@pytest.mark.parametrize("factor", [1.1, 2.0, 3.0])
@pytest.mark.parametrize("steps", [200, 500])
def test_a_rebound_below_the_tolerance_is_still_accumulation(method, h, e, factor, steps):
    """The last rebound is smaller than atol, long before the intervals reach 1e-6 of the run."""
    t_zeno = np.sqrt(2 * h / G) * (1 + e) / (1 - e)
    d = from_builder(_ball(e, reset_position=False))
    d.set_param("x", "init_conds", h)
    t = factor * t_zeno
    with pytest.raises(SimulationError, match="state resets of v accumulate near t=") as info:
        d.run(t=t, dt=t / steps, method=method)
    reported = float(str(info.value).split("t=")[1].split()[0])
    assert reported == pytest.approx(t_zeno, rel=1e-2)


def test_event_cap_with_resets_is_an_error_not_a_run_without_resets():
    d = from_builder(_ramp("falling", omega=2 * np.pi * 50))
    d.dsim.engine.zero_crossing_max_events = 20
    with pytest.raises(SimulationError, match="state reset of x needs zero-crossing.*cap of 20"):
        d.run(t=2.0, dt=0.001)


# ---------------------------------------------------------- repeated runs


def test_repeat_run_is_identical_and_a_new_initial_value_is_used():
    d = from_builder(_ramp("falling", init_conds=0.25))
    first = d.run(t=2.5)
    second = d.run(t=2.5)
    assert second.diagnostics["compile_cache_hit"] is True
    np.testing.assert_array_equal(_trace(first, "x"), _trace(second, "x"))

    third = d.run(t=2.5, params={("x", "init_conds"): -4.0})
    want = _ramp_exact(third.time, [1.0], x0=-4.0, start=-4.0)
    off = np.abs(third.time - 1.0) > 1e-6
    np.testing.assert_allclose(_trace(third, "x")[off], want[off], atol=1e-8)


# ------------------------------------------------------------- interpreter


def _grid_ramp(n, dt, trigger, x0, start, lag=False):
    """x[k+1] = x[k] + dt, or x0 when the trigger fell since the last sample."""
    x, level = [start], None
    for k in range(n - 1):
        positive = bool(trigger(k * dt) > 0)
        fell = level is not None and level and not positive
        level = positive
        x.append(x0 if fell else x[-1] + (0.0 if lag and k == 0 else dt))
    return np.array(x)


@pytest.mark.parametrize("method", ["FWD_EULER", "BWD_EULER", "TUSTIN", "RK4", "SOLVE_IVP"])
def test_interpreter_methods(method):
    omega = np.pi / 0.955  # edges at 0.955 and 2.865, off the grid
    d = from_builder(_ramp("falling", x0=-1.0, omega=omega, init_conds=0.5, method=method))
    r = d.run(t=3.5, dt=0.01, solver="interpreter")
    assert r.engine == "interpreter"
    x = _trace(r, "x")
    want = _grid_ramp(len(x), 0.01, lambda t: np.sin(omega * t), -1.0, 0.5, method == "BWD_EULER")
    if method == "TUSTIN":
        want[1:97] -= 0.005  # the first step averages the input with zero
    np.testing.assert_allclose(x, want, atol=1e-9)


def test_interpreter_accepts_a_zero_to_one_step():
    b = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    b.add_block("Step", 0, 0, name="trig", params={"value": 1.0, "delay": 1.505})
    _integrator(b, "x", "u", "trig", reset="rising", init_conds=0.0)
    _scope(b, "x")
    r = from_builder(b).run(solver="interpreter")
    want = np.where(r.time < 1.515, r.time, r.time - 1.52)
    np.testing.assert_allclose(_trace(r, "x"), want, atol=1e-9)


@pytest.mark.parametrize("bad", [{"reset": "sideways"}, {"reset": "rising", "reset_to": "x"}])
@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_unknown_settings_are_errors(bad, solver):
    d = from_builder(_ramp(**{"reset": "rising", **bad}))
    with pytest.raises(SimulationError, match="unknown reset"):
        d.run(solver=solver)


def test_wrong_reset_size_is_an_error_naming_the_block():
    d = from_builder(_ramp("falling", x0=[1.0, 2.0, 3.0], u=[1.0, 1.0], init_conds=[0.0, 0.0]))
    with pytest.raises(SimulationError, match="x.*3 elements for 2 state"):
        d.run(t=2.0)


@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_sampled_integrator(solver):
    """Ts = 0.1: x[n+1] = x[n] + Ts, or init_conds after a falling sample."""
    ts, omega = 0.1, np.pi / 0.95
    d = from_builder(
        _ramp("falling", omega=omega, init_conds=0.3, sampling_time=ts, method="FWD_EULER")
    )
    r = d.run(t=3.5, dt=0.01, solver=solver)
    assert r.engine == solver
    held = _grid_ramp(36, ts, lambda t: np.sin(omega * t), 0.3, 0.3)
    want = held[np.floor(r.time / ts + 1e-6).astype(int)]
    np.testing.assert_allclose(_trace(r, "x"), want, atol=1e-9)


# --------------------------------------------------------- solver selection


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"zero_crossing": False}, "zero-crossing"),
        ({"method": "Euler"}, "Euler"),
        ({"method": "RK4"}, "RK4"),
    ],
)
def test_without_event_location_the_interpreter_resets_on_the_grid(options, reason):
    r = from_builder(_ramp("falling", omega=np.pi / 0.955)).run(t=2.5, **options)
    assert r.engine == "interpreter"
    assert r.fallback_reason.startswith("x (Integrator)") and reason in r.fallback_reason
    x = _trace(r, "x")
    k = int(np.flatnonzero(np.diff(x) < -0.5)[0])
    assert x[k + 1] == 0.0
    assert 0.0 <= r.time[k] - 0.955 <= 0.01


def test_block_opt_out_uses_the_interpreter():
    r = from_builder(_ramp("falling", zero_crossing="off")).run(t=1.5)
    assert r.engine == "interpreter"
    assert "x (Integrator)" in r.fallback_reason


# ----------------------------------------------------------- compatibility


def _user_params(params):
    return {k: v for k, v in params.items() if not k.startswith("_")}


def _old_integrators(path):
    """``{sid: block}`` of the Integrators saved without the reset settings."""
    blocks = json.loads(path.read_text(encoding="utf-8"))["blocks_data"]
    return {
        b["sid"]: b
        for b in blocks
        if b["block_fn"] == "Integrator" and "reset" not in b.get("params", {})
    }


OLD_FILES = [p for p in sorted(EXAMPLES.glob("*.diablos")) if _old_integrators(p)]


def test_there_are_old_files_to_check():
    assert len(OLD_FILES) >= 5


@pytest.mark.parametrize("path", OLD_FILES, ids=lambda p: p.stem)
def test_existing_integrators_keep_their_ports_and_parameters(path, tmp_path):
    old = _old_integrators(path)
    d = load(str(path))
    loaded = {b.sid: b for b in d.dsim.blocks_list if b.block_fn == "Integrator"}
    for sid in old:
        assert loaded[sid].in_ports == 1
        assert loaded[sid].get_port_names()[0] == ["in"]
    again = tmp_path / "again.diablos"
    d.save(str(again))
    saved = _old_integrators(again)
    for sid, block in old.items():
        assert saved[sid]["in_ports"] == 1
        assert set(_user_params(saved[sid]["params"])) == set(_user_params(block["params"]))


def test_integrator_without_the_new_keys_registers_no_event(tmp_path):
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", 2.0)
    b.add_block(
        "Integrator",
        0,
        0,
        name="x",
        params={
            "init_conds": 1.0,
            "method": "SOLVE_IVP",
            "ivp_method": "RK45",
            "_init_start_": True,
            "sampling_time": -1.0,
        },
    )
    b.connect("u", 0, "x", 0)
    _scope(b, "x")
    data = b.to_dict()
    for block in data["blocks_data"]:
        assert "reset" not in block["params"]
    path = tmp_path / "old.diablos"
    path.write_text(json.dumps(data), encoding="utf-8")
    d = load(str(path))
    r = d.run()
    assert r.diagnostics["backend"] == "scipy"
    (x,) = r.signals.values()
    np.testing.assert_allclose(x, 1.0 + 2.0 * r.time, atol=1e-9)
    block = next(blk for blk in d.dsim.blocks_list if blk.block_fn == "Integrator")
    assert "reset" not in block.params
    assert block.params_missing_from_file() == {"reset": "none", "reset_to": "init_conds"}


@pytest.mark.parametrize("x0, ports", [(None, ["in", "reset"]), (2.0, ["in", "reset", "x0"])])
def test_save_and_load_keeps_the_reset_ports(tmp_path, x0, ports):
    d = from_builder(_ramp("falling", x0=x0))
    path = tmp_path / "reset.diablos"
    d.save(str(path))
    again = load(str(path))
    block = next(b for b in again.dsim.blocks_list if b.name == "x")
    assert block.get_port_names()[0] == ports
    assert len(block.in_coords) == len(ports)
    wires = {(ln.srcblock, ln.dstport) for ln in again.dsim.line_list if ln.dstblock == "x"}
    assert wires == set(zip(["u", "trig", "x0"], range(len(ports))))
    np.testing.assert_array_equal(_trace(d.run(t=2.5), "x"), _trace(again.run(t=2.5), "x"))


def test_editing_the_reset_of_a_block_from_an_old_file_adds_the_ports():
    b = DiagramBuilder()
    _constant(b, "u", 1.0)
    b.add_block("Integrator", 0, 0, name="x", params={})
    b.connect("u", 0, "x", 0)
    d = from_builder(b)
    block = next(blk for blk in d.dsim.blocks_list if blk.name == "x")
    del block.params["reset"], block.params["reset_to"]
    block.update_params({"reset": "rising", "not_a_parameter": 1})
    assert block.params["reset"] == "rising" and "not_a_parameter" not in block.params
    assert block.in_ports == 2
    block.update_params({"reset_to": "input"})
    assert block.in_ports == 3
    block.update_params({"reset": "none"})
    assert block.in_ports == 1


def _old_file(tmp_path, builder):
    """Load ``builder``'s diagram from a file without the reset settings."""
    path = tmp_path / "old.diablos"
    from_builder(builder).save(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    for block in data["blocks_data"]:
        for key in ("reset", "reset_to"):
            block["params"].pop(key, None)
    path.write_text(json.dumps(data), encoding="utf-8")
    return load(str(path))


def test_a_reset_added_to_a_block_from_an_old_file_is_saved(tmp_path):
    b = DiagramBuilder(sim_time=2.5, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _sine(b, "trig", np.pi)
    _constant(b, "x0", -2.0)
    b.add_block("Integrator", 0, 0, name="x", params={"init_conds": 0.0})
    b.connect("u", 0, "x", 0)
    _scope(b, "x")
    d = _old_file(tmp_path, b)
    block = next(blk for blk in d.dsim.blocks_list if blk.name == "x")
    assert "reset" not in block.params
    block.update_params({"reset": "falling"})
    block.update_params({"reset_to": "input"})
    for port, src in enumerate(("trig", "x0"), start=1):
        source = next(blk for blk in d.dsim.blocks_list if blk.name == src)
        d.dsim.model.add_line((src, 0, source.out_coords[0]), ("x", port, block.in_coords[port]))
    first = d.run()
    again_path = tmp_path / "again.diablos"
    d.save(str(again_path))
    again = load(str(again_path))
    assert again.params("x")["reset"] == "falling" and again.params("x")["reset_to"] == "input"
    np.testing.assert_array_equal(_trace(again.run(), "x"), _trace(first, "x"))
    assert _trace(first, "x")[-1] == pytest.approx(-0.5, abs=1e-8)
    clone = d.dsim.clone_for_analysis()
    assert next(blk for blk in clone.blocks_list if blk.name == "x").in_ports == 3


CHANGES = [("reset", "none"), ("reset_to", "init_conds")]


@pytest.mark.parametrize("change", CHANGES)
def test_a_file_saved_after_a_reset_was_turned_off_runs_the_same(tmp_path, change):
    d = from_builder(_ramp("falling", x0=-1.0))
    d.set_param("x", *change)
    first = d.run()
    path = tmp_path / "stale.diablos"
    d.save(str(path))
    again = load(str(path))
    assert {ln.dstport for ln in again.dsim.line_list if ln.dstblock == "x"} == {0, 1, 2}
    for solver in ("compiled", "interpreter"):
        r = again.run(solver=solver)
        assert r.engine == solver
        reference = first if solver == "compiled" else d.run(solver=solver)
        np.testing.assert_array_equal(_trace(r, "x"), _trace(reference, "x"))
    # Turning the reset on again uses the same wires.
    again.set_param("x", change[0], "falling" if change[0] == "reset" else "input")
    expected = from_builder(_ramp("falling", x0=-1.0)).run()
    np.testing.assert_array_equal(_trace(again.run(), "x"), _trace(expected, "x"))


def _reset_in_a_subsystem(**extra):
    """``Subsystem1`` holds x' = u, reset by the falling edge of ``trig``."""
    d = from_builder(_ramp("falling", **extra))
    dsim = d.dsim
    inner = [blk for blk in dsim.blocks_list if blk.name == "x"]
    dsim.create_subsystem_from_selection(inner)
    name = next(blk.name for blk in dsim.blocks_list if blk.block_fn == "Subsystem")
    return d, name


@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_a_reset_turned_off_inside_a_subsystem_survives_the_file(tmp_path, solver):
    d, name = _reset_in_a_subsystem()
    d.set_param(f"{name}/x", "reset", "none")
    first = d.run(solver=solver)
    assert first.engine == solver
    path = tmp_path / "nested.diablos"
    d.save(str(path))
    again = load(str(path))
    r = again.run(solver=solver)
    np.testing.assert_array_equal(_trace(r, "x"), _trace(first, "x"))
    assert _trace(r, "x")[-1] == pytest.approx(4.0, abs=0.011)
    dsim = again.dsim
    dsim.enter_subsystem(next(blk for blk in dsim.blocks_list if blk.name == name))
    dsim.model.update_lines()


@pytest.mark.parametrize("kind", ["PID", "Sum", "Integrator"])
def test_a_wire_on_a_port_that_never_existed_is_refused(tmp_path, kind):
    """The builder gives these blocks fewer ports than the wires need."""
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    params, port = {"Sum": ({"sign": "++"}, 2)}.get(kind, ({}, 1))
    b.add_block(kind, 0, 0, name="blk", params=params)
    for i in range(port + 1):
        b.connect("u", 0, "blk", i)
    _scope(b, "blk")
    message = f"the wire u:0 -> blk:{port} uses input port {port} of blk"
    with pytest.raises(ValueError, match=message):
        from_builder(b)

    from diablos.core import cli

    path = tmp_path / "bad.diablos"
    path.write_text(json.dumps(b.to_dict()), encoding="utf-8")
    with pytest.raises(SimulationError, match="uses input port"):
        load(str(path))
    assert cli.main(["run", str(path), "--out", str(tmp_path / "out.csv")]) != 0
    assert not (tmp_path / "out.csv").exists()


def test_a_subclass_keeps_the_ports_it_declares():
    from diablos.blocks.integrator import IntegratorBlock

    class Own(IntegratorBlock):
        @property
        def inputs(self):
            return super().inputs + [{"name": "rst", "type": "any"}]

    assert [p["name"] for p in Own().get_inputs({"reset": "none"})] == ["in", "rst"]
    names = [p["name"] for p in IntegratorBlock().get_inputs({"reset": "rising"})]
    assert names == ["in", "reset"]


@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_a_variable_named_like_an_option_does_not_change_the_setting(solver):
    d = from_builder(_ramp("falling", init_conds="falling"))
    for name in ("none", "input", "init_conds", "falling"):
        d.set_variable(name, 2.0)
    r = d.run(t=1.5, solver=solver)
    assert r.engine == solver
    assert _trace(r, "x")[0] == 2.0  # init_conds is an expression and does use the variable
    # The interpreter resets a sample late: sin(pi) is still 1e-16 above zero at t = 1.
    assert _trace(r, "x")[-1] == pytest.approx(2.5, abs=0.021)

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _integrator(b, "x", "u", init_conds=0.0)
    _scope(b, "x")
    d = from_builder(b)
    d.set_variable("none", 2.0)
    assert _trace(d.run(solver=solver), "x")[-1] == pytest.approx(1.0, abs=1e-9)


def test_a_mask_parameter_named_like_an_option_does_not_change_the_setting():
    from diablos.core.masks import resolve_params_in_scope
    from diablos.core.workspace import option_keys

    dsim = from_builder(_ramp("falling", x0=1.0)).dsim
    block = next(blk for blk in dsim.blocks_list if blk.name == "x")
    scope = {"input": 3.0, "falling": 4.0, "k": 5.0}
    block.params["init_conds"] = "k"
    keep = option_keys(block, scope)
    assert set(keep) == {"reset", "reset_to"}
    resolved = resolve_params_in_scope(block.params, scope, keep=keep)
    assert (resolved["reset"], resolved["reset_to"]) == ("falling", "input")
    assert resolved["init_conds"] == 5.0


@pytest.mark.parametrize("solver", ["compiled", "interpreter"])
def test_a_masked_reset_runs_with_a_parameter_named_like_an_option(solver):
    from diablos.core.masks import set_mask

    d, name = _reset_in_a_subsystem(init_conds="falling")
    subsystem = next(blk for blk in d.dsim.blocks_list if blk.name == name)
    mask = {
        "name": "Ramp",
        "category": "User Library",
        "parameters": [{"name": "falling", "type": "float", "default": 2.0, "doc": ""}],
    }
    set_mask(subsystem, mask)
    r = d.run(t=1.5, solver=solver)
    assert r.engine == solver
    assert _trace(r, "x")[0] == 2.0
    # The interpreter resets a sample late: sin(pi) is still 1e-16 above zero at t = 1.
    assert _trace(r, "x")[-1] == pytest.approx(2.5, abs=0.021)
    # What the engine itself resolves on the block, before flattening.
    inner = next(blk for blk in subsystem.sub_blocks if blk.name == "x")
    assert inner.exec_params["reset"] == "falling"
    assert inner.exec_params["init_conds"] == 2.0


def _relay(b, src, upper, lower):
    """``src`` -> Hysteresis h -> Integrator z, so z is the time h spent high."""
    b.add_block(
        "Hysteresis",
        0,
        0,
        name="h",
        params={"upper": upper, "lower": lower, "high": 1.0, "low": 0.0},
    )
    b.connect(src, 0, "h", 0)
    _integrator(b, "z", "h", init_conds=0.0)


def _sawtooth():
    """x' = 1, reset to zero when it reaches 1."""
    b = DiagramBuilder(sim_time=4.5, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _constant(b, "level", -1.0)
    b.add_block("Sum", 0, 0, name="excess", params={"sign": "++"})
    _integrator(b, "x", "u", "excess", reset="rising", init_conds=0.0)
    b.connect("x", 0, "excess", 0)
    b.connect("level", 0, "excess", 1)
    return b


@pytest.mark.parametrize(
    "upper, lower, high_time",
    [
        (0.8, 0.0, 0.8),  # reset exactly onto the lower threshold
        (0.8, 0.2, 0.8),  # reset past it
        (0.8, -0.5, 3.7),  # no threshold is passed at the reset
        (1.0, 0.0, 0.0),  # both thresholds at the reset instant
        (1.0, -0.5, 3.5),  # upper threshold reached at the reset instant
    ],
)
@pytest.mark.parametrize("method", ADAPTIVE)
def test_a_relay_follows_the_jump_of_a_reset(method, upper, lower, high_time):
    b = _sawtooth()
    _relay(b, "x", upper, lower)
    _scope(b, "x", "h", "z")
    r = from_builder(b).run(method=method)
    assert r.engine == "compiled"
    assert _trace(r, "z")[-1] == pytest.approx(high_time, abs=1e-7)
    # The recorded relay output is that of a relay fed with the recorded input.
    # The first sample after a reset is at 0.01, just above the value reset to.
    # A sample on the upper threshold is on either side of the located instant.
    x = _trace(r, "x")
    level, expected = 0.0, []
    for value in x:
        level = 1.0 if value >= upper - 1e-9 else 0.0 if value <= lower + 0.011 else level
        expected.append(level)
    away = np.abs(x - upper) > 1e-6
    np.testing.assert_array_equal(_trace(r, "h")[away], np.array(expected)[away])
    interpreted = from_builder(b).run(solver="interpreter")
    assert _trace(interpreted, "z")[-1] == pytest.approx(high_time, abs=0.1)


def test_a_relay_on_the_velocity_of_the_ball():
    """The impact takes the velocity from below -1 to above 1 at once."""
    b = _ball(0.8)
    _relay(b, "v", 1.0, -1.0)
    _scope(b, "z")
    r = from_builder(b).run(t=1.1)
    t1 = np.sqrt(2.0 / G)
    assert _trace(r, "z")[-1] == pytest.approx((0.8 * G * t1 + 1.0) / G, abs=1e-8)


def test_a_relay_that_a_reset_flips_can_set_off_another_reset():
    b = _sawtooth()
    _relay(b, "x", 0.8, 0.0)
    _constant(b, "one", 1.0)
    _integrator(b, "w", "one", "h", reset="falling", init_conds=0.0)
    _scope(b, "z", "w")
    r = from_builder(b).run()
    assert r.engine == "compiled"
    assert _trace(r, "z")[-1] == pytest.approx(0.8, abs=1e-8)
    assert _trace(r, "w")[-1] == pytest.approx(0.5, abs=1e-8)


# --------------------------------------------------------------- refusals


@pytest.mark.parametrize("sampled", [False, True])
def test_linearization_refuses(sampled):
    d = from_builder(_ramp("falling", sampling_time=0.1 if sampled else -1.0))
    with pytest.raises(ValueError, match=r"x \(Integrator\).*state reset"):
        d.linearize(sampled=sampled)


def test_operating_point_refuses():
    with pytest.raises(ValueError, match=r"x \(Integrator\).*state reset"):
        from_builder(_ramp("falling")).find_operating_point()


def test_block_algebra_refuses():
    from diablos.core.analysis.block_algebra import AlgebraError, transfer_function

    dsim = from_builder(_ramp("falling")).dsim
    with pytest.raises(AlgebraError, match='Integrator "x".*state reset'):
        transfer_function(dsim.blocks_list, dsim.line_list, "u", ("x", 0))


def test_symbolic_extraction_refuses():
    pytest.importorskip("sympy")
    dsim = from_builder(_ramp("falling")).dsim
    with pytest.raises(ValueError, match=r"x \(Integrator\).*state reset"):
        dsim.extract_transfer_function("u", "x")
    with pytest.raises(ValueError, match=r"x \(Integrator\).*state reset"):
        dsim.get_symbolic_equations()


def test_python_export_refuses():
    from diablos.core.export.python_codegen import CodegenUnsupportedError, generate_python_script

    dsim = from_builder(_ramp("falling")).dsim
    with pytest.raises(CodegenUnsupportedError, match=r"x \(Integrator\).*state reset"):
        generate_python_script(dsim.blocks_list, dsim.line_list)


def test_python_export_ignores_a_variable_named_like_an_option():
    from diablos.core.export.python_codegen import generate_python_script

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    _constant(b, "u", 1.0)
    _integrator(b, "x", "u", init_conds="none")
    _scope(b, "x")
    d = from_builder(b)
    d.set_variable("none", 2.0)
    script = generate_python_script(
        d.dsim.blocks_list, d.dsim.line_list, workspace=d.dsim.workspace
    )
    assert "2.0" in script  # init_conds is an expression and does use the variable


def test_the_optimizer_does_not_score_a_run_that_was_rejected(monkeypatch):
    from diablos.core.engine.optimization_engine import OptimizationEngine

    dsim = from_builder(_ball(0.5)).dsim
    dsim.sim_time, dsim.sim_dt, dsim.execution_time = 2.0, 0.01, 2.0
    engine = OptimizationEngine(dsim=dsim)
    monkeypatch.setattr(engine, "compute_cost", lambda: 0.0)
    objective = engine.create_objective([], {"verbose": False})
    assert objective(np.zeros(0)) == 1e10
    assert dsim.engine.compiled_run_rejected
    dsim.sim_time = dsim.execution_time = 1.0  # ends before the impacts accumulate
    assert objective(np.zeros(0)) == 0.0


# ---------------------------------------------------------------- example


def test_bouncing_ball_example():
    d = load(str(EXAMPLES / "bouncing_ball.diablos"))
    r = d.run()
    assert r.engine == "compiled"
    np.testing.assert_allclose(_events(r, "velocity")[:7], _impacts(0.8, 7), rtol=0, atol=1e-9)
    traces = {k: np.asarray(v).reshape(len(r.time), -1) for k, v in r.signals.items()}
    assert min(v.min() for k, v in traces.items() if "position" in k) > -1e-9
