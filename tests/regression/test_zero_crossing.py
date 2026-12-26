"""Zero-crossing (event) detection on the compiled fast-solver path.

The compiled path folds a diagram into one ODE right-hand side; a discontinuous
block makes that RHS piecewise, and without event detection an adaptive step
straddling the switching instant only ever locates it to step accuracy.  These
tests pin the four properties that buys us:

1. Switching instants land on their analytic time (relay feedback, saturation
   limits, a step edge) rather than somewhere inside a step.
2. The located instants -- and the trajectory through them -- do not depend on
   the output step size, which is the visible symptom of a smeared switch.
3. A chattering relay terminates: the guard gives up, says so, and finishes with
   a fixed step instead of grinding the adaptive step toward machine epsilon.
4. With the setting off, the compiled path is byte-identical to the plain
   single-shot ``solve_ivp`` call it has always made -- including for every
   example diagram that registers no events at all.

See ``src/diablos/core/engine/zero_crossing.py`` and ``docs/FAST_SOLVER.md``.
"""

import gc
import time
from pathlib import Path

import numpy as np
import pytest

from diablos.core.api import from_builder
from diablos.core.block_loader import load_blocks
from diablos.core.diagram_builder import DiagramBuilder


pytestmark = pytest.mark.regression

EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"


@pytest.fixture(autouse=True)
def _collect_dsims():
    """Reclaim each test's DSim while Qt is idle.

    Every test here builds one or more DSim objects, each of which owns
    pyqtgraph-backed plotting state.  Left to CPython's own timing, that state
    is freed at whatever arbitrary point a later allocation triggers a
    collection -- and a pyqtgraph item deleted from under a widget that is
    mid-construction segfaults the interpreter, so a module that leaks a few
    dozen of them shows up as a crash somewhere else entirely.  Collecting on
    the way out of each test keeps the deletions here, where nothing is being
    built.
    """
    yield
    gc.collect()


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
_PARAM_DEFAULTS = {}


def _defaults(block_name):
    """Declared defaults for a block, so builder diagrams are fully populated.

    DiagramBuilder writes only the params it is handed, but the engine's
    interpreted initialization step reads a block's full parameter set (an
    Integrator wants ``method``, say).  Pull the defaults from the block class
    itself rather than restating them here.
    """
    if not _PARAM_DEFAULTS:
        for cls in load_blocks():
            try:
                block = cls()
                _PARAM_DEFAULTS[block.block_name] = {
                    name: meta["default"]
                    for name, meta in (block.params or {}).items()
                    if isinstance(meta, dict) and "default" in meta
                }
            except Exception:  # noqa: BLE001 - not every block is bare-constructible
                continue
    return dict(_PARAM_DEFAULTS.get(block_name, {}))


def _add(builder, block_type, name, params=None, **kwargs):
    merged = _defaults(block_type)
    merged.update(params or {})
    x = 60 + 120 * len(builder.blocks)
    return builder.add_block(block_type, x, 100, name=name, params=merged, **kwargs)


def _run(builder, tmp_path, sim_time, sim_dt, zero_crossing=True, max_events=None):
    """Save the built diagram, load it and run it through the compiled path."""
    from diablos.core.lib import DSim
    from diablos.core.workspace import WorkspaceManager

    path = tmp_path / "diagram.diablos"
    builder.save(str(path))

    WorkspaceManager._instance = None
    dsim = DSim()
    data = dsim.file_service.load(filepath=str(path))
    assert data is not None
    dsim.file_service.apply_loaded_data(data)
    dsim.use_fast_solver = True
    dsim.zero_crossing = zero_crossing
    dsim.engine.update_sim_params(sim_time, sim_dt, zero_crossing=zero_crossing)
    if max_events is not None:
        dsim.engine.zero_crossing_max_events = max_events

    ok, err = dsim.run_tuning_simulation(sim_time, sim_dt)
    assert ok, "compiled run failed: {}".format(err)
    diagnostics = dsim.engine.get_solver_diagnostics()
    assert diagnostics.get("backend") in ("scipy", "scipy+events"), (
        "expected the compiled adaptive path, got backend={!r}".format(diagnostics.get("backend"))
    )
    return dsim, diagnostics


def _event_times(diagnostics):
    info = diagnostics.get("zero_crossing") or {}
    return [t for t, _labels in info.get("first_events", [])]


def _scope_trace(dsim):
    """The (n_samples,) trace captured by the diagram's single Scope."""
    for block in dsim.engine.active_blocks_list:
        if block.block_fn != "Scope":
            continue
        params = getattr(block, "exec_params", block.params)
        vector = params.get("vector")
        if vector is None:
            continue
        return np.asarray(vector, dtype=float).reshape(-1, params.get("vec_dim", 1)).ravel()
    raise AssertionError("no Scope captured a signal")


def _relay_loop(sim_dt, half_width=0.25):
    """Relay feedback: Integrator -> Hysteresis -> Gain(-1) -> back to Integrator.

    ``dy/dt = -relay(y)`` with a relay of +-1 and thresholds +-``half_width``.
    Starting at y = 0 latched low (the relay outputs -1 between thresholds), y
    rises at unit rate to +h, the relay flips, y falls at unit rate to -h, and
    so on: switching at t = h, 3h, 5h, ... exactly, forever.

    A *bare* sign relay has no such analytic schedule -- it reaches the
    switching surface and then slides, switching infinitely fast -- which is
    why the relay-feedback fixture has hysteresis (and why the sliding case is
    the chattering-guard test instead).
    """
    builder = DiagramBuilder(sim_time=2.0, sim_dt=sim_dt)
    _add(builder, "Integrator", "plant", params={"init_conds": 0.0})
    _add(
        builder,
        "Hysteresis",
        "relay",
        params={"upper": half_width, "lower": -half_width, "high": 1.0, "low": -1.0},
    )
    _add(builder, "Gain", "invert", params={"gain": -1.0})
    _add(builder, "Scope", "scope", params={"labels": "y"})
    builder.connect("plant", 0, "relay", 0)
    builder.connect("relay", 0, "invert", 0)
    builder.connect("invert", 0, "plant", 0)
    builder.connect("plant", 0, "scope", 0)
    return builder


# --------------------------------------------------------------------------- #
# (a) Relay feedback: switching times are exact and step-size independent
# --------------------------------------------------------------------------- #
class TestRelayFeedback:
    HALF_WIDTH = 0.25
    # Switching at h, 3h, 5h, ... while t <= 2.0.
    EXPECTED = [0.25, 0.75, 1.25, 1.75]

    def test_switching_times_are_analytic(self, qapp, tmp_path):
        _dsim, diagnostics = _run(_relay_loop(0.01), tmp_path, 2.0, 0.01)

        info = diagnostics["zero_crossing"]
        assert info["enabled"] and not info["guard_tripped"]
        assert info["n_events"] == len(self.EXPECTED)
        located = _event_times(diagnostics)
        assert located == pytest.approx(self.EXPECTED, abs=1e-6)

    def test_switching_times_do_not_depend_on_the_step(self, qapp, tmp_path):
        """The whole point: the located instant is a property of the system.

        Two unrelated output steps (and one of them not a divisor of any
        switching time) must give the same switching schedule and the same
        trajectory.  Without events the switch lands wherever the adaptive step
        happened to fall and the answers drift apart.
        """
        coarse_times = _event_times(_run(_relay_loop(0.05), tmp_path, 2.0, 0.05)[1])
        fine_times = _event_times(_run(_relay_loop(0.004), tmp_path, 2.0, 0.004)[1])

        assert coarse_times == pytest.approx(self.EXPECTED, abs=1e-6)
        assert fine_times == pytest.approx(self.EXPECTED, abs=1e-6)
        assert coarse_times == pytest.approx(fine_times, abs=1e-9)

    def test_trajectory_matches_the_analytic_triangle_wave(self, qapp, tmp_path):
        dsim, _diagnostics = _run(_relay_loop(0.01), tmp_path, 2.0, 0.01)
        t = np.asarray(dsim.engine.timeline, dtype=float)
        y = _scope_trace(dsim)

        # Unit-rate triangle wave: up from 0 to +h, then down to -h, period 4h.
        h = self.HALF_WIDTH
        phase = np.mod(t + h, 4 * h)  # 0 at the bottom of the rising edge
        expected = np.where(phase <= 2 * h, phase - h, 3 * h - phase)
        assert np.max(np.abs(y - expected)) < 1e-6


# --------------------------------------------------------------------------- #
# (b) Saturation: entering and leaving a limit
# --------------------------------------------------------------------------- #
class TestSaturation:
    def test_entering_and_leaving_the_upper_limit(self, qapp, tmp_path):
        """sin(t) clipped at 0.5 enters the limit at pi/6 and leaves at 5pi/6."""
        builder = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 1.0})
        _add(builder, "Saturation", "sat", params={"min": -0.5, "max": 0.5})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "sat", 0)
        builder.connect("sat", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        dsim, diagnostics = _run(builder, tmp_path, 3.0, 0.01)

        assert _event_times(diagnostics) == pytest.approx([np.pi / 6, 5 * np.pi / 6], abs=1e-6)

        # Integral of the clipped sine: sin until pi/6, flat 0.5 to 5pi/6, sin after.
        t = np.asarray(dsim.engine.timeline, dtype=float)
        t1, t2 = np.pi / 6, 5 * np.pi / 6
        y1 = 1 - np.cos(t1)
        y2 = y1 + 0.5 * (t2 - t1)
        expected = np.where(
            t <= t1,
            1 - np.cos(t),
            np.where(t <= t2, y1 + 0.5 * (t - t1), y2 + (np.cos(t2) - np.cos(t))),
        )
        assert np.max(np.abs(_scope_trace(dsim) - expected)) < 1e-6

    def test_an_infinite_limit_contributes_no_event(self, qapp, tmp_path):
        """A limit that can never be reached is not a discontinuity."""
        builder = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 1.0})
        _add(builder, "Saturation", "sat", params={"min": -np.inf, "max": np.inf})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "sat", 0)
        builder.connect("sat", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        _dsim, diagnostics = _run(builder, tmp_path, 1.0, 0.01)
        assert diagnostics["backend"] == "scipy"  # no events registered at all
        assert not diagnostics["zero_crossing"]["enabled"]


# --------------------------------------------------------------------------- #
# (c) Hysteresis: the relay loop closes, and it compiles only with events
# --------------------------------------------------------------------------- #
class TestHysteresis:
    def test_latch_direction_alternates(self, qapp, tmp_path):
        """A sine through a relay: rise through `upper`, fall through `lower`.

        sin(2t) reaches +0.5 at t = pi/12 and comes back down through -0.5 at
        7pi/12; the relay's guard switches which threshold it watches at each
        flip, so the located instants alternate between the two.
        """
        builder = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 2.0})
        _add(
            builder,
            "Hysteresis",
            "relay",
            params={"upper": 0.5, "lower": -0.5, "high": 1.0, "low": 0.0},
        )
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "relay", 0)
        builder.connect("relay", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        dsim, diagnostics = _run(builder, tmp_path, 4.0, 0.01)

        expected = [np.pi / 12, 7 * np.pi / 12, 13 * np.pi / 12]
        assert _event_times(diagnostics) == pytest.approx(expected, abs=1e-6)

        # The relay output is 1 between the first and second switch and between
        # the third and the end, 0 otherwise; the integrator accumulates that.
        on_time = (expected[1] - expected[0]) + (4.0 - expected[2])
        assert _scope_trace(dsim)[-1] == pytest.approx(on_time, abs=1e-6)

    def test_relay_output_is_replayed_not_frozen(self, qapp, tmp_path):
        """A Scope wired straight to the relay sees every switch.

        The event solve freezes the latch and flips it only at located roots;
        the post-solve replay used to inherit that frozen holder and emitted
        one constant mode for every sample. The replay must re-derive the
        mode along the trajectory: high on [pi/12, 7pi/12] and from 13pi/12
        on, low elsewhere.
        """
        builder = DiagramBuilder(sim_time=4.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 2.0})
        _add(
            builder,
            "Hysteresis",
            "relay",
            params={"upper": 0.5, "lower": -0.5, "high": 1.0, "low": 0.0},
        )
        _add(builder, "Scope", "scope", params={"labels": "relay"})
        # A state so the run takes the event-driven solve, not the algebraic one.
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "acc_scope", params={"labels": "acc"})
        builder.connect("src", 0, "relay", 0)
        builder.connect("relay", 0, "scope", 0)
        builder.connect("relay", 0, "acc", 0)
        builder.connect("acc", 0, "acc_scope", 0)

        dsim, diagnostics = _run(builder, tmp_path, 4.0, 0.01)
        assert diagnostics.get("backend") == "scipy+events"
        assert len(_event_times(diagnostics)) == 3

        trace = None
        for block in dsim.engine.active_blocks_list:
            params = getattr(block, "exec_params", block.params)
            if block.block_fn == "Scope" and params.get("labels") == "relay":
                trace = np.asarray(params["vector"], dtype=float).ravel()
        assert trace is not None
        t = np.arange(trace.size) * 0.01
        switches = [np.pi / 12, 7 * np.pi / 12, 13 * np.pi / 12]
        expected = ((t > switches[0]) & (t < switches[1])) | (t > switches[2])
        # Away from the located instants the replayed relay matches exactly.
        clear = np.all(np.abs(t[:, None] - np.asarray(switches)[None, :]) > 0.011, axis=1)
        assert set(np.unique(trace)) == {0.0, 1.0}
        np.testing.assert_array_equal(trace[clear], expected[clear].astype(float))

    def test_hysteresis_is_interpreter_only_without_events(self, qapp):
        """Its latch cannot be a pure function of (t, y) without located events.

        With detection off the compiler must refuse the block so the diagram
        falls back to the interpreter, rather than compiling a relay whose
        latch the solver's out-of-order probing would corrupt.
        """
        from diablos.core.lib import DSim

        engine = DSim().engine

        class _Block:
            block_fn = "Hysteresis"
            name = "relay"
            params = {}

        engine.update_sim_params(1.0, 0.01, zero_crossing=True)
        assert engine.check_compilability([_Block()]) is True

        engine.update_sim_params(1.0, 0.01, zero_crossing=False)
        assert engine.check_compilability([_Block()]) is False


# --------------------------------------------------------------------------- #
# (d) A step edge lands exactly on its own time
# --------------------------------------------------------------------------- #
class TestRelayInputJumps:
    """Another block's event can carry a relay over its threshold in one jump.
    The relay itself then has no crossing to locate and has to be settled."""

    RELAY = {"upper": 0.5, "lower": -0.5, "high": 1.0, "low": -1.0}

    def test_relay_behind_a_step(self, qapp, tmp_path):
        """y falls at 1/s until the step at 0.33, then rises at 1/s."""
        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        step = _add(b, "Step", "step", {"value": 1.0, "delay": 0.33, "type": "up"})
        relay = _add(b, "Hysteresis", "relay", self.RELAY)
        x = _add(b, "Integrator", "x", {"init_conds": 0.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(step, relay), (relay, x), (x, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 1.0, 0.05)
        assert dsim.engine.last_solver_diagnostics["backend"] == "scipy+events"
        t = np.asarray(dsim.engine.timeline)
        np.testing.assert_allclose(_scope_trace(dsim), np.abs(t - 0.33) - 0.33, atol=1e-8)

    def test_relay_behind_a_relay(self, qapp, tmp_path):
        """The second relay follows the first, at t0 and at both switches."""
        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        sine = _add(
            b, "Sine", "sine", {"amplitude": 2.0, "omega": 2.0 * np.pi, "init_angle": np.pi / 2}
        )
        first = _add(b, "Hysteresis", "first", self.RELAY)
        second = _add(b, "Hysteresis", "second", dict(self.RELAY, high=3.0, low=-3.0))
        x = _add(b, "Integrator", "x", {"init_conds": 0.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(sine, first), (first, second), (second, x), (x, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 1.0, 0.05)
        t = np.asarray(dsim.engine.timeline)
        # 2 cos(2 pi t) falls through -0.5 at t1 and rises through 0.5 at t2.
        t1 = np.arccos(-0.25) / (2.0 * np.pi)
        t2 = 1.0 - np.arccos(0.25) / (2.0 * np.pi)
        expected = 3.0 * np.interp(
            t, [0.0, t1, t2, 1.0], [0.0, t1, 2 * t1 - t2, 2 * t1 - 2 * t2 + 1]
        )
        np.testing.assert_allclose(_scope_trace(dsim), expected, atol=1e-7)

    def test_second_run_starts_from_the_same_mode(self, qapp, tmp_path):
        """The RateLimiter starts at its input, the relay output at t0. A second
        run reuses the compiled diagram, which held the relay's last mode. The
        input starts between the thresholds, where it cannot set the mode."""
        b = DiagramBuilder(sim_time=0.5, sim_dt=0.05)
        sine = _add(b, "Sine", "sine", {"amplitude": 2.0, "omega": 2.0 * np.pi, "init_angle": 0.0})
        relay = _add(b, "Hysteresis", "relay", self.RELAY)
        limiter = _add(b, "RateLimiter", "limiter", {"rising_slew": 1.0, "falling_slew": -1.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(sine, relay), (relay, limiter), (limiter, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 0.5, 0.05)
        first = np.array(_scope_trace(dsim))
        assert first[0] == -1.0 and first[-1] > -1.0
        ok, err = dsim.run_tuning_simulation(0.5, 0.05)
        assert ok, err
        np.testing.assert_array_equal(_scope_trace(dsim), first)

    def test_a_relay_trace_survives_a_linearization(self, qapp, tmp_path):
        """It compiles the diagram anew; the next run reuses the first compile."""
        from diablos.core.analysis.linearizer import Linearizer

        b = DiagramBuilder(sim_time=3.0, sim_dt=0.05)
        band = {"upper": 0.25, "lower": -0.25, "high": 1.0, "low": -1.0}
        relay = _add(b, "Hysteresis", "relay", band)
        x = _add(b, "Integrator", "x", {"init_conds": 0.0})
        minus = _add(b, "Gain", "minus", {"gain": -1.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(relay, x), (x, minus), (minus, relay), (relay, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 3.0, 0.05)
        first = np.array(_scope_trace(dsim))
        assert np.count_nonzero(np.diff(first)) >= 5
        Linearizer(dsim).find_operating_point()
        hits = dsim.engine.compile_cache_hits
        ok, err = dsim.run_tuning_simulation(3.0, 0.05)
        assert ok, err
        assert dsim.engine.compile_cache_hits == hits + 1
        np.testing.assert_array_equal(_scope_trace(dsim), first)

    def test_a_relay_without_a_band_that_starts_at_its_threshold(self, qapp, tmp_path):
        """x = t rises from the threshold 0, so the output is high from the start."""
        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        one = _add(b, "Constant", "one", {"value": 1.0})
        x = _add(b, "Integrator", "x", {"init_conds": 0.0})
        no_band = {"upper": 0.0, "lower": 0.0, "high": 1.0, "low": -1.0}
        relay = _add(b, "Hysteresis", "relay", no_band)
        y = _add(b, "Integrator", "y", {"init_conds": 0.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(one, x), (x, relay), (relay, y), (y, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 1.0, 0.05)
        np.testing.assert_allclose(_scope_trace(dsim), dsim.engine.timeline, atol=1e-8)

    @pytest.mark.parametrize("start", [-1.0, 1.0])
    def test_a_relay_without_a_band_slides(self, qapp, tmp_path, start):
        """z' = -sign(z) reaches 0 at t = 1 and stays; the relay chatters there."""
        b = DiagramBuilder(sim_time=3.0, sim_dt=0.05)
        no_band = {"upper": 0.0, "lower": 0.0, "high": 1.0, "low": -1.0}
        relay = _add(b, "Hysteresis", "relay", no_band)
        gain = _add(b, "Gain", "gain", {"gain": -1.0})
        z = _add(b, "Integrator", "z", {"init_conds": start})
        scope = _add(b, "Scope", "scope", {"labels": "z"}, in_ports=1, out_ports=0)
        for src, dst in [(relay, gain), (gain, z), (z, relay), (z, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, diagnostics = _run(b, tmp_path, 3.0, 0.05)
        exact = start * np.maximum(1.0 - np.asarray(dsim.engine.timeline), 0.0)
        np.testing.assert_allclose(_scope_trace(dsim), exact, atol=1e-8)
        assert "chattering" in diagnostics["zero_crossing"]["guard_reason"]

    @pytest.mark.parametrize(
        "feedback, contradictory", [(-0.5, True), (-0.05, False), (0.5, False)]
    )
    def test_a_relay_that_contradicts_itself_is_reported(
        self, qapp, tmp_path, caplog, feedback, contradictory
    ):
        """u = feedback * h with a band of +-0.1: h = 1 gives u = -0.5, which asks for
        h = -1, which gives u = 0.5. Inside the band, or with u = 0.5 h, a mode fits."""
        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        band = {"upper": 0.1, "lower": -0.1, "high": 1.0, "low": -1.0}
        relay = _add(b, "Hysteresis", "relay", band)
        gain = _add(b, "Gain", "gain", {"gain": feedback})
        y = _add(b, "Integrator", "y", {"init_conds": 0.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(relay, gain), (gain, relay), (relay, y), (y, scope)]:
            b.connect(src, 0, dst, 0)
        with caplog.at_level("WARNING", logger="diablos.core.engine.zero_crossing"):
            _dsim, diagnostics = _run(b, tmp_path, 1.0, 0.05)
        reported = diagnostics["zero_crossing"]["contradictory_relays"]
        assert list(reported.values()) == ([0.0] if contradictory else [])
        found = [r for r in caplog.records if "drives its own input" in r.getMessage()]
        assert len(found) == contradictory

    def test_relay_behind_a_relay_already_switched_at_t0(self, qapp, tmp_path):
        b = DiagramBuilder(sim_time=3.0, sim_dt=0.05)
        one = _add(b, "Constant", "one", {"value": 1.0})
        first = _add(b, "Hysteresis", "first", self.RELAY)
        second = _add(b, "Hysteresis", "second", dict(self.RELAY, high=2.0, low=-2.0))
        x = _add(b, "Integrator", "x", {"init_conds": 0.0})
        scope = _add(b, "Scope", "scope", {"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst in [(one, first), (first, second), (second, x), (x, scope)]:
            b.connect(src, 0, dst, 0)
        dsim, _ = _run(b, tmp_path, 3.0, 0.05)
        t = np.asarray(dsim.engine.timeline)
        np.testing.assert_allclose(_scope_trace(dsim), 2.0 * t, atol=1e-9)


class TestStepEdge:
    def test_step_at_one_second(self, qapp, tmp_path):
        builder = DiagramBuilder(sim_time=3.0, sim_dt=0.1)
        _add(builder, "Step", "src", params={"value": 1.0, "delay": 1.0, "type": "up"})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        dsim, diagnostics = _run(builder, tmp_path, 3.0, 0.1)

        # The edge is located exactly, not to solver-step accuracy.
        located = _event_times(diagnostics)
        assert len(located) == 1
        assert located[0] == 1.0

        t = np.asarray(dsim.engine.timeline, dtype=float)
        y = _scope_trace(dsim)
        assert np.max(np.abs(y - np.maximum(0.0, t - 1.0))) < 1e-8
        # The ramp starts at the edge, so the sample at t = 1.0 is still zero.
        assert y[np.argmin(np.abs(t - 1.0))] == pytest.approx(0.0, abs=1e-9)

    def test_a_step_edge_needs_no_step_cap(self, qapp, tmp_path):
        """``t - delay`` is monotonic, so it cannot hide a round trip in a step.

        Marking it so keeps the max-step cap (which state-dependent guards do
        need) away from the many diagrams whose only discontinuity is a step.
        """
        from diablos.core.engine.compiler_kernels import EVENT_BUILDERS, BuildContext

        ctx = BuildContext(
            block=None,
            b_name="src",
            fn="Step",
            params={"type": "up", "delay": 1.0},
            input_sources=[],
            deps={},
            state_map={},
            block_matrices={},
        )
        specs = EVENT_BUILDERS["Step"](ctx)
        assert [spec.monotonic for spec in specs] == [True]


# --------------------------------------------------------------------------- #
# (e) The chattering guard
# --------------------------------------------------------------------------- #
class TestChatteringGuard:
    def _sliding_relay(self, sim_dt=0.01):
        """``dy/dt = -100*sign(y)`` from y = 0.1: reaches 0 and then slides.

        Past t = 0.001 the exact solution switches infinitely often, so every
        event restart lands on top of the previous one.  Nothing bounds this on
        its own -- and an adaptive solver with events switched off does not
        finish either, since its error control just keeps shrinking the step.
        """
        builder = DiagramBuilder(sim_time=1.0, sim_dt=sim_dt)
        _add(builder, "MathFunction", "sgn", params={"function": "sign"})
        _add(builder, "Gain", "gain", params={"gain": -100.0})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.1})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("acc", 0, "sgn", 0)
        builder.connect("sgn", 0, "gain", 0)
        builder.connect("gain", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)
        return builder

    def test_guard_trips_and_the_run_still_finishes(self, qapp, tmp_path):
        started = time.perf_counter()
        dsim, diagnostics = _run(self._sliding_relay(), tmp_path, 1.0, 0.01, max_events=500)
        elapsed = time.perf_counter() - started

        info = diagnostics["zero_crossing"]
        assert info["guard_tripped"]
        assert "chattering" in info["guard_reason"]
        # Bounded work, not a hang: the guard stops well short of its own cap.
        assert info["n_events"] < 500
        assert elapsed < 30.0

        # The output grid is intact -- the fixed-step fallback fills the tail.
        t = np.asarray(dsim.engine.timeline, dtype=float)
        assert t[0] == pytest.approx(0.0)
        assert t[-1] == pytest.approx(1.0)
        assert len(_scope_trace(dsim)) == len(t)
        assert np.all(np.isfinite(_scope_trace(dsim)))

    def test_event_cap_also_trips_the_guard(self, qapp, tmp_path):
        """A low cap is the second bound, for chattering too gradual to streak."""
        _dsim, diagnostics = _run(self._sliding_relay(), tmp_path, 1.0, 0.01, max_events=5)
        info = diagnostics["zero_crossing"]
        assert info["guard_tripped"]
        assert info["n_events"] == 5
        assert "event cap" in info["guard_reason"]


# --------------------------------------------------------------------------- #
# (f) The setting off reproduces the pre-existing single-shot solve
# --------------------------------------------------------------------------- #
class TestDisabled:
    def test_off_matches_a_plain_solve_ivp(self, qapp, tmp_path):
        """With the setting off the compiled path must be the old code path.

        Not "close to" it: the same compiled RHS handed to one ``solve_ivp``
        call over the same grid, so the states must agree exactly.
        """
        from scipy.integrate import solve_ivp

        builder = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 1.0})
        _add(builder, "Saturation", "sat", params={"min": -0.5, "max": 0.5})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "sat", 0)
        builder.connect("sat", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        dsim, diagnostics = _run(builder, tmp_path, 3.0, 0.01, zero_crossing=False)
        assert diagnostics["backend"] == "scipy"
        assert not diagnostics["zero_crossing"]["enabled"]

        blocks = dsim.engine.active_blocks_list
        lines = dsim.engine.active_line_list or dsim.line_list
        model_func, y0, _state_map, _matrices = dsim.engine.compiler.compile_system(
            blocks, sorted(blocks, key=lambda b: b.hierarchy), lines
        )
        reference = solve_ivp(
            model_func,
            (0.0, 3.0),
            y0,
            t_eval=np.asarray(dsim.engine.timeline, dtype=float),
            method="RK45",
            rtol=dsim.engine.rtol,
            atol=dsim.engine.atol,
        )
        assert np.array_equal(dsim.engine.outs, reference.y)

    def test_a_block_can_opt_out_on_its_own(self, qapp, tmp_path):
        """The per-block param drops that block's events, not the diagram's."""
        builder = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
        _add(builder, "Sine", "src", params={"amplitude": 1.0, "frequency": 1.0})
        _add(
            builder,
            "Saturation",
            "sat",
            params={"min": -0.5, "max": 0.5, "zero_crossing": "off"},
        )
        _add(builder, "Step", "kick", params={"value": 1.0, "delay": 1.0, "type": "up"})
        _add(builder, "Sum", "mix", params={"sign": "++"})
        _add(builder, "Integrator", "acc", params={"init_conds": 0.0})
        _add(builder, "Scope", "scope", params={"labels": "y"})
        builder.connect("src", 0, "sat", 0)
        builder.connect("sat", 0, "mix", 0)
        builder.connect("kick", 0, "mix", 1)
        builder.connect("mix", 0, "acc", 0)
        builder.connect("acc", 0, "scope", 0)

        _dsim, diagnostics = _run(builder, tmp_path, 3.0, 0.01)
        info = diagnostics["zero_crossing"]
        assert info["enabled"]
        labels = {label for _t, group in info["first_events"] for label in group}
        assert labels == {"step2:edge"}, "the opted-out Saturation still fired events"


# --------------------------------------------------------------------------- #
# (g) Every compilable example: events on vs off
# --------------------------------------------------------------------------- #
def _example_files():
    return sorted(p.name for p in EXAMPLES_DIR.glob("*.diablos"))


@pytest.mark.slow
@pytest.mark.parametrize("filename", _example_files())
def test_examples_agree_with_events_on_and_off(filename, qapp):
    """No example may change shape -- or, without discontinuities, value.

    A diagram that registers no event functions has nothing for the machinery
    to do, so its output must be bit-for-bit what it was before.  One that does
    register events legitimately moves (that is the fix), but only to solver
    tolerance, and never in shape.
    """
    from diablos.core.lib import DSim
    from diablos.core.workspace import WorkspaceManager

    def run(zero_crossing):
        WorkspaceManager._instance = None
        dsim = DSim()
        data = dsim.file_service.load(filepath=str(EXAMPLES_DIR / filename))
        assert data is not None, "failed to load {}".format(filename)
        dsim.file_service.apply_loaded_data(data)
        dsim.use_fast_solver = True
        dsim.zero_crossing = zero_crossing
        if not dsim.engine.check_compilability(dsim.blocks_list):
            return None
        ok, err = dsim.run_tuning_simulation(dsim.sim_time, dsim.sim_dt)
        assert ok, "{} failed with zero_crossing={}: {}".format(filename, zero_crossing, err)
        if dsim.engine.get_solver_diagnostics().get("backend") not in (
            "scipy",
            "scipy+events",
        ):
            return None  # algebraic or fixed-step: no adaptive solve to compare
        return dsim

    with_events = run(True)
    if with_events is None:
        pytest.skip("{} does not reach the compiled adaptive solver".format(filename))
    without_events = run(False)
    if without_events is None:
        # Hysteresis is in SystemCompiler.ZERO_CROSSING_ONLY_BLOCKS: a diagram
        # containing one compiles only while events are available, and drops to
        # the interpreter when they are switched off. The two configurations
        # then run different engines, so there is no adaptive solve to compare
        # (examples/relay_thermostat_events.diablos, nonlinear_blocks.diablos).
        pytest.skip("{} leaves the compiled path when zero-crossing is off".format(filename))

    info = with_events.engine.get_solver_diagnostics()["zero_crossing"] or {}
    assert not info.get("guard_tripped"), "{} tripped the chattering guard".format(filename)

    on = np.asarray(with_events.engine.outs, dtype=float)
    off = np.asarray(without_events.engine.outs, dtype=float)
    assert on.shape == off.shape, "{}: event stitching changed the output shape".format(filename)
    assert np.array_equal(
        np.asarray(with_events.engine.timeline), np.asarray(without_events.engine.timeline)
    )

    if not info.get("enabled"):
        # No discontinuous blocks: the two runs are literally the same call.
        assert np.array_equal(on, off), "{} changed without any events".format(filename)
    else:
        scale = max(1.0, float(np.max(np.abs(off))) if off.size else 1.0)
        assert np.max(np.abs(on - off)) < 1e-4 * scale, (
            "{}: events moved the trajectory far more than solver tolerance".format(filename)
        )


class TestRelayAtAJump:
    """A relay input that jumps between two segments has no root to locate."""

    HIGH = {"upper": 0.6, "lower": -1.0, "high": 1.0, "low": 0.0}

    def _high_time(self, b, source):
        _add(b, "Integrator", "z", {"init_conds": 0.0})
        _add(b, "Scope", "s", {"labels": "z"})
        b.connect(source, 0, "z", 0)
        b.connect("z", 0, "s", 0)
        r = from_builder(b).run(t=2.0, dt=0.01)
        assert r.engine == "compiled"
        return np.ravel(next(iter(r.signals.values())))[-1]

    def test_sampled_input(self, qapp):
        """t sampled every 0.25 s first exceeds 0.6 at 0.75 s."""
        b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
        _add(b, "Ramp", "ramp", {"slope": 1.0, "delay": 0.0})
        _add(b, "ZeroOrderHold", "hold", {"sampling_time": 0.25})
        _add(b, "Hysteresis", "relay", self.HIGH)
        b.connect("ramp", 0, "hold", 0)
        b.connect("hold", 0, "relay", 0)
        assert self._high_time(b, "relay") == pytest.approx(1.25, abs=1e-7)

    def test_relay_behind_a_relay(self, qapp):
        """The first one switches at 0.6 s and its output is the input of the second."""
        b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
        _add(b, "Ramp", "ramp", {"slope": 1.0, "delay": 0.0})
        _add(b, "Hysteresis", "first", self.HIGH)
        _add(b, "Hysteresis", "second", self.HIGH)
        b.connect("ramp", 0, "first", 0)
        b.connect("first", 0, "second", 0)
        assert self._high_time(b, "second") == pytest.approx(1.4, abs=1e-7)

    def test_several_relays_on_one_step(self, qapp):
        """scipy reports one root, but the step takes both inputs past a threshold."""
        b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
        _add(b, "Step", "step", {"value": 1.0, "delay": 0.5, "type": "up"})
        _add(b, "Hysteresis", "first", self.HIGH)
        _add(b, "Hysteresis", "second", self.HIGH)
        _add(b, "Sum", "sum", {"sign": "++"})
        b.connect("step", 0, "first", 0)
        b.connect("step", 0, "second", 0)
        b.connect("first", 0, "sum", 0)
        b.connect("second", 0, "sum", 1)
        assert self._high_time(b, "sum") == pytest.approx(3.0, abs=1e-7)
