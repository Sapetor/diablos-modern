"""Differences between the solvers that random diagrams turned up, one by one.

Each case has a known solution and runs on the interpreter and on the compiled
solver; some also as an exported script. ``test_random_diagrams.py`` is the
search that found them.
"""

import numpy as np
import pytest

from tests.regression.test_random_diagrams import _run_script
from tests.regression.test_sampled_loops_both_solvers import SOLVERS, _run

T = 0.1
SINE = {"amplitude": 1.0, "omega": 2.0, "init_angle": 1.0}


def _one(result):
    """``(t, y)`` of a run with one Scope: a column per channel."""
    t, signals = result
    return t, np.column_stack([np.asarray(y).reshape(len(t), -1) for y in signals.values()])


def _scope(n=1, labels="y"):
    return ("s", "Scope", {"labels": labels}, n, 0)


@pytest.mark.regression
@pytest.mark.parametrize("fast", SOLVERS)
class TestClock:
    @pytest.mark.parametrize("delay", [0.11, 0.12, 0.13, 0.14])
    def test_a_step_on_a_grid_point_is_on_there(self, qapp, tmp_path, fast, delay):
        """The interpreter summed its steps: 12 * 0.01 came to just below 0.12."""
        blocks = [("u", "Step", {"value": 1.0, "delay": delay}), _scope()]
        t, y = _one(_run(tmp_path, blocks, [("u", "s", 0)], fast, 0.5, 0.01))
        assert np.array_equal(y[:, 0], np.arange(51) >= round(delay / 0.01))

    def test_the_time_does_not_drift(self, qapp, tmp_path, fast):
        blocks = [("u", "Constant", {"value": 1.0}), _scope()]
        t, _y = _one(_run(tmp_path, blocks, [("u", "s", 0)], fast, 20.0, 0.01))
        assert np.array_equal(t, np.arange(2001) * 0.01)


@pytest.mark.regression
@pytest.mark.parametrize("fast", SOLVERS)
class TestDelaysInLoops:
    def _loop(self, delay_blocks, delay_wires):
        """z = held(r - y), y = z(t - 0.2), sampled every 0.1 s."""
        blocks = [
            ("r", "Constant", {"value": 1.0}),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("z", "ZeroOrderHold", {"sampling_time": T}),
            ("g", "Gain", {"gain": 1.0}),
            *delay_blocks,
            _scope(),
        ]
        wires = [("r", "e", 0), ("d", "e", 1), ("e", "z", 0), ("z", "g", 0), ("g", "d", 0)]
        return blocks, [*wires, *delay_wires, ("g", "s", 0)]

    def _expected(self, t):
        z = [1.0, 1.0]
        for k in range(2, 11):
            z.append(1.0 - z[k - 2])
        return np.array(z)[np.floor(t / T + 1e-6).astype(int)]

    def test_a_sample_in_a_loop_through_a_fixed_delay(self, qapp, tmp_path, fast):
        """The delay counted as direct feedthrough on the interpreter, so blocks
        behind the hold saw its previous sample."""
        d = ("d", "TransportDelay", {"delay_time": 0.2, "initial_value": 0.0})
        t, y = _one(_run(tmp_path, *self._loop([d], []), fast, 1.0, 0.05))
        np.testing.assert_allclose(y[:, 0], self._expected(t), atol=1e-12)

    def test_a_sample_in_a_loop_through_a_variable_delay(self, qapp, tmp_path, fast):
        delay = [
            ("tau", "Constant", {"value": 0.2}),
            ("d", "VariableTransportDelay", {"max_delay": 1.0, "initial_value": 0.0}, 2, 1),
        ]
        t, y = _one(_run(tmp_path, *self._loop(delay, [("tau", "d", 1)]), fast, 1.0, 0.05))
        np.testing.assert_allclose(y[:, 0], self._expected(t), atol=1e-12)

    def test_a_delay_of_one_step_returns_the_first_input(self, qapp, tmp_path, fast):
        blocks = [
            ("u", "Constant", {"value": 2.0}),
            ("d", "TransportDelay", {"delay_time": 0.05, "initial_value": 0.5}),
            _scope(),
        ]
        _t, y = _one(_run(tmp_path, blocks, [("u", "d", 0), ("d", "s", 0)], fast, 0.3, 0.05))
        assert y[:3, 0].tolist() == [0.5, 2.0, 2.0]


@pytest.mark.regression
class TestVariableDelay:
    """The compiled solver follows it exactly; it used to be interpreter-only."""

    def _solve(self, tmp_path, u, tau, fast=True, sim_time=4.0):
        blocks = [
            u,
            tau,
            ("d", "VariableTransportDelay", {"max_delay": 3.0, "initial_value": 0.0}, 2, 1),
            ("x", "Integrator", {"init_conds": 0.0}),
            _scope(2, "y, x"),
        ]
        wires = [(u[0], "d", 0), (tau[0], "d", 1), ("d", "x", 0), ("d", "s", 0), ("x", "s", 1)]
        t, signals = _run(tmp_path, blocks, wires, fast, sim_time, 0.01)
        return t, np.ravel(signals["y"]), np.ravel(signals["x"])

    def test_a_delay_that_grows_with_time(self, qapp, tmp_path):
        """y(t) = u(t / 2 - 0.1) reaches the Step at t = 0.86."""
        tau = ("tau", "Ramp", {"slope": 0.5, "delay": -0.2})
        t, y, x = self._solve(tmp_path, ("u", "Step", {"value": 1.0, "delay": 0.33}), tau)
        assert np.array_equal(y, (t >= 0.86 - 1e-9).astype(float))
        np.testing.assert_allclose(x, np.maximum(0.0, t - 0.86), atol=1e-9)

    def test_a_smooth_signal(self, qapp, tmp_path):
        tau = ("tau", "Ramp", {"slope": 0.5, "delay": -0.2})
        t, y, x = self._solve(tmp_path, ("u", "Sine", SINE), tau)
        q = 0.5 * t - 0.1
        np.testing.assert_allclose(y, np.where(q >= -1e-9, np.sin(2 * q + 1), 0.0), atol=1e-8)
        integral = np.where(q > 0, np.cos(1.0) - np.cos(2 * q + 1), 0.0)
        np.testing.assert_allclose(x, integral, atol=1e-8)

    @pytest.mark.parametrize("fast", SOLVERS)
    @pytest.mark.parametrize("sim_time", [0.6, 1.0])
    def test_a_jump_that_leaves_on_a_grid_point(self, qapp, tmp_path, fast, sim_time):
        """At t = 0.6 the read time is the Step instant. That is also the last
        output of one of the runs, where no root follows."""
        tau = ("tau", "Constant", {"value": 0.27})
        u = ("u", "Step", {"value": 1.0, "delay": 0.33})
        t, y, _x = self._solve(tmp_path, u, tau, fast, sim_time)
        np.testing.assert_allclose(y, np.arange(t.size) >= 60, atol=1e-9)

    @pytest.mark.parametrize("fast", SOLVERS)
    def test_a_delay_time_that_jumps(self, qapp, tmp_path, fast):
        """The delay falls from 0.5 to 0.2 at t = 0.6, over the Step at t = 0.3."""
        u = ("u", "Step", {"value": 1.0, "delay": 0.3})
        blocks = [
            u,
            ("a", "Constant", {"value": 0.5}),
            ("b", "Step", {"value": -0.3, "delay": 0.6}),
            ("tau", "Sum", {"sign": "++"}, 2, 1),
            ("d", "VariableTransportDelay", {"max_delay": 3.0, "initial_value": 0.0}, 2, 1),
            _scope(),
        ]
        wires = [("a", "tau", 0), ("b", "tau", 1), ("u", "d", 0), ("tau", "d", 1), ("d", "s", 0)]
        t, y = _one(_run(tmp_path, blocks, wires, fast, 1.0, 0.01))
        assert np.array_equal(y[:, 0], np.arange(t.size) >= 60)

    def test_a_delay_shorter_than_a_step_runs_on_the_interpreter(self, qapp, tmp_path):
        with pytest.raises(AssertionError, match="less than one time step"):
            self._solve(tmp_path, ("u", "Sine", SINE), ("tau", "Constant", {"value": 0.004}))


@pytest.mark.regression
class TestSignalWidths:
    """Number and vector signals mixed; each used to depend on their order."""

    A = ("a", "Ramp", {"slope": 1.0, "delay": 0.0})
    B = ("b", "Constant", {"value": 2.0})

    def _all(self, tmp_path, blocks, wires):
        yield from (_one(_run(tmp_path, blocks, wires, fast, 0.5, 0.05)) for fast in (True, False))
        yield _one(_run_script(str(tmp_path / "loop.diablos")))

    @pytest.mark.parametrize("fn", ["Sum", "Product"])
    @pytest.mark.parametrize("vector_first", [False, True])
    def test_a_number_and_a_vector(self, qapp, tmp_path, fn, vector_first):
        blocks = [
            self.A,
            self.B,
            ("d", "TransportDelay", {"delay_time": 0.05, "initial_value": 0.0}),
            ("v", "Mux", {}, 2, 1),
            ("f", fn, {"sign": "++"} if fn == "Sum" else {"ops": "**"}, 2, 1),
            ("s", "Scope", {"labels": "y"}, 1, 0),
        ]
        port = int(not vector_first)
        wires = [
            ("a", "v", 0),
            ("b", "v", 1),
            ("b", "d", 0),
            ("v", "f", port),
            ("d", "f", 1 - port),
        ]
        for t, y in self._all(tmp_path, blocks, [*wires, ("f", "s", 0)]):
            d = np.where(t > 0.049, 2.0, 0.0)
            v = np.stack([t, np.full(t.size, 2.0)], axis=1)
            expected = v + d[:, None] if fn == "Sum" else v * d[:, None]
            np.testing.assert_allclose(y, expected, atol=1e-9)

    def test_a_mux_of_a_number_and_a_vector(self, qapp, tmp_path):
        blocks = [
            self.A,
            self.B,
            ("v", "Mux", {}, 2, 1),
            ("w", "Mux", {}, 2, 1),
            ("s", "Scope", {"labels": "y"}, 1, 0),
        ]
        wires = [("a", "v", 0), ("b", "v", 1), ("a", "w", 0), ("v", "w", 1), ("w", "s", 0)]
        for t, y in self._all(tmp_path, blocks, wires):
            np.testing.assert_allclose(y, np.stack([t, t, np.full(t.size, 2.0)], axis=1), atol=1e-9)

    def test_a_demux_behind_a_delayed_vector(self, qapp, tmp_path):
        """Until the delay has elapsed the block put out one number, not two."""
        blocks = [
            self.A,
            self.B,
            ("v", "Mux", {}, 2, 1),
            ("d", "TransportDelay", {"delay_time": 0.2, "initial_value": 0.5}),
            ("m", "Demux", {"output_shape": 1}, 1, 2),
            ("x", "Integrator", {"init_conds": 0.0}),
            ("s", "Scope", {"labels": "y, z, x"}, 3, 0),
        ]
        wires = [("a", "v", 0), ("b", "v", 1), ("v", "d", 0), ("d", "m", 0), ("m", "x", 0, 1)]
        wires += [("m", "s", 0), ("m", "s", 1, 1), ("x", "s", 2)]
        for t, y in self._all(tmp_path, blocks, wires):
            late = t > 0.199
            np.testing.assert_allclose(y[:, 0], np.where(late, t - 0.2, 0.5), atol=1e-9)
            np.testing.assert_allclose(y[:, 1], np.where(late, 2.0, 0.5), atol=1e-9)
            x = np.where(late, 0.1 + 2.0 * (t - 0.2), 0.5 * t)
            np.testing.assert_allclose(y[:, 2], x, atol=0.08)  # Euler on the interpreter


@pytest.mark.regression
class TestSourceEdges:
    """The solver stops just before an edge it knows of, and restarts behind it."""

    def _events(self, tmp_path, source, sim_time=1.2):
        """A kink at rest behind a filter that ``source`` moves."""
        from diablos.core.cli import load_diagram

        blocks = [
            source,
            ("x", "StateSpace", {"A": [[-2.0]], "B": [[1.5]], "C": [[1.0]], "D": [[0.0]]}),
            ("a", "Abs", {}),
            _scope(),
        ]
        wires = [(source[0], "x", 0), ("x", "a", 0), ("a", "s", 0)]
        t, y = _one(_run(tmp_path, blocks, wires, True, sim_time, 0.01))
        dsim, _ = load_diagram(str(tmp_path / "loop.diablos"))
        dsim.run_tuning_simulation(sim_time, 0.01)
        return t, y[:, 0], dsim.engine.last_solver_diagnostics["zero_crossing"]

    @pytest.mark.parametrize("delay", [0.07, 0.123, 0.5])
    def test_a_step_does_not_move_the_states_before_it(self, qapp, tmp_path, delay):
        """Solver steps across the edge gave states of 1e-11 before it. The Abs
        behind them reported a crossing, up to hundreds of times."""
        t, y, info = self._events(tmp_path, ("u", "Step", {"value": 0.007, "delay": delay}))
        assert info["n_events"] == 1 and not info["guard_tripped"]
        exact = 0.00525 * (1.0 - np.exp(-2.0 * np.maximum(0.0, t - delay)))
        np.testing.assert_allclose(y, exact, atol=1e-11)

    def test_every_edge_of_a_pulse_train(self, qapp, tmp_path):
        source = ("u", "Step", {"value": 1.0, "delay": 0.15, "type": "pulse"})
        _t, y, info = self._events(tmp_path, source)
        edges = [t for t, names in info["first_events"] if "step0:pulse_edge" in names]
        np.testing.assert_allclose(edges, 0.15 * np.arange(1, 9), atol=1e-12)
        x = 0.0
        for k in range(8):
            steady = 0.75 if k % 2 == 0 else 0.0
            x = steady + (x - steady) * np.exp(-0.3)
        assert y[-1] == pytest.approx(x, abs=1e-9)

    def test_edges_of_a_square_wave_with_a_phase(self, qapp, tmp_path):
        source = (
            "u",
            "WaveGenerator",
            {"waveform": "Square", "amplitude": 1.0, "frequency": 2.0, "phase": 0.7, "bias": 1.0},
            0,
            1,
        )
        _t, _y, info = self._events(tmp_path, source, 1.0)
        found = [t for t, names in info["first_events"] if "wavegenerator0:square_edge" in names]
        expected = (np.arange(1, 5) * np.pi - 0.7) / (4.0 * np.pi)
        np.testing.assert_allclose(found, expected, atol=1e-12)


@pytest.mark.regression
class TestHoldBlocks:
    """FirstOrderHold and RateTransition: compiled, and exported to a script."""

    @staticmethod
    def _case(fn, params):
        blocks = [
            ("u", "Sine", SINE),
            ("h", fn, params),
            _scope(),
        ]
        return blocks, [("u", "h", 0), ("h", "s", 0)]

    @staticmethod
    def _sampled(t):
        k = np.floor(t / T + 1e-6)
        return k, np.sin(2.0 * T * k + 1.0)

    def _check(self, tmp_path, case, expected):
        for fast in (True, False):
            t, y = _one(_run(tmp_path, *case, fast, 1.0, 0.01))
            np.testing.assert_allclose(y[:, 0], expected(t), atol=1e-9)
        t, traces = _run_script(str(tmp_path / "loop.diablos"))
        np.testing.assert_allclose(traces["y"], expected(t), atol=1e-9)

    def test_first_order_hold(self, qapp, tmp_path):
        def expected(t):
            k, u = self._sampled(t)
            before = np.where(k > 0, np.sin(2.0 * T * (k - 1) + 1.0), u)
            return u + (u - before) * (t / T - k)

        self._check(tmp_path, self._case("FirstOrderHold", {"input_sample_time": T}), expected)

    @pytest.mark.parametrize("mode", ["ZOH", "Sample"])
    def test_rate_transition(self, qapp, tmp_path, mode):
        params = {"output_sample_time": T, "transition_mode": mode}
        case = self._case("RateTransition", params)
        self._check(tmp_path, case, lambda t: self._sampled(t)[1])

    def test_filter_mode_takes_numbers_and_arrays(self):
        """The same signal can be a number at one sample and a 1-element array at
        the next; the filter stopped with a TypeError."""
        from diablos.blocks.rate_transition import RateTransitionBlock

        block = RateTransitionBlock()
        params = {
            "output_sample_time": T,
            "transition_mode": "Filter",
            "filter_cutoff": 0.4,
            "_init_start_": True,
        }
        alpha, y = min(1.0, 2.0 * np.pi * 0.4 * T), 0.0
        for k, u in enumerate([np.array([1.0]), 2.0, np.array([3.0]), np.array([1.0, -1.0])]):
            out = block.execute(time=k * T, inputs={0: u}, params=params)
            y = alpha * u + (1.0 - alpha) * y
            np.testing.assert_allclose(out[0], y, atol=1e-12)
