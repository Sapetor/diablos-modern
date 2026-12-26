"""Sampled blocks in loops: the interpreter and the compiled solver agree.

Each case is a difference equation with a closed-form or directly iterated
solution, and each one used to differ between the two solvers or from the
solution:

* a ZeroOrderHold that feeds itself through a gain handed its previous sample to
  every consumer on the interpreter, not only to the loop;
* a clocked NetworkChannel, whose packets take a positive time, counted as a
  block with direct feedthrough on the interpreter, so a loop through it and a
  ZeroOrderHold ran one sample late;
* a sampled Integrator with method RK4 took one of its four stages per sample
  and so advanced by one period every four samples.
"""

import numpy as np
import pytest

T = 0.1
SOLVERS = [pytest.param(True, id="compiled"), pytest.param(False, id="interpreter")]


def _run(tmp_path, blocks, wires, fast, sim_time=1.0, sim_dt=0.05):
    """Run a diagram; ``(t, {label: samples})`` with vectors as columns."""
    from diablos.core.analysis.resim import harvest_scope_signals
    from diablos.core.cli import load_diagram
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=sim_time, sim_dt=sim_dt)
    ids = {}
    for i, (name, fn, params, *ports) in enumerate(blocks):
        kwargs = {"in_ports": ports[0], "out_ports": ports[1]} if ports else {}
        ids[name] = b.add_block(fn, 100 + 120 * i, 100, name=name, params=params, **kwargs)
    for src, dst, port, *src_port in wires:
        b.connect(ids[src], *(src_port or [0]), ids[dst], port)
    path = tmp_path / "loop.diablos"
    b.save(str(path))
    dsim, _ = load_diagram(str(path))
    dsim.use_fast_solver = fast
    ok, err = dsim.run_tuning_simulation(sim_time, sim_dt)
    assert ok, err
    reason = dsim.engine.get_compile_fallback_reason()
    assert not fast or reason is None, reason
    data = harvest_scope_signals(dsim)
    return np.ravel(data["timeline"]), {k: np.asarray(v) for k, v in data["signals"].items()}


def _held(samples, t):
    return np.asarray(samples)[np.floor(t / T + 1e-6).astype(int)]


def _iterate(n, x0, step):
    x = [x0]
    for k in range(n - 1):
        x.append(step(k, x[-1]))
    return np.array(x)


@pytest.mark.regression
@pytest.mark.parametrize("fast", SOLVERS)
class TestHoldThatFeedsItself:
    """z[k] = r[k] - 0.5 z[k-1]: algebraic at the instant, so it reads its last sample."""

    @staticmethod
    def _samples(r, n=11):
        z, previous = [], 0.0
        for k in range(n):
            previous = r(k * T) - 0.5 * previous
            z.append(previous)
        return np.array(z)

    def test_every_consumer_sees_the_new_sample(self, qapp, tmp_path, fast):
        blocks = [
            ("r", "Ramp", {"slope": 1.0, "delay": 0.0}),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("z", "ZeroOrderHold", {"sampling_time": T}),
            ("g", "Gain", {"gain": 0.5}),
            ("h", "Gain", {"gain": 2.0}),
            ("x", "Integrator", {"init_conds": 0.0, "method": "FWD_EULER"}),
            ("sz", "Scope", {"labels": "z, h"}, 2, 0),
            ("sx", "Scope", {"labels": "x"}, 1, 0),
        ]
        wires = [("r", "e", 0), ("g", "e", 1), ("e", "z", 0), ("z", "g", 0), ("z", "h", 0)]
        wires += [("z", "sz", 0), ("h", "sz", 1), ("z", "x", 0), ("x", "sx", 0)]
        t, sig = _run(tmp_path, blocks, wires, fast)
        z = self._samples(lambda s: s)
        np.testing.assert_allclose(sig["z"], _held(z, t), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sig["h"], 2.0 * _held(z, t), rtol=0, atol=1e-12)
        # The integral of a staircase, exact for forward Euler on the grid.
        area = np.concatenate([[0.0], np.cumsum(T * z)])
        k = np.floor(t / T + 1e-6).astype(int)
        np.testing.assert_allclose(sig["x"], area[k] + (t - k * T) * z[k], rtol=0, atol=1e-8)

    def test_a_constant_reference(self, qapp, tmp_path, fast):
        blocks = [
            ("r", "Constant", {"value": 1.0}),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("z", "ZeroOrderHold", {"sampling_time": T}),
            ("g", "Gain", {"gain": 0.5}),
            ("sc", "Scope", {"labels": "z"}, 1, 0),
        ]
        wires = [("r", "e", 0), ("g", "e", 1), ("e", "z", 0), ("z", "g", 0), ("z", "sc", 0)]
        t, sig = _run(tmp_path, blocks, wires, fast)
        np.testing.assert_allclose(sig["z"], _held(self._samples(lambda s: 1.0), t), atol=1e-12)


@pytest.mark.regression
class TestChannelInALoop:
    """1 -> Sum -> ZOH -> 0.5 -> NetworkChannel -> Sum, every packet one period late."""

    @staticmethod
    def _diagram(**channel):
        params = {"loss_prob": 0.0, "min_delay": T, "max_delay": T, "sample_time": T, "seed": 3}
        blocks = [
            ("r", "Constant", {"value": 1.0}),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("z", "ZeroOrderHold", {"sampling_time": T}),
            ("g", "Gain", {"gain": 0.5}),
            ("n", "NetworkChannel", {**params, **channel}),
            ("sc", "Scope", {"labels": "y, u"}, 2, 0),
        ]
        wires = [("r", "e", 0), ("n", "e", 1), ("e", "z", 0), ("z", "g", 0), ("g", "n", 0)]
        return blocks, wires + [("n", "sc", 0), ("z", "sc", 1)]

    @pytest.mark.parametrize("fast", SOLVERS)
    def test_one_period_of_delay(self, qapp, tmp_path, fast):
        """y[k+1] = 0.5 (1 - y[k])"""
        t, sig = _run(tmp_path, *self._diagram(), fast)
        y = _iterate(11, 0.0, lambda k, y: 0.5 * (1.0 - y))
        np.testing.assert_allclose(sig["y"], _held(y, t), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sig["u"], _held(1.0 - y, t), rtol=0, atol=1e-12)

    def test_random_losses_and_delays_draw_the_same_numbers(self, qapp, tmp_path):
        """Reading the output for the loop must not draw or queue a packet."""
        diagram = self._diagram(loss_prob=0.3, min_delay=0.05, max_delay=0.35, seed=11)
        _, compiled = _run(tmp_path, *diagram, True, sim_time=5.0)
        _, interpreted = _run(tmp_path, *diagram, False, sim_time=5.0)
        assert np.unique(compiled["y"]).size > 10
        for label in ("y", "u"):
            np.testing.assert_allclose(interpreted[label], compiled[label], rtol=0, atol=1e-12)


@pytest.mark.regression
@pytest.mark.parametrize("fast", SOLVERS)
@pytest.mark.parametrize("method", ["RK4", "RK45", "FWD_EULER"])
class TestSampledIntegrator:
    def test_one_step_per_sample(self, qapp, tmp_path, fast, method):
        """x[k+1] = x[k] + T u[k] for an input held over the sample."""
        blocks = [
            ("u", "Sine", {"amplitude": 1.0, "omega": 3.0, "init_angle": 0.4}),
            ("i", "Integrator", {"init_conds": 0.5, "method": method, "sampling_time": T}),
            ("sc", "Scope", {"labels": "x"}, 1, 0),
        ]
        t, sig = _run(tmp_path, blocks, [("u", "i", 0), ("i", "sc", 0)], fast)
        x = _iterate(11, 0.5, lambda k, x: x + T * np.sin(3.0 * k * T + 0.4))
        np.testing.assert_allclose(sig["x"], _held(x, t), rtol=0, atol=1e-12)

    def test_next_to_a_continuous_block(self, qapp, tmp_path, fast, method):
        """A sampled integrator adds no Runge-Kutta sub-steps to the run."""
        blocks = [
            ("u", "Constant", {"value": 1.0}),
            ("i", "Integrator", {"init_conds": 0.0, "method": method, "sampling_time": T}),
            ("c", "Integrator", {"init_conds": 0.0, "method": "FWD_EULER"}),
            ("sc", "Scope", {"labels": "x, c"}, 2, 0),
        ]
        wires = [("u", "i", 0), ("u", "c", 0), ("i", "sc", 0), ("c", "sc", 1)]
        t, sig = _run(tmp_path, blocks, wires, fast)
        np.testing.assert_allclose(t, 0.05 * np.arange(21), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sig["x"], _held(T * np.arange(11), t), rtol=0, atol=1e-12)
        np.testing.assert_allclose(sig["c"], t, rtol=0, atol=1e-9)


@pytest.mark.regression
@pytest.mark.parametrize("fast", SOLVERS)
class TestScalarStartOfAVector:
    """A recorder keeps every channel when a vector signal starts as a scalar."""

    BLOCKS = [
        ("c", "Constant", {"value": [1.0, 2.0]}),
        ("k", "Constant", {"value": 7.0}),
        ("d", "TransportDelay", {"delay_time": 0.3, "initial_value": 0.5}),
    ]

    def test_scope(self, qapp, tmp_path, fast):
        blocks = [
            *self.BLOCKS,
            ("one", "Scope", {"labels": "a, b"}, 1, 0),
            ("two", "Scope", {"labels": "p, q, r"}, 2, 0),
        ]
        wires = [("c", "d", 0), ("d", "one", 0), ("d", "two", 0), ("k", "two", 1)]
        t, sig = _run(tmp_path, blocks, wires, fast)
        assert set(sig) == {"a", "b", "p", "q", "r"}
        arrived = t > 0.3 - 1e-9
        for label, value in {"a": 1.0, "b": 2.0, "p": 1.0, "q": 2.0}.items():
            np.testing.assert_allclose(sig[label], np.where(arrived, value, 0.5), err_msg=label)
        np.testing.assert_allclose(sig["r"], np.full(t.size, 7.0))
