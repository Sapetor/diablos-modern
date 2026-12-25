"""An inherited sample rate inside a Subsystem on the compiled (hybrid) path.

``DSim.execution_batch`` and ``DSim.run_tuning_simulation`` used to ask
``check_compilability`` about the unflattened block list. Inherited rates are
resolved on the engine's flattened clones only, so a discrete block with
``sampling_time = 0`` inside a Subsystem looked unresolved there and sent the
whole diagram to the interpreter. The check now reads the flattened list.

The interpreter gives the same numbers on most of these diagrams, so every test
asserts which engine ran as well as the values. The expected values come from
hand recursions and from exact matrix-exponential propagation.
"""

import copy

import numpy as np
import pytest
from scipy import signal
from scipy.linalg import expm

T, T_STEP, T_END = 0.1, 0.93, 3.0
NUM_C, DEN_C = [2.0], [1.0, 3.0, 2.0]
NUM_D, DEN_D = [1.05, -1.0], [1.0, -1.0]


def _load(builder, tmp_path):
    from diablos.core.cli import load_diagram

    path = tmp_path / "diagram.diablos"
    builder.save(str(path))
    dsim, _ = load_diagram(str(path))
    return dsim


def _by_fn(dsim, fn):
    """The root-level blocks of type ``fn``, in list order (loading renames blocks)."""
    return [b for b in dsim.blocks_list if b.block_fn == fn]


def _wrap(dsim, *blocks):
    """Group ``blocks`` the way the GUI's Create Subsystem does."""
    subsystem = dsim.create_subsystem_from_selection(list(blocks))
    assert subsystem is not None
    return subsystem


def _run(dsim, sim_time, sim_dt):
    from diablos.core.analysis.resim import harvest_scope_signals

    ok, err = dsim.run_tuning_simulation(sim_time, sim_dt)
    assert ok, err
    data = harvest_scope_signals(dsim)
    t = np.array(data["timeline"], dtype=float).ravel()
    return t, {k: np.array(v, dtype=float).ravel() for k, v in data["signals"].items()}


def _backend(dsim):
    return (dsim.engine.last_solver_diagnostics or {}).get("backend")


def _assert_hybrid(dsim, backend="scipy+hybrid"):
    assert _backend(dsim) == backend, dsim.engine.get_compile_fallback_reason()
    assert dsim.engine.get_compile_fallback_reason() is None


def _flat_block(dsim, fn):
    return next(b for b in dsim.engine.active_blocks_list if b.block_fn == fn)


def _all_blocks(blocks):
    for block in blocks:
        yield block
        yield from _all_blocks(getattr(block, "sub_blocks", None) or [])


# --------------------------------------------------------------------- diagrams


def _staircase():
    """Ramp -> ZOH(0.2) -> y[k] = 0.5 y[k-1] + u[k-1], inherited rate -> Scope."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.1)
    r = b.add_block("Ramp", 100, 100, name="r", params={"slope": 1.0, "delay": 0.0})
    z = b.add_block("ZeroOrderHold", 250, 100, name="z", params={"sampling_time": 0.2})
    d = b.add_block(
        "DiscreteTranFn",
        400,
        100,
        name="d",
        params={"numerator": [1.0], "denominator": [1.0, -0.5], "sampling_time": 0.0},
    )
    sc = b.add_block("Scope", 550, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    b.connect(r, 0, z, 0)
    b.connect(z, 0, d, 0)
    b.connect(d, 0, sc, 0)
    return b


def _staircase_values(period, n):
    """y at t = 0, period, ...: y[k] = 0.5 y[k-1] + u[k-1] with u[k] = k * period."""
    y = [0.0]
    for k in range(1, n):
        y.append(0.5 * y[-1] + (k - 1) * period)
    return np.array(y)


def _assert_staircase(t, y, period=0.2):
    """The held recursion at every output time, between the instants too."""
    expected = _staircase_values(period, int(round(t[-1] / period)) + 1)
    k = np.floor(t / period + 1e-9).astype(int)
    np.testing.assert_allclose(y, expected[k], rtol=0, atol=1e-12)


def _wrap_staircase(dsim, grouping):
    z, d = _by_fn(dsim, "ZeroOrderHold")[0], _by_fn(dsim, "DiscreteTranFn")[0]
    if grouping == "rate enters":
        _wrap(dsim, d)
    elif grouping == "rate leaves":
        _wrap(dsim, z)
    elif grouping == "both inside":
        _wrap(dsim, z, d)
    elif grouping == "siblings":
        _wrap(dsim, z)
        _wrap(dsim, d)
    elif grouping == "leaves and enters nested":
        _wrap(dsim, _wrap(dsim, z))
        _wrap(dsim, _wrap(dsim, d))
    else:
        raise AssertionError(grouping)


def _loop():
    """Step -> Sum -> ZOH(0.1) -> discrete PI, inherited rate -> plant -> feedback."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=T_END, sim_dt=0.01)
    r = b.add_block(
        "Step", 100, 100, name="r", params={"value": 1.0, "delay": T_STEP, "type": "up"}
    )
    e = b.add_block("Sum", 250, 100, name="e", params={"sign": "+-"}, in_ports=2)
    z = b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": T})
    pi = b.add_block(
        "DiscreteTranFn",
        550,
        100,
        name="pi",
        params={"numerator": NUM_D, "denominator": DEN_D, "sampling_time": 0.0},
    )
    g = b.add_block("TranFn", 700, 100, name="g", params={"numerator": NUM_C, "denominator": DEN_C})
    sc = b.add_block(
        "Scope", 850, 100, name="sc", params={"labels": "y, u"}, in_ports=2, out_ports=0
    )
    b.connect(r, 0, e, 0)
    b.connect(e, 0, z, 0)
    b.connect(z, 0, pi, 0)
    b.connect(pi, 0, g, 0)
    b.connect(g, 0, e, 1)
    b.connect(g, 0, sc, 0)
    b.connect(pi, 0, sc, 1)
    return b


def _wrap_loop(dsim, grouping):
    e, z = _by_fn(dsim, "Sum")[0], _by_fn(dsim, "ZeroOrderHold")[0]
    pi, g = _by_fn(dsim, "DiscreteTranFn")[0], _by_fn(dsim, "TranFn")[0]
    if grouping == "one subsystem":
        _wrap(dsim, pi)
    elif grouping == "nested":
        _wrap(dsim, _wrap(dsim, pi))
    elif grouping == "nested, hold in the middle layer":
        _wrap(dsim, _wrap(dsim, pi), z)
    elif grouping == "nested, whole loop inside":
        _wrap(dsim, _wrap(dsim, z, pi), e, g)
    else:
        assert grouping == "flat"


def _exact_loop(query_t):
    """(y, u) of the sampled loop: u[k] from e[kT], held on [kT, (k+1)T)."""
    A, B, C, _ = signal.tf2ss(NUM_C, DEN_C)
    n = A.shape[0]

    def phi_gamma(h):
        M = np.zeros((n + 1, n + 1))
        M[:n, :n], M[:n, n:] = A * h, B * h
        E = expm(M)
        return E[:n, :n], E[:n, n:]

    phi, gamma = phi_gamma(T)
    x, u_prev, e_prev = np.zeros((n, 1)), 0.0, 0.0
    xs, us = [], []
    for k in range(int(round(T_END / T)) + 1):
        e = (1.0 if k * T >= T_STEP else 0.0) - (C @ x).item()
        u = NUM_D[0] * e + NUM_D[1] * e_prev - DEN_D[1] * u_prev
        u_prev, e_prev = u, e
        xs.append(x)
        us.append(u)
        x = phi @ x + gamma * u
    y_out, u_out = [], []
    for t in query_t:
        k = min(int(np.floor(t / T + 1e-9)), len(xs) - 1)
        P, G = phi_gamma(t - k * T)
        y_out.append((C @ (P @ xs[k] + G * us[k])).item())
        u_out.append(us[k])
    return np.array(y_out), np.array(u_out)


# ------------------------------------------------------------------------ tests


@pytest.mark.regression
class TestSampledLoopInSubsystems:
    @pytest.mark.parametrize(
        "grouping",
        [
            "flat",
            "one subsystem",
            "nested",
            "nested, hold in the middle layer",
            "nested, whole loop inside",
        ],
    )
    def test_loop_compiles_and_matches_exact_propagation(self, qapp, tmp_path, grouping):
        dsim = _load(_loop(), tmp_path)
        _wrap_loop(dsim, grouping)
        t, sig = _run(dsim, T_END, 0.01)

        _assert_hybrid(dsim)
        zero_crossing = dsim.engine.last_solver_diagnostics["zero_crossing"]
        assert zero_crossing["n_sample_hits"] == int(round(T_END / T)) + 1
        y, u = _exact_loop(t)
        assert np.max(np.abs(y)) > 0.1  # the loop moves, so the comparison has content
        np.testing.assert_allclose(sig["y"], y, rtol=0, atol=1e-7)
        np.testing.assert_allclose(sig["u"], u, rtol=0, atol=1e-7)

        flat = _load(_loop(), tmp_path)
        t_flat, sig_flat = _run(flat, T_END, 0.01)
        np.testing.assert_array_equal(t, t_flat)
        for label in ("y", "u"):
            np.testing.assert_allclose(sig[label], sig_flat[label], rtol=0, atol=1e-12)


GROUPINGS = [
    "rate enters",
    "rate leaves",
    "both inside",
    "siblings",
    "leaves and enters nested",
]


@pytest.mark.regression
class TestRateCrossesTheBoundary:
    @pytest.mark.parametrize("grouping", GROUPINGS)
    def test_staircase(self, qapp, tmp_path, grouping):
        dsim = _load(_staircase(), tmp_path)
        _wrap_staircase(dsim, grouping)
        t, sig = _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim)
        _assert_staircase(t, sig["y"])

    def test_execution_batch_uses_the_same_check(self, qapp, tmp_path):
        """The GUI's Run goes through execution_init + execution_batch."""
        from diablos.core.analysis.resim import harvest_scope_signals

        dsim = _load(_staircase(), tmp_path)
        _wrap_staircase(dsim, "rate enters")
        dsim.sim_time, dsim.sim_dt = 1.0, 0.1
        assert dsim.execution_init(ask=False), dsim.error_msg
        dsim.execution_batch(defer_plots=True)
        assert dsim.last_solver_type == "Fast (Compiled)"
        _assert_hybrid(dsim)
        data = harvest_scope_signals(dsim)
        _assert_staircase(np.ravel(data["timeline"]), np.ravel(data["signals"]["y"]))

    def test_fixed_step_solver(self, qapp, tmp_path):
        dsim = _load(_staircase(), tmp_path)
        _wrap_staircase(dsim, "rate enters")
        dsim.solver_method = "RK4"
        t, sig = _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim, "fixed_step+hybrid")
        _assert_staircase(t, sig["y"])

    def test_the_fastest_of_two_outer_rates_is_inherited(self, qapp, tmp_path):
        """Proportional PID on ZOH(0.2) - ZOH(0.3), sampled at the faster rate."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=1.2, sim_dt=0.05)
        r = b.add_block("Ramp", 100, 100, name="r", params={"slope": 1.0, "delay": 0.0})
        z1 = b.add_block("ZeroOrderHold", 250, 50, name="z1", params={"sampling_time": 0.2})
        z2 = b.add_block("ZeroOrderHold", 250, 150, name="z2", params={"sampling_time": 0.3})
        p = b.add_block(
            "PID",
            400,
            100,
            name="p",
            params={"Kp": 1.0, "Ki": 0.0, "Kd": 0.0, "sampling_time": 0.0},
            in_ports=2,
        )
        sc = b.add_block(
            "Scope", 550, 100, name="sc", params={"labels": "u"}, in_ports=1, out_ports=0
        )
        b.connect(r, 0, z1, 0)
        b.connect(r, 0, z2, 0)
        b.connect(z1, 0, p, 0)
        b.connect(z2, 0, p, 1)
        b.connect(p, 0, sc, 0)

        dsim = _load(b, tmp_path)
        _wrap(dsim, _by_fn(dsim, "PID")[0])
        t, sig = _run(dsim, 1.2, 0.05)
        _assert_hybrid(dsim)
        assert _flat_block(dsim, "PID").effective_sample_time == pytest.approx(0.2)
        t_k = 0.2 * np.floor(t / 0.2 + 1e-9)
        expected = t_k - 0.3 * np.floor(t_k / 0.3 + 1e-9)
        np.testing.assert_allclose(sig["u"], expected, rtol=0, atol=1e-12)

    def test_stochastic_block_inherits_its_clock(self, qapp, tmp_path):
        """Lossless PacketLoss: its output is the ZOH staircase it is fed."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=1.0, sim_dt=0.1)
        r = b.add_block("Ramp", 100, 100, name="r", params={"slope": 1.0, "delay": 0.0})
        z = b.add_block("ZeroOrderHold", 250, 100, name="z", params={"sampling_time": 0.2})
        p = b.add_block(
            "PacketLoss",
            400,
            100,
            name="p",
            params={"loss_prob": 0.0, "sample_time": 0.0, "seed": 3},
        )
        sc = b.add_block(
            "Scope", 550, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0
        )
        b.connect(r, 0, z, 0)
        b.connect(z, 0, p, 0)
        b.connect(p, 0, sc, 0)

        dsim = _load(b, tmp_path)
        _wrap(dsim, _by_fn(dsim, "PacketLoss")[0])
        t, sig = _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim)
        np.testing.assert_allclose(sig["y"], 0.2 * np.floor(t / 0.2 + 1e-9), rtol=0, atol=1e-12)


@pytest.mark.regression
class TestUnresolvedRateStillFallsBack:
    @staticmethod
    def _drop_hold(dsim):
        """Remove the ZOH and wire the Ramp straight to the discrete block."""
        r, d = _by_fn(dsim, "Ramp")[0], _by_fn(dsim, "DiscreteTranFn")[0]
        dsim.remove_block_and_lines(_by_fn(dsim, "ZeroOrderHold")[0])
        dsim.add_line((r.name, 0, r.out_coords[0]), (d.name, 0, d.in_coords[0]))
        return d

    @staticmethod
    def _assert_unresolved(dsim, subsystem, block, t, y):
        """Interpreter run, one recursion per solver step, with the block's path named."""
        assert _backend(dsim) is None
        assert not dsim.engine.last_solver_diagnostics  # no failed compiled attempt either
        reason = dsim.engine.get_compile_fallback_reason()
        assert reason.startswith(f"{subsystem.name}/{block.name} (DiscreteTranFn)")
        assert "unresolved" in reason
        expected = [0.0]
        for u_prev in t[:-1]:
            expected.append(0.5 * expected[-1] + u_prev)
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-12)

    def test_no_upstream_rate(self, qapp, tmp_path):
        dsim = _load(_staircase(), tmp_path)
        d = self._drop_hold(dsim)
        subsystem = _wrap(dsim, d)
        t, sig = _run(dsim, 1.0, 0.1)
        self._assert_unresolved(dsim, subsystem, d, t, sig["y"])

    def test_rate_left_over_from_an_earlier_flat_run(self, qapp, tmp_path):
        """The flat run stamps 0.2 on the original block. After the ZOH is gone
        that number is stale and must not let the diagram through the check."""
        dsim = _load(_staircase(), tmp_path)
        _run(dsim, 1.0, 0.1)
        d = self._drop_hold(dsim)
        subsystem = _wrap(dsim, d)
        assert d.effective_sample_time == pytest.approx(0.2)  # stale
        t, sig = _run(dsim, 1.0, 0.1)
        self._assert_unresolved(dsim, subsystem, d, t, sig["y"])


@pytest.mark.regression
class TestDiagramAndCache:
    @staticmethod
    def _snapshot(dsim):
        root, _ = dsim.get_root_context()
        return [
            (id(b), b.name, copy.deepcopy(b.params), b.effective_sample_time)
            for b in _all_blocks(root)
        ]

    def test_the_user_diagram_is_not_changed(self, qapp, tmp_path):
        dsim = _load(_staircase(), tmp_path)
        _wrap_staircase(dsim, "leaves and enters nested")
        # Initialization derives b_type and exec_params on the originals, with or
        # without a compilability check, so the snapshot is taken after it.
        dsim.sim_time, dsim.sim_dt = 1.0, 0.1
        assert dsim.execution_init(ask=False), dsim.error_msg
        serialized, blocks = copy.deepcopy(dsim.serialize()), self._snapshot(dsim)
        inner = [b for b in _all_blocks(dsim.blocks_list) if b not in dsim.blocks_list]
        assert {"ZeroOrderHold", "DiscreteTranFn"} <= {b.block_fn for b in inner}

        assert dsim._is_compilable(dsim.blocks_list)
        np.testing.assert_equal(dsim.serialize(), serialized)
        np.testing.assert_equal(self._snapshot(dsim), blocks)

        _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim)
        np.testing.assert_equal(dsim.serialize(), serialized)
        np.testing.assert_equal(self._snapshot(dsim), blocks)
        assert all(b.effective_sample_time == -1.0 for b in inner)
        assert _flat_block(dsim, "DiscreteTranFn").effective_sample_time == pytest.approx(0.2)

    def test_a_new_outer_rate_is_not_served_from_the_compile_cache(self, qapp, tmp_path):
        dsim = _load(_staircase(), tmp_path)
        _wrap_staircase(dsim, "rate enters")
        t1, first = _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim)
        hits = dsim.engine.compile_cache_hits
        _, second = _run(dsim, 1.0, 0.1)
        assert dsim.engine.compile_cache_hits == hits + 1
        np.testing.assert_array_equal(first["y"], second["y"])
        _assert_staircase(t1, second["y"])

        _by_fn(dsim, "ZeroOrderHold")[0].params["sampling_time"] = 0.1
        t, third = _run(dsim, 1.0, 0.1)
        _assert_hybrid(dsim)
        _assert_staircase(t, third["y"], period=0.1)


# ------------------------------------------- loops closed through sampled blocks


def _digital_loop(kind):
    """A unit-step loop whose only dynamics are sampled, dt = 0.05.

    "pi and state space": Sum -> PI (0.1) -> x+ = .6x + u, y = .4x -> Sum.
    "hold, pi and plant": Sum -> ZOH (0.2) -> PI -> 0.4/(z - 0.6) -> Sum.
    "hold and gain": Sum -> ZOH (0.1) -> 0.5/(z - 0.5) -> Gain 0.5 -> Sum.
    """
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=2.0, sim_dt=0.05)

    def discrete(num, den, x, ts=0.0):
        params = {"numerator": num, "denominator": den, "sampling_time": ts}
        return b.add_block("DiscreteTranFn", x, 100, name=f"d{x}", params=params)

    r = b.add_block("Step", 100, 100, name="r", params={"value": 1.0, "delay": 0.25, "type": "up"})
    e = b.add_block("Sum", 250, 100, name="e", params={"sign": "+-"}, in_ports=2)
    if kind == "pi and state space":
        plant = {"A": [[0.6]], "B": [[1.0]], "C": [[0.4]], "D": [[0.0]], "sampling_time": 0.0}
        chain = [
            discrete([1.0, -0.6], [1.0, -1.0], 400, ts=0.1),
            b.add_block("DiscreteStateSpace", 550, 100, name="p", params=plant),
        ]
        out = chain[-1]
    elif kind == "hold, pi and plant":
        chain = [
            b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.2}),
            discrete([1.2, -0.8], [1.0, -1.0], 550),
            discrete([0.4], [1.0, -0.6], 700),
        ]
        out = chain[-1]
    else:
        chain = [
            b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.1}),
            discrete([0.5], [1.0, -0.5], 550),
            b.add_block("Gain", 700, 100, name="g", params={"gain": 0.5}),
        ]
        out = chain[1]
    sc = b.add_block("Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    b.connect(r, 0, e, 0)
    for src, dst in zip([e] + chain, chain):
        b.connect(src, 0, dst, 0)
    b.connect(chain[-1], 0, e, 1)
    b.connect(out, 0, sc, 0)
    return b


def _digital_loop_values(kind, t):
    """y of :func:`_digital_loop` at the times ``t``, from its difference equations."""
    period, gain, b0, b1, a, c = {
        "pi and state space": (0.1, 1.0, 1.0, -0.6, 0.6, 0.4),
        "hold, pi and plant": (0.2, 1.0, 1.2, -0.8, 0.6, 0.4),
        "hold and gain": (0.1, 0.5, None, None, 0.5, 0.5),
    }[kind]
    x = u = e_prev = 0.0
    ys = []
    for k in range(int(round(t[-1] / period)) + 1):
        y = c * x
        e = (1.0 if k * period >= 0.25 else 0.0) - gain * y
        u = e if b0 is None else b0 * e + b1 * e_prev + u
        e_prev = e
        x = a * x + u
        ys.append(y)
    return np.array(ys)[np.floor(t / period + 1e-9).astype(int)]


def _feedthrough_cycle():
    """ZOH -> PID (inherits) -> (s + 2)/(s + 1) -> ZOH: no block in the loop delays."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
    r = b.add_block("Step", 100, 100, name="r", params={"value": 1.0, "delay": 0.1, "type": "up"})
    z = b.add_block("ZeroOrderHold", 250, 200, name="z", params={"sampling_time": 0.1})
    gains = {"Kp": 0.5, "Ki": 0.4, "Kd": 0.0, "sampling_time": 0.0}
    p = b.add_block("PID", 400, 100, name="p", params=gains, in_ports=2)
    tf = {"numerator": [1.0, 2.0], "denominator": [1.0, 1.0]}
    g = b.add_block("TranFn", 550, 100, name="g", params=tf)
    sc = b.add_block("Scope", 700, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    b.connect(r, 0, p, 0)
    b.connect(z, 0, p, 1)
    b.connect(p, 0, g, 0)
    b.connect(g, 0, z, 0)
    b.connect(g, 0, sc, 0)
    return b


SAMPLED_FNS = ("ZeroOrderHold", "DiscreteTranFn", "DiscreteStateSpace", "PID")


def _wrap_sampled(dsim, grouping):
    sampled = [b for b in dsim.blocks_list if b.block_fn in SAMPLED_FNS]
    if grouping == "first inside":
        _wrap(dsim, sampled[0])
    elif grouping == "last inside":
        _wrap(dsim, sampled[-1])
    elif grouping == "all inside":
        _wrap(dsim, *sampled)
    elif grouping == "one each, nested":
        for block in sampled:
            _wrap(dsim, _wrap(dsim, block))
    else:
        assert grouping == "flat"


LOOP_GROUPINGS = ["flat", "first inside", "last inside", "all inside", "one each, nested"]


@pytest.mark.regression
class TestLoopThroughSampledBlocksOnly:
    """The strictly proper block's y[k] is latched before any block samples.

    Its output used to appear only at its own update, so the first block of the
    loop sampled y[k-1] and the loop carried one extra period of delay.
    """

    @pytest.mark.parametrize("solver", ["RK45", "RK4"])
    @pytest.mark.parametrize("grouping", LOOP_GROUPINGS)
    @pytest.mark.parametrize("kind", ["pi and state space", "hold, pi and plant", "hold and gain"])
    def test_matches_the_difference_equations(self, qapp, tmp_path, kind, grouping, solver):
        dsim = _load(_digital_loop(kind), tmp_path)
        _wrap_sampled(dsim, grouping)
        dsim.solver_method = solver
        t, sig = _run(dsim, 2.0, 0.05)
        _assert_hybrid(dsim, "scipy+hybrid" if solver == "RK45" else "fixed_step+hybrid")
        expected = _digital_loop_values(kind, t)
        assert np.max(expected) > 0.5
        np.testing.assert_allclose(sig["y"], expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("grouping", LOOP_GROUPINGS)
    def test_a_loop_without_delay_keeps_the_interpreter(self, qapp, tmp_path, grouping):
        """No update order exists, and the compiled answer used to depend on
        which block came first in the list, i.e. on the grouping."""
        dsim = _load(_feedthrough_cycle(), tmp_path)
        _wrap_sampled(dsim, grouping)
        _, sig = _run(dsim, 1.0, 0.05)
        assert _backend(dsim) is None
        reason = dsim.engine.get_compile_fallback_reason()
        assert "feed each other without a delay" in reason
        assert "zeroorderhold" in reason and "pid" in reason

        reference = _load(_feedthrough_cycle(), tmp_path)
        reference.use_fast_solver = False
        _, expected = _run(reference, 1.0, 0.05)
        assert np.max(np.abs(expected["y"])) > 0.5
        np.testing.assert_allclose(sig["y"], expected["y"], rtol=0, atol=1e-12)


# --------------------------------------------------------------- vector signals


def _vector_chain(consumer):
    """Mux(Sine, Ramp) -> ZOH(0.1) -> 2x2 system, inherited rate -> Demux -> consumer.

    A Hysteresis -> ZOH(0.1) branch shares the diagram: its relay starts high.
    """
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
    sine = {"amplitude": 1.0, "omega": 3.0, "init_angle": 0.4}
    s1 = b.add_block("Sine", 100, 50, name="s1", params=sine)
    s2 = b.add_block("Ramp", 100, 150, name="s2", params={"slope": 1.0, "delay": 0.0})
    m = b.add_block("Mux", 250, 100, name="m", in_ports=2)
    z = b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.1})
    eye, zero = [[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]
    system = {"A": [[0.5, 0.1], [0.0, 0.3]], "B": eye, "C": eye, "D": zero, "sampling_time": 0.0}
    d = b.add_block("DiscreteStateSpace", 550, 100, name="d", params=system)
    x = b.add_block("Demux", 700, 100, name="x", params={"output_shape": 1}, out_ports=2)
    if consumer == "Sum":
        c = b.add_block("Sum", 850, 100, name="c", params={"sign": "++"}, in_ports=2)
    else:
        c = b.add_block("Mux", 850, 100, name="c", in_ports=2)
    f = b.add_block("Gain", 1000, 100, name="f", params={"gain": 1.0})
    sc = b.add_block("Scope", 1150, 100, name="sc", in_ports=1, out_ports=0)
    k = b.add_block("Constant", 100, 300, name="k", params={"value": 1.0})
    relay = {"upper": 0.5, "lower": -0.5, "high": 2.0, "low": -2.0}
    h = b.add_block("Hysteresis", 250, 300, name="h", params=relay)
    zh = b.add_block("ZeroOrderHold", 400, 300, name="zh", params={"sampling_time": 0.1})
    sh = b.add_block(
        "Scope", 550, 300, name="sh", params={"labels": "relay"}, in_ports=1, out_ports=0
    )
    for src, sp, dst, dp in [
        (s1, 0, m, 0),
        (s2, 0, m, 1),
        (m, 0, z, 0),
        (z, 0, d, 0),
        (d, 0, x, 0),
        (x, 0, c, 0),
        (x, 1, c, 1),
        (c, 0, f, 0),
        (f, 0, sc, 0),
        (k, 0, h, 0),
        (h, 0, zh, 0),
        (zh, 0, sh, 0),
    ]:
        b.connect(src, sp, dst, dp)
    return b


@pytest.mark.regression
class TestVectorSampledSignals:
    """Before its first sample a holder used to publish a scalar 0, which a
    Demux behind it split into empty slices; the compiled run then failed."""

    @pytest.mark.parametrize("consumer", ["Sum", "Mux"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_demux_behind_a_sampled_vector(self, qapp, tmp_path, consumer, nested):
        dsim = _load(_vector_chain(consumer), tmp_path)
        if nested:
            _wrap(dsim, _by_fn(dsim, "DiscreteStateSpace")[0])
        t, sig = _run(dsim, 1.0, 0.05)
        _assert_hybrid(dsim)

        A, x, rows = np.array([[0.5, 0.1], [0.0, 0.3]]), np.zeros(2), []
        for k in range(11):
            rows.append(x)
            x = A @ x + np.array([np.sin(3.0 * 0.1 * k + 0.4), 0.1 * k])
        expected = np.array(rows)[np.floor(t / 0.1 + 1e-9).astype(int)]
        np.testing.assert_allclose(sig.pop("relay"), 2.0, rtol=0, atol=0)
        got = np.array(list(sig.values())).T
        if consumer == "Sum":
            expected = expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


@pytest.mark.regression
class TestInterpreterRescuesAFailedCompiledRun:
    """The compiled run's error must not mark the completed interpreter run as failed."""

    @staticmethod
    def _failing(dsim, monkeypatch):
        def fail(*args, **kwargs):
            dsim.engine.compiled_run_cancelled = False
            dsim.engine.error_msg = "Compiled simulation failed: ValueError: boom"
            return False

        monkeypatch.setattr(dsim.engine, "run_compiled_simulation", fail)

    def test_headless_run(self, qapp, tmp_path, monkeypatch):
        dsim = _load(_staircase(), tmp_path)
        self._failing(dsim, monkeypatch)
        t, sig = _run(dsim, 1.0, 0.1)  # asserts success
        assert dsim.error_msg == ""
        _assert_staircase(t, sig["y"])

    def test_batch_run(self, qapp, tmp_path, monkeypatch):
        dsim = _load(_staircase(), tmp_path)
        self._failing(dsim, monkeypatch)
        dsim.sim_time, dsim.sim_dt = 1.0, 0.1
        assert dsim.execution_init(ask=False), dsim.error_msg
        dsim.execution_batch(defer_plots=True)
        assert dsim.last_solver_type == "Standard (Interpreter)"
        assert dsim.error_msg == ""  # the GUI reports a failed run when this is set
