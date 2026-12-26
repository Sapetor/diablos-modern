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

    def test_demux_behind_a_hold(self, qapp, tmp_path):
        """A ZOH feeds through, so its width is known only from its input."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        for name, value in (("one", 1.0), ("two", 2.0)):
            b.add_block("Constant", 100, 100, name=name, params={"value": value})
        b.add_block("Mux", 250, 100, name="m", in_ports=2)
        b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.1})
        b.add_block("Demux", 550, 100, name="x", params={"output_shape": 1}, out_ports=2)
        b.add_block("Sum", 700, 100, name="c", params={"sign": "+-"}, in_ports=2)
        b.add_block("Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
        for src, sp, dst, dp in [
            ("one", 0, "m", 0),
            ("two", 0, "m", 1),
            ("m", 0, "z", 0),
            ("z", 0, "x", 0),
            ("x", 0, "c", 0),
            ("x", 1, "c", 1),
            ("c", 0, "sc", 0),
        ]:
            b.connect(src, sp, dst, dp)
        dsim = _load(b, tmp_path)
        _, sig = _run(dsim, 1.0, 0.05)
        _assert_hybrid(dsim)
        np.testing.assert_array_equal(sig["y"], -1.0)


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

    @pytest.mark.parametrize("next_step", ["real-time run", "new diagram"])
    def test_the_reason_does_not_outlive_its_run(self, qapp, tmp_path, monkeypatch, next_step):
        dsim = _load(_staircase(), tmp_path)
        self._failing(dsim, monkeypatch)
        _run(dsim, 1.0, 0.1)
        assert "boom" in dsim.engine.get_compile_fallback_reason()
        if next_step == "new diagram":
            dsim.new_diagram()
        else:
            assert dsim.execution_init(ask=False), dsim.error_msg
        assert dsim.engine.get_compile_fallback_reason() is None

    @staticmethod
    def _with_a_probe(nested):
        """A FieldProbe whose position is a workspace variable, beside a recorded signal."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        r = b.add_block("Ramp", 100, 100, name="r", params={"slope": 1.0, "delay": 0.0})
        out = r
        if nested:
            z = b.add_block("ZeroOrderHold", 250, 100, name="z", params={"sampling_time": 0.1})
            tf = {"numerator": [1.0], "denominator": [1.0, -0.5], "sampling_time": 0.0}
            out = b.add_block("DiscreteTranFn", 400, 100, name="d", params=tf)
            b.connect(r, 0, z, 0)
            b.connect(z, 0, out, 0)
        sc = b.add_block(
            "Scope", 550, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0
        )
        m = b.add_block("Mux", 250, 250, name="m", in_ports=2)
        f = b.add_block("FieldProbe", 400, 250, name="f", params={"position": "p0"})
        sp = b.add_block(
            "Scope", 550, 250, name="sp", params={"labels": "probe"}, in_ports=1, out_ports=0
        )
        b.connect(out, 0, sc, 0)
        b.connect(r, 0, m, 0)
        b.connect(r, 0, m, 1)
        b.connect(m, 0, f, 0)
        b.connect(f, 0, sp, 0)
        return b

    def _load_failing_replay(self, tmp_path, monkeypatch, nested):
        """The solve succeeds, then the probe's replay handler raises at the
        third output point, after the Scopes recorded samples."""
        from diablos.core.engine import replay_handlers

        def fail(step, block, inputs, handler=replay_handlers.REPLAY_HANDLERS["Fieldprobe"]):
            if step.t > 0.09:
                raise ValueError("boom in p0")
            return handler(step, block, inputs)

        monkeypatch.setitem(replay_handlers.REPLAY_HANDLERS, "Fieldprobe", fail)
        dsim = _load(self._with_a_probe(nested), tmp_path)
        dsim.workspace.variables["p0"] = 0.5
        if nested:
            _wrap(dsim, _by_fn(dsim, "DiscreteTranFn")[0])
        return dsim

    @pytest.mark.parametrize("nested", [False, True])
    def test_a_workspace_variable_reaches_the_replay(self, qapp, tmp_path, nested):
        """The replay read the variable's name and the whole run fell back."""
        dsim = _load(self._with_a_probe(nested), tmp_path)
        dsim.workspace.variables["p0"] = 0.5
        if nested:
            _wrap(dsim, _by_fn(dsim, "DiscreteTranFn")[0])
        t, sig = _run(dsim, 1.0, 0.05)
        assert dsim.engine.get_compile_fallback_reason() is None
        np.testing.assert_allclose(sig["probe"], t, rtol=0, atol=1e-12)

    @staticmethod
    def _assert_rescued(dsim, t, sig, nested):
        np.testing.assert_allclose(t, 0.05 * np.arange(21), rtol=0, atol=1e-12)
        assert sig["y"].shape == sig["probe"].shape == t.shape
        np.testing.assert_allclose(sig["probe"], t, rtol=0, atol=1e-12)
        if nested:
            _assert_staircase(t, sig["y"], period=0.1)
        else:
            np.testing.assert_allclose(sig["y"], t, rtol=0, atol=1e-12)
        assert dsim.engine.last_solver_diagnostics["failure_stage"] == "exception"
        assert "p0" in dsim.engine.get_compile_fallback_reason()

    @pytest.mark.parametrize("nested", [False, True])
    def test_failure_in_the_replay_keeps_every_sample(self, qapp, tmp_path, monkeypatch, nested):
        """The replay had already overwritten the Scope histories, so the
        interpreter's traces came out one sample short and one step early."""
        dsim = self._load_failing_replay(tmp_path, monkeypatch, nested)
        for _ in range(2):  # a second run starts from what the first one left
            t, sig = _run(dsim, 1.0, 0.05)
            self._assert_rescued(dsim, t, sig, nested)

        dsim.workspace.variables["p0"] = 0.25
        dsim.use_fast_solver = False
        _run(dsim, 1.0, 0.05)
        assert dsim.engine.get_compile_fallback_reason() is None  # not the old failure

    @pytest.mark.parametrize("nested", [False, True])
    def test_batch_run_keeps_every_sample_and_the_reason(self, qapp, tmp_path, monkeypatch, nested):
        from diablos.core.analysis.resim import harvest_scope_signals

        dsim = self._load_failing_replay(tmp_path, monkeypatch, nested)
        dsim.sim_time, dsim.sim_dt = 1.0, 0.05
        assert dsim.execution_init(ask=False), dsim.error_msg
        dsim.execution_batch(defer_plots=True)
        assert dsim.error_msg == ""
        assert dsim.last_solver_type == "Standard (Interpreter)"
        data = harvest_scope_signals(dsim)
        sig = {k: np.ravel(v) for k, v in data["signals"].items()}
        self._assert_rescued(dsim, np.ravel(data["timeline"]), sig, nested)
        # What the GUI appends to "Simulation finished [Standard (Interpreter)]".
        summary = dsim.last_solver_diagnostics_summary
        assert summary.startswith("fast solver failed") and "p0" in summary


# ------------------------------------------------ relays behind sampled signals


RELAY = {"upper": 0.5, "lower": -0.5, "high": 1.0, "low": -1.0}


def _relay_values(u, relay=RELAY):
    """The relay rule applied to the samples ``u``, starting low."""
    state, out = relay["low"], []
    for value in u:
        if value >= relay["upper"]:
            state = relay["high"]
        elif value <= relay["lower"]:
            state = relay["low"]
        out.append(state)
    return np.array(out)


def _at_samples(values, t, period=0.1):
    return np.asarray(values)[np.floor(t / period + 1e-9).astype(int)]


def _sine_filter_relay():
    """Sine -> ZOH(0.1) -> (z + .2)/(z - .2), inherited rate -> relay -> Scope."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=2.0, sim_dt=0.05)
    sine = {"amplitude": 2.0, "omega": 2.0 * np.pi, "init_angle": 0.1}
    s = b.add_block("Sine", 100, 100, name="s", params=sine)
    z = b.add_block("ZeroOrderHold", 250, 100, name="z", params={"sampling_time": 0.1})
    tf = {"numerator": [1.0, 0.2], "denominator": [1.0, -0.2], "sampling_time": 0.0}
    d = b.add_block("DiscreteTranFn", 400, 100, name="d", params=tf)
    h = b.add_block("Hysteresis", 550, 100, name="h", params=RELAY)
    sc = b.add_block("Scope", 700, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    for src, dst in [(s, z), (z, d), (d, h), (h, sc)]:
        b.connect(src, 0, dst, 0)
    return b


def _digital_relay_loop():
    """1 -> Sum -> relay -> ZOH(0.1) -> 0.3/(z - 0.9), inherited rate -> Sum."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=3.0, sim_dt=0.05)
    r = b.add_block("Constant", 100, 100, name="r", params={"value": 1.0})
    e = b.add_block("Sum", 250, 100, name="e", params={"sign": "+-"}, in_ports=2)
    relay = {"upper": 0.1, "lower": -0.1, "high": 1.0, "low": 0.0}
    h = b.add_block("Hysteresis", 400, 100, name="h", params=relay)
    z = b.add_block("ZeroOrderHold", 550, 100, name="z", params={"sampling_time": 0.1})
    tf = {"numerator": [0.3], "denominator": [1.0, -0.9], "sampling_time": 0.0}
    d = b.add_block("DiscreteTranFn", 700, 100, name="d", params=tf)
    sc = b.add_block("Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    for src, dst in [(r, e), (e, h), (h, z), (z, d), (d, sc)]:
        b.connect(src, 0, dst, 0)
    b.connect(d, 0, e, 1)
    return b


def _relay_drives_plant():
    """1 -> Sum -> ZOH(0.1) -> PI, inherited rate -> relay (0 or 3) -> 1/(0.5s + 1) -> Sum."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
    r = b.add_block("Constant", 100, 100, name="r", params={"value": 1.0})
    e = b.add_block("Sum", 250, 100, name="e", params={"sign": "+-"}, in_ports=2)
    z = b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.1})
    pi = {"numerator": [2.0, -1.8], "denominator": [1.0, -1.0], "sampling_time": 0.0}
    d = b.add_block("DiscreteTranFn", 550, 100, name="d", params=pi)
    relay = {"upper": 0.1, "lower": -0.1, "high": 3.0, "low": 0.0}
    h = b.add_block("Hysteresis", 700, 100, name="h", params=relay)
    g = b.add_block(
        "TranFn", 850, 100, name="g", params={"numerator": [1.0], "denominator": [0.5, 1.0]}
    )
    sc = b.add_block("Scope", 1000, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    for src, dst in [(r, e), (e, z), (z, d), (d, h), (h, g), (g, sc)]:
        b.connect(src, 0, dst, 0)
    b.connect(g, 0, e, 1)
    return b


@pytest.mark.regression
@pytest.mark.parametrize("solver", ["RK45", "RK4"])
class TestRelayBehindASampledSignal:
    """A sampled signal jumps over the relay's threshold, so the solver has no
    crossing to locate; the relay used to keep its first mode."""

    @staticmethod
    def _run_wrapped(builder, tmp_path, solver, nested, sim_time, sim_dt):
        dsim = _load(builder, tmp_path)
        if nested:
            _wrap(dsim, _by_fn(dsim, "DiscreteTranFn")[0])
        dsim.solver_method = solver
        t, sig = _run(dsim, sim_time, sim_dt)
        _assert_hybrid(dsim, "scipy+hybrid" if solver == "RK45" else "fixed_step+hybrid")
        return t, sig["y"]

    @pytest.mark.parametrize("nested", [False, True])
    def test_open_chain(self, qapp, tmp_path, solver, nested):
        t, y = self._run_wrapped(_sine_filter_relay(), tmp_path, solver, nested, 2.0, 0.05)
        u = 2.0 * np.sin(2.0 * np.pi * 0.1 * np.arange(21) + 0.1)
        v = signal.lfilter([1.0, 0.2], [1.0, -0.2], u)
        expected = _relay_values(v)
        assert np.count_nonzero(np.diff(expected)) == 4
        np.testing.assert_array_equal(y, _at_samples(expected, t))

    @pytest.mark.parametrize("nested", [False, True])
    def test_relay_between_sampled_blocks(self, qapp, tmp_path, solver, nested):
        """The hold behind the relay samples the mode that the plant's new
        output has just caused."""
        t, y = self._run_wrapped(_digital_relay_loop(), tmp_path, solver, nested, 3.0, 0.05)
        state, x, expected = 0.0, 0.0, []
        for _ in range(31):
            expected.append(x)
            if 1.0 - x >= 0.1:
                state = 1.0
            elif 1.0 - x <= -0.1:
                state = 0.0
            x = 0.9 * x + 0.3 * state
        assert 1.1 < max(expected) < 2.0
        np.testing.assert_allclose(y, _at_samples(expected, t), rtol=0, atol=1e-12)

    @pytest.mark.parametrize("nested", [False, True])
    def test_relay_drives_a_continuous_plant(self, qapp, tmp_path, solver, nested):
        t, y = self._run_wrapped(_relay_drives_plant(), tmp_path, solver, nested, 3.0, 0.01)
        x, u, e_prev, state, starts, drives = 0.0, 0.0, 0.0, 0.0, [], []
        for _ in range(31):
            e = 1.0 - x
            u += 2.0 * e - 1.8 * e_prev
            e_prev = e
            state = 3.0 if u >= 0.1 else 0.0 if u <= -0.1 else state
            starts.append(x)
            drives.append(state)
            x = state + (x - state) * np.exp(-0.2)
        assert len(set(drives[5:])) == 2  # it limit-cycles
        k = np.floor(t / 0.1 + 1e-9).astype(int)
        x0, drive = np.array(starts)[k], np.array(drives)[k]
        expected = drive + (x0 - drive) * np.exp(-2.0 * (t - 0.1 * k))
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-7)

    @pytest.mark.parametrize("held_output", [True, False])
    def test_a_mix_of_fresh_and_held_samples_does_not_switch(
        self, qapp, tmp_path, solver, held_output
    ):
        """Both holds carry the same ramp, so their difference is 0 at every
        instant. Between their updates it is 0.1, which must leave no trace.
        A third hold behind the relay settles it before its own update."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
        r = b.add_block("Ramp", 100, 100, name="r", params={"slope": 1.0, "delay": 0.0})
        hold = {"sampling_time": 0.1}
        z1 = b.add_block("ZeroOrderHold", 250, 50, name="z1", params=hold)
        z2 = b.add_block("ZeroOrderHold", 250, 150, name="z2", params=hold)
        e = b.add_block("Sum", 400, 100, name="e", params={"sign": "+-"}, in_ports=2)
        relay = dict(RELAY, upper=0.05, lower=-0.05)
        h = b.add_block("Hysteresis", 550, 100, name="h", params=relay)
        if held_output:
            z3 = b.add_block("ZeroOrderHold", 700, 100, name="z3", params=hold)
        else:
            z3 = b.add_block("Gain", 700, 100, name="z3", params={"gain": 1.0})
        sc = b.add_block(
            "Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0
        )
        for src, dst, port in [(r, z1, 0), (r, z2, 0), (z1, e, 0), (z2, e, 1)]:
            b.connect(src, 0, dst, port)
        for src, dst in [(e, h), (h, z3), (z3, sc)]:
            b.connect(src, 0, dst, 0)
        _, y = self._run_wrapped(b, tmp_path, solver, False, 1.0, 0.05)
        np.testing.assert_array_equal(y, -1.0)

    @pytest.mark.parametrize("delay, ts", [(1.0, 0.1), (0.5, 0.25), (0.7, 0.1), (0.3, 0.1)])
    def test_a_step_at_a_sample_instant(self, qapp, tmp_path, solver, delay, ts):
        """The Step and its sampled copy jump together: their difference stays 0.
        Settled after the edge but before the sample, the relay would see 1."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=2.0, sim_dt=0.05)
        b.add_block("Step", 100, 100, name="s", params={"value": 1.0, "delay": delay, "type": "up"})
        b.add_block("ZeroOrderHold", 250, 150, name="z", params={"sampling_time": ts})
        b.add_block("Sum", 400, 100, name="e", params={"sign": "+-"}, in_ports=2)
        relay = {"upper": 0.7, "lower": -0.7, "high": 1.0, "low": 0.0}
        b.add_block("Hysteresis", 550, 100, name="h", params=relay)
        b.add_block("Integrator", 700, 100, name="x", params={"init_conds": 0.0})
        b.add_block("Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
        for src, dst, port in [
            ("s", "z", 0),
            ("s", "e", 0),
            ("z", "e", 1),
            ("e", "h", 0),
            ("h", "x", 0),
            ("x", "sc", 0),
        ]:
            b.connect(src, 0, dst, port)
        _, y = self._run_wrapped(b, tmp_path, solver, False, 2.0, 0.05)
        # The last RK4 stage before the instant already evaluates the Step's new
        # value, as for any Step: one weight of dt/6, once.
        np.testing.assert_allclose(y, 0.0, atol=1e-9 if solver == "RK45" else 0.05 / 6 + 1e-9)

    def test_relay_switches_between_the_instants_too(self, qapp, tmp_path, solver):
        """A relay on a continuous signal beside a slow hold. The fixed-step
        replay used to show its switches only at the hold's instants."""
        from diablos.core.diagram_builder import DiagramBuilder

        b = DiagramBuilder(sim_time=2.0, sim_dt=0.05)
        sine = {"amplitude": 2.0, "omega": 2.0 * np.pi, "init_angle": 0.1}
        s = b.add_block("Sine", 100, 100, name="s", params=sine)
        h = b.add_block("Hysteresis", 250, 50, name="h", params=RELAY)
        z = b.add_block("ZeroOrderHold", 250, 150, name="z", params={"sampling_time": 0.5})
        params = {"labels": "y, held"}
        sc = b.add_block("Scope", 400, 100, name="sc", params=params, in_ports=2, out_ports=0)
        b.connect(s, 0, h, 0)
        b.connect(s, 0, z, 0)
        b.connect(h, 0, sc, 0)
        b.connect(z, 0, sc, 1)
        t, y = self._run_wrapped(b, tmp_path, solver, False, 2.0, 0.05)
        expected = _relay_values(2.0 * np.sin(2.0 * np.pi * t + 0.1))
        np.testing.assert_array_equal(y, expected)


@pytest.mark.regression
@pytest.mark.parametrize("ts", [0.02, 0.05, 0.1])
def test_euler_relay_loop_beside_an_unrelated_hold(qapp, tmp_path, ts):
    """Thermostat x' = 3 h - x with a relay of band +-0.1 on 1 - x. The hold
    splits the grid; a switch in the step before an instant must be kept."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
    b.add_block("Constant", 0, 0, name="r", params={"value": 1.0})
    b.add_block("Sum", 0, 0, name="e", params={"sign": "+-"}, in_ports=2)
    relay = {"upper": 0.1, "lower": -0.1, "high": 3.0, "low": 0.0}
    b.add_block("Hysteresis", 0, 0, name="h", params=relay)
    b.add_block("Sum", 0, 0, name="dx", params={"sign": "+-"}, in_ports=2)
    b.add_block("Integrator", 0, 0, name="x", params={"init_conds": 0.0})
    sine = {"amplitude": 1.0, "omega": 1.0, "init_angle": 0.0}
    b.add_block("Sine", 0, 0, name="s", params=sine)
    b.add_block("ZeroOrderHold", 0, 0, name="z", params={"sampling_time": ts})
    params = {"labels": "y, other"}
    b.add_block("Scope", 0, 0, name="sc", params=params, in_ports=2, out_ports=0)
    for src, dst, port in [
        ("r", "e", 0),
        ("x", "e", 1),
        ("e", "h", 0),
        ("h", "dx", 0),
        ("x", "dx", 1),
        ("dx", "x", 0),
        ("s", "z", 0),
        ("x", "sc", 0),
        ("z", "sc", 1),
    ]:
        b.connect(src, 0, dst, port)
    dsim = _load(b, tmp_path)
    dsim.solver_method = "Euler"
    _, sig = _run(dsim, 3.0, 0.01)
    _assert_hybrid(dsim, "fixed_step+hybrid")
    x, h, expected, switches = 0.0, 0.0, [], 0
    for _ in range(301):
        expected.append(x)
        new = 3.0 if 1.0 - x >= 0.1 else 0.0 if 1.0 - x <= -0.1 else h
        switches += new != h
        h = new
        x += 0.01 * (h - x)
    assert switches > 5
    np.testing.assert_allclose(sig["y"], expected, rtol=0, atol=1e-12)


# ------------------------------------------------- loops through a lossy channel


def _networked_loop(min_delay, max_delay):
    """1 -> Sum -> ZOH(0.1) -> Gain 0.5 -> NetworkChannel, lossless -> Sum."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
    r = b.add_block("Constant", 100, 100, name="r", params={"value": 1.0})
    e = b.add_block("Sum", 250, 100, name="e", params={"sign": "+-"}, in_ports=2)
    z = b.add_block("ZeroOrderHold", 400, 100, name="z", params={"sampling_time": 0.1})
    g = b.add_block("Gain", 550, 100, name="g", params={"gain": 0.5})
    channel = {"loss_prob": 0.0, "min_delay": min_delay, "max_delay": max_delay}
    n = b.add_block(
        "NetworkChannel", 700, 100, name="n", params=dict(channel, sample_time=0.1, seed=3)
    )
    sc = b.add_block("Scope", 850, 100, name="sc", params={"labels": "y"}, in_ports=1, out_ports=0)
    for src, dst in [(r, e), (e, z), (z, g), (g, n), (n, sc)]:
        b.connect(src, 0, dst, 0)
    b.connect(n, 0, e, 1)
    return b


@pytest.mark.regression
class TestLoopThroughANetworkChannel:
    @pytest.mark.parametrize("solver", ["RK45", "RK4"])
    @pytest.mark.parametrize("min_delay, max_delay", [(0.1, 0.1), (0.06, 0.09), (0.09, 0.06)])
    def test_a_positive_delay_breaks_the_loop(self, qapp, tmp_path, solver, min_delay, max_delay):
        """Every packet arrives at the next instant: y[k+1] = 0.5 (1 - y[k])."""
        dsim = _load(_networked_loop(min_delay, max_delay), tmp_path)
        dsim.solver_method = solver
        t, sig = _run(dsim, 1.0, 0.05)
        _assert_hybrid(dsim, "scipy+hybrid" if solver == "RK45" else "fixed_step+hybrid")
        y = [0.0]
        for _ in range(10):
            y.append(0.5 * (1.0 - y[-1]))
        np.testing.assert_allclose(sig["y"], _at_samples(y, t), rtol=0, atol=1e-12)

    def test_reading_the_output_early_draws_no_random_number(self, qapp, tmp_path):
        """Random latencies of one to three samples, replayed with the block's
        own draws: one per packet for the loss, one for the latency."""
        dsim = _load(_networked_loop(0.1, 0.3), tmp_path)
        t, sig = _run(dsim, 1.0, 0.05)
        _assert_hybrid(dsim)
        rng = np.random.default_rng(3)
        queue, held, y = [], 0.0, []
        for k in range(11):
            for arrival, value in sorted(queue, key=lambda packet: packet[0]):
                if arrival <= 0.1 * k + 1e-9:
                    held = value
            queue = [p for p in queue if p[0] > 0.1 * k + 1e-9]
            y.append(held)
            rng.random()
            queue.append((0.1 * k + rng.uniform(0.1, 0.3), 0.5 * (1.0 - held)))
        assert len(set(np.round(y, 9))) > 3
        np.testing.assert_allclose(sig["y"], _at_samples(y, t), rtol=0, atol=1e-12)

    def test_a_zero_delay_keeps_the_interpreter(self, qapp, tmp_path):
        dsim = _load(_networked_loop(0.0, 0.1), tmp_path)
        _run(dsim, 1.0, 0.05)
        assert _backend(dsim) is None
        assert "feed each other without a delay" in dsim.engine.get_compile_fallback_reason()
