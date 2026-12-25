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
