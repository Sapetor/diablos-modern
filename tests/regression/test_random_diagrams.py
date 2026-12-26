"""Random diagrams run the same on the interpreter, the compiled solver and as
an exported script.

The diagrams (``_random_diagrams.py``) are built so that the interpreter's fixed
step adds no error, which leaves rounding as the only accepted difference. A
failure prints the diagram; ``RandomDiagram(seed, n_blocks, n_loops)`` rebuilds
it. To search further, raise ``DIABLOS_RANDOM_DIAGRAMS`` (seeds per test).
"""

import os

import numpy as np
import pytest

from tests.regression._random_diagrams import DT, T_END, RandomDiagram

SEEDS = int(os.environ.get("DIABLOS_RANDOM_DIAGRAMS", "5"))
TOL = 1e-6


def _run(path, fast):
    from diablos.core.analysis.resim import harvest_scope_signals
    from diablos.core.cli import load_diagram

    dsim, _ = load_diagram(path)
    dsim.use_fast_solver = fast
    ok, err = dsim.run_tuning_simulation(T_END, DT)
    assert ok, err
    reason = dsim.engine.get_compile_fallback_reason()
    assert not fast or reason is None, reason
    data = harvest_scope_signals(dsim)
    return np.ravel(data["timeline"]), {k: np.ravel(v) for k, v in data["signals"].items()}


def _run_script(path):
    from diablos.core.cli import export_python

    out = path.replace(".diablos", ".py")
    export_python(path, out_path=out)
    with open(out, encoding="utf-8") as fp:
        script = {"__name__": "exported"}
        exec(compile(fp.read(), out, "exec"), script)
    t, x_hist = script["simulate"]()
    traces = script["flatten_traces"](script["scope_traces"](t, x_hist))
    return t, {k: np.ravel(v) for k, v in traces.items()}


def _assert_same(diagram, a, b):
    np.testing.assert_allclose(a[0], b[0], atol=1e-12)
    worst = None
    for label in diagram.labels:
        x, y = a[1][label], b[1][label]
        off = ~(np.abs(x - y) <= TOL * (1.0 + np.max(np.abs(x))))
        if off.any():
            first = int(np.argmax(off))
            if worst is None or first < worst[0]:
                worst = first, label, x[first], y[first]
    if worst is not None:
        k, label, x, y = worst
        pytest.fail(f"{label} differs at t={a[0][k]:.6g}: {x!r} and {y!r}\n{diagram.describe()}")


def _check(seeds, tmp_path, second, **shape):
    for seed in seeds:
        diagram = RandomDiagram(seed, **shape)
        path = diagram.save(tmp_path / f"{seed}.diablos")
        try:
            _assert_same(diagram, _run(path, fast=True), second(path))
        except Exception as e:
            raise AssertionError(f"seed {seed}, {shape}:\n{diagram.describe()}") from e


@pytest.mark.regression
@pytest.mark.parametrize("group", range(4))
@pytest.mark.parametrize("n_blocks, n_loops", [(8, 1), (14, 1), (24, 2)])
class TestSolversAgree:
    def test_interpreter_and_compiled_solver(self, qapp, tmp_path, group, n_blocks, n_loops):
        seeds = range(1000 * group, 1000 * group + SEEDS)
        _check(
            seeds,
            tmp_path,
            lambda path: _run(path, fast=False),
            n_blocks=n_blocks,
            n_loops=n_loops,
        )

    def test_compiled_solver_and_exported_script(self, qapp, tmp_path, group, n_blocks, n_loops):
        seeds = range(1000 * group + 500, 1000 * group + 500 + SEEDS)
        _check(seeds, tmp_path, _run_script, n_blocks=n_blocks, n_loops=n_loops, exportable=True)


@pytest.mark.regression
def test_the_generator_covers_what_it_should(qapp):
    diagrams = [RandomDiagram(seed, 14, 1) for seed in range(100)]
    used = {fn for d in diagrams for _name, fn, *_rest in d.blocks}
    assert used >= {
        "Hysteresis",
        "TransportDelay",
        "VariableTransportDelay",
        "FirstOrderHold",
        "RateTransition",
        "ZeroOrderHold",
        "DiscreteTranFn",
        "DiscreteStateSpace",
        "PID",
        "TranFn",
        "StateSpace",
        "Integrator",
        "Deriv",
        "Mux",
        "Demux",
        "Switch",
    }
