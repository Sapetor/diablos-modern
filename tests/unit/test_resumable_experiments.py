"""Interrupted Monte-Carlo ensembles and sweeps continue from ``checkpoint_dir``.

Covers ``src/diablos/core/analysis/checkpoint.py``, the ``state``/``restore``
pairs of the accumulators and the checkpoint half of ``experiment_storage.py``:

  * a run stopped at any index and repeated gives the bytes of a run that was
    never stopped and never used a checkpoint;
  * only the missing simulations are executed;
  * a checkpoint of another experiment, of another format version, or damaged,
    raises before the first simulation and is left as it was;
  * loading never unpickles.

The expected values come from the same call without ``checkpoint_dir``, from an
accumulator that was never saved, or from numbers computed in the test.
"""

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from diablos.api import CheckpointError, load
from diablos.core.analysis import parallel
from diablos.core.analysis import streaming
from diablos.core.analysis.checkpoint import Checkpoint, experiment_fingerprint
from diablos.core.analysis.experiment_storage import ExperimentStorage
from diablos.core.analysis.monte_carlo import MonteCarloRunner
from diablos.core.analysis.streaming import EnsembleAccumulator, SweepAccumulator, reduce_run
from diablos.core.diagram_builder import DiagramBuilder
from tests.unit.test_disk_traces import FINISHED, _assert_same_result, _listing
from tests.unit.test_monte_carlo import _params
from tests.unit.test_scalable_experiments import _synthetic_runs

pytestmark = [pytest.mark.unit, pytest.mark.file_io]

N = 8
MC = dict(seed=5, t=0.2, dt=0.01)


@pytest.fixture
def diagram(qapp, tmp_path):
    """Path of a Noise -> TranFn -> Gain -> Scope diagram; the gain is sampled."""
    b = DiagramBuilder()
    n = b.add_block("Noise", 50, 100, params=_params("Noise"))
    tf = b.add_block("TranFn", 200, 100, params=_params("TranFn"))
    g = b.add_block("Gain", 350, 100, params=_params("Gain", gain=1.0))
    s = b.add_block("Scope", 500, 100, params=_params("Scope"))
    b.connect(n, 0, tf, 0)
    b.connect(tf, 0, g, 0)
    b.connect(g, 0, s, 0)
    path = tmp_path / "noise.diablos"
    b.save(str(path))
    return str(path)


@pytest.fixture
def product(qapp, tmp_path):
    """Path of a Constant -> Gain -> Scope diagram: the output is value * gain."""
    b = DiagramBuilder()
    c = b.add_block("Constant", 50, 100, params=_params("Constant", value=1.0))
    g = b.add_block("Gain", 200, 100, params=_params("Gain", gain=1.0))
    s = b.add_block("Scope", 350, 100, params=_params("Scope"))
    b.connect(c, 0, g, 0)
    b.connect(g, 0, s, 0)
    path = tmp_path / "product.diablos"
    b.save(str(path))
    return str(path)


def _block(sim, block_fn):
    (name,) = [nm for nm in sim.blocks if sim.block_type(nm) == block_fn]
    return name


def _log_uniform(rng):
    return float(10 ** rng.uniform(-1, 1))


def _ensemble(path, n=N, progress_cb=None, cancel_cb=None, sampler=_log_uniform, sim=None, **kw):
    """One ensemble on a freshly loaded diagram, through the runner."""
    sim = sim or load(path)
    kw = {**MC, **kw}
    t, dt = sim._prepare_batch(kw.pop("t"), kw.pop("dt"))
    return MonteCarloRunner(sim.dsim).run(
        n,
        master_seed=kw.pop("seed"),
        sim_time=t,
        sim_dt=dt,
        samplers={(_block(sim, "Gain"), "gain"): sampler},
        progress_cb=progress_cb,
        cancel_cb=cancel_cb,
        **kw,
    )


def _stop_after(k):
    def progress(done, total):
        if done == k:
            raise KeyboardInterrupt

    return progress


def _next_index(folder):
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as npz:
        return json.loads(npz["meta"].tobytes())["next_index"]


def _count_simulations(monkeypatch):
    calls = []
    real = parallel.simulate_and_reduce

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(parallel, "simulate_and_reduce", spy)
    return calls


def _forbid_simulations(monkeypatch):
    def fail(*a, **k):
        pytest.fail("a simulation was started")

    monkeypatch.setattr(parallel, "simulate_and_reduce", fail)


# --------------------------------------------------------- exact resume
@pytest.mark.parametrize("at", [1, 3, 4, 7, 8])
@pytest.mark.parametrize(
    "keep,on_disk", [(True, False), (True, True), (3, False), (3, True), (False, False)]
)
def test_monte_carlo_resumes_exactly(diagram, tmp_path, monkeypatch, at, keep, on_disk):
    """at=8 stops after the last run, before the result is built."""
    want = _ensemble(diagram, keep_traces=keep)
    (sig,) = want["signals"].values()
    assert want["n_ok"] == N and np.ptp(sig["metrics"]["final"]) > 0

    ck = tmp_path / "ck"
    kw = dict(keep_traces=keep, checkpoint_dir=ck, checkpoint_every=3)
    if on_disk:
        kw["trace_dir"] = tmp_path / "traces"
    with pytest.raises(KeyboardInterrupt):
        _ensemble(diagram, progress_cb=_stop_after(at), **kw)
    assert _next_index(ck) == at

    calls = _count_simulations(monkeypatch)
    seen = []
    got = _ensemble(diagram, progress_cb=lambda d, t: seen.append((d, t)), **kw)
    assert len(calls) == N - at
    assert seen == [(i, N) for i in range(at + 1, N + 1)]
    _assert_same_result(got, want)
    assert _listing(ck) == []
    if on_disk:
        assert _listing(tmp_path / "traces") == FINISHED
        on_file = np.load(tmp_path / "traces" / "traces.npy")
        assert on_file[:, 0].tobytes() == sig["runs"].tobytes()
    elif keep:
        (res,) = got["signals"].values()
        assert type(res["runs"]) is np.ndarray


def test_repeating_a_completed_study(diagram, tmp_path):
    """Without trace_dir it is a new study; finished traces are never replaced."""
    out = tmp_path / "out"
    want = _ensemble(diagram, checkpoint_dir=out)
    _assert_same_result(_ensemble(diagram, checkpoint_dir=out), want)
    _ensemble(diagram, checkpoint_dir=out, trace_dir=out)
    before = (out / "traces.npy").read_bytes()
    with pytest.raises(FileExistsError, match="already holds traces"):
        _ensemble(diagram, checkpoint_dir=out, trace_dir=out)
    assert _listing(out) == FINISHED and (out / "traces.npy").read_bytes() == before


def test_every_interruption_of_one_ensemble(diagram, tmp_path):
    """Stopped in every session, in one folder used for both kinds of files."""
    want = _ensemble(diagram)
    out = tmp_path / "out"
    kw = dict(checkpoint_dir=out, trace_dir=out, checkpoint_every=100)
    for at in (2, 3, 6):
        with pytest.raises(KeyboardInterrupt):
            _ensemble(diagram, progress_cb=_stop_after(at), **kw)
        assert _next_index(out) == at
        assert _listing(out) == ["checkpoint.npz", "traces.npy.part"]
    _assert_same_result(_ensemble(diagram, **kw), want)
    assert _listing(out) == FINISHED


def test_uninterrupted_run_with_checkpoints(diagram, tmp_path):
    _assert_same_result(_ensemble(diagram, checkpoint_dir=tmp_path / "ck"), _ensemble(diagram))
    assert _listing(tmp_path / "ck") == []


def _axes(sim, two=False):
    x = {"block": _block(sim, "Gain"), "param": "gain", "values": [0.5, 2.0, -4.0]}
    y = {"block": _block(sim, "Constant"), "param": "value", "values": [3.0, 7.0]}
    return [x, y] if two else [x]


def _sweep(path, two=False, progress_cb=None, **kw):
    from diablos.core.analysis.parameter_sweep import ParameterSweepRunner

    sim = load(path)
    t, dt = sim._prepare_batch(0.2, 0.05)
    return ParameterSweepRunner(sim.dsim).run(
        _axes(sim, two), sim_time=t, sim_dt=dt, progress_cb=progress_cb, **kw
    )


@pytest.mark.parametrize("on_disk", [False, True])
@pytest.mark.parametrize("at", [1, 2, 3])
def test_1d_sweep_resumes_exactly(product, tmp_path, monkeypatch, at, on_disk):
    kw = dict(checkpoint_dir=tmp_path / "ck", checkpoint_every=2)
    if on_disk:
        kw["trace_dir"] = tmp_path / "traces"
    with pytest.raises(KeyboardInterrupt):
        _sweep(product, progress_cb=_stop_after(at), **kw)
    calls = _count_simulations(monkeypatch)
    got = _sweep(product, **kw)
    assert len(calls) == 3 - at
    (sig,) = got["signals"].values()
    family = np.asarray(sig["traces"])
    np.testing.assert_allclose(family[:, -1], [0.5, 2.0, -4.0], rtol=1e-12)
    np.testing.assert_allclose(sig["metrics"]["final"], [0.5, 2.0, -4.0], rtol=1e-12)
    _assert_same_result(got, _sweep(product))
    assert _listing(tmp_path / "ck") == []


@pytest.mark.parametrize("at", [1, 4, 5])
def test_2d_sweep_resumes_exactly(product, tmp_path, monkeypatch, at):
    kw = dict(two=True, checkpoint_dir=tmp_path / "ck", checkpoint_every=2)
    with pytest.raises(KeyboardInterrupt):
        _sweep(product, progress_cb=_stop_after(at), **kw)
    calls = _count_simulations(monkeypatch)
    got = _sweep(product, **kw)
    assert len(calls) == 6 - at
    (sig,) = got["signals"].values()
    want = np.outer([0.5, 2.0, -4.0], [3.0, 7.0])
    np.testing.assert_allclose(sig["metrics"]["final"], want, rtol=1e-12)
    _assert_same_result(got, _sweep(product, two=True))


@pytest.mark.parametrize("first,second", [(2, 2), (1, 2), (2, 1)])
def test_resume_with_a_process_pool(diagram, tmp_path, first, second):
    ck = tmp_path / "ck"
    kw = dict(checkpoint_dir=ck, checkpoint_every=2)
    with pytest.raises(KeyboardInterrupt):
        _ensemble(diagram, progress_cb=_stop_after(4), workers=first, **kw)
    # A pool may finish later runs before run 0, so 0 is possible too.
    assert 0 <= _next_index(ck) <= 4
    got = _ensemble(diagram, workers=second, **kw)
    _assert_same_result(got, _ensemble(diagram))
    assert _listing(ck) == []


@pytest.mark.parametrize("on_disk", [False, True])
def test_resume_after_a_killed_process(diagram, tmp_path, monkeypatch, on_disk):
    """os._exit runs no cleanup, so only the periodic checkpoint is left."""
    ck = tmp_path / "ck"
    script = (
        "import os, sys\n"
        "from tests.unit.test_resumable_experiments import _ensemble\n"
        "_ensemble(sys.argv[1], checkpoint_dir=sys.argv[2], checkpoint_every=2,\n"
        "    trace_dir=sys.argv[3] or None,\n"
        "    progress_cb=lambda d, t: os._exit(7) if d == 5 else None)\n"
    )
    traces = str(tmp_path / "traces") if on_disk else ""
    proc = subprocess.run(
        [sys.executable, "-c", script, diagram, str(ck), traces],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 7, proc.stderr
    assert _next_index(ck) == 4
    calls = _count_simulations(monkeypatch)
    got = _ensemble(diagram, checkpoint_dir=ck, checkpoint_every=2, trace_dir=traces or None)
    assert len(calls) == N - 4
    _assert_same_result(got, _ensemble(diagram))


@pytest.mark.parametrize("on_disk", [False, True])
def test_cancelled_run_returns_a_partial_result_and_resumes(diagram, tmp_path, on_disk):
    done = []
    stop = dict(
        progress_cb=lambda d, t: done.append(d),
        cancel_cb=lambda: len(done) >= 3,
    )
    want_partial = _ensemble(diagram, **stop)
    assert want_partial["n_runs"] == 3
    done.clear()
    kw = dict(checkpoint_dir=tmp_path / "ck", trace_dir=tmp_path / "tr" if on_disk else None)
    partial = _ensemble(diagram, **stop, **kw)
    _assert_same_result(partial, want_partial)
    _assert_same_result(_ensemble(diagram, **kw), _ensemble(diagram))


def test_cancelled_sweep_resumes_over_its_padding(product, tmp_path):
    """The partial result fills the trace file with NaN rows up to the last point."""
    done = []
    kw = dict(checkpoint_dir=tmp_path / "ck", trace_dir=tmp_path / "tr")
    from diablos.core.analysis.parameter_sweep import ParameterSweepRunner

    sim = load(product)
    t, dt = sim._prepare_batch(0.2, 0.05)
    partial = ParameterSweepRunner(sim.dsim).run(
        _axes(sim),
        sim_time=t,
        sim_dt=dt,
        progress_cb=lambda d, t: done.append(d),
        cancel_cb=lambda: len(done) >= 1,
        **kw,
    )
    (sig,) = partial["signals"].values()
    np.testing.assert_allclose(sig["traces"][:, -1], [0.5, np.nan, np.nan])
    _assert_same_result(_sweep(product, **kw), _sweep(product))


def test_cancel_before_the_first_run(diagram, tmp_path):
    kw = dict(checkpoint_dir=tmp_path / "ck", trace_dir=tmp_path / "tr")
    assert _ensemble(diagram, cancel_cb=lambda: True, **kw)["n_runs"] == 0
    assert _next_index(tmp_path / "ck") == 0
    _assert_same_result(_ensemble(diagram, **kw), _ensemble(diagram))


def test_same_object_after_an_interruption(diagram, tmp_path):
    """The diagram is restored, so the second call sees the same experiment."""
    sim = load(diagram)
    before = sim.params(_block(sim, "Gain")), sim.params(_block(sim, "Noise"))
    with pytest.raises(KeyboardInterrupt):
        _ensemble(diagram, sim=sim, progress_cb=_stop_after(2), checkpoint_dir=tmp_path / "ck")
    assert (sim.params(_block(sim, "Gain")), sim.params(_block(sim, "Noise"))) == before
    got = _ensemble(diagram, sim=sim, checkpoint_dir=tmp_path / "ck")
    _assert_same_result(got, _ensemble(diagram))


# --------------------------------------------------------- synthetic records
def _storage(folder, n, acc_of, trace_dir=None, every=100, keep=True):
    storage = ExperimentStorage(
        n, trace_dir, "monte_carlo", Checkpoint(folder, every, {"x": "1"}), keep_traces=keep
    )
    acc = acc_of(storage.store)
    return storage, acc


def _records(runs):
    return [reduce_run(h, keep_signals=True) for h in runs]


def _plain(recs, keep=True):
    acc = EnsembleAccumulator(len(recs), keep)
    for i, rec in enumerate(recs):
        acc.add(i, rec)
    return acc.result()


def _fill(sweep_acc):
    return sweep_acc.fill({"timeline": None, "signals": {}})


def _plain_sweep(recs):
    acc = SweepAccumulator("1d", (len(recs),))
    for i, rec in enumerate(recs):
        acc.add(i, rec)
    return _fill(acc)


def test_gap_after_a_cancelled_pool(tmp_path):
    """The pool reports runs beyond an aborted one; the resume repeats them."""
    recs = _records(_synthetic_runs(n=7))
    n = len(recs)
    storage, acc = _storage(tmp_path, n, lambda st: EnsembleAccumulator(n, True, store=st))
    with storage:
        assert storage.attach(acc) == 0
        for i in (0, 1, 2, 4, 5):
            storage.record(i, recs[i])
        partial = storage.finish(acc.result, "runs")
    assert partial["n_runs"] == 5
    assert _next_index(tmp_path) == 3

    storage, acc = _storage(tmp_path, n, lambda st: EnsembleAccumulator(n, True, store=st))
    with storage:
        start = storage.attach(acc)
        assert start == 3
        for i in range(start, n):
            storage.record(i, recs[i])
        got = storage.finish(acc.result, "runs")
    _assert_same_result(got, _plain(recs))


def test_interrupt_in_the_middle_of_a_fold(diagram, tmp_path, monkeypatch):
    """A half-updated accumulator must not be saved."""
    want = _ensemble(diagram)
    ck = tmp_path / "ck"

    class Numpy:
        folds = 0

        def __getattr__(self, name):
            return getattr(np, name)

        def minimum(self, *a, **k):
            Numpy.folds += 1
            if Numpy.folds == 5:  # run index 5: mean and M2 are already updated
                raise KeyboardInterrupt
            return np.minimum(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(streaming, "np", Numpy())
        with pytest.raises(KeyboardInterrupt):
            _ensemble(diagram, checkpoint_dir=ck, checkpoint_every=2)
    assert _next_index(ck) == 4
    _assert_same_result(_ensemble(diagram, checkpoint_dir=ck, checkpoint_every=2), want)


def _random_runs(case):
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 12)
    runs = [
        {"timeline": t, "signals": {"b": rng.normal(size=12), "a": 1e9 + rng.normal(size=12)}}
        for _ in range(6)
    ]
    if case == "failed first":
        runs[0] = runs[1] = runs[2] = None
    elif case == "all failed":
        runs = [None] * 6
    elif case == "nan":
        runs[1]["signals"]["a"][3] = np.nan
        runs[2]["signals"]["b"][:] = np.inf
    elif case == "no common signal":
        runs[2]["signals"] = {"c": rng.normal(size=12)}
    elif case == "signal lost":
        runs[2]["signals"].pop("a")
    elif case == "shorter":
        runs[2]["signals"]["a"] = runs[2]["signals"]["a"][:7]
    elif case == "empty":
        runs[2]["signals"]["a"] = np.zeros(0)
    return runs


@pytest.mark.parametrize("split", [1, 3, 5])
@pytest.mark.parametrize(
    "case",
    ["failed first", "all failed", "nan", "no common signal", "signal lost", "shorter", "empty"],
)
def test_accumulator_state_round_trip(tmp_path, case, split):
    recs = _records(_random_runs(case))
    n = len(recs)

    def sweep(store):
        return SweepAccumulator("1d", (n,), store=store)

    cases = [
        ("mc", lambda st: EnsembleAccumulator(n, True, store=st), "runs", True, _plain(recs)),
        ("lean", lambda st: EnsembleAccumulator(n, False), "runs", False, _plain(recs, False)),
    ]
    if case != "empty":  # a sweep does not accept a zero-length signal
        cases.append(("sweep", sweep, "traces", True, _plain_sweep(recs)))
    for name, acc_of, key, keep, want in cases:
        for end in (split, n):
            storage, acc = _storage(tmp_path / name, n, acc_of, keep=keep)
            with storage:
                for i in range(storage.attach(acc), end):
                    storage.record(i, recs[i])
                build = acc.result if key == "runs" else lambda acc=acc: _fill(acc)
                got = storage.finish(build, key)
        _assert_same_result(got, want)
        assert _listing(tmp_path / name) == []


# --------------------------------------------------------- rejection
def _interrupted(path, folder, at=2, **kw):
    with pytest.raises(KeyboardInterrupt):
        _ensemble(path, progress_cb=_stop_after(at), checkpoint_dir=folder, **kw)
    return folder / "checkpoint.npz"


def _assert_rejected(monkeypatch, folder, match, call):
    before = {p: hashlib.sha256((folder / p).read_bytes()).hexdigest() for p in _listing(folder)}
    _forbid_simulations(monkeypatch)
    with pytest.raises(CheckpointError, match=match):
        call()
    after = {p: hashlib.sha256((folder / p).read_bytes()).hexdigest() for p in _listing(folder)}
    assert before == after


def _edited(change):
    def make(path):
        sim = load(path)
        change(sim)
        return dict(sim=sim)

    return make


def _set_noise(sim):
    sim.set_param(_block(sim, "Noise"), "sigma", 1.5)


def _edit_file(edit):
    def make(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        edit(data)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        return {}

    return make


def _drop_wire(data):
    data["lines_data"].pop(0)


def _add_block(data):
    (noise,) = [b for b in data["blocks_data"] if b["block_fn"] == "Noise"]
    data["blocks_data"].append({**noise, "sid": 99, "username": "extra"})


def _solver(**kw):
    return _edit_file(lambda data: data["sim_data"].update(kw))


DIFFERENT = {
    "block parameter": (_edited(_set_noise), "diagram"),
    "wire": (_edit_file(_drop_wire), "diagram"),
    "block": (_edit_file(_add_block), "diagram"),
    "workspace": (_edited(lambda s: s.set_variable("K", 2.0)), "workspace"),
    "method": (_solver(solver_method="Radau"), "solver"),
    "rtol": (_solver(rtol=1e-7), "solver"),
    "atol": (_solver(atol=1e-7), "solver"),
    "zero crossing": (_solver(zero_crossing=False), "solver"),
    "seed": (lambda p: dict(seed=6), "seed"),
    "runs": (lambda p: dict(n=N + 1), "n_runs"),
    "t": (lambda p: dict(t=0.3), "horizon"),
    "dt": (lambda p: dict(dt=0.02), "horizon"),
    "keep_traces": (lambda p: dict(keep_traces=3), "traces"),
    "sampler": (lambda p: dict(sampler=lambda rng: 2 * _log_uniform(rng)), "draws"),
    "sampler kind": (lambda p: dict(sampler=(0.1, 10.0)), "draws"),
}


@pytest.mark.parametrize("case", DIFFERENT)
def test_a_different_experiment_is_rejected(diagram, tmp_path, monkeypatch, case):
    make, component = DIFFERENT[case]
    ck = tmp_path / "ck"
    _interrupted(diagram, ck)
    kw = make(diagram)
    _assert_rejected(
        monkeypatch,
        ck,
        rf"differs in: [^)]*\b{component}\b",
        lambda: _ensemble(diagram, checkpoint_dir=ck, **kw),
    )


def test_unreproducible_sampler_is_rejected(diagram, tmp_path, monkeypatch):
    entropy = np.random.default_rng()
    ck = tmp_path / "ck"
    _interrupted(diagram, ck, sampler=lambda rng: entropy.uniform())
    _assert_rejected(
        monkeypatch,
        ck,
        r"differs in: draws\)",
        lambda: _ensemble(diagram, checkpoint_dir=ck, sampler=lambda rng: entropy.uniform()),
    )


@pytest.mark.parametrize("library", ["numpy", "scipy"])
def test_another_library_version_is_rejected(diagram, tmp_path, monkeypatch, library):
    ck = tmp_path / "ck"
    _interrupted(diagram, ck)
    monkeypatch.setattr(sys.modules[library], "__version__", "0.0.1")
    _assert_rejected(
        monkeypatch,
        ck,
        r"differs in: environment\).*0\.0\.1",
        lambda: _ensemble(diagram, checkpoint_dir=ck),
    )


def test_other_sweep_values_are_rejected(product, tmp_path, monkeypatch):
    ck = tmp_path / "ck"
    with pytest.raises(KeyboardInterrupt):
        _sweep(product, progress_cb=_stop_after(1), checkpoint_dir=ck)
    monkeypatch.setitem(globals(), "_axes", lambda sim, two, real=_axes: _scaled(real(sim, two)))
    _assert_rejected(monkeypatch, ck, "axes", lambda: _sweep(product, two=False, checkpoint_dir=ck))


def _scaled(axes):
    axes[0]["values"][2] = np.nextafter(axes[0]["values"][2], 0.0)
    return axes


def test_edited_user_block_is_rejected(qapp, tmp_path, monkeypatch):
    from diablos.core import user_blocks as ub
    from tests.unit.test_user_blocks import GOOD_BLOCK

    folder = tmp_path / "user_blocks"
    folder.mkdir()
    source = folder / "scale.py"
    code = GOOD_BLOCK.format(cls="ResumeScaleBlock", name="ResumeScale", category="Math", gain=2.0)
    source.write_text(code)
    monkeypatch.setenv(ub.BLOCKS_ENV_VAR, str(folder))
    b = DiagramBuilder()
    c = b.add_block("Constant", 50, 100, params=_params("Constant", value=1.5))
    u = b.add_block("ResumeScale", 200, 100, params={"gain": 2.0})
    s = b.add_block("Scope", 350, 100, params=_params("Scope"))
    b.connect(c, 0, u, 0)
    b.connect(u, 0, s, 0)
    path = str(tmp_path / "user.diablos")
    b.save(path)

    def ensemble(**kw):
        sim = load(path)
        t, dt = sim._prepare_batch(0.1, 0.05)
        return MonteCarloRunner(sim.dsim).run(
            3, sim_time=t, sim_dt=dt, checkpoint_dir=tmp_path / "ck", **kw
        )

    with pytest.raises(KeyboardInterrupt):
        ensemble(progress_cb=_stop_after(1))
    source.write_text(code + "# edited\n")
    with monkeypatch.context() as m:
        _assert_rejected(m, tmp_path / "ck", r"user_blocks\)", ensemble)
    source.write_text(code)
    (sig,) = ensemble()["signals"].values()
    np.testing.assert_allclose(sig["mean"], 3.0)


def _write_series(path, value):
    path.write_text(f"t,u,y\n0,1,{value}\n0.5,1,{value}\n1,1,{value}\n")


def _file_diagram(folder, data_file, block_fn="FromFile"):
    """Path of a <data block> -> Gain -> Scope diagram."""
    b = DiagramBuilder()
    f = b.add_block(block_fn, 50, 100, params=_params(block_fn, data_file=data_file))
    g = b.add_block("Gain", 200, 100, params=_params("Gain", gain=1.0))
    s = b.add_block("Scope", 350, 100, params=_params("Scope"))
    b.connect(f, 0, g, 0)
    b.connect(g, 0, s, 0)
    path = str(folder / "file.diablos")
    b.save(path)
    return path


@pytest.mark.parametrize("study", ["monte_carlo", "sweep"])
def test_edited_data_file_is_rejected(qapp, tmp_path, monkeypatch, study):
    data = tmp_path / "ref.csv"
    _write_series(data, 3.0)
    path = _file_diagram(tmp_path, str(data))
    sims = [load(path)]

    def call(**kw):
        sim, target = sims[-1], (_block(sims[-1], "Gain"), "gain")
        if study == "sweep":
            axis = {"block": target[0], "param": target[1], "values": [1.0] * 4}
            return sim.sweep([axis], t=0.2, dt=0.05, checkpoint_dir=tmp_path / "ck", **kw)
        samplers = {target: (1.0, 1.0)}
        return sim.monte_carlo(
            4, t=0.2, dt=0.05, samplers=samplers, checkpoint_dir=tmp_path / "ck", **kw
        )

    real, calls = parallel.simulate_and_reduce, []

    def stop_at_third(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(parallel, "simulate_and_reduce", stop_at_third)
        with pytest.raises(KeyboardInterrupt):
            call()
    _write_series(data, 5.0)
    for sim in (sims[0], load(path)):  # same session, new session
        sims.append(sim)
        with monkeypatch.context() as m:
            _assert_rejected(m, tmp_path / "ck", r"differs in: data_files\)", call)
    data.unlink()
    with monkeypatch.context() as m:
        _assert_rejected(m, tmp_path / "ck", r"differs in: data_files\)", call)
    _write_series(data, 3.0)
    sims.append(sims[0])
    (sig,) = call()["signals"].values()
    np.testing.assert_allclose(sig["metrics"]["final"], [3.0] * 4)


@pytest.mark.parametrize("block_fn", ["FromFile", "SystemIdentification", "DataFit"])
def test_every_data_block_ties_the_fingerprint_to_its_file(qapp, tmp_path, block_fn):
    data = tmp_path / "ref.csv"
    dsim = load(_file_diagram(tmp_path, str(data), block_fn)).dsim

    def digest():
        return experiment_fingerprint(dsim, 1.0, 0.1, [])

    seen = [digest()]
    for value in (1.0, 2.0):
        _write_series(data, value)
        assert digest() == digest()
        seen.append(digest())
    assert len({fp["data_files"] for fp in seen}) == 3
    assert len({json.dumps({**fp, "data_files": None}) for fp in seen}) == 1


def test_data_file_given_by_a_workspace_variable(qapp, tmp_path):
    data = tmp_path / "ref.csv"
    _write_series(data, 1.0)
    sim = load(_file_diagram(tmp_path, "REF"))
    sim.set_variable("REF", str(data))
    before = experiment_fingerprint(sim.dsim, 1.0, 0.1, [])
    _write_series(data, 2.0)
    after = experiment_fingerprint(sim.dsim, 1.0, 0.1, [])
    assert [k for k in before if before[k] != after[k]] == ["data_files"]


def test_text_data_file_that_exists_only_compressed(qapp, tmp_path):
    """np.loadtxt("ref.txt") reads ref.txt.gz when there is no ref.txt."""
    sim = load(_file_diagram(tmp_path, str(tmp_path / "ref.txt")))
    seen = []
    for value in (1.0, 2.0):
        with gzip.open(tmp_path / "ref.txt.gz", "wt") as fh:
            fh.write(f"0 {value}\n1 {value}\n")
        ens = sim.monte_carlo(1, t=0.2, dt=0.1)
        (sig,) = ens["signals"].values()
        np.testing.assert_allclose(sig["mean"], value)
        seen.append(experiment_fingerprint(sim.dsim, 1.0, 0.1, [])["data_files"])
    assert seen[0] != seen[1]


def test_data_file_chosen_per_run_through_a_mask(qapp, tmp_path, monkeypatch):
    """The sampled mask parameter names the file; only some runs read each one."""
    from diablos.core.masks import set_mask
    from tests.regression.test_mask_resolution import _subsystem

    files = [tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "unused.csv"]
    for i, f in enumerate(files):
        _write_series(f, 10.0 + i)

    def call(**kw):
        sim = load(_file_diagram(tmp_path, str(files[0])))  # one file block outside
        inner = load(_file_diagram(tmp_path, "path")).dsim
        (scope,) = [b for b in inner.blocks_list if b.block_fn == "Scope"]
        scope.params["labels"] = "inner"
        sub = _subsystem(qapp, "Sub", inner.blocks_list, inner.line_list)
        spec = {"name": "path", "type": "string", "default": str(files[2])}
        set_mask(sub, {"name": "Sub", "parameters": [spec]})
        sim.dsim.blocks_list.append(sub)
        samplers = {("Sub", "path"): lambda rng: str(files[int(rng.integers(2))])}
        ens = sim.monte_carlo(6, seed=3, t=0.2, dt=0.1, samplers=samplers, **kw)
        return ens["signals"]["inner"]["metrics"]["final"]

    want = call()
    assert set(want) == {10.0, 11.0}  # the engine reads the sampled files

    ck, real, calls = tmp_path / "ck", parallel.simulate_and_reduce, []

    def stop_at_third(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(parallel, "simulate_and_reduce", stop_at_third)
        with pytest.raises(KeyboardInterrupt):
            call(checkpoint_dir=ck)
    _write_series(files[1], 99.0)
    with monkeypatch.context() as m:
        _assert_rejected(m, ck, r"data_files\)", lambda: call(checkpoint_dir=ck))
    _write_series(files[1], 11.0)
    _write_series(files[2], 99.0)  # no run reads this one
    np.testing.assert_array_equal(call(checkpoint_dir=ck), want)


@pytest.mark.parametrize("workers,checkpointed", [(1, True), (2, False), (2, True)])
def test_sampler_that_reuses_its_buffer(diagram, tmp_path, workers, checkpointed):
    """Each run gets the value drawn for it, not the last one written."""

    def reusing():
        buf = np.zeros(1)

        def sampler(rng):
            buf[0] = _log_uniform(rng)
            return buf

        return sampler

    kw = dict(checkpoint_dir=tmp_path / "ck") if checkpointed else {}
    got = _ensemble(diagram, sampler=reusing(), workers=workers, **kw)
    _assert_same_result(got, _ensemble(diagram, sampler=lambda rng: np.array([_log_uniform(rng)])))


def test_appearance_and_earlier_runs_do_not_matter(diagram, tmp_path):
    want = _ensemble(diagram)
    ck = tmp_path / "ck"
    _interrupted(diagram, ck, at=3)

    def restyle(data):
        for b in data["blocks_data"]:
            b["coords_left"] += 40
            b["coords_top"] += 10
            b["b_color"] = "#123456"
            b["flipped"] = True

    _edit_file(restyle)(diagram)
    sim = load(diagram)
    sim.run(t=0.7, dt=0.02)
    _assert_same_result(_ensemble(diagram, sim=sim, checkpoint_dir=ck), want)


def test_fingerprint_of_a_used_diagram(qapp):
    """A run rewrites ``b_type`` in this example; the experiment is the same."""
    sim = load(os.path.join("examples", "pi_loop_three_plants.diablos"))

    def b_types():
        return [b["b_type"] for b in sim.dsim.serialize_root()["blocks_data"]]

    sim.dsim.use_fast_solver = True
    before, types = experiment_fingerprint(sim.dsim, 1.0, 0.01, []), b_types()
    ok, err = sim.dsim.run_tuning_simulation(0.05, 0.01)
    assert ok, err
    assert b_types() != types
    assert experiment_fingerprint(sim.dsim, 1.0, 0.01, []) == before


def test_a_value_without_a_stable_form_is_refused(diagram, tmp_path, monkeypatch):
    _forbid_simulations(monkeypatch)
    sim = load(diagram)
    sim.set_variable("K", object())
    with pytest.raises(CheckpointError, match="workspace contains .* type object"):
        _ensemble(diagram, sim=sim, checkpoint_dir=tmp_path / "ck")
    assert _listing(tmp_path) == ["noise.diablos"]


@pytest.mark.parametrize("every", [0, -1, 2.5])
def test_bad_checkpoint_every(diagram, tmp_path, every):
    with pytest.raises(ValueError, match="checkpoint_every"):
        _ensemble(diagram, checkpoint_dir=tmp_path / "ck", checkpoint_every=every)
    assert not (tmp_path / "ck").exists()


# --------------------------------------------------------- the file itself
def _rewrite_meta(file, **changes):
    with np.load(file, allow_pickle=False) as npz:
        members = {k: npz[k] for k in npz.files}
    meta = json.loads(members["meta"].tobytes())
    meta.update(changes)
    members["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(file, **members)


@pytest.mark.parametrize(
    "changes,match",
    [({"version": 2}, "format version 2"), ({"format": "other"}, "not a DiaBloS")],
)
def test_other_format_is_rejected(diagram, tmp_path, monkeypatch, changes, match):
    ck = tmp_path / "ck"
    _rewrite_meta(_interrupted(diagram, ck), **changes)
    _assert_rejected(monkeypatch, ck, match, lambda: _ensemble(diagram, checkpoint_dir=ck))


class _Payload:
    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return open, (self.target, "w")


@pytest.mark.parametrize("member", ["meta", "timeline"])
def test_loading_never_unpickles(diagram, tmp_path, monkeypatch, member):
    ck = tmp_path / "ck"
    file = _interrupted(diagram, ck)
    sentinel = tmp_path / "executed"
    with np.load(file, allow_pickle=False) as npz:  # a real one needs no pickle
        members = {k: npz[k] for k in npz.files}
    assert member in members
    members[member] = np.array([_Payload(str(sentinel))], dtype=object)
    np.savez(file, **members)
    with monkeypatch.context() as m:
        _assert_rejected(m, ck, "damaged", lambda: _ensemble(diagram, checkpoint_dir=ck))
    assert not sentinel.exists()
    with np.load(file, allow_pickle=True) as npz:
        npz[member][0].close()
    assert sentinel.exists()  # the payload does work when unpickled


@pytest.mark.parametrize(
    "damage",
    [lambda d: b"", lambda d: d[: len(d) // 2], lambda d: b"junk" * 50, lambda d: d[:-30]],
)
def test_damaged_file_is_not_a_fresh_start(diagram, tmp_path, monkeypatch, damage):
    ck = tmp_path / "ck"
    file = _interrupted(diagram, ck)
    file.write_bytes(damage(file.read_bytes()))
    _assert_rejected(monkeypatch, ck, "damaged", lambda: _ensemble(diagram, checkpoint_dir=ck))


def test_flipped_bits_are_detected(diagram, tmp_path, monkeypatch):
    ck = tmp_path / "ck"
    file = _interrupted(diagram, ck)
    with np.load(file) as npz:
        mean = npz["s0_mean"].tobytes()
    data = bytearray(file.read_bytes())
    data[data.index(mean) + 20] ^= 1
    file.write_bytes(data)
    _assert_rejected(monkeypatch, ck, "damaged", lambda: _ensemble(diagram, checkpoint_dir=ck))


@pytest.mark.parametrize("broken", ["replace", "fsync"])
def test_failed_save_keeps_the_previous_checkpoint(diagram, tmp_path, monkeypatch, caplog, broken):
    want = _ensemble(diagram)
    ck = tmp_path / "ck"
    saved = []
    real = getattr(os, broken)

    def progress(done, total):
        if done == 2:
            saved.append((ck / "checkpoint.npz").read_bytes())

            def fail(*a, **k):
                raise OSError("disk trouble")

            monkeypatch.setattr(os, broken, fail)
        if done == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ensemble(diagram, checkpoint_dir=ck, checkpoint_every=2, progress_cb=progress)
    monkeypatch.setattr(os, broken, real)
    assert "disk trouble" in caplog.text and "first 2 runs" in caplog.text
    assert (ck / "checkpoint.npz").read_bytes() == saved[0]
    assert _listing(ck) == ["checkpoint.npz", "traces.npy.part"]
    _assert_same_result(_ensemble(diagram, checkpoint_dir=ck, checkpoint_every=2), want)


def test_unwritable_folder_fails_before_the_first_run(diagram, tmp_path, monkeypatch):
    _forbid_simulations(monkeypatch)
    (tmp_path / "ck").write_text("a file, not a folder")
    with pytest.raises(OSError):
        _ensemble(diagram, checkpoint_dir=tmp_path / "ck", keep_traces=False)


# --------------------------------------------------------- the trace file
def test_trace_file_must_match_the_checkpoint(diagram, tmp_path, monkeypatch):
    ck, other = tmp_path / "ck", tmp_path / "other"
    _interrupted(diagram, ck, at=3)
    _interrupted(diagram, other, at=3)
    part = ck / "traces.npy.part"
    good = part.read_bytes()

    def rejected(match):
        with monkeypatch.context() as m:
            _assert_rejected(m, ck, match, lambda: _ensemble(diagram, checkpoint_dir=ck))

    part.unlink()
    rejected("does not exist")
    part.write_bytes(good[:-8])
    rejected("shorter")
    part.write_bytes(good[:50])
    rejected("shorter")
    part.write_bytes((other / "traces.npy.part").read_bytes())
    rejected("does not belong")
    part.write_bytes(good)
    (ck / "traces.npy").write_bytes(b"finished")
    rejected("already holds finished traces")
    (ck / "traces.npy").unlink()

    # Rows written after the checkpoint, the last one cut short.
    part.write_bytes(good + os.urandom(len(good) // 2 + 3))
    _assert_same_result(_ensemble(diagram, checkpoint_dir=ck), _ensemble(diagram))


@pytest.mark.parametrize("size", [0, 40, 128, 200])
def test_first_rows_lost_before_any_checkpoint_counted_them(diagram, tmp_path, size):
    ck = tmp_path / "ck"
    assert _ensemble(diagram, cancel_cb=lambda: True, checkpoint_dir=ck)["n_runs"] == 0
    with np.load(ck / "checkpoint.npz") as npz:
        token = json.loads(npz["meta"].tobytes())["trace"]["token"]
    head = (b"DIABLOS-PARTIAL\0" + token.encode()).ljust(128, b"\0") + bytes(range(72))
    (ck / "traces.npy.part").write_bytes(head[:size])
    _assert_same_result(_ensemble(diagram, checkpoint_dir=ck), _ensemble(diagram))


def test_resume_into_a_folder_with_finished_traces(diagram, product, tmp_path, monkeypatch):
    """The error names the changed trace_dir, and both experiments stay intact."""
    finished, mine = tmp_path / "finished", tmp_path / "mine"
    _ensemble(diagram, trace_dir=finished)
    before = (finished / "traces.npy").read_bytes()
    ck = tmp_path / "ck"
    with pytest.raises(KeyboardInterrupt):
        _sweep(product, progress_cb=_stop_after(2), checkpoint_dir=ck, trace_dir=mine)
    with monkeypatch.context() as m:
        _assert_rejected(
            m,
            ck,
            "belong to another experiment, keep them .* trace_dir of the interrupted",
            lambda: _sweep(product, checkpoint_dir=ck, trace_dir=finished),
        )
    assert (finished / "traces.npy").read_bytes() == before
    assert _listing(finished) == FINISHED
    _assert_same_result(_sweep(product, checkpoint_dir=ck, trace_dir=mine), _sweep(product))


def test_failed_final_rename_can_be_resumed(diagram, tmp_path, monkeypatch):
    """The statistics and traces of a complete run survive a failed commit."""
    out = tmp_path / "out"
    kw = dict(checkpoint_dir=out, trace_dir=out)
    real = os.replace

    def refuse(src, dst):
        if str(dst).endswith("traces.npy"):
            raise OSError("disk trouble")
        return real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", refuse)
        with pytest.raises(OSError, match="disk trouble"):
            _ensemble(diagram, **kw)
    with pytest.raises(ValueError):
        np.load(out / "traces.npy.part")  # not mistaken for a finished file
    want = _ensemble(diagram)
    _forbid_simulations(monkeypatch)
    _assert_same_result(_ensemble(diagram, **kw), want)
    assert _listing(out) == FINISHED


# --------------------------------------------------------- public API
def test_documented_script_runs(tmp_path):
    """The study.py of the user guide works as a file, with its worker processes."""
    root = Path(__file__).resolve().parents[2]
    guide = (root / "docs" / "user-guide" / "python-api.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(# study\.py.*?)```", guide, flags=re.S)
    assert "workers=4" in code
    (example,) = re.findall(r'load\("(.*?)"\)', code)
    (tmp_path / "examples").mkdir()
    shutil.copy(root / example, tmp_path / example)
    script = tmp_path / "study.py"
    script.write_text(code.replace("monte_carlo(2000", "monte_carlo(3"), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "3 runs succeeded" in proc.stdout
    assert _listing(tmp_path / "study1") == []


def test_public_api(diagram, product, tmp_path, monkeypatch):
    import diablos.api
    import diablos.core.api

    assert issubclass(CheckpointError, ValueError)
    for module in (diablos.api, diablos.core.api):
        assert "CheckpointError" in module.__all__ and module.CheckpointError is CheckpointError

    real = parallel.simulate_and_reduce
    calls, saved = [], []

    def stop_at_third(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            # Before the interrupt, which saves whatever the interval is.
            saved.append(_next_index(ck))
            raise KeyboardInterrupt
        return real(*a, **k)

    def mc(**kw):
        return load(diagram).monte_carlo(5, **MC, **kw)

    def sweep(**kw):
        sim = load(product)
        return sim.sweep(_axes(sim, two=True), t=0.2, dt=0.05, **kw)

    for name, call, n in (("mc", mc, 5), ("sweep", sweep, 6)):
        want = call()
        ck = tmp_path / name
        monkeypatch.setattr(parallel, "simulate_and_reduce", stop_at_third)
        calls.clear()
        with pytest.raises(KeyboardInterrupt):
            call(checkpoint_dir=str(ck), checkpoint_every=1)
        assert saved.pop() == 2
        assert _next_index(ck) == 2
        got = call(checkpoint_dir=str(ck), checkpoint_every=1)
        assert len(calls) == 3 + n - 2
        monkeypatch.setattr(parallel, "simulate_and_reduce", real)
        _assert_same_result(got, want)
        assert _listing(ck) == []
