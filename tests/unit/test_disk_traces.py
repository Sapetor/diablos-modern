"""Kept experiment traces on disk (``trace_dir``).

Covers ``src/diablos/core/analysis/trace_store.py`` and ``experiment_storage.py``
through the accumulators, both runners and the public API:

  * traces, percentiles and metrics equal the in-memory ones byte for byte;
  * memory does not grow with the number of kept traces;
  * no handle stays open, so Windows can delete the files;
  * nothing is written outside the chosen directory;
  * an interrupted run leaves nothing that reads as a finished one.

Expected values come from matrices built in the test, numpy's own ``.npy``
reader, or the in-memory path, never from the code under test.
"""

import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

from diablos.core.analysis import monte_carlo as monte_carlo_mod
from diablos.core.analysis import parameter_sweep as parameter_sweep_mod
from diablos.core.analysis import trace_store as ts
from diablos.core.analysis.experiment_storage import ExperimentStorage
from diablos.core.analysis.monte_carlo import MonteCarloRunner
from diablos.core.analysis.parameter_sweep import ParameterSweepRunner
from diablos.core.analysis.streaming import EnsembleAccumulator, SweepAccumulator, reduce_run
from diablos.core.analysis.trace_store import DiskTraces, TraceStore
from diablos.core.diagram_builder import DiagramBuilder
from tests.unit.test_monte_carlo import _load, _name_of, _params
from tests.unit.test_scalable_experiments import (
    _gain_scope,
    _noise_tf_scope,
    _old_aggregate,
    _synthetic_runs,
)

pytestmark = [pytest.mark.unit, pytest.mark.file_io]

FINISHED = ["traces.json", "traces.npy"]
MC = dict(master_seed=21, sim_time=0.3, sim_dt=0.01)


def _same_bytes(a, b, label=""):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, label
    assert a.dtype == b.dtype, label
    assert a.tobytes() == b.tobytes(), label


def _assert_same_result(disk, memory):
    """Every key equal, arrays byte for byte."""
    assert disk.keys() == memory.keys()
    for k, want in memory.items():
        if isinstance(want, dict):
            _assert_same_result(disk[k], want)
        elif isinstance(want, np.ndarray):
            _same_bytes(disk[k], want, k)
        else:
            assert disk[k] == want, k


def _listing(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _fold(runs, trace_dir=None, keep_traces=True):
    with ExperimentStorage(len(runs), trace_dir, "monte_carlo") as storage:
        storage.acc = EnsembleAccumulator(len(runs), keep_traces, store=storage.store)
        for i, h in enumerate(runs):
            storage.record(i, reduce_run(h, keep_signals=True))
        return storage.finish(storage.acc.result, "runs")


def _fold_sweep(runs, trace_dir=None):
    with ExperimentStorage(len(runs), trace_dir, "sweep") as storage:
        acc = storage.acc = SweepAccumulator("1d", (len(runs),), store=storage.store)
        for k, h in enumerate(runs):
            storage.record(k, reduce_run(h, keep_signals=True))
        return storage.finish(lambda: acc.fill({"timeline": None, "signals": {}}), "traces")


def _gain_axes(dsim, values):
    return [{"block": _name_of(dsim, "Gain"), "param": "gain", "values": values}]


# --------------------------------------------------------- exact values
@pytest.mark.parametrize("chunk", [1, 25 * 8 * 7, 16 * 1024 * 1024])
def test_ensemble_equals_batch_matrix(tmp_path, monkeypatch, chunk):
    """chunk=1 reads one column per chunk, the second seven, the last all."""
    monkeypatch.setattr(ts, "CHUNK_BYTES", chunk)
    runs = _synthetic_runs()
    res = _fold(runs, tmp_path / "out")
    ok = [i for i, r in enumerate(runs) if r is not None]
    on_file = np.load(tmp_path / "out" / "traces.npy")
    meta = json.loads((tmp_path / "out" / "traces.json").read_text())
    assert meta["signals"] == ["a", "b"] and meta["row_index"] == ok
    assert meta["timeline"] == runs[0]["timeline"].tolist()
    for s, nm in enumerate(["a", "b"]):
        full = np.vstack([runs[i]["signals"][nm] for i in ok])
        sig = res["signals"][nm]
        assert isinstance(sig["runs"], DiskTraces)
        _same_bytes(sig["runs"], full)
        _same_bytes(on_file[:, s], full)
        for key, q in (("p5", 5), ("p50", 50), ("p95", 95)):
            _same_bytes(sig[key], np.percentile(full, q, axis=0), key)
    _assert_same_result(res, _fold(runs))


@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 9), (2, 5), (7, 1), (40, 33)])
@pytest.mark.parametrize("chunk", [1, 1000])
def test_percentiles_of_awkward_columns(tmp_path, monkeypatch, rows, cols, chunk):
    monkeypatch.setattr(ts, "CHUNK_BYTES", chunk)
    rng = np.random.default_rng(rows * 100 + cols)
    full = rng.integers(-2, 3, size=(rows, cols)).astype(float)  # many ties
    full[full == 0] = rng.choice([0.0, -0.0], size=int((full == 0).sum()))
    full[rng.random(full.shape) < 0.05] = np.nan
    full[rng.random(full.shape) < 0.05] = np.inf
    full[rng.random(full.shape) < 0.05] = -np.inf
    store = TraceStore(tmp_path / "out")
    for i, row in enumerate(full):
        store.put(i, {"x": row}, {"x"}, cols)
    view = store.view("x", cols)
    with np.errstate(all="ignore"):
        got = ts.column_percentiles(view)
        want = [np.percentile(full, q, axis=0) for q in (5, 50, 95)]
        for name, vec in ts.row_metrics(view).items():
            _same_bytes(vec, ts.OUTCOME_METRICS[name](full), name)
    store.discard()
    for g, w in zip(got, want):
        _same_bytes(g, w)


def test_view_indexes_like_an_array(tmp_path):
    full = np.arange(60.0).reshape(5, 12)
    store = TraceStore(tmp_path / "out")
    for i, row in enumerate(full):
        store.put(i, {"pad": -row, "x": row}, {"pad", "x"}, 12)
    view = store.view("x", 10)
    want = full[:, :10]
    assert (view.shape, view.ndim, view.size, len(view)) == ((5, 10), 2, 50, 5)
    assert view.dtype == want.dtype
    keys = [0, -1, (2, 3), (slice(None), 3), (slice(1, 4), slice(None, None, 3)), [0, 4]]
    for key in keys + [slice(None, None, -1), want[:, 0] > 20, Ellipsis]:
        _same_bytes(view[key], want[key], repr(key))
    _same_bytes(np.vstack(list(view)), want)
    _same_bytes(np.asarray(view, dtype=np.float32), want.astype(np.float32))
    with pytest.raises(IndexError):
        view[5]
    store.discard()


@pytest.mark.parametrize("failed", [(0, 1), (3,), (7,), (0, 4, 7)])
def test_sweep_failed_points_are_nan_rows(tmp_path, failed):
    runs = [r or _synthetic_runs(L=20, seed=9)[0] for r in _synthetic_runs(n=8, L=20)]
    want = np.vstack([r["signals"]["b"] for r in runs])
    for k in failed:
        runs[k] = None
        want[k] = np.nan
    res = _fold_sweep(runs, tmp_path / "out")
    _same_bytes(res["signals"]["b"]["traces"], want)
    _same_bytes(np.load(tmp_path / "out" / "traces.npy")[:, 1], want)
    _assert_same_result(res, _fold_sweep(runs))


@pytest.mark.parametrize("chunk", [1, 16 * 1024 * 1024])
def test_shorter_run_and_missing_signal(tmp_path, monkeypatch, chunk):
    monkeypatch.setattr(ts, "CHUNK_BYTES", chunk)
    runs = _synthetic_runs(n=8, L=40)
    runs[5]["signals"] = {k: v[:30] for k, v in runs[5]["signals"].items()}
    runs[6]["signals"] = {"a": runs[6]["signals"]["a"]}
    ref = _old_aggregate(runs)

    res = _fold(runs, tmp_path / "mc")
    _assert_same_result(res, _fold(runs))
    _same_bytes(res["signals"]["a"]["runs"], ref["signals"]["a"]["runs"])
    for m, vec in ref["signals"]["a"]["metrics"].items():
        _same_bytes(res["signals"]["a"]["metrics"][m], vec, m)
    on_file = np.load(tmp_path / "mc" / "traces.npy")
    assert on_file.shape == (7, 1, 30)
    _same_bytes(on_file[:, 0], ref["signals"]["a"]["runs"])
    assert _listing(tmp_path / "mc") == FINISHED

    _assert_same_result(_fold_sweep(runs, tmp_path / "sw"), _fold_sweep(runs))
    assert np.load(tmp_path / "sw" / "traces.npy").shape == (8, 1, 30)


def test_sampled_traces(tmp_path):
    runs = _synthetic_runs(n=25)
    res = _fold(runs, tmp_path / "out", keep_traces=5)
    _assert_same_result(res, _fold(runs, keep_traces=5))
    assert res["traces"] == "sample" and res["signals"]["a"]["p50"] is None
    rows = json.loads((tmp_path / "out" / "traces.json").read_text())["row_index"]
    want = np.vstack([runs[i]["signals"]["a"] for i in rows])
    _same_bytes(np.load(tmp_path / "out" / "traces.npy")[:, 0], want)


def test_no_trace_to_write_leaves_no_file(tmp_path):
    runs = _synthetic_runs(n=6)
    runs[0] = None  # the only run a sample of one keeps
    res = _fold(runs, tmp_path / "a", keep_traces=1)
    _assert_same_result(res, _fold(runs, keep_traces=1))
    assert res["signals"]["a"]["runs"] is None
    _assert_same_result(_fold([None, None], tmp_path / "b"), _fold([None, None]))
    assert _listing(tmp_path) == []


# --------------------------------------------------------- runners
@pytest.mark.parametrize("workers", [1, 2])
def test_monte_carlo_matches_memory(qapp, tmp_path, workers):
    dsim = _noise_tf_scope(tmp_path)
    memory = MonteCarloRunner(dsim).run(6, **MC)
    disk = MonteCarloRunner(dsim).run(6, workers=workers, trace_dir=tmp_path / "out", **MC)
    _assert_same_result(disk, memory)
    ((_, sig),) = memory["signals"].items()
    assert type(sig["runs"]) is np.ndarray
    assert np.ptp(sig["runs"][:, -1]) > 0  # the runs do differ
    _same_bytes(np.load(tmp_path / "out" / "traces.npy")[:, 0], sig["runs"])
    assert _listing(tmp_path / "out") == FINISHED


@pytest.mark.parametrize("workers", [1, 2])
def test_sweep_matches_memory(qapp, tmp_path, workers):
    dsim = _gain_scope(tmp_path, const_value=3.0)
    gains = [0.5, 2.0, -4.0]
    kw = dict(sim_time=0.2, sim_dt=0.05)
    memory = ParameterSweepRunner(dsim).run(_gain_axes(dsim, gains), **kw)
    disk = ParameterSweepRunner(dsim).run(
        _gain_axes(dsim, gains), workers=workers, trace_dir=tmp_path / "out", **kw
    )
    _assert_same_result(disk, memory)
    (sig,) = disk["signals"].values()
    L = len(disk["timeline"])
    assert L > 1
    np.testing.assert_allclose(sig["traces"], np.outer(gains, np.full(L, 3.0)), rtol=1e-12)
    np.testing.assert_allclose(sig["traces"][2], np.full(L, -12.0), rtol=1e-12)


def test_public_api(qapp, tmp_path):
    from diablos.api import load

    _noise_tf_scope(tmp_path, "mc.diablos")
    _gain_scope(tmp_path, name="sw.diablos")
    mc = load(str(tmp_path / "mc.diablos"))
    kw = dict(seed=3, t=0.2, dt=0.01)
    _assert_same_result(
        mc.monte_carlo(3, trace_dir=str(tmp_path / "mc"), **kw), mc.monte_carlo(3, **kw)
    )
    sw = load(str(tmp_path / "sw.diablos"))
    axes = _gain_axes(sw.dsim, [1.0, 2.0])
    _assert_same_result(
        sw.sweep(axes, t=0.2, dt=0.05, trace_dir=str(tmp_path / "sw")),
        sw.sweep(axes, t=0.2, dt=0.05),
    )
    assert _listing(tmp_path / "mc") == _listing(tmp_path / "sw") == FINISHED


# --------------------------------------------------------- memory
def _peak_of_generated_ensemble(trace_dir, n=300, L=4000):
    t = np.linspace(0.0, 1.0, L)

    def record(i):
        x = np.random.default_rng(i).normal(size=L)
        return reduce_run({"timeline": t, "signals": {"x": x}}, keep_signals=True)

    gc.collect()
    tracemalloc.start()
    try:
        with ExperimentStorage(n, trace_dir, "monte_carlo") as storage:
            storage.acc = EnsembleAccumulator(n, True, store=storage.store)
            for i in range(n):
                storage.record(i, record(i))
            res = storage.finish(storage.acc.result, "runs")
        return tracemalloc.get_traced_memory()[1], res
    finally:
        tracemalloc.stop()


def test_peak_memory_stays_below_the_traces(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "CHUNK_BYTES", 256 * 1024)
    traces = 300 * 4000 * 8  # 9.6 MB
    in_memory, _ = _peak_of_generated_ensemble(None)
    assert in_memory > traces  # the measurement does see retained traces
    on_disk, res = _peak_of_generated_ensemble(tmp_path / "out")
    assert on_disk < 2_000_000
    assert res["signals"]["x"]["runs"].shape == (300, 4000)


# --------------------------------------------------------- files
def _assert_no_open_handle(folder):
    if os.path.isdir("/proc/self/fd"):
        targets = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                targets.append(os.readlink(f"/proc/self/fd/{fd}"))
            except OSError:
                pass
        assert not [t for t in targets if t.startswith(str(folder))]


@pytest.mark.parametrize("cancelled", [False, True])
def test_files_can_be_deleted_while_the_result_is_alive(qapp, tmp_path, cancelled):
    """Windows refuses the delete (WinError 32) if any handle or mapping is open."""
    dsim = _noise_tf_scope(tmp_path)
    out = tmp_path / "out"
    done = []
    res = MonteCarloRunner(dsim).run(
        4,
        trace_dir=out,
        progress_cb=lambda d, t: done.append(d),
        cancel_cb=lambda: cancelled and len(done) >= 2,
        **MC,
    )
    (sig,) = res["signals"].values()
    kept = [sig["runs"][0], sig["runs"][:, 3], np.asarray(sig["runs"])]
    with pytest.raises(IndexError):
        sig["runs"][99]
    _assert_no_open_handle(out)
    shutil.rmtree(out)
    assert not out.exists()
    _same_bytes(kept[2][:, 3], kept[1])
    with pytest.raises(FileNotFoundError):
        sig["runs"][0]


def test_nothing_is_written_outside_the_directory(qapp, tmp_path, monkeypatch):
    labels = ["../evil", "a/b", "C:x"]
    b = DiagramBuilder()
    c = b.add_block("Constant", 50, 100, params=_params("Constant", value=2.0))
    g = b.add_block("Gain", 200, 100, params=_params("Gain", gain=1.0))
    b.connect(c, 0, g, 0)
    for j, label in enumerate(labels):
        s = b.add_block("Scope", 350, 100 + 100 * j, params=_params("Scope", labels=label))
        b.connect(g, 0, s, 0)
    dsim = _load(b, tmp_path, "labels.diablos")
    (tmp_path / "cwd").mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("keep me")
    monkeypatch.chdir(tmp_path / "cwd")
    before = _listing(tmp_path)

    kw = dict(sim_time=0.2, sim_dt=0.05)
    res = ParameterSweepRunner(dsim).run(
        _gain_axes(dsim, [1.0, 2.0]), trace_dir=os.path.join("..", "out"), **kw
    )
    monkeypatch.chdir(tmp_path)  # the result does not depend on the cwd
    assert sorted(res["signals"]) == sorted(labels)
    np.testing.assert_allclose(res["signals"]["a/b"]["traces"][:, -1], [2.0, 4.0])
    assert sorted(set(_listing(tmp_path)) - set(before)) == ["out/traces.json", "out/traces.npy"]
    assert (tmp_path / "out" / "notes.txt").read_text() == "keep me"


@pytest.mark.parametrize("name", ["traces.npy", "traces.json", "traces.npy.part"])
def test_existing_traces_are_never_overwritten(qapp, tmp_path, monkeypatch, name):
    dsim = _noise_tf_scope(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / name).write_bytes(b"earlier result")
    digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
    monkeypatch.setattr(monte_carlo_mod, "run_indexed", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(FileExistsError, match=name.replace(".", r"\.")):
        MonteCarloRunner(dsim).run(2, trace_dir=out, **MC)
    assert _listing(out) == [name]
    assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_two_experiments_cannot_share_a_directory(tmp_path):
    first, second = TraceStore(tmp_path), TraceStore(tmp_path)
    x = {"x": np.arange(4.0)}
    first.put(0, x, {"x"}, 4)
    with pytest.raises(FileExistsError):
        second.put(0, x, {"x"}, 4)
    second.discard()
    first.commit(["x"], 4, {})
    np.testing.assert_array_equal(np.load(tmp_path / "traces.npy"), [[x["x"]]])


def test_arguments_that_would_write_nothing_are_rejected(qapp, tmp_path, monkeypatch):
    def fail(*a, **k):
        pytest.fail("a run was started")

    monkeypatch.setattr(monte_carlo_mod, "run_indexed", fail)
    monkeypatch.setattr(parameter_sweep_mod, "run_indexed", fail)
    dsim = _gain_scope(tmp_path)
    out = tmp_path / "out"
    for keep in (False, 0, None):
        with pytest.raises(ValueError, match="trace_dir"):
            MonteCarloRunner(dsim).run(2, keep_traces=keep, trace_dir=out, **MC)
    axes = _gain_axes(dsim, [1.0, 2.0])
    other = {"block": _name_of(dsim, "Constant"), "param": "value", "values": [1.0, 2.0]}
    with pytest.raises(ValueError, match="trace_dir"):
        ParameterSweepRunner(dsim).run(axes, keep_traces=False, trace_dir=out)
    with pytest.raises(ValueError, match="trace_dir"):
        ParameterSweepRunner(dsim).run(axes + [other], trace_dir=out)
    with pytest.raises(ValueError, match="No block"):
        ParameterSweepRunner(dsim).run([dict(axes[0], block="nope")], trace_dir=out)
    assert not out.exists()


# --------------------------------------------------------- interrupted runs
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("at", [2, 4])
def test_exception_leaves_no_file(qapp, tmp_path, workers, at):
    """Also when it arrives after the last run (at=4) but before the commit."""
    dsim = _noise_tf_scope(tmp_path)

    def interrupt(done, total):
        if done == at:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        MonteCarloRunner(dsim).run(
            4, trace_dir=tmp_path / "out", progress_cb=interrupt, workers=workers, **MC
        )
    assert _listing(tmp_path / "out") == []


def test_killed_process_leaves_only_an_unreadable_part_file(qapp, tmp_path):
    dsim = _noise_tf_scope(tmp_path)
    out = tmp_path / "out"
    script = (
        "import os, sys\n"
        "from diablos.api import load\n"
        "from diablos.core.analysis.monte_carlo import MonteCarloRunner\n"
        "sim = load(sys.argv[1])\n"
        "MonteCarloRunner(sim.dsim).run(5, sim_time=0.3, sim_dt=0.01, trace_dir=sys.argv[2],\n"
        "    progress_cb=lambda d, t: os._exit(7) if d == 3 else None)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "noise_tf.diablos"), str(out)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 7, proc.stderr
    assert _listing(out) == ["traces.npy.part"]
    size = (out / "traces.npy.part").stat().st_size
    assert size > 128  # rows were on disk before the kill
    for allow_pickle in (False, True):
        with pytest.raises(Exception):
            np.load(out / "traces.npy.part", allow_pickle=allow_pickle)
    with pytest.raises(FileExistsError, match="unfinished"):
        MonteCarloRunner(dsim).run(2, trace_dir=out, **MC)
    assert (out / "traces.npy.part").stat().st_size == size


@pytest.mark.parametrize("workers", [1, 2])
def test_cancelled_run_keeps_a_partial_result_without_a_finished_file(qapp, tmp_path, workers):
    dsim = _noise_tf_scope(tmp_path)
    out = tmp_path / "out"
    done = []
    n = 60
    res = MonteCarloRunner(dsim).run(
        n,
        trace_dir=out,
        workers=workers,
        progress_cb=lambda d, t: done.append(d),
        cancel_cb=lambda: len(done) >= 2,
        **MC,
    )
    k = res["n_runs"]
    assert 2 <= k < n
    assert _listing(out) == ["traces.npy.part"]
    with pytest.raises(ValueError):
        np.load(out / "traces.npy.part")
    (sig,) = res["signals"].values()
    (want,) = MonteCarloRunner(dsim).run(n, **MC)["signals"].values()
    # A cancelled pool may skip a run that was still in flight, so find out
    # which run each row is instead of assuming the first k.
    run_of = {row.tobytes(): i for i, row in enumerate(want["runs"])}
    assert len(run_of) == n and sig["runs"].shape == (k, want["runs"].shape[1])
    kept = [run_of[row.tobytes()] for row in sig["runs"]]
    assert kept == sorted(set(kept))
    if workers == 1:
        assert kept == list(range(k))
    _same_bytes(sig["p50"], np.percentile(np.asarray(sig["runs"]), 50, axis=0))


def test_cancelled_sweep_fills_the_missing_points_with_nan(qapp, tmp_path):
    dsim = _gain_scope(tmp_path)
    done = []
    res = ParameterSweepRunner(dsim).run(
        _gain_axes(dsim, [1.0, 2.0, 3.0]),
        sim_time=0.2,
        sim_dt=0.05,
        trace_dir=tmp_path / "out",
        progress_cb=lambda d, t: done.append(d),
        cancel_cb=lambda: len(done) >= 2,
    )
    (sig,) = res["signals"].values()
    np.testing.assert_allclose(sig["traces"][:, -1], [1.0, 2.0, np.nan])
    assert _listing(tmp_path / "out") == ["traces.npy.part"]


@pytest.mark.parametrize("ragged", [False, True])
def test_failed_rename_leaves_no_finished_file(tmp_path, monkeypatch, ragged):
    runs = _synthetic_runs(n=6, L=20)
    if ragged:  # commit goes through the copy
        runs[5]["signals"] = {k: v[:10] for k, v in runs[5]["signals"].items()}
    real = os.replace

    def refuse(src, dst):
        if str(dst).endswith("traces.npy"):
            raise OSError("disk trouble")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError, match="disk trouble"):
        _fold(runs, tmp_path / "out")
    assert _listing(tmp_path / "out") == []


def test_short_writes_and_a_full_disk(tmp_path):
    class Raw:
        name = "traces.npy.part"

        def __init__(self, room):
            self.room, self.data = room, b""

        def write(self, view):
            n = min(3, self.room - len(self.data), len(view))
            self.data += bytes(view[:n])
            return n

    data = bytes(range(20))
    whole = Raw(100)
    ts._write_all(whole, data)
    assert whole.data == data
    with pytest.raises(OSError):
        ts._write_all(Raw(10), data)


def test_element_count_does_not_wrap_at_32_bits(tmp_path, monkeypatch):
    """numpy 1.x on Windows multiplies 32-bit integers in np.prod.

    The file would need 40 GiB, so its contents are faked: every value is 1.5.
    """
    shape = (2000, 3, 900_000)
    path = tmp_path / "traces.npy"
    path.write_bytes(ts._npy_header(shape))
    real_prod = np.prod
    monkeypatch.setattr(
        np, "prod", lambda a, **k: real_prod(np.asarray(a, np.int32), dtype=np.int32)
    )
    monkeypatch.setattr(
        np, "frombuffer", lambda buf, dtype, count, offset: np.broadcast_to(np.float64(1.5), count)
    )
    view = DiskTraces(str(path), shape, 1, 900_000)
    assert view[1999, 899_999] == 1.5


def test_header_is_what_numpy_writes_for_large_shapes(tmp_path):
    for shape in [(1, 1, 1), (10**6, 40, 10**7)]:
        header = ts._npy_header(shape)
        assert len(header) == 128
        path = tmp_path / "h.npy"
        path.write_bytes(header)
        with open(path, "rb") as fh:
            assert np.lib.format.read_magic(fh) == (1, 0)
            got = np.lib.format.read_array_header_1_0(fh)
            assert fh.tell() == 128
        assert got == (shape, False, np.dtype("<f8"))
