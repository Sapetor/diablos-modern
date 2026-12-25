"""1-D / 2-D parameter sweep over a diagram on the headless re-sim path.

Re-runs a diagram across a grid of one or two block-parameter values, harvests
each run's Scope traces, and reduces them so the result window can show:

  * **1-D** -- the *response family*: one trace per swept value (overlay), plus a
    per-value scalar metric (final / peak / rms / ...) for a metric-vs-parameter
    plot.
  * **2-D** -- a *heatmap* of a per-run scalar metric over the (x, y) grid.

This is the deterministic sibling of :class:`diablos.core.analysis.monte_carlo.MonteCarloRunner`
and shares its re-sim plumbing via :mod:`diablos.core.analysis.resim`
(:func:`harvest_scope_signals`, :data:`OUTCOME_METRICS`). Original parameter
values are restored afterwards so the runner never mutates the user's diagram.

Result-dict contract::

    {
      "mode": "1d" | "2d",
      "n_points": int, "n_ok": int,
      "timeline": ndarray(L) | None,
      # 1-D:
      "axis":   {"block": str, "param": str, "values": ndarray(Nx)},
      # 2-D:
      "axis_x": {"block": str, "param": str, "values": ndarray(Nx)},
      "axis_y": {"block": str, "param": str, "values": ndarray(Ny)},
      "signals": {
        signal_name: {
          "traces":  ndarray(Nx, L),                 # 1-D with keep_traces only
                   | DiskTraces(Nx, L),              # ... and trace_dir
          "metrics": {name: ndarray(Nx)},            # 1-D
                   | {name: ndarray(Nx, Ny)},        # 2-D
        }
      }
    }

Failed runs leave NaN rows (1-D) / NaN cells (2-D). ``signals`` is empty when no
run succeeded.
"""

import logging
import numpy as np

from diablos.core.analysis.checkpoint import make_checkpoint
from diablos.core.analysis.experiment_storage import ExperimentStorage
from diablos.core.analysis.parallel import run_indexed
from diablos.core.analysis.resim import iter_blocks_qualified, root_blocks_of, validate_target
from diablos.core.analysis.streaming import SweepAccumulator

logger = logging.getLogger(__name__)


class ParameterSweepRunner:
    """Run a 1-D/2-D parameter sweep of ``dsim`` and aggregate Scope statistics."""

    def __init__(self, dsim):
        self.dsim = dsim

    def run(
        self,
        axes,
        sim_time=None,
        sim_dt=None,
        progress_cb=None,
        cancel_cb=None,
        keep_traces=True,
        workers=1,
        trace_dir=None,
        checkpoint_dir=None,
        checkpoint_every=10,
    ):
        """Sweep one or two parameters across their value grids.

        Args:
            axes: list of 1 or 2 dicts ``{"block": name, "param": pname,
                "values": array-like}``. One axis -> 1-D sweep; two -> 2-D grid.
            sim_time, sim_dt: overrides (default: the diagram's current values).
            progress_cb: optional callable(done, total).
            cancel_cb: optional callable() -> bool, polled before each grid point
                *and* periodically inside each run (it is forwarded to
                ``run_tuning_simulation``); when it returns True the sweep stops
                early and the partial grid gathered so far is aggregated and
                returned (diagram still restored).
            keep_traces: 1-D only -- keep each point's trace for the response
                family (``traces``; default True). ``False`` drops ``traces``
                and keeps only the per-point metrics. 2-D sweeps never keep
                traces: each grid point is reduced to its metrics as soon as it
                finishes, so memory does not scale with the trace length.
            workers: ``1`` (default) runs in this process; ``> 1`` runs on a
                spawn-based process pool (see :mod:`diablos.core.analysis.parallel`),
                with results identical to ``workers=1``.
            trace_dir: 1-D with ``keep_traces`` only -- folder for the response
                family, written there point by point instead of being held in
                memory. ``traces`` is then a
                :class:`~diablos.core.analysis.trace_store.DiskTraces` with the
                same values. Same rules for existing files, cancellation and
                errors as in ``MonteCarloRunner.run``.
            checkpoint_dir, checkpoint_every: 1-D and 2-D -- save the progress
                every ``checkpoint_every`` completed points so that the same
                call continues after an interruption, as in
                ``MonteCarloRunner.run``.

        Returns:
            A sweep-result dict (see module docstring).
        """
        dsim = self.dsim
        if not axes or len(axes) not in (1, 2):
            raise ValueError("axes must contain 1 or 2 entries")
        if trace_dir is not None and (len(axes) != 1 or not keep_traces):
            raise ValueError("trace_dir needs a 1-D sweep with keep_traces=True")
        sim_time = float(sim_time if sim_time is not None else getattr(dsim, "sim_time", 1.0))
        sim_dt = float(sim_dt if sim_dt is not None else getattr(dsim, "sim_dt", 0.01))
        # Includes blocks nested in Subsystems, keyed by qualified "Sub/block" name.
        blocks_by_name = dict(iter_blocks_qualified(root_blocks_of(dsim)))

        # Resolve + validate each axis; snapshot originals so we restore exactly.
        resolved = []
        original = {}
        for ax in axes:
            bn, pn = ax.get("block"), ax.get("param")
            b = validate_target(blocks_by_name, bn, pn)
            if (bn, pn) in original:
                raise ValueError(f"Duplicate sweep axis for ({bn}, {pn})")
            values = np.asarray(ax.get("values"), dtype=float).ravel()
            if values.size == 0:
                raise ValueError(f"Axis ({bn}, {pn}) has no values")
            if not np.isfinite(values).all():
                raise ValueError(f"Axis ({bn}, {pn}) requires finite values")
            resolved.append((b, bn, pn, values))
            original[(bn, pn)] = b.params.get(pn)

        mode = "1d" if len(resolved) == 1 else "2d"
        if mode == "1d":
            nx = resolved[0][3].size
            grid = [(i,) for i in range(nx)]
            shape = (nx,)
        else:
            nx, ny = resolved[0][3].size, resolved[1][3].size
            grid = [(i, j) for i in range(nx) for j in range(ny)]
            shape = (nx, ny)
        n_points = len(grid)

        def assignments_for(k):
            idx = grid[k]
            return {
                (bn, pn): float(values[idx[axi]])
                for axi, (_b, bn, pn, values) in enumerate(resolved)
            }

        keep_traces = bool(keep_traces) and mode == "1d"
        checkpoint = None
        if checkpoint_dir is not None:
            assignments = [assignments_for(k) for k in range(n_points)]
            assignments_for = assignments.__getitem__
            checkpoint = make_checkpoint(
                checkpoint_dir,
                checkpoint_every,
                dsim,
                sim_time,
                sim_dt,
                assignments,
                kind="sweep",
                axes=[[bn, pn, values] for _b, bn, pn, values in resolved],
                traces=[keep_traces, trace_dir is not None],
            )

        with ExperimentStorage(
            n_points, trace_dir, "sweep", checkpoint, keep_traces=keep_traces
        ) as storage:
            acc = SweepAccumulator(mode, shape, keep_traces=keep_traces, store=storage.store)
            start = storage.attach(acc)
            try:
                run_indexed(
                    dsim,
                    n_points,
                    assignments_for,
                    storage.record,
                    sim_time,
                    sim_dt,
                    keep_signals=acc.keep_traces,
                    workers=workers,
                    progress_cb=progress_cb,
                    cancel_cb=cancel_cb,
                    label="sweep point",
                    start=start,
                )
            finally:
                for (bn, pn), val in original.items():
                    b = blocks_by_name.get(bn)
                    if b is None:
                        continue
                    if val is None:
                        b.params.pop(pn, None)
                    else:
                        b.params[pn] = val
                    # Keep exec_params in sync with params (restore the original value
                    # rather than dropping the key) so the diagram is left untouched.
                    if getattr(b, "exec_params", None) is not None:
                        if val is None:
                            b.exec_params.pop(pn, None)
                        else:
                            b.exec_params[pn] = val

            result = self._result_skeleton(mode, resolved, n_points)
            result["n_ok"] = acc.n_ok
            return storage.finish(lambda: acc.fill(result), "traces")

    @staticmethod
    def _result_skeleton(mode, resolved, n_points):
        """Sweep-result dict with the axes filled in and no signals yet."""
        result = {
            "mode": mode,
            "n_points": n_points,
            "n_ok": 0,
            "timeline": None,
            "signals": {},
        }
        if mode == "1d":
            _b, bn, pn, xv = resolved[0]
            result["axis"] = {"block": bn, "param": pn, "values": xv}
        else:
            result["axis_x"] = {
                "block": resolved[0][1],
                "param": resolved[0][2],
                "values": resolved[0][3],
            }
            result["axis_y"] = {
                "block": resolved[1][1],
                "param": resolved[1][2],
                "values": resolved[1][3],
            }
        return result
