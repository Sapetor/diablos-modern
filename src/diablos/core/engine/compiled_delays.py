"""Transport delays on the compiled path: the method of steps.

``TransportDelay`` makes the diagram a delay differential equation: the RHS at
``t`` reads the delay's input at ``t - tau``. ``solve_ivp`` integrates it
correctly only if that read is a fixed function of ``t``, i.e. if it comes
from a part of the trajectory that is already integrated. So every ``k * tau``
is a breakpoint of ``zero_crossing.solve_with_events`` (merged with the
sample instants): no segment is longer than the shortest delay, and inside a
segment ``t - tau`` always falls into a finished segment.

A jump or a corner in a delay's input leaves the delay ``tau`` later. It sits
on a segment boundary when it goes in (a located event, a sample instant), and
``finish`` returns the instant at which it comes out, which the solver adds to
its breakpoints. So a jump also stays on a boundary through a chain of delays,
no spline runs across it, and a relay or a state reset behind the delay is
settled there.

:class:`DelayHistory` holds the delayed inputs, one shared object per compile:

* ``finish(sol)`` runs after each segment, before the updates at its end. It
  evaluates the diagram on nodes of the solver's dense output (accepted steps
  only, never trial stages) at most ``dt / 3`` apart and stores a cubic spline
  per segment. One evaluation serves every delay in the diagram. The first
  node sees the updates at the segment's start and the last sits just inside
  its end, so the spline never straddles a jump.
* ``value(i, q)`` is the kernel's read: ``initial_value`` before ``t0``, else
  the spline of the segment holding ``q``. Near a boundary, within ``2e-9`` of
  the run, the time ``q + tau`` of the read decides the side. Up to the start
  of the segment being integrated it is the later segment (right-continuous:
  sample updates, a segment's first point, the replay). Beyond it, only the
  end of the segment can meet a boundary, and gets the earlier one, so its RHS
  stays smooth up to its end, as a sampled holder's does. A read past the
  recorded history raises :class:`CompiledDelayError` rather than
  extrapolating.

The history resets at the start of every run (``reset``), which matters on a
compile-cache hit, and stays filled afterwards so the post-solve replay reads
the same trajectory the solve did.
"""

import bisect
import logging

import numpy as np
from scipy.interpolate import CubicSpline, PPoly

from diablos.blocks.input_helpers import fit_channels
from diablos.core.engine.block_names import canonical_fn
from diablos.core.engine.block_params import runtime_params

logger = logging.getLogger(__name__)

#: Canonical fn-names of the delay blocks the compiler handles.
DELAY_FNS = frozenset({"Transportdelay"})

#: Spline nodes per output step.
NODES_PER_DT = 3

#: Least distance between two nodes, relative to the output step.
MIN_NODE_GAP = 1e-5

#: Discontinuities of a delayed input that get a breakpoint, relative to the
#: input's largest value: a jump, and a slope change times the node spacing (a
#: spline across a corner is off by a few percent of that).
JUMP_TOL = 1e-9
CORNER_TOL = 1e-6

#: Breakpoints added per run for delayed discontinuities. In a loop through
#: several delays without a state in between, their number grows without bound.
MAX_ARRIVALS = 20000


class CompiledDelayError(RuntimeError):
    """A compiled delay read history that is not integrated yet."""


def is_delay_block(block) -> bool:
    return canonical_fn(getattr(block, "block_fn", "")) in DELAY_FNS


def delay_time(block) -> float:
    """The block's resolved delay in seconds; ``nan`` when unreadable."""
    try:
        return float(runtime_params(block).get("delay_time", 0.1))
    except (TypeError, ValueError):
        return float("nan")


class DelayHistory:
    """Recorded inputs of every delay block in one compiled diagram."""

    def __init__(self):
        self.delays = []  # (name, tau, initial output, input signal key)
        self.model_func = None
        self.reset()

    def add(self, name, tau, initial, source_key) -> int:
        self.delays.append((name, float(tau), np.atleast_1d(float(initial)), source_key))
        return len(self.delays) - 1

    @property
    def taus(self):
        return [tau for _name, tau, _init, _src in self.delays]

    def reset(self, t0=None, dt=None, span=1.0):
        """Forget the recorded history (start of a run)."""
        self._t0 = t0
        self._dt = dt
        self._near = 2e-9 * (abs(span) or 1.0)
        self._starts, self._ends, self._segments = [], [], []
        self._widths = None
        self._slices = None
        self._memo = (None, None)
        self._scale = 0.0
        self._n_arrivals = 0

    # -- recording ---------------------------------------------------------

    def _row(self, signals):
        parts = []
        for _name, _tau, _init, key in self.delays:
            value = 0.0 if key is None else signals.get(key, 0.0)
            parts.append(np.ravel(np.asarray(value, dtype=float)))
        widths = [part.size for part in parts]
        if widths == self._widths:
            return np.concatenate(parts)
        if self._widths is None:
            self._set_widths(widths)
            return np.concatenate(parts)
        row, widths, columns = fit_channels(parts, self._widths)
        if columns is not None:
            # A scalar, such as the initial value of a delay that feeds this one,
            # became a vector. It holds for every channel of the recorded part.
            for j, seg in enumerate(self._segments):
                if isinstance(seg, np.ndarray):
                    self._segments[j] = seg[columns]
                else:
                    self._segments[j] = PPoly(seg.c[:, :, columns], seg.x)
            if np.ndim(self._scale):
                self._scale = self._scale[columns]
            self._set_widths(widths)
        return row

    def _set_widths(self, widths):
        self._widths = widths
        stops = np.cumsum(widths)
        self._slices = [slice(stop - w, stop) for w, stop in zip(widths, stops)]
        self._memo = (None, None)

    def _rows_at(self, times, states):
        rows = []
        for k, t in enumerate(times):
            _dy, signals = self.model_func.evaluate(float(t), states[:, k])
            rows.append(self._row(signals))
        return np.asarray(rows)

    def _store(self, start, end, segment):
        self._starts.append(start)
        self._ends.append(end)
        self._segments.append(segment)
        self._memo = (None, None)

    def finish(self, sol):
        """Record the segment ``sol`` just integrated (before its end updates).

        Returns the instants at which a discontinuity at the start of this
        segment comes out of a delay.
        """
        dense = sol.sol
        ts = np.asarray(dense.ts, dtype=float)
        if ts.size < 2 or ts[-1] <= ts[0]:
            return []
        nodes = []
        for a, b in zip(ts[:-1], ts[1:]):
            n = NODES_PER_DT
            if self._dt:
                n = max(n, int(np.ceil(NODES_PER_DT * (b - a) / self._dt)))
            nodes.append(a + (b - a) * np.arange(n) / n)
        # The end node sits just inside the segment: a time source that jumps
        # at a located event (a Step edge) already reads its new value at the
        # root, and one post-jump node would make the spline ring over the
        # whole segment. The next segment's first node is the right-hand value.
        end = ts[-1] - max(1e-9 * (ts[-1] - ts[-2]), 4 * np.spacing(abs(ts[-1])))
        nodes = np.concatenate(nodes)
        # The last step can be a remnant of rounding size. The slope between
        # nodes that close together is noise, which the spline spreads.
        gap = min(MIN_NODE_GAP * (self._dt or np.inf), 1e-2 * (end - ts[0]))
        apart = np.diff(nodes, prepend=-np.inf) > gap
        nodes = np.append(nodes[apart & (nodes < end - gap)], end)
        rows = self._rows_at(nodes, np.atleast_2d(dense(nodes)))
        segment = rows[0] if nodes.size < 2 else CubicSpline(nodes, rows, axis=0)
        self._store(float(ts[0]), float(ts[-1]), segment)
        self._scale = np.maximum(self._scale, np.max(np.abs(rows), axis=0))
        return self._arrivals()

    def _arrivals(self):
        """When the discontinuity between the last two segments leaves each delay."""
        if len(self._segments) < 2 or self._n_arrivals >= MAX_ARRIVALS:
            return []
        start = self._starts[-1]
        (left, left_slope), (right, right_slope) = (
            (seg, np.zeros_like(seg))
            if isinstance(seg, np.ndarray)
            else (seg(start), seg(start, 1))
            for seg in self._segments[-2:]
        )
        jump = np.abs(right - left)
        corner = np.abs(right_slope - left_slope) * (self._dt or 0.0) / NODES_PER_DT
        found = (jump > JUMP_TOL * self._scale) | (corner > CORNER_TOL * self._scale)
        times = {
            self._ends[-2] + d[1]
            for d, part in zip(self.delays, self._slices)
            if np.any(found[part])
        }
        self._n_arrivals += len(times)
        if self._n_arrivals >= MAX_ARRIVALS:
            logger.warning(
                "The transport delays carried more than %d jumps by t=%.6g s. Later ones are "
                "located to step accuracy only.",
                MAX_ARRIVALS,
                start,
            )
        return sorted(times)

    # -- reading -----------------------------------------------------------

    def _lookup(self, q, right):
        if self._memo[0] == (q, right):
            return self._memo[1]
        if right:
            j = bisect.bisect_right(self._starts, q + self._near) - 1
        else:
            j = bisect.bisect_left(self._starts, q - self._near) - 1
        if j < 0 or q > self._ends[j] + self._near:
            raise CompiledDelayError(
                f"delay history read at t={q:.6g} past the integrated "
                f"{self._ends[-1] if self._ends else self._t0!r}"
            )
        segment = self._segments[j]
        row = segment if isinstance(segment, np.ndarray) else segment(q)
        self._memo = ((q, right), row)
        return row

    def value(self, i, q):
        """Delay ``i``'s output: its input at ``q = t - tau``."""
        _name, tau, initial, _key = self.delays[i]
        if self._t0 is None:
            return initial.copy()
        right = bool(self._ends) and q + tau <= self._ends[-1] + 2.0 * self._near
        if q < self._t0 - self._near or not right and q <= self._t0 + self._near:
            return initial.copy()
        row = self._lookup(float(q), right)
        return np.array(row[self._slices[i]], dtype=float)


def build_delay(ctx, history):
    """Kernel for one TransportDelay: a pure read of ``history``."""
    b_name = ctx.b_name
    tau = float(ctx.params.get("delay_time", 0.1))
    initial = float(ctx.params.get("initial_value", 0.0))
    source = ctx.input_sources[0] if ctx.input_sources else None
    index = history.add(b_name, tau, initial, source)

    def exec_delay(t, y, dy_vec, signals):
        signals[b_name] = history.value(index, t - tau)

    return exec_delay
