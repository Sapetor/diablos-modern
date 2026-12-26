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

A variable delay reads ``q = t - tau(t)`` with ``tau`` from a signal, so neither
the segments nor the arrivals are known in advance:

* The solver asks :meth:`DelayHistory.segment_limit` how far the next segment
  may go, an estimate from the last lag and its trend. If a read still passes
  the recorded history, :class:`DelayReadAhead` makes the solver repeat the
  segment with an earlier end. A delay shorter than one output step raises
  :class:`CompiledDelayError` instead, and the interpreter runs.
* The discontinuities of its input split the history into pieces. The kernel
  reads one piece, the block's latch ``mode``, and two events watch ``q`` reach
  the end of the piece or go back to its start (:func:`delay_events`). So a
  jump comes out of the delay at a located instant, and the RHS is smooth in
  between. Where ``tau`` itself jumps, the ``on_jump`` hook finds the new piece.
"""

import bisect
import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.interpolate import CubicSpline, PPoly

from diablos.blocks.input_helpers import fit_channels
from diablos.core.engine.block_names import canonical_fn
from diablos.core.engine.block_params import runtime_params
from diablos.core.engine.zero_crossing import EventSpec, SegmentTooLongError

logger = logging.getLogger(__name__)

#: Canonical fn-names of the delay blocks the compiler handles.
DELAY_FNS = frozenset({"Transportdelay"})
VARIABLE_DELAY_FNS = frozenset({"Variabletransportdelay"})

#: Shortest variable delay, relative to the output step.
MIN_LAG = 0.9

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


class DelayReadAhead(CompiledDelayError, SegmentTooLongError):
    """The same, in a segment that can be repeated with an earlier end."""


def is_delay_block(block) -> bool:
    fn = canonical_fn(getattr(block, "block_fn", ""))
    return fn in DELAY_FNS or fn in VARIABLE_DELAY_FNS


def is_variable_delay(block) -> bool:
    return canonical_fn(getattr(block, "block_fn", "")) in VARIABLE_DELAY_FNS


def instantaneous_inputs(blocks, input_map):
    """``input_map`` without the signal inputs of the variable delays.

    Such a delay needs the value of ``tau`` (port 1) in the same evaluation, but
    only recorded history of its signal (port 0).
    """
    variable = {b.name for b in blocks if is_variable_delay(b)}
    return {
        name: {p: src for p, src in ports.items() if p != 0} if name in variable else ports
        for name, ports in input_map.items()
    }


def delay_time(block) -> float:
    """The block's resolved delay in seconds; ``nan`` when unreadable."""
    try:
        return float(runtime_params(block).get("delay_time", 0.1))
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class _Delay:
    """One delay block. ``tau`` is None for a variable delay, which reads it
    from the signal ``tau_source`` and clips it to ``[0, max_delay]``."""

    name: str
    initial: float  # output before the first sample
    source: Optional[str]  # signal key of the input
    tau: Optional[float] = None
    tau_source: Optional[str] = None
    max_delay: float = 0.0
    latch: Optional[dict] = None  # of a variable delay: "mode" is the piece it reads
    width: int = 1  # channels of the initial output
    upstream: frozenset = frozenset()  # blocks to run for the input to be current
    cuts: List[float] = field(default_factory=list)  # discontinuities of the input

    def lag(self, signals) -> float:
        if self.tau is not None:
            return self.tau
        tau = np.ravel(np.asarray(signals.get(self.tau_source, 0.0), dtype=float))
        return min(max(float(tau[0]) if tau.size else 0.0, 0.0), self.max_delay)


class DelayHistory:
    """Recorded inputs of every delay block in one compiled diagram."""

    def __init__(self):
        self.delays: List[_Delay] = []
        self.model_func = None
        #: Outputs to use instead of the history, by delay index (linearization).
        self.forced = None
        self.reset()

    def add(self, name, tau, initial, source_key, **variable) -> int:
        self.delays.append(_Delay(name, float(initial), source_key, tau, **variable))
        return len(self.delays) - 1

    @property
    def taus(self):
        """The fixed delays; their multiples are breakpoints."""
        return [d.tau for d in self.delays if d.tau is not None]

    @property
    def has_variable(self) -> bool:
        return any(d.tau is None for d in self.delays)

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
        self._limit = np.inf
        for d in self.delays:
            d.cuts = [] if t0 is None else [t0]

    def find_widths(self, model_func, t0, y0) -> bool:
        """Give every delay's initial output the width its input has at ``t0``.

        That output is a number, and a block such as Demux needs a vector.
        Returns True if a width changed: then a delay behind it may change too.
        Only what feeds the input is evaluated. A block behind a delay whose
        width is not known yet can fail, and is left for the next call.
        """
        before = [d.width for d in self.delays]
        for d in self.delays:
            if d.source is None:
                continue
            try:
                signals = model_func.evaluate_only(t0, np.asarray(y0, dtype=float), d.upstream)
                d.width = max(1, np.size(signals[d.source]))
            except Exception:  # noqa: BLE001 - reported by the solve if it persists
                logger.debug("Could not size the input of %s at t0", d.name, exc_info=True)
        return [d.width for d in self.delays] != before

    def _before_start(self, i):
        """Delay ``i``'s output before the first sample arrives."""
        d = self.delays[i]
        return np.full(d.width, d.initial)

    # -- recording ---------------------------------------------------------

    def _row(self, signals):
        parts = []
        for d in self.delays:
            value = 0.0 if d.source is None else signals.get(d.source, 0.0)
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
        """The delayed inputs at ``times``, and the lags at the last two."""
        rows, lags = [], []
        for k, t in enumerate(times):
            _dy, signals = self.model_func.evaluate(float(t), states[:, k])
            rows.append(self._row(signals))
            if k >= len(times) - 2:
                lags.append([d.lag(signals) for d in self.delays])
        return np.asarray(rows), lags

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
        rows, lags = self._rows_at(nodes, np.atleast_2d(dense(nodes)))
        segment = rows[0] if nodes.size < 2 else CubicSpline(nodes, rows, axis=0)
        self._predict_limit(nodes, lags, float(ts[-1]))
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
        times = set()
        for d, part in zip(self.delays, self._slices):
            if not np.any(found[part]):
                continue
            if d.tau is None:
                d.cuts.append(self._ends[-2])
            else:
                times.add(self._ends[-2] + d.tau)
        self._n_arrivals += len(times)
        if self._n_arrivals >= MAX_ARRIVALS:
            logger.warning(
                "The transport delays carried more than %d jumps by t=%.6g s. Later ones are "
                "located to step accuracy only.",
                MAX_ARRIVALS,
                start,
            )
        return sorted(times)

    def _predict_limit(self, nodes, lags, end):
        """Estimate when the first variable delay will read past ``end``."""
        self._limit = np.inf
        for i, d in enumerate(self.delays):
            if d.tau is not None:
                continue
            lag, rate = lags[-1][i], 1.0
            self._check_piece(i, float(nodes[-1]), lag)
            if len(lags) > 1:
                rate -= (lag - lags[0][i]) / (nodes[-1] - nodes[-2])
            if abs(rate - 1.0) > 1e-6:
                rate = max(1.1 * rate, 0.5)
            else:
                rate = 1.0
            self._limit = min(self._limit, end + max(lag / rate, MIN_LAG * (self._dt or 0.0)))

    def _check_piece(self, i, t, lag):
        """The events must have kept the read time inside its piece."""
        d, q = self.delays[i], t - lag
        piece = d.latch["mode"]
        low = d.cuts[piece - 1] if piece > 0 else -np.inf
        high = d.cuts[piece] if piece < len(d.cuts) else np.inf
        if not low - 5.0 * self._near <= q <= high + 5.0 * self._near:
            raise CompiledDelayError(
                f"{d.name}: a jump of its input was not located on its way out (t={t:.6g})"
            )

    def segment_limit(self, signals) -> float:
        """Where the segment after the last recorded one has to end at the latest.

        ``signals`` are those at its start, where a delay time may have jumped.
        """
        if not self._ends:
            return self._limit
        lags = [d.lag(signals) for d in self.delays if d.tau is None]
        return min(self._limit, self._ends[-1] + max(min(lags), MIN_LAG * (self._dt or 0.0)))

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
        if self.forced is not None:
            return self.forced[i]
        tau = self.delays[i].tau
        if self._t0 is None:
            return self._before_start(i)
        right = bool(self._ends) and q + tau <= self._ends[-1] + 2.0 * self._near
        if q < self._t0 - self._near or not right and q <= self._t0 + self._near:
            return self._before_start(i)
        row = self._lookup(float(q), right)
        return np.array(row[self._slices[i]], dtype=float)

    def piece_at(self, i, q) -> int:
        """Piece of delay ``i``'s input that holds ``q``: 0 is before ``t0``,
        piece ``k`` starts at the ``k``-th discontinuity."""
        return bisect.bisect_right(self.delays[i].cuts, q + self._near)

    def distance(self, i, piece, t, signals, forward) -> float:
        """Signed distance of the read time past the end (``forward``) of
        ``piece``, or from its start; +-1 where that side is open."""
        d = self.delays[i]
        q = t - d.lag(signals)
        if forward:
            return q - d.cuts[piece] if piece < len(d.cuts) else -1.0
        # Reads up to 2 * near before the start still belong to the piece, so
        # that rounding cannot start a segment on the far side of this event.
        return q - d.cuts[piece - 1] + 2.0 * self._near if piece > 0 else 1.0

    def value_in_piece(self, i, piece, t, signals):
        """Variable delay ``i``'s output, continued as a constant past ``piece``."""
        if self.forced is not None:
            return self.forced[i]
        d = self.delays[i]
        if self._t0 is None or piece == 0:
            return self._before_start(i)
        lag = d.lag(signals)
        q = max(t - lag, d.cuts[piece - 1])
        at_end = piece < len(d.cuts) and q >= d.cuts[piece] - self._near
        if at_end:
            q = d.cuts[piece]
        end = self._ends[-1] if self._ends else self._t0
        if q > end + self._near or not self._ends:
            shortest = MIN_LAG * (self._dt or 0.0)
            if t - end > shortest:
                raise DelayReadAhead(
                    f"{d.name} read t={q:.6g}, past the integrated {end:.6g}", t_reached=t
                )
            raise CompiledDelayError(
                f"{d.name}: at t={t:.6g} its delay is {lag:.3g} s, less than one time step "
                f"({self._dt:g} s), which the fast solver cannot follow"
            )
        row = self._lookup(float(q), not at_end)
        return np.array(row[self._slices[i]], dtype=float)


def build_delay(ctx, history):
    """Kernel for one transport delay: a pure read of ``history``."""
    b_name = ctx.b_name
    initial = float(ctx.params.get("initial_value", 0.0))
    sources = list(ctx.input_sources) + [None, None]
    if is_variable_delay(ctx.block):
        max_delay = max(0.0, float(ctx.params.get("max_delay", 1.0)))
        latch = ctx.latch(mode=0, init=0)
        index = history.add(
            b_name,
            None,
            initial,
            sources[0],
            tau_source=sources[1],
            max_delay=max_delay,
            latch=latch,
        )

        def exec_variable_delay(t, y, dy_vec, signals, _latch=latch):
            signals[b_name] = history.value_in_piece(index, _latch["mode"], t, signals)

        return exec_variable_delay
    tau = float(ctx.params.get("delay_time", 0.1))
    index = history.add(b_name, tau, initial, sources[0])

    def exec_delay(t, y, dy_vec, signals):
        signals[b_name] = history.value(index, t - tau)

    return exec_delay


def delay_events(ctx, history):
    """Events that move a variable delay's read window (see the module docstring)."""
    latch = ctx.latch(mode=0, init=0)
    latch["event_driven"] = True
    index = next(i for i, d in enumerate(history.delays) if d.latch is latch)

    def distance(forward):
        def func(t, y, signals, _latch=latch):
            return history.distance(index, _latch["mode"], t, signals, forward)

        return func

    def move(by):
        def on_event(t, y, signals, _latch=latch):
            _latch["mode"] += by

        return on_event

    def follow_jump(t, y, signals, switched=False, _latch=latch):
        before = _latch["mode"]
        _latch["mode"] = history.piece_at(index, t - history.delays[index].lag(signals))
        return _latch["mode"] != before

    return [
        EventSpec(
            block=ctx.b_name,
            label="next_piece",
            func=distance(True),
            direction=1.0,
            on_event=move(1),
            on_start=follow_jump,
            on_jump=follow_jump,
        ),
        EventSpec(
            block=ctx.b_name,
            label="previous_piece",
            func=distance(False),
            direction=-1.0,
            on_event=move(-1),
        ),
    ]
