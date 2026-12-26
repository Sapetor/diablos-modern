"""Zero-crossing (event) detection for the compiled (fast-solver) path.

The compiled path assembles the whole diagram into a single ODE right-hand side
``f(t, y)`` and hands it to ``scipy.integrate.solve_ivp``.  Discontinuous blocks
(Saturation, Switch, Deadband, Hysteresis, Step, ...) make that RHS piecewise:
an adaptive Runge-Kutta step that straddles a switching instant sees a kink or a
jump it cannot represent, so it either smears the discontinuity over the step or
burns a pile of rejected steps shrinking around it.

The fix is the standard hybrid-system one: give the solver a set of scalar
*event functions* ``g(t, y)`` whose sign change marks a switching instant, stop
integration exactly at the root, apply any discrete update (a relay latch, say),
and restart a fresh integration from there.  Each continuous segment is then
genuinely smooth and the solver's error control is meaningful again.

Layout of this module:

* :class:`EventSpec` -- one scalar event contributed by one block.  Kernels in
  ``diablos.core.engine.compiler_kernels`` build these through the ``@events(...)``
  registry, so a new discontinuous block adds events without touching the
  runner.
* :class:`_SignalCache` -- one-entry memo around the compiled evaluator so all
  event functions at the same ``(t, y)`` share a single RHS evaluation.
* :func:`solve_with_events` -- the segmented driver: solve, stop on a terminal
  event, apply discrete updates, restart, and stitch the segments back onto the
  caller's ``t_eval`` grid so the returned ``(t, y)`` has exactly the shape a
  plain ``solve_ivp`` call would have produced.

Chattering guard
----------------
A relay in sliding mode switches infinitely often in finite time; naive event
restarts then never reach ``t_end``.  Two limits bound the work: a minimum
separation between consecutive events (a streak of closer-together events is
chattering) and a hard cap on the event count.  Tripping either logs a warning
and finishes the run with a fixed step instead -- degraded accuracy, never a
hang (an adaptive solver turned loose on a chattering system does not finish at
all: with no event to stop at, its error control drives the step toward machine
precision).

State resets
------------
An event with ``state_reset`` jumps the ODE state itself (an Integrator with a
reset input). Losing one gives a wrong trajectory, so these events get stricter
rules than a kink does, all kept in :class:`_StateResets`: a failing hook
raises, an edge that the root finder does not report (a second event at the same
instant, a trigger that jumps at a ``Step``, at a sample instant or because of
another reset) is found by comparing the trigger before and after the instant,
and resets that accumulate (a bouncing ball coming to rest) stop the run with
:class:`StateResetAccumulationError` instead of continuing without events.

Latches at a jump
-----------------
A frozen latch flips at a root inside a segment. A signal that jumps between two
segments (a state reset, a sample, a source edge) can pass a threshold without a
root, so :class:`_Latches` derives every latch again from its input there.
"""

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Guard / restart tuning.  All the time-like constants are fractions of the
# simulation span so they behave the same for a 1 ms and a 1000 s run.
# --------------------------------------------------------------------------- #

#: Hard cap on located events per run before the guard trips.
DEFAULT_MAX_EVENTS = 10000

#: Consecutive too-close events that count as chattering.
CHATTER_STREAK_LIMIT = 20

#: Events closer than this fraction of the span are "too close".
MIN_SEPARATION_FRACTION = 1e-9

#: How far past a located event integration restarts.  Without a nudge the
#: restart sees ``g(t_restart) == 0`` and scipy immediately re-detects the same
#: crossing (``find_active_events`` treats a zero as active), which would spin
#: forever at one instant.  The state is carried across the gap by one explicit
#: Euler step (see ``_state_at_restart``), so a guard written on the *state* is
#: also strictly past its root at the restart; the error is the O(nudge^2) of
#: that single step, ~1e-22 of the span.
RESTART_NUDGE_FRACTION = 1e-11

#: Rounds of resets that may set each other off at one instant.
RESET_CASCADE_LIMIT = 20

#: Two shrinking intervals between resets of one block, the last one shorter
#: than this fraction of the span, count as accumulating.
RESET_ACCUMULATION_FRACTION = 1e-6

#: The same for a trigger that the reset turned around but that did not get
#: back across zero, as a fraction of the block's longest interval instead.
RESET_CONTACT_FRACTION = 1e-3


class StateResetError(RuntimeError):
    """A state reset could not be applied, so the compiled run has no valid result.

    ``block`` is the name of the block whose state should have been reset. The
    runner reports the error and does not fall back to the interpreter.
    """

    def __init__(self, block: str, message: str):
        super().__init__(message)
        self.block = block


class SegmentTooLongError(RuntimeError):
    """The RHS cannot be evaluated this far past the segment's start.

    ``t_reached`` is the time of the failed evaluation. The solver repeats the
    segment with an earlier end.
    """

    def __init__(self, message: str, t_reached: float):
        super().__init__(message)
        self.t_reached = float(t_reached)


class StateResetAccumulationError(StateResetError):
    """Infinitely many state resets in finite time (Zeno behaviour)."""


@dataclass
class EventSpec:
    """One scalar event function contributed by one compiled block.

    Attributes:
        block: Owning block name (diagnostics only).
        label: Short description of *which* crossing this is ("upper_limit").
        func: ``(t, y, signals) -> float``.  ``signals`` is the compiled
            evaluator's signal dict for this exact ``(t, y)``, so an event sees
            precisely the values the RHS saw -- including the three-group
            (sources -> algebraic -> D=0 state) execution order.
        direction: ``+1`` rising, ``-1`` falling, ``0`` either (scipy semantics).
        on_event: Optional ``(t, y, signals) -> None`` discrete update applied
            at the located root before integration restarts (relay latch flip,
            sample-and-hold capture, ...).
        on_start: Optional ``(t, y, signals) -> None`` run once at ``t0`` to
            reconcile a discrete mode with the actual initial condition (a relay
            whose input already sits past a threshold starts latched, not at its
            nominal default).
        on_jump: Optional ``(t, y, signals, switched=False) -> bool`` for a
            discrete mode, run wherever signals may have jumped later in the
            run: after the updates at a sample instant, after another block's
            event and after a state reset. A jump over a threshold has no root
            for the solver to locate, so without this hook a frozen latch would
            miss it. It derives the mode from the present input and returns
            True when that changed it. It may be called several times at one
            instant, each time from the mode that held before the jump (see
            :func:`settle_latches`). ``switched`` is True when ``on_event`` has
            just set the mode and no jump is known to have followed.
        monotonic: True when ``g`` is monotonic in ``t`` and so cannot change
            sign twice inside one step -- a pure time event like a Step edge
            (``t - delay``).  ``solve_ivp`` only compares event signs at
            accepted step ends, so a *non*-monotonic ``g`` can dip through zero
            and back inside a single large step and be missed entirely; the
            driver caps the step size when any such event is present.  Marking a
            genuinely monotonic event keeps that cap (and its cost) away from
            diagrams that only have step/ramp edges.
        state_reset: True when ``on_event`` writes the ODE state ``y`` in place.
            ``func`` is then a two-level trigger, positive or not positive (an
            exact zero is not positive), ``direction`` selects its edge, and
            errors in ``func`` or ``on_event`` stop the run.
        feedback: Only read for ``state_reset``. False when the trigger does not
            depend on the block it resets, so the resets cannot accumulate.
        edges: ``(first, period)`` of an event whose instants are known in
            advance, ``first + k * period`` (``period`` None: only ``first``).
            The driver then ends a segment just before each instant instead of
            searching for a root of ``func``. No solver step contains the jump,
            so it cannot leak into the states before it: a filter at rest that
            seemed to move made a kink behind it fire again and again.
    """

    block: str
    label: str
    func: Callable[[float, np.ndarray, Dict[str, Any]], float]
    direction: float = 0.0
    on_event: Optional[Callable[[float, np.ndarray, Dict[str, Any]], None]] = None
    on_start: Optional[Callable[[float, np.ndarray, Dict[str, Any]], None]] = None
    on_jump: Optional[Callable[..., bool]] = None
    monotonic: bool = False
    state_reset: bool = False
    feedback: bool = True
    edges: Optional[Tuple[float, Optional[float]]] = None

    def next_edge(self, t: float) -> Tuple[float, float, float]:
        """``(edge, switched, before)`` for the first of ``edges`` after ``t``.

        The signal has its new value from ``switched`` on at the latest, and still
        the old one at ``before``. A periodic source switches up to 1e-9 periods
        early, so that a grid point that rounds to just below an edge is after it.
        """
        if self.edges is None:
            return np.inf, np.inf, np.inf
        edge, period = self.edges
        if period is None:
            return (edge, edge, edge - 4.0 * np.spacing(abs(edge))) if edge > t else (np.inf,) * 3
        early = 1e-9 * period
        k = np.floor((t - edge) / period + 2e-9) + 1.0
        edge += k * period
        return edge, edge - early, edge - 2.0 * early

    @property
    def name(self) -> str:
        return "{}:{}".format(self.block, self.label)


def signal_scalar(signals: Dict[str, Any], key: Optional[str], default: float = 0.0) -> float:
    """Read ``signals[key]`` as a scalar float.

    Event functions must be scalar, but compiled signals are freely scalar or
    vector (a Mux output, a length-1 Constant, ...).  Mirrors the reduction the
    scalar kernels already do (``np.ravel(v)[0]``) so an event never disagrees
    with the block whose switching it is watching.
    """
    if not key:
        return float(default)
    val = signals.get(key, default)
    arr = np.ravel(np.asarray(val, dtype=float))
    if arr.size == 0:
        return float(default)
    return float(arr[0])


class _SignalCache:
    """One-entry ``(t, y) -> signals`` memo around the compiled evaluator.

    ``solve_ivp`` calls every event function in turn at the same ``(t, y)``.
    Without this each would trigger its own full-diagram evaluation; with it a
    diagram contributing N events costs one evaluation per probe instead of N.
    """

    __slots__ = ("_evaluate", "_t", "_y", "_signals")

    def __init__(self, evaluate: Callable):
        self._evaluate = evaluate
        self._t = None
        self._y = None
        self._signals = None

    def signals(self, t, y) -> Dict[str, Any]:
        y = np.asarray(y, dtype=float)
        if (
            self._t is not None
            and t == self._t
            and self._y is not None
            and self._y.shape == y.shape
            and np.array_equal(self._y, y)
        ):
            return self._signals
        _, signals = self._evaluate(t, y)
        self._t = t
        self._y = y.copy()
        self._signals = signals
        return signals

    def fresh_signals(self, t, y) -> Dict[str, Any]:
        """:meth:`signals` without the memo (a mode has changed since)."""
        self.invalidate()
        return self.signals(t, y)

    def invalidate(self) -> None:
        self._t = None
        self._y = None
        self._signals = None


class EventSolveResult:
    """``solve_ivp``-shaped result for a segmented (event-driven) solve.

    Carries the attributes ``SimulationEngine`` and
    ``diablos.core.engine.solver_diagnostics`` read off a scipy result, plus the
    event bookkeeping this module adds.
    """

    __slots__ = (
        "t",
        "y",
        "success",
        "message",
        "status",
        "nfev",
        "njev",
        "nlu",
        "event_log",
        "n_events",
        "n_segments",
        "guard_tripped",
        "guard_reason",
        "mode_history",
        "events_off_at",
        "n_sample_hits",
        "contradictory_relays",
    )

    def __init__(self):
        self.t = None
        self.y = None
        self.success = True
        self.message = ""
        self.status = 0
        self.nfev = 0
        self.njev = 0
        self.nlu = 0
        self.event_log: List[Tuple[float, List[str]]] = []
        self.n_events = 0
        self.n_segments = 0
        self.guard_tripped = False
        self.guard_reason = None
        # (t, [mode per holder in mode_states order]) after seeding at t0 and
        # after every located event; the post-solve replay walks this so a
        # latched block's recorded output switches exactly where the solve did.
        self.mode_history: List[Tuple[float, List[Any]]] = []
        # Instant from which latches free-ran again (chattering guard), or None.
        self.events_off_at: Optional[float] = None
        # Sample instants processed through ``on_breakpoint`` (t0 included).
        self.n_sample_hits = 0
        # Relays without a consistent mode -> the first instant of it.
        self.contradictory_relays: Dict[str, float] = {}

    def report_contradiction(self, t: float, blocks: List[str]) -> None:
        """Record and log relays that found no consistent mode at ``t``."""
        new = [name for name in blocks if name not in self.contradictory_relays]
        for name in new:
            self.contradictory_relays[name] = float(t)
        if new:
            logger.warning(
                "Relay %s drives its own input without a state in between, and at t=%.6g s "
                "neither of its outputs agrees with the input it causes. The run continues with "
                "one of them, and the result depends on which. Put a state or a delay in the "
                "loop, or make the relay's band wider than the feedback.",
                ", ".join(new),
                t,
            )

    def summary(self) -> Dict[str, Any]:
        """Compact dict for the run diagnostics / log line."""
        return {
            "enabled": True,
            "n_events": int(self.n_events),
            "n_segments": int(self.n_segments),
            "guard_tripped": bool(self.guard_tripped),
            "guard_reason": self.guard_reason,
            "n_sample_hits": int(self.n_sample_hits),
            "contradictory_relays": dict(self.contradictory_relays),
            # Keep the log bounded: the first few instants are what a user
            # needs to see; the count above says how many there were in total.
            "first_events": [(float(t), list(labels)) for t, labels in self.event_log[:10]],
        }


def _make_event_callable(spec: EventSpec, cache: _SignalCache):
    """Wrap an EventSpec as the ``event(t, y) -> float`` scipy expects."""
    # A signal can rest on zero: an integrator output about to be reset, the
    # input of an Abs before a Step, of a Saturation held at its limit. scipy
    # counts a step from zero to zero as a crossing, so the event would fire
    # again and again at the start of the segment. Zero therefore belongs to
    # the "not positive" side. Not so for a relay, which switches on reaching
    # its threshold, and for a time edge, which nothing rests on.
    if spec.edges is not None:

        def _event(t, y):
            return 1.0  # the driver stops at the edges itself

        _event.terminal, _event.direction = True, 0.0
        return _event

    zero_is_below = spec.state_reset or (spec.on_event is None and not spec.monotonic)

    def _event(t, y, _spec=spec, _cache=cache):
        try:
            value = float(_spec.func(t, y, _cache.signals(t, y)))
            if value == 0.0 and zero_is_below:
                return -np.finfo(float).tiny
            return value
        except SegmentTooLongError:
            raise  # the driver repeats the segment with an earlier end
        except Exception as e:  # noqa: BLE001 - an event must never break a solve
            if _spec.state_reset:
                raise _reset_failure(_spec, t, e) from e
            logger.debug("Event %s failed to evaluate at t=%s", _spec.name, t, exc_info=True)
            # A constant keeps the sign flat so no spurious crossing is seen.
            return 1.0

    _event.terminal = True
    _event.direction = float(spec.direction)
    return _event


def _reset_failure(spec: EventSpec, t: float, error: Exception) -> StateResetError:
    return StateResetError(
        spec.block, "state reset of {} failed at t={:.9g} s: {}".format(spec.block, t, error)
    )


def _includes(specs, spec: EventSpec) -> bool:
    """Whether ``spec`` itself (not an equal one) is in ``specs``."""
    return any(spec is other for other in specs)


class _Latches:
    """The frozen latches of one run, re-derived where the signals jump."""

    def __init__(
        self, specs: List[EventSpec], cache: "_SignalCache", mode_states=None, on_contradiction=None
    ):
        # Execution order, so a latch that feeds another one settles first.
        self._specs = [spec for spec in specs or () if spec.on_jump is not None]
        self._cache = cache
        self._mode_states = mode_states
        self._on_contradiction = on_contradiction

    def settle(self, t: float, y, switched=(), base=None) -> List[EventSpec]:
        """Settle the latches at ``(t, y)``; return the specs whose mode changed.

        ``switched`` are the specs that fired at this instant. ``base`` are the
        modes to start from (:func:`latch_modes`), by default the present ones;
        "changed" is relative to them. See :func:`settle_latches`.
        """
        if not self._specs:
            return []
        changed = [False] * len(self._specs)

        def hook(i, spec):
            def run(t, y, signals):
                changed[i] = bool(spec.on_jump(t, y, signals, _includes(switched, spec)))

            return run

        hooks = [hook(i, spec) for i, spec in enumerate(self._specs)]
        try:
            settle_latches(
                self._cache.fresh_signals,
                hooks,
                self._mode_states,
                t,
                y,
                base,
                self._on_contradiction,
            )
        except Exception:  # noqa: BLE001 - a latch update must not abort the run
            logger.debug("Latches could not be updated at t=%s", t, exc_info=True)
        self._cache.invalidate()
        return [spec for spec, moved in zip(self._specs, changed) if moved]


class _StateResets:
    """Edge bookkeeping for the ``state_reset`` events of one run.

    The root finder locates a trigger that crosses zero *inside* a segment. It
    cannot see a level change that falls between two segments, and segments are
    split wherever the diagram jumps. So the trigger levels are compared on
    both sides of every split, and an unreported edge gets its reset there.
    """

    def __init__(self, specs: List[EventSpec], cache: "_SignalCache", span: float, latches=None):
        self._specs = specs
        self._cache = cache
        self._latches = latches or _Latches([], cache)
        self._span = span
        # Reset times per (spec, trigger level after the edge).
        self._times: Dict[Tuple[int, bool], List[float]] = {}
        self._longest: Dict[Tuple[int, bool], float] = {}

    def levels(self, t: float, y) -> List[bool]:
        """Whether each trigger is positive at ``(t, y)``."""
        out = []
        for spec in self._specs:
            try:
                out.append(float(spec.func(t, y, self._cache.signals(t, y))) > 0.0)
            except Exception as e:  # noqa: BLE001 - reported with the block's name
                raise _reset_failure(spec, t, e) from e
        return out

    def edges(self, before: List[bool], after: List[bool]) -> List[EventSpec]:
        """Specs whose trigger edge lies between two level snapshots."""
        return [
            spec
            for spec, was, now in zip(self._specs, before, after)
            if was != now and (spec.direction == 0 or (spec.direction > 0) == now)
        ]

    def unreported(self, start: List[bool], end: List[bool]) -> List[bool]:
        """Levels to look for an edge from at the end of a segment without a root.

        These are the ``end`` levels, except where a trigger has an edge between
        ``start`` and ``end``. The solver judges a crossing from its own end
        state, and the interpolated one can lie on the other side of a trigger
        that is zero right there; that edge has yet to get its reset.
        """
        lost = self.edges(start, end)
        return [
            was if _includes(lost, spec) else now for spec, was, now in zip(self._specs, start, end)
        ]

    def after_sample(self, fired, before, after, sampled) -> List[EventSpec]:
        """Resets due when a sample was taken at the same instant as a root.

        ``after`` are the levels past the root with the old samples, ``sampled``
        with the new ones. An edge that the new samples take back is not an
        edge; one that they cause is.
        """
        taken_back = [
            spec
            for spec, was, old, new in zip(self._specs, before, after, sampled)
            if old != was and new == was
        ]
        kept = [s for s in fired if s.state_reset and not _includes(taken_back, s)]
        return kept + [s for s in self.edges(before, sampled) if not _includes(kept, s)]

    def settle(
        self, before: List[bool], t: float, y, switched=()
    ) -> Tuple[np.ndarray, List[EventSpec]]:
        """Apply the resets set off by a jump from the ``before`` levels to ``(t, y)``.

        Each round's resets may move latches and other triggers, so this repeats
        until no trigger has an edge. Returns the settled state and every spec
        applied, latches included. ``switched`` is for :meth:`_Latches.settle`.
        """
        y = np.array(y, dtype=float)
        applied: List[EventSpec] = []
        for _ in range(RESET_CASCADE_LIMIT):
            applied.extend(self._latches.settle(t, y, switched))
            now = self.levels(t, y)
            hit = self.edges(before, now)
            if not hit:
                return y, applied
            _apply_discrete_updates(hit, t, y, self._cache)
            applied.extend(hit)
            before, switched = now, ()
        names = ", ".join(sorted({spec.block for spec in hit}))
        raise StateResetAccumulationError(
            hit[0].block,
            "state resets of {} set each other off without end at t={:.9g} s".format(names, t),
        )

    def _held(self, before, fired, levels) -> List[Tuple[int, bool]]:
        """``(index, fired level)`` of the fired specs whose trigger stayed on that level."""
        out = []
        for i, spec in enumerate(self._specs):
            if _includes(fired, spec):
                level = spec.direction > 0 if spec.direction else not before[i]
                if levels[i] == level:
                    out.append((i, level))
        return out

    def check_accumulation(self, t_event: float, before, fired, t: float, y) -> None:
        """Raise when the resets of a fired spec accumulate at ``t_event``.

        A trigger that is still on its fired side after the reset has either
        been left there on purpose or was not brought back because the reset is
        smaller than the rounding error of the state. In the second case the
        next edge is never seen. Two shrinking intervals between edges of the
        same sign, far below the span, identify it. A trigger that does not
        depend on the reset (``feedback`` False) cannot accumulate, whatever
        its edges look like.
        """
        for i, spec in enumerate(self._specs):
            if _includes(fired, spec):
                level = spec.direction > 0 if spec.direction else not before[i]
                times = self._times.setdefault((i, level), [])
                times.append(t_event)
                del times[:-3]
                if len(times) > 1:
                    longest = self._longest.get((i, level), 0.0)
                    self._longest[i, level] = max(longest, times[-1] - times[-2])
        limit = RESET_ACCUMULATION_FRACTION * self._span
        for i, level in self._held(before, fired, self.levels(t, y)):
            if self._shrinking(i, level) < limit:
                raise self.accumulation_error(t_event, [self._specs[i]])

    def check_contact(self, model_func, t_event: float, before, fired, points) -> None:
        """Raise when a reset turned a trigger around that then stays on its fired side.

        This is the end of an accumulation in which the rebound got smaller than
        the solver can resolve while the intervals were still long compared with
        the span. ``points`` are ``(t, y)`` just before the reset, just after it
        and at the restart. The trigger is either where it was before the reset
        (only its rate changed), exactly at zero, or the last interval is far
        shorter than the block's longest one. A trigger that was already on its
        way off the fired side before the reset means the solver lost the rebound
        before that.
        """
        (t0, y0), after, restart = points
        for i, level in self._held(before, fired, self.levels(*restart)):
            interval = self._shrinking(i, level)
            longest = self._longest.get((i, level), 0.0)
            if not np.isfinite(interval):
                continue
            depth = self._distance(i, level, *after)
            if (
                depth in (0.0, self._distance(i, level, t0, y0))
                or interval < RESET_CONTACT_FRACTION * longest
            ) and any(self._leaves(model_func, i, level, t, y) for t, y in points):
                raise self.accumulation_error(t_event, [self._specs[i]])

    def _leaves(self, model_func, i: int, level: bool, t: float, y) -> bool:
        """Whether the first visible change of the trigger from ``(t, y)`` is off its fired side."""
        flow = _linear_flow(model_func, t, y)
        now = self._distance(i, level, t, y)
        step = RESTART_NUDGE_FRACTION * self._span
        while step < self._longest[i, level]:
            ahead = self._distance(i, level, t + step, flow(t + step))
            if ahead != now:
                return ahead < now
            step *= 2.0
        return False

    def check_unlocatable(self, t_event: Optional[float], error: ValueError) -> None:
        """Raise when scipy's root finder failed because a rebound is below rounding error.

        It evaluates the trigger at the segment start through the interpolant,
        and a rebound that small can have the other sign there.
        """
        if "different signs" not in str(error):
            return
        for (i, level), times in self._times.items():
            if times[-1] == t_event and np.isfinite(self._shrinking(i, level)):
                raise self.accumulation_error(t_event, [self._specs[i]]) from error

    def _shrinking(self, i: int, level: bool) -> float:
        """The last interval between resets if it is the shorter one of two, else infinity.

        Intervals as short as the restart nudge cannot shrink any further.
        """
        times = self._times[i, level]
        if len(times) < 3 or not self._specs[i].feedback:
            return np.inf
        first, second = times[1] - times[0], times[2] - times[1]
        shortest = 2.0 * RESTART_NUDGE_FRACTION * self._span
        return second if second < first or second <= shortest else np.inf

    def _distance(self, i: int, level: bool, t: float, y) -> float:
        """How far the trigger is on its fired side; negative once it has left it."""
        value = float(self._specs[i].func(t, y, self._cache.signals(t, y)))
        return value if level else -value

    def lift(self, model_func, others, before, fired, t: float, y, t_max: float, nudge: float):
        """Restart point inside a rebound that the restart nudge did not reach.

        A slow rebound moves the trigger by less than its rounding error within
        one nudge, so the trigger is still on its fired side at ``(t, y)``. A
        solver step longer than the rebound would then never see it leave that
        side, and the next edge would be lost. When the flow does bring the
        trigger back, this returns a point near the top of the rebound.
        The probes stop before ``t_max``, or as soon as the trigger moves away.

        ``others`` are the event functions of the other blocks: a point past one
        of their roots is not used.
        """
        for i, level in self._held(before, fired, self.levels(t, y)):
            if not self._specs[i].feedback:
                continue
            best = None
            distance = self._distance(i, level, t, y)
            step = 2.0 * nudge
            while t + step < t_max:
                y_try = _rk4_step(model_func, t, y, step)
                now = self._distance(i, level, t + step, y_try)
                if now > distance:
                    break
                distance = now
                if now <= 0.0 if level else now < 0.0:
                    best = (t + step, y_try)
                step *= 2.0
            if best is None:
                continue
            if all((g(t, y) > 0.0) == (g(*best) > 0.0) for g in others):
                return best
        return t, y

    @staticmethod
    def accumulation_error(t_event: float, fired) -> StateResetAccumulationError:
        names = ", ".join(sorted({spec.block for spec in fired}))
        return StateResetAccumulationError(
            fired[0].block,
            "state resets of {} accumulate near t={:.6g} s (infinitely many resets in finite "
            "time); end the simulation before this time or change the model".format(names, t_event),
        )

    def guard_error(self, result: "EventSolveResult", t_event: float, fired) -> StateResetError:
        """The chattering guard's limit, as an error: without events there is no reset."""
        resets = [spec for spec in fired if spec.state_reset]
        if resets and result.guard_reason.startswith("chattering"):
            return self.accumulation_error(t_event, resets)
        spec = (resets or self._specs)[0]
        return StateResetError(
            spec.block,
            "the state reset of {} needs zero-crossing detection, which stopped: {}".format(
                spec.block, result.guard_reason
            ),
        )


def reset_mode_states(mode_states, frozen: bool) -> None:
    """Restore every latch/mode holder to its initial value.

    Compiled closures are cached across runs (``_compile_system_cached``), so a
    latch holding last run's mode would leak into the next one.  ``frozen``
    says whether the mode is under event control (updated only at located
    roots) or free-running (legacy behaviour, used after a guard trip).

    Only a holder whose block actually contributed an event is frozen: a block
    that opted out of zero-crossing keeps its latch free-running even while
    other blocks in the same diagram are event-driven.
    """
    for holder in mode_states or ():
        holder["mode"] = holder.get("init")
        holder["frozen"] = bool(frozen) and bool(holder.get("event_driven", False))
        reset = holder.get("reset")
        if reset is not None:
            # Sampled-data holders also carry run-local block params.
            reset(holder)


def latch_modes(mode_states) -> List[Any]:
    """Modes of the latch holders (the sampled holders are left out)."""
    return [h.get("mode") for h in mode_states or () if h.get("kind") != "sampled"]


def settle_latches(
    signals_at, hooks, mode_states, t: float, y, base=None, on_contradiction=None
) -> Dict[str, Any]:
    """Bring every latch in line with its input at ``(t, y)``; return the signals.

    For an instant at which signals jump.  Each latch restarts from ``base``,
    the mode it had before the jump, and ``hooks`` (the ``on_start`` or
    ``on_jump`` hooks) move it according to its present input.  Restarting
    matters while the sampled blocks of one instant update one after the other:
    a latch fed by two of them sees a mix of fresh and held values in between,
    and must not remember a switch that only that mix caused.

    Latches can feed each other, so the diagram is evaluated again until no
    mode changes, at most once per latch and once more.  Relays that drive
    themselves or each other without any delay may have no consistent modes;
    they keep the last ones tried, and ``on_contradiction`` is told.

    Args:
        signals_at: ``(t, y) -> signals``, a fresh evaluation at every call.
        hooks: Hooks to run after each evaluation.
        mode_states: All mode holders; the sampled ones are not touched.
        base: Modes to start from, as :func:`latch_modes` returns them.
            Defaults to the present ones.
        on_contradiction: ``(t, block names) -> None``, called when the last
            evaluation still moved the latches of these blocks.
    """
    latches = [h for h in mode_states or () if h.get("kind") != "sampled"]
    base = latch_modes(latches) if base is None else base
    driven = [(h, mode) for h, mode in zip(latches, base) if h.get("event_driven", False)]
    flags = [h.get("frozen", False) for h in latches]
    signals: Dict[str, Any] = {}
    try:
        for holder, mode in zip(latches, base):
            holder["mode"] = mode
        for holder, _mode in driven:
            holder["frozen"] = True
        for _ in range(len(driven) + 1):
            for holder, mode in zip(latches, base):
                if not holder.get("event_driven", False):
                    holder["mode"] = mode  # free-running: the evaluation itself moves it
            before = [holder["mode"] for holder, _mode in driven]
            signals = signals_at(t, y)
            if not hooks:
                break
            for holder, mode in driven:
                holder["mode"] = mode
            for hook in hooks:
                hook(t, y, signals)
            if [holder["mode"] for holder, _mode in driven] == before:
                break
        else:
            if on_contradiction is not None:
                moved = [h for (h, _mode), was in zip(driven, before) if h["mode"] != was]
                on_contradiction(t, [str(h.get("block", "?")) for h in moved])
    finally:
        for holder, frozen in zip(latches, flags):
            holder["frozen"] = frozen
    return signals


def set_latch_modes(mode_states, modes) -> None:
    """Put back the modes that :func:`latch_modes` returned."""
    latches = [h for h in mode_states or () if h.get("kind") != "sampled"]
    for holder, mode in zip(latches, modes):
        holder["mode"] = mode


def jump_hooks(specs) -> List[Callable]:
    """The ``on_jump`` hooks of ``specs``."""
    return [spec.on_jump for spec in specs or () if spec.on_jump is not None]


@dataclass
class _SegmentLoop:
    """Mutable state the segmented driver carries from one segment to the next.

    Attributes:
        idx: Next unfilled column of the output grid.
        t_start, y_start: Where the next segment starts (a nudge past the
            last root, with the state carried across the gap).
        events_active: False once the chattering guard has tripped.
        last_event_t: Instant of the previous located root, or None.
        chatter_streak: Consecutive roots closer than the minimum separation.
    """

    idx: int
    t_start: float
    y_start: np.ndarray
    events_active: bool = True
    last_event_t: Optional[float] = None
    chatter_streak: int = 0


def solve_with_events(
    model_func,
    t_span,
    y0,
    t_eval,
    specs: List[EventSpec],
    method: str,
    rtol: float,
    atol: float,
    max_events: int = DEFAULT_MAX_EVENTS,
    mode_states=None,
    max_step=None,
    fallback_integrator=None,
    solve_ivp=None,
    breakpoints=None,
    on_breakpoint=None,
    on_segment_end=None,
    segment_limit=None,
) -> EventSolveResult:
    """Integrate ``model_func`` with terminal zero-crossing events.

    Integration proceeds in segments.  Each segment runs to ``t_span[1]`` with
    every event marked terminal; if one fires, the root is the segment end, the
    discrete updates of all events that fired at that instant are applied, and
    the next segment restarts a hair past the root with the same (continuous)
    state.  Every segment writes its share of the caller's ``t_eval`` grid, so
    the returned ``t`` is exactly ``t_eval`` and ``y`` has the same
    ``(n_states, len(t_eval))`` shape a plain ``solve_ivp`` would return --
    replay, scope capture, CSV/NPZ export and plotting see no difference.

    The phases, in order, are the private helpers below: ``_step_cap`` (cap the
    solver stride when a non-monotonic event is present), ``_seed_modes`` (run
    the ``on_start`` hooks at ``t0``), then per segment ``_fill_gap_samples``
    (grid points inside a restart nudge), ``_run_segment`` (one ``solve_ivp``
    call, output written in place), ``_resolve_event`` (earliest root and every
    event at that instant), ``_apply_discrete_updates`` (``on_event`` hooks),
    ``_record_event`` (log, mode snapshot, count), ``_update_chatter_guard``
    (streak / cap bookkeeping), ``_restart_point`` (nudged ``t`` and the state
    one Euler step past the root) and, once the guard trips, ``_disable_events``
    followed by ``_finish_fixed_step``.  With ``state_reset`` specs present,
    :class:`_StateResets` also looks for reset edges at every segment boundary,
    a sample instant or grid point that shares the root's instant (within the
    minimum separation) takes the state from before the reset, and a guard trip
    raises instead of finishing without events.  :class:`_Latches` updates the
    latches at the same boundaries, before and after a reset.

    Args:
        model_func: Compiled RHS with an ``.evaluate(t, y)`` attribute (see
            ``SystemCompiler.compile_system``).
        t_span: ``(t0, t_end)``.
        y0: Initial state.
        t_eval: Output grid (must be sorted and inside ``t_span``).
        specs: Event functions to watch.  May be empty when ``breakpoints``
            are given (a sampled diagram with no discontinuities).
        method: A scipy adaptive method name (RK45, LSODA, ...).
        rtol, atol: Solver tolerances.
        max_events: Hard cap before the chattering guard trips.
        mode_states: Latch/mode holder dicts to reset (and unfreeze on a guard
            trip).
        max_step: Cap on the solver's internal step, applied only when some
            event is non-monotonic (see ``EventSpec.monotonic``).  ``solve_ivp``
            compares event signs at accepted step ends only, so a signal that
            crosses a threshold and comes back inside one large step would be
            missed; capping at the output step makes anything visible in the
            output visible to the detector.  Pass the simulation ``dt``.
        fallback_integrator: ``(f, grid, y0, scheme) -> y_history`` used to
            finish the run after the chattering guard trips.  A chattering
            system is one an adaptive solver cannot integrate at all -- its
            step collapses toward machine precision and the run never ends --
            so the fallback must be a fixed-step scheme, which terminates by
            construction (and matches what the interpreted path would produce).
            Omit it and the remainder is attempted with events simply switched
            off.
        solve_ivp: Injectable for tests; defaults to scipy's.
        breakpoints: Sorted sample instants in ``(t0, t_end]`` (sampled-data
            blocks).  Unlike an event a breakpoint is known in advance: the
            segment ends *exactly* there, ``on_breakpoint(t, y)`` applies the
            discrete updates, and the next segment starts at the same ``t``
            with the same ``y`` -- no nudge, no root finding.
        on_breakpoint: ``(t, y) -> None``, also called once at ``t0`` (the
            k = 0 sample) before the first segment when given.  Exceptions
            propagate: a failed sample must stop the run.  It may return
            False to say nothing was due at ``t`` (a breakpoint that only
            bounds a transport delay's segments); ``n_sample_hits`` counts
            the rest.
        on_segment_end: ``(sol) -> times`` after each successful segment and
            before the updates at its end (transport-delay history,
            ``diablos.core.engine.compiled_delays``); ``sol`` carries dense output
            (requested only when this hook is given). The returned times become
            further breakpoints.
        segment_limit: ``(signals) -> t`` where the next segment has to end at
            the latest (a variable delay's recorded history), from the signals at
            its start. When it comes before the next breakpoint, it becomes one. An RHS that
            raises :class:`SegmentTooLongError` shortens the segment further.

    Returns:
        EventSolveResult

    Raises:
        StateResetError: a state reset failed, or its events had to be given up.
        StateResetAccumulationError: the resets accumulate at a finite time.
    """
    if solve_ivp is None:
        from scipy.integrate import solve_ivp as solve_ivp

    t0 = float(t_span[0])
    tf = float(t_span[1])
    span = abs(tf - t0) or 1.0
    min_separation = MIN_SEPARATION_FRACTION * span
    nudge = RESTART_NUDGE_FRACTION * span

    t_eval = np.asarray(t_eval, dtype=float)
    n_points = int(t_eval.size)
    y0 = np.asarray(y0, dtype=float)

    result = EventSolveResult()
    result.t = t_eval
    result.y = np.zeros((y0.size, n_points))

    reset_mode_states(mode_states, frozen=True)
    step_cap = _step_cap(max_step, specs)
    cache = _SignalCache(model_func.evaluate)
    bps = np.asarray(breakpoints if breakpoints is not None else [], dtype=float)
    # The t0 sample comes first, and its hook seeds the latches a sampled block
    # reads (ZOH after a Hysteresis). The latches are then seeded from scratch:
    # one behind a sampled block must start from the first sample rather than
    # from the empty holder, 0 -- which, frozen, it would otherwise keep until
    # a real crossing.  The interpreter gets both from its dataflow order.
    if on_breakpoint is not None:
        on_breakpoint(t0, y0.copy())
        result.n_sample_hits += 1
        cache.invalidate()
        _reset_latches(mode_states)
    _seed_modes(specs, cache, t0, y0, mode_states, result.report_contradiction)
    latches = _Latches(specs, cache, mode_states, result.report_contradiction)
    result.mode_history.append((t0, _snapshot_modes(mode_states)))
    event_callables = [_make_event_callable(spec, cache) for spec in specs]
    reset_specs = [spec for spec in specs if spec.state_reset]
    resets = _StateResets(reset_specs, cache, span, latches) if reset_specs else None
    other_events = [g for g, spec in zip(event_callables, specs) if not spec.state_reset]

    def take_sample(t_hit, t, y, before=None):
        """Sample-instant updates due at ``t_hit``, applied to the state at ``t``.

        ``before`` are the trigger levels to look for an edge from, by default
        those at ``(t, y)`` with the old samples.
        """
        if resets and before is None:
            before = resets.levels(t, y)
        flipped = _apply_breakpoint(
            result, on_breakpoint, mode_states, cache, t_hit, y, latches, t_settle=t
        )
        if not resets:
            return y
        y, applied = resets.settle(before, t, y)
        if applied:
            _record_event(result, mode_states, t, flipped + applied)
            # The output at t itself is from before the reset.
            modes = result.mode_history.pop()[1]
            result.mode_history.append((float(np.nextafter(t, np.inf)), modes))
        return y

    def climb_out(before, fired) -> bool:
        """Move the restart point into a rebound too slow for the nudge (``lift``)."""
        # A transport delay's history may have no gap wider than its tolerance.
        reach = RESET_ACCUMULATION_FRACTION * span if on_segment_end is None else min_separation
        t_max = min(tf, loop.t_start + reach)
        if bp_i < bps.size:
            t_max = min(t_max, float(bps[bp_i]))
        t, y = loop.t_start, loop.y_start
        t_up, y_up = resets.lift(model_func, other_events, before, fired, t, y, t_max, nudge)
        if t_up > t:
            while loop.idx < n_points and t_eval[loop.idx] < t_up:
                step = max(0.0, t_eval[loop.idx] - t)
                result.y[:, loop.idx] = _rk4_step(model_func, t, y, step)
                loop.idx += 1
            y_up, applied = resets.settle(resets.levels(t, y), t_up, y_up)
            result.event_log[-1][1].extend(spec.name for spec in applied)
            if any(not spec.state_reset for spec in applied):
                result.mode_history.append((float(t_up), _snapshot_modes(mode_states)))
            loop.t_start, loop.y_start = t_up, y_up
        cache.invalidate()
        return t_up > t

    def finish_segment(sol, t_end):
        """Hand the segment to ``on_segment_end`` and add the breakpoints it returns.

        Comes after the last look at the signals before ``t_end``: from here on
        a transport delay reads what is behind a jump there.
        """
        nonlocal bps
        if on_segment_end is None:
            return
        for t in on_segment_end(sol) or ():
            bps = _with_breakpoint(bps, t, t_end, tf, t_eval, min_separation)
        cache.invalidate()

    loop = _SegmentLoop(idx=0, t_start=t0, y_start=y0.copy())
    bp_i = 0
    while True:
        loop.idx = _fill_gap_samples(result, t_eval, loop.idx, loop.t_start, loop.y_start)
        if loop.idx >= n_points and (bp_i >= bps.size or bps[bp_i] > tf):
            break

        # A restart nudge can carry t_start past a sample instant; take the
        # sample late rather than skip it.
        while bp_i < bps.size and bps[bp_i] <= loop.t_start:
            loop.y_start = take_sample(bps[bp_i], loop.t_start, loop.y_start)
            bp_i += 1
        if loop.idx >= n_points:
            break
        if segment_limit is not None:
            t_limit = float(segment_limit(cache.signals(loop.t_start, loop.y_start)))
            if t_limit < (bps[bp_i] if bp_i < bps.size else tf):
                bps = _with_breakpoint(bps, t_limit, loop.t_start, tf, t_eval, min_separation)
        seg_end = min(tf, float(bps[bp_i])) if bp_i < bps.size else tf
        at_breakpoint = bp_i < bps.size and seg_end == bps[bp_i]

        try:
            sol = _run_segment(
                solve_ivp,
                model_func,
                seg_end,
                t_eval,
                loop,
                result,
                method,
                rtol,
                atol,
                step_cap,
                event_callables,
                at_breakpoint,
                dense_output=on_segment_end is not None,
                specs=specs,
                min_separation=min_separation,
            )
        except SegmentTooLongError as e:
            t_end = loop.t_start + 0.8 * (min(e.t_reached, seg_end) - loop.t_start)
            shorter = _with_breakpoint(bps, t_end, loop.t_start, tf, t_eval, min_separation)
            if shorter is bps:
                raise
            bps = shorter
            cache.invalidate()
            continue
        except ValueError as e:
            if resets:
                resets.check_unlocatable(loop.last_event_t, e)
            raise
        if not sol.success:
            result.success = False
            break
        if sol.status != 1:
            if at_breakpoint:
                # Sample instant: same t, same y, discrete updates in between.
                y_end = np.asarray(sol.y, dtype=float)[:, -1].copy()
                before = None
                if resets:
                    before = resets.unreported(
                        resets.levels(loop.t_start, loop.y_start), resets.levels(seg_end, y_end)
                    )
                finish_segment(sol, seg_end)
                y_end = take_sample(seg_end, seg_end, y_end, before)
                bp_i += 1
                loop.t_start, loop.y_start = seg_end, y_end
                if seg_end < tf:
                    continue
            # Reached t_end with no further event: every remaining grid point
            # was produced by this segment. A jump exactly at t_end has no root
            # after it, but shows in the last output.
            if not at_breakpoint and latches.settle(tf, np.asarray(sol.y, dtype=float)[:, -1]):
                result.mode_history.append((tf, _snapshot_modes(mode_states)))
            result.status = 0
            break

        t_event, y_event, fired = _resolve_event(sol, specs, min_separation, loop.y_start)
        if t_event is None:
            # Terminal status without a locatable root (defensive).
            result.status = 0
            break

        t_restart = t_event
        if resets:
            flow = _linear_flow(model_func, t_event, y_event)
            back = max(t_event - nudge, min(loop.t_start, t_event))
            t_after = _nudged(t_event, nudge)
            before = resets.levels(back, flow(back))
            finish_segment(sol, t_event)
            # Latches first, along the flow before the reset: they pass their
            # output on within the instant, as on the interpreter.
            switched = [s for s in fired if not s.state_reset]
            due = [s for s in fired if s.state_reset]
            if switched:
                _apply_discrete_updates(switched, t_event, y_event, cache)
            modes = latch_modes(mode_states)
            flipped = latches.settle(t_after, flow(t_after), switched)
            after = resets.levels(t_after, flow(t_after))
            due += [s for s in resets.edges(before, after) if not _includes(due, s)]
            # The root is located to rounding, on either side of a sample
            # instant or grid point it coincides with. Both take the value
            # before the reset, whichever side it is.
            same_instant = max(t_event + min_separation, t_after)
            if bp_i < bps.size and bps[bp_i] <= same_instant:
                # The latches start over: they were settled on held samples.
                set_latch_modes(mode_states, modes)
                while bp_i < bps.size and bps[bp_i] <= same_instant:
                    t_hit = float(bps[bp_i])
                    _apply_breakpoint(
                        result, on_breakpoint, mode_states, cache, t_hit, flow(t_hit), latches
                    )
                    t_restart = max(t_restart, t_hit)
                    bp_i += 1
                t_after = max(t_restart, t_after)
                flipped = latches.settle(t_after, flow(t_after), switched, modes)
                sampled = resets.levels(t_after, flow(t_after))
                due = resets.after_sample(due, before, after, sampled)
                after = sampled
            modes_before_reset = _snapshot_modes(mode_states)
            flipped_by_reset = []
            if due:
                # x0 is the value before the instant, on whichever side the root is.
                _apply_discrete_updates(due, t_event, y_event, cache, t_signals=back)
                # At the reset value itself; the restart point is past it.
                flipped_by_reset = latches.settle(t_after, y_event)
            fired = switched + [s for s in flipped if not _includes(switched, s)] + due
            fired += [s for s in flipped_by_reset if not _includes(fired, s)]
        else:
            finish_segment(sol, t_event)
            _apply_discrete_updates(fired, t_event, y_event, cache)
        t_modes = t_event if resets and due else _output_instant(result, t_event, min_separation)
        _record_event(result, mode_states, t_event, fired, t_modes)
        _update_chatter_guard(result, loop, t_event, fired, min_separation, max_events)
        loop.t_start, loop.y_start = _restart_point(model_func, t_event, y_event, nudge, t_restart)
        cache.invalidate()

        if not resets:
            # A sample due by now is taken at the top of the loop, which settles
            # the latches. Before it they would see a mix of the event's new
            # signals and the old samples.
            sample_due = bp_i < bps.size and bps[bp_i] <= loop.t_start
            flipped = [] if sample_due else latches.settle(loop.t_start, loop.y_start, fired)
            if flipped:
                result.event_log[-1][1].extend(spec.name for spec in flipped)
                result.mode_history[-1] = (t_modes, _snapshot_modes(mode_states))
        else:
            loop.y_start, applied = resets.settle(
                after, loop.t_start, loop.y_start, () if due else switched
            )
            late = [s for s in applied if not _includes(fired, s)]
            result.event_log[-1][1].extend(spec.name for spec in late)
            fired += late
            if result.guard_tripped:
                raise resets.guard_error(result, t_event, fired)
            was_reset = any(s.state_reset for s in fired)
            fill_to = same_instant if was_reset else t_restart
            while loop.idx < n_points and t_eval[loop.idx] <= fill_to:
                result.y[:, loop.idx] = flow(t_eval[loop.idx])
                loop.idx += 1
            if flipped_by_reset or any(not s.state_reset for s in applied):
                # The outputs up to fill_to are from before the reset.
                result.mode_history[-1] = (float(t_event), modes_before_reset)
                t_modes = float(np.nextafter(fill_to, np.inf)) if was_reset else t_modes
                result.mode_history.append((t_modes, _snapshot_modes(mode_states)))
            if was_reset:
                resets.check_accumulation(t_event, before, fired, loop.t_start, loop.y_start)
                if not climb_out(before, fired):
                    points = [
                        (t_event, flow(t_event)),
                        (t_event, y_event),
                        (loop.t_start, loop.y_start),
                    ]
                    resets.check_contact(model_func, t_event, before, fired, points)
                    cache.invalidate()

        if result.guard_tripped and loop.events_active:
            _disable_events(result, loop, mode_states)
            if fallback_integrator is not None:
                loop.idx = _finish_fixed_step(
                    result,
                    model_func,
                    t_eval,
                    loop.idx,
                    loop.t_start,
                    loop.y_start,
                    fallback_integrator,
                    breakpoints=bps[bp_i:],
                    on_hit=lambda t, y: _apply_breakpoint(
                        result, on_breakpoint, mode_states, cache, t, y, latches
                    ),
                    mode_states=mode_states,
                )
                break

    _truncate_to_produced(result, t_eval, loop.idx)
    return result


def _with_breakpoint(bps, t: float, t_now: float, tf: float, t_eval, tol: float):
    """``bps`` with ``t`` added, on the output grid point within ``tol`` if there is one.

    Unchanged when ``t`` is not inside ``(t_now, tf]`` or already there.
    """
    if t <= t_now + tol or t > tf + tol:
        return bps
    j = int(np.searchsorted(t_eval, t - tol))
    if j < t_eval.size and t_eval[j] <= t + tol:
        t = float(t_eval[j])
    t = min(t, tf)
    j = int(np.searchsorted(bps, t - tol))
    if j < bps.size and bps[j] <= t + tol:
        return bps
    return np.insert(bps, j, t)


def _step_cap(max_step, specs: List[EventSpec]) -> float:
    """Solver step cap: ``max_step`` when some event is non-monotonic, else unbounded.

    A monotonic event (a Step edge, say) cannot hide a round trip through zero
    inside one step, so a diagram whose only discontinuities are scheduled in
    time keeps the solver's full stride.
    """
    step_cap = np.inf
    if max_step and np.isfinite(max_step) and max_step > 0:
        if any(not spec.monotonic and spec.edges is None for spec in specs):
            step_cap = float(max_step)
    return step_cap


def _reset_latches(mode_states) -> None:
    """Latch holders back to their initial mode; sampled holders keep theirs."""
    for holder in mode_states or ():
        if holder.get("kind") != "sampled":
            holder["mode"] = holder.get("init")


def _seed_modes(
    specs: List[EventSpec],
    cache: _SignalCache,
    t0: float,
    y0: np.ndarray,
    mode_states=(),
    on_contradiction=None,
) -> None:
    """Run every ``on_start`` hook at ``(t0, y0)`` and drop the cached signals.

    Seeds discrete modes from the initial condition before the first segment,
    so a latch whose input already sits past a threshold starts in the right
    mode instead of switching spuriously on the way back.  A diagram with no
    ``on_start`` hooks costs nothing here.
    """
    hooks = [spec.on_start for spec in specs if spec.on_start is not None]
    if not hooks:
        return
    try:
        settle_latches(
            cache.fresh_signals, hooks, mode_states, t0, y0, on_contradiction=on_contradiction
        )
    except Exception:  # noqa: BLE001 - seeding is best-effort
        logger.debug("Event mode seeding failed at t0", exc_info=True)
    cache.invalidate()


def _fill_gap_samples(result, t_eval, idx: int, t_start: float, y_start) -> int:
    """Write ``y_start`` into every grid point before ``t_start``; return the new index.

    Grid points inside a restart nudge gap: the state is continuous there, so
    carry the event-time state across the (sub-picosecond) gap rather than
    dropping the sample and shortening the output.
    """
    n_points = int(t_eval.size)
    while idx < n_points and t_eval[idx] < t_start:
        result.y[:, idx] = y_start
        idx += 1
    return idx


def _run_segment(
    solve_ivp,
    model_func,
    seg_end: float,
    t_eval,
    loop: _SegmentLoop,
    result: EventSolveResult,
    method: str,
    rtol: float,
    atol: float,
    step_cap: float,
    event_callables,
    at_breakpoint: bool = False,
    dense_output: bool = False,
    specs=(),
    min_separation: float = 0.0,
):
    """One ``solve_ivp`` call from ``loop.t_start`` towards ``seg_end``.

    ``seg_end`` is ``t_end`` or the next sample instant.  The segment owns the
    grid points up to and including ``seg_end``.  With ``at_breakpoint``,
    ``seg_end`` is evaluated even when it is not a grid point, so the caller
    has the state at the sample instant in ``sol.y[:, -1]``.

    Writes the grid samples the segment produced into ``result.y`` (advancing
    ``loop.idx``), folds the solver counters and the last message/status into
    ``result``, and returns the raw scipy result so the caller can tell a
    finished run from a terminal event.  With events switched off (after a
    guard trip) the call is a plain, uncapped ``solve_ivp``.

    When a known edge (``EventSpec.edges``) comes first, the solver stops just
    before it and the result reports the edge as a located event.
    """
    edges = [spec.next_edge(loop.t_start) for spec in specs] if loop.events_active else []
    edge, switched, before = min(edges, default=(np.inf,) * 3)
    to_edge = switched <= seg_end
    if to_edge:
        at_breakpoint = False
        seg_end = max(before, loop.t_start)
        if seg_end - loop.t_start <= min_separation:
            sol = SimpleNamespace(success=True, status=0, t=[], y=[], y_end=loop.y_start)
            sol.sol = SimpleNamespace(ts=np.array([loop.t_start]))
            return _at_edge(sol, model_func, edges, edge, loop.t_start, t_eval, loop, result)
    hi = int(np.searchsorted(t_eval, seg_end, side="right"))
    seg_eval = t_eval[loop.idx : hi]
    n_grid = int(seg_eval.size)
    if (at_breakpoint or to_edge) and (n_grid == 0 or seg_eval[-1] < seg_end):
        seg_eval = np.append(seg_eval, seg_end)
    extra = {"dense_output": True} if dense_output else {}
    options = {
        "method": method,
        "rtol": rtol,
        "atol": atol,
        "max_step": step_cap if loop.events_active else np.inf,
    }

    def solve(**extra):
        return solve_ivp(
            model_func,
            (loop.t_start, seg_end),
            loop.y_start,
            t_eval=seg_eval,
            events=event_callables if loop.events_active else None,
            **options,
            **extra,
        )

    try:
        sol = solve(**extra)
    except ValueError as e:
        if not dense_output or "strictly increasing" not in str(e):
            raise
        # The event is exactly where a solver step starts, and scipy cannot build
        # the dense output with that empty step. Find the event without it, and
        # get the dense output from the steps before the event.
        sol = solve()
        t_end = min(float(times[-1]) for times in sol.t_events if len(times))
        sol.sol = SimpleNamespace(ts=np.array([loop.t_start]))
        if t_end > loop.t_start:
            sol.sol = solve_ivp(
                model_func, (loop.t_start, t_end), loop.y_start, dense_output=True, **options
            ).sol
    result.n_segments += 1
    result.nfev += int(getattr(sol, "nfev", 0) or 0)
    result.njev += int(getattr(sol, "njev", 0) or 0)
    result.nlu += int(getattr(sol, "nlu", 0) or 0)
    result.message = str(getattr(sol, "message", "") or "")
    result.status = int(getattr(sol, "status", 0) or 0)

    # A segment that ends before the next grid point produces no output
    # samples at all -- and scipy then leaves `t`/`y` as the empty *lists*
    # it accumulates into, so normalise before touching `.size`.
    seg_t = np.asarray(sol.t, dtype=float)
    produced = min(int(seg_t.size), n_grid)
    if produced:
        result.y[:, loop.idx : loop.idx + produced] = np.asarray(sol.y, dtype=float)[:, :produced]
        loop.idx += produced
    if to_edge and sol.success and sol.status != 1:
        sol.y_end = np.asarray(sol.y, dtype=float)[:, -1]
        return _at_edge(sol, model_func, edges, edge, seg_end, t_eval, loop, result)
    return sol


def _at_edge(sol, model_func, edges, edge, t_end, t_eval, loop, result):
    """Report ``edge``, just after the end ``t_end`` of ``sol``, as its terminal event."""
    y_edge = _state_at_restart(model_func, t_end, sol.y_end, edge - t_end)
    n_points = int(t_eval.size)
    while loop.idx < n_points and t_eval[loop.idx] <= edge:
        result.y[:, loop.idx] = y_edge
        loop.idx += 1
    sol.status = 1
    sol.t_events = [np.array([e[0]] if np.isfinite(e[0]) else []) for e in edges]
    sol.y_events = [np.array([y_edge] if t.size else []) for t in sol.t_events]
    return sol


def _apply_discrete_updates(
    fired: List[EventSpec], t_event: float, y_event, cache, t_signals=None
) -> None:
    """Run the ``on_event`` hook of every event that fired at ``t_event``.

    All hooks see the same signals, evaluated once, at the root or at
    ``t_signals`` (a time just before it, for a source that jumps there); the cache is
    dropped afterwards because a hook may have flipped a latch the signals
    depended on.  A failing hook is logged and skipped -- it must not abort
    the run -- unless it is a state reset, which raises.
    """
    cache.invalidate()
    # Vector states appear in the signals as views of the state vector; the
    # copy keeps them at their pre-event values while the hooks write to it.
    t_signals = t_event if t_signals is None else t_signals
    signals_at_event = cache.signals(t_signals, np.array(y_event, dtype=float))
    for spec in fired:
        if spec.on_event is not None:
            try:
                spec.on_event(t_event, y_event, signals_at_event)
            except Exception as e:  # noqa: BLE001 - a bad update must not abort the run
                if spec.state_reset:
                    raise _reset_failure(spec, t_event, e) from e
                logger.warning("Discrete update for event %s failed at t=%.12g", spec.name, t_event)
    cache.invalidate()


def _record_event(result, mode_states, t_event: float, fired, t_modes=None) -> None:
    """Append the located root to the event log and the post-event modes to the history.

    ``t_modes`` is the time the modes hold from, by default the root itself.
    """
    result.event_log.append((float(t_event), [spec.name for spec in fired]))
    t_modes = float(t_event if t_modes is None else t_modes)
    result.mode_history.append((t_modes, _snapshot_modes(mode_states)))
    result.n_events += 1


def _output_instant(result, t_event: float, tol: float) -> float:
    """The output point ``t_event`` coincides with, or ``t_event`` itself.

    A root is located to rounding. When it lands just after an output point, that
    point would still be replayed with the modes from before the event.
    """
    j = int(np.searchsorted(result.t, t_event - tol))
    if j < result.t.size and result.t[j] < t_event:
        last = result.mode_history[-1][0] if result.mode_history else -np.inf
        return max(float(result.t[j]), last)
    return float(t_event)


def _update_chatter_guard(
    result: EventSolveResult,
    loop: _SegmentLoop,
    t_event: float,
    fired,
    min_separation: float,
    max_events: int,
) -> None:
    """Advance the chattering streak and trip the guard on a streak or the event cap.

    Sets ``result.guard_tripped`` / ``guard_reason``; the caller decides what
    to do about it (see ``_disable_events``).
    """
    if loop.last_event_t is not None and (t_event - loop.last_event_t) < min_separation:
        loop.chatter_streak += 1
    else:
        loop.chatter_streak = 0
    loop.last_event_t = t_event

    if loop.chatter_streak >= CHATTER_STREAK_LIMIT:
        result.guard_tripped = True
        result.guard_reason = (
            "chattering: {} consecutive events closer than {:.3g}s (around t={:.6g}s, {})".format(
                CHATTER_STREAK_LIMIT,
                min_separation,
                t_event,
                ", ".join(spec.name for spec in fired),
            )
        )
    elif result.n_events >= max_events:
        result.guard_tripped = True
        result.guard_reason = "event cap of {} reached at t={:.6g}s".format(max_events, t_event)


def _nudged(t: float, nudge: float) -> float:
    """``t + nudge``, or one ulp forward when that is lost to rounding at huge ``|t|``."""
    ahead = t + nudge
    return ahead if ahead > t else float(np.nextafter(t, np.inf))


def _linear_flow(model_func, t_event: float, y_event) -> Callable[[float], np.ndarray]:
    """``t -> state`` near ``t_event``, on the trajectory before the discrete updates."""
    y0 = np.array(y_event, dtype=float)
    dy, _signals = model_func.evaluate(t_event, y0)
    dy = np.array(dy, dtype=float)
    return lambda t: y0 + (t - t_event) * dy


def _rk4_step(model_func, t: float, y, step: float) -> np.ndarray:
    """One classical Runge-Kutta step."""

    def slope(t, y):
        return np.array(model_func.evaluate(t, y)[0], dtype=float)

    y = np.asarray(y, dtype=float)
    k1 = slope(t, y)
    k2 = slope(t + step / 2, y + step / 2 * k1)
    k3 = slope(t + step / 2, y + step / 2 * k2)
    k4 = slope(t + step, y + step * k3)
    return y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _restart_point(model_func, t_event: float, y_event, nudge: float, not_before=-np.inf):
    """``(t_start, y_start)`` for the segment after a root: a nudge past it in both coordinates.

    ``not_before`` moves it further, to a sample instant that shares the root's.
    """
    t_start = max(_nudged(t_event, nudge), not_before)
    y_start = _state_at_restart(model_func, t_event, y_event, t_start - t_event)
    return t_start, y_start


def _disable_events(result: EventSolveResult, loop: _SegmentLoop, mode_states) -> None:
    """Turn event detection off for the rest of the run after a guard trip.

    Logs the reason once, records the instant, and lets latching blocks go
    back to updating their mode from the RHS: with events off nothing else
    would ever advance them.
    """
    logger.warning(
        "Zero-crossing detection disabled for the rest of this run -- %s. "
        "Switching instants after this point are located only to step "
        "accuracy. Add hysteresis to the switching element, or turn "
        "zero-crossing off in Simulation settings to silence this.",
        result.guard_reason,
    )
    loop.events_active = False
    result.events_off_at = float(loop.t_start)
    _reset_mode_states_frozen(mode_states, False)


def _truncate_to_produced(result: EventSolveResult, t_eval, idx: int) -> None:
    """Shorten ``result.t`` / ``result.y`` to the columns actually integrated.

    A failed or truncated solve leaves the tail unfilled; mirror scipy by
    reporting only what was integrated so callers see the short array.
    """
    if idx < int(t_eval.size):
        result.t = t_eval[:idx]
        result.y = result.y[:, :idx]


def _state_at_restart(model_func, t_event, y_event, gap: float) -> np.ndarray:
    """State to restart the next segment with, one explicit Euler step past the root.

    The restart has to move *both* coordinates of the event function.  Nudging
    only ``t`` and carrying ``y`` across unchanged is enough for a guard that is
    a function of time (a ``Step`` edge, ``t - delay``), but not for one written
    on the state: ``Saturation``'s ``u - max`` with ``u`` an integrator output is
    still exactly zero at ``(t_event + nudge, y_event)``, and scipy's
    ``find_active_events`` counts a zero at the start of a step as active and
    brentq returns that same instant as the root.  A single monotone crossing
    then re-fired ``CHATTER_STREAK_LIMIT`` times at ``nudge`` spacing and the run
    finished on the fixed-step fallback with every later switch located only to
    step accuracy.

    Taking the step makes ``g`` at the new segment start ``dg/dt * gap`` away
    from zero -- non-zero for any transversal crossing, and of the sign the
    trajectory is heading in, so the event is behind the segment rather than on
    its edge.  The state is advanced consistently with the time, which the plain
    carry-across was not, and the truncation error is one Euler step over
    ``1e-11`` of the span.

    Genuine chattering is untouched: a sliding relay's ``dy/dt`` at the switching
    surface is zero (or flips straight back), so the restart lands on the root
    again, the streak still builds and the guard still trips.

    Falls back to the unchanged state whenever the RHS cannot be evaluated or
    returns something unusable -- degrading to the old behaviour is always safer
    than aborting a solve.
    """
    y_event = np.asarray(y_event, dtype=float)
    if not gap > 0.0 or y_event.size == 0:
        return y_event
    try:
        dy, _signals = model_func.evaluate(t_event, y_event)
        dy = np.asarray(dy, dtype=float)
    except Exception:  # noqa: BLE001 - a restart must never break a solve
        logger.debug("RHS evaluation for the event restart failed at t=%s", t_event, exc_info=True)
        return y_event
    if dy.shape != y_event.shape or not np.all(np.isfinite(dy)):
        return y_event
    return y_event + gap * dy


def _finish_fixed_step(
    result,
    model_func,
    t_eval,
    idx,
    t_start,
    y_start,
    integrator,
    breakpoints=(),
    on_hit=None,
    scheme="rk4",
    mode_states=None,
) -> int:
    """Fill the rest of the output grid with a fixed-step integration.

    Reached only after the chattering guard gives up.  An adaptive solver
    cannot finish a chattering system -- with no event to stop at, its error
    control drives the step toward machine precision and the run effectively
    never terminates -- so the tail is integrated on the output grid itself,
    which costs exactly one pass and always ends.  Remaining sample instants
    still split the grid, with ``on_hit(t, y)`` applied at each: an instant
    off the grid ends a shortened step exactly there. ``mode_states`` are the
    holders whose latches settle at an instant.  Returns the new grid index.
    Also the whole of a fixed-step hybrid run, see
    :func:`solve_fixed_step_with_breakpoints`.
    """
    evals_per_step = 4 if scheme == "rk4" else 1
    n_points = int(t_eval.size)
    y_start = np.asarray(y_start, dtype=float)
    tf = float(t_eval[-1]) if n_points else t_start
    for t_hit in list(np.asarray(breakpoints, dtype=float)) + [None]:
        while idx < n_points and t_eval[idx] < t_start:
            result.y[:, idx] = y_start
            idx += 1
        if t_hit is None or t_hit > tf:
            end, hi = tf, n_points
        else:
            end = float(t_hit)
            hi = int(np.searchsorted(t_eval, end, side="right"))
        grid = np.concatenate(([t_start], t_eval[idx:hi]))
        if grid[-1] < end:
            grid = np.append(grid, end)
        if grid.size > 1:
            # The last RK4 stage into an instant evaluates the diagram there,
            # where a free-running latch sees new signals beside samples still
            # held. Keep the modes from before that evaluation.
            modes_before_end = []
            t_last = float(grid[-1] - 0.25 * (grid[-1] - grid[-2]))

            def rhs(t, y, _t_last=t_last, _kept=modes_before_end):
                if t > _t_last and not _kept:
                    _kept.append(latch_modes(mode_states))
                return model_func(t, y)

            history = np.asarray(integrator(rhs, grid, y_start, scheme), dtype=float)
            result.nfev += (grid.size - 1) * evals_per_step
            result.y[:, idx:hi] = history[:, 1 : 1 + (hi - idx)]
            y_start = history[:, -1].copy()
            if modes_before_end and on_hit is not None and t_hit is not None and t_hit <= tf:
                set_latch_modes(mode_states, modes_before_end[0])
        idx, t_start = hi, end
        if t_hit is None or t_hit > tf:
            break
        if on_hit is not None:
            on_hit(end, y_start)
    result.message = "Finished with a fixed step after the zero-crossing guard tripped"
    result.status = 0
    return idx


def solve_fixed_step_with_breakpoints(
    model_func,
    t_span,
    y0,
    t_eval,
    scheme,
    integrator,
    breakpoints,
    on_breakpoint,
    mode_states=None,
    specs=(),
) -> EventSolveResult:
    """Fixed-step (Euler / RK4) integration split at sample instants.

    The hybrid path for the fixed-step solver settings: the grid is the output
    grid plus every sample instant, so an instant off the grid (Ts = 0.15 on
    dt = 0.1) ends a shortened step exactly there, ``on_breakpoint(t, y)``
    applies the sampled blocks' updates, and the next step resumes from it.
    ``on_breakpoint`` also runs once at ``t0``.  There is no event location
    (as on the plain fixed-step path): latches free-run between the instants,
    and ``specs`` serve only to settle them at each instant.  The result has
    the same shape and ``mode_history`` as :func:`solve_with_events`, so the
    replay and the diagnostics need nothing else.
    """
    t0 = float(t_span[0])
    t_eval = np.asarray(t_eval, dtype=float)
    y0 = np.asarray(y0, dtype=float)
    result = EventSolveResult()
    result.t = t_eval
    result.y = np.zeros((y0.size, int(t_eval.size)))
    reset_mode_states(mode_states, frozen=False)
    result.events_off_at = t0  # the replay lets the latches run free as well
    cache = _SignalCache(model_func.evaluate)
    on_breakpoint(t0, y0.copy())
    result.n_sample_hits += 1
    _reset_latches(mode_states)
    _seed_modes(specs, cache, t0, y0, mode_states, result.report_contradiction)
    latches = _Latches(specs, cache, mode_states, result.report_contradiction)
    result.mode_history.append((t0, _snapshot_modes(mode_states)))
    idx = 0
    if t_eval.size and t_eval[0] <= t0:
        result.y[:, 0] = y0
        idx = 1
    bps = np.asarray(breakpoints, dtype=float)
    idx = _finish_fixed_step(
        result,
        model_func,
        t_eval,
        idx,
        t0,
        y0,
        integrator,
        breakpoints=bps[bps > t0],
        on_hit=lambda t, y: _apply_breakpoint(
            result, on_breakpoint, mode_states, cache, t, y, latches
        ),
        scheme=scheme,
        mode_states=mode_states,
    )
    result.message = f"Fixed-step {scheme} between sample instants"
    _truncate_to_produced(result, t_eval, idx)
    return result


def _apply_breakpoint(
    result, on_breakpoint, mode_states, cache, t, y, latches, t_settle=None
) -> List[EventSpec]:
    """Run the sample-instant updates at ``t`` and record the new outputs.

    The new outputs can carry a latch's input over its threshold in one jump,
    which no event will report, so the latches are settled here, at
    ``t_settle`` when the state ``y`` belongs to a time just past ``t``.
    Returns the specs of the latches that changed.
    """
    t, y = float(t), np.asarray(y, dtype=float)
    cache.invalidate()
    before = latch_modes(mode_states)
    fired = False
    if on_breakpoint is not None:
        fired = on_breakpoint(t, y.copy())
    flipped = latches.settle(t if t_settle is None else t_settle, y, base=before)
    cache.invalidate()
    if fired is not False:
        result.n_sample_hits += 1
    result.mode_history.append((t, _snapshot_modes(mode_states)))
    return flipped


def _snapshot_modes(mode_states) -> List[Any]:
    return [holder.get("mode") for holder in (mode_states or ())]


class ModeHistoryReplayer:
    """Drive latch holders through the modes the event solve recorded.

    ``solve_with_events`` freezes every claimed latch and flips it only at
    located roots, then leaves it at its end-of-run mode.  The post-solve
    replay re-executes kernels on the output grid, and a relay cannot re-derive
    its mode from grid samples: in a thermostat loop the error touches the
    thresholds only *at* the located instants, between samples, and turns back
    at once, so a Scope on the relay used to record one flat line while the
    temperature it drove limit-cycled.  Instead the replay calls :meth:`at`
    before each sample and the holders take the mode that held at that time
    (post-event at an event's own instant), frozen so the kernel just reads
    them.  After a chattering-guard trip, and in a whole fixed-step run, the
    latches were free-running in the solve, so from ``events_off_at`` on they
    are unfrozen here too: they take each recorded mode once, at its instant,
    and the kernel advances them from the reconstructed signals in between.
    Holders whose block opted out of zero-crossing were never frozen, and a
    plain fixed-step run records no modes at all; those holders are reset to
    their initial mode and left free-running.
    """

    def __init__(self, mode_states, result) -> None:
        self._holders = list(mode_states or ())
        self._history = list(getattr(result, "mode_history", None) or [])
        self._off_at = getattr(result, "events_off_at", None)
        self._idx = -1
        for holder in self._holders:
            if not (holder.get("event_driven", False) and self._history):
                holder["mode"] = holder.get("init")
                holder["frozen"] = False
        self.active = bool(self._holders) and bool(self._history)

    def at(self, t: float) -> None:
        if not self.active:
            return
        history, previous = self._history, self._idx
        while self._idx + 1 < len(history) and history[self._idx + 1][0] <= t:
            self._idx += 1
        if self._idx < 0:
            return
        free = self._off_at is not None and t >= self._off_at
        for holder, mode in zip(self._holders, history[self._idx][1]):
            if not holder.get("event_driven", False):
                continue
            if holder.get("kind") == "sampled":
                # Sample instants stay scheduled after a guard trip.
                holder["mode"] = mode
            elif free:
                holder["frozen"] = False
                if self._idx != previous:
                    holder["mode"] = mode
            else:
                holder["mode"] = mode
                holder["frozen"] = True


def _reset_mode_states_frozen(mode_states, frozen: bool) -> None:
    """Flip the freeze flag on latch holders without disturbing their values."""
    for holder in mode_states or ():
        holder["frozen"] = bool(frozen)


def _resolve_event(sol, specs, min_separation, y_fallback):
    """Earliest root in a terminated segment, plus every *reported* event at that instant.

    scipy stops at the first terminal root and reports only that one, even when
    a second event function has the same root. For a kink that costs nothing
    (the solver restarts there anyway). A missed latch or state reset gives a
    wrong trajectory, so the caller looks for those itself (``_Latches``,
    ``_StateResets``).
    """
    t_event = None
    y_event = None
    t_events = getattr(sol, "t_events", None) or []
    y_events = getattr(sol, "y_events", None) or []

    for i in range(len(specs)):
        roots = t_events[i] if i < len(t_events) else None
        if roots is None or len(roots) == 0:
            continue
        te = float(roots[-1])
        if t_event is None or te < t_event:
            t_event = te
            states = y_events[i] if i < len(y_events) else None
            if states is not None and len(states):
                y_event = np.asarray(states[-1], dtype=float)

    if t_event is None:
        return None, None, []

    if y_event is None:
        seg_y = np.asarray(sol.y, dtype=float)
        y_event = np.asarray(seg_y[:, -1] if seg_y.size else y_fallback, dtype=float)

    tol = max(min_separation, 1e-12)
    fired = []
    for i, spec in enumerate(specs):
        roots = t_events[i] if i < len(t_events) else None
        if roots is None or len(roots) == 0:
            continue
        if abs(float(roots[-1]) - t_event) <= tol:
            fired.append(spec)
    return t_event, y_event, fired
