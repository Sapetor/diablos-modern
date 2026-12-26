"""Sampled-data kernels for the compiled (hybrid) path.

A discrete block (ZeroOrderHold, DiscreteTranFn, DiscreteStateSpace), or a
continuous one given a rate (TranFn, StateSpace, PID, Integrator, Derivative
with ``sampling_time > 0``, which the interpreter runs only at its instants,
discretized over ``dtime = Ts``), or a RateTransition that samples at its output
instants, holds its output between sample instants, so inside the ODE right-hand
side it is a pure read of a per-compile *holder*: a source, as far as the RHS is
concerned.  A FirstOrderHold follows a ramp instead, whose slope is in its holder
too.  The holder changes only at sample instants, where the runner calls
:func:`sample_update` (see ``diablos.core.engine.zero_crossing.solve_with_events``,
``breakpoints``).

The update runs the block's own ``execute()`` on a run-local copy of its
params, so the discrete math has one source of truth and the compiled samples
equal the interpreter's.  The copy starts with ``_init_start_`` set, because
the engine's initialization has already advanced the live ``exec_params`` once
at t = 0; :func:`reset_sampled` restores it at the start of every run, which
matters on a compile-cache hit.

Holders join the compiler's mode registry, so ``solve_with_events`` records
their outputs in ``mode_history`` at every sample instant and the post-solve
replay (``ModeHistoryReplayer``) shows the value that held at each output
sample.
"""

import copy

import numpy as np
from scipy import signal

from diablos.blocks.input_helpers import SAMPLE_TIME_EPS, safe_float
from diablos.core.engine.block_names import canonical_fn
from diablos.core.engine.block_params import runtime_params
from diablos.core.engine.compiler_kernels import kernel
from diablos.core.user_blocks import is_user_block

#: Canonical fn-names of the blocks that are always sampled.
DISCRETE_FNS = frozenset({"Zeroorderhold", "Discretetranfn", "Discretestatespace"})

#: Continuous blocks that become sampled when given a rate (``sampling_time >
#: 0``, or inheriting one).
RATED_FNS = frozenset({"TransferFcn", "StateSpace", "PID", "Pid", "Integrator", "Deriv"})


# Random draws are permitted only at clock ticks. Keep these separate from
# RATED_FNS, which is also consumed by the deterministic Python exporter.
STOCHASTIC_FNS = frozenset({"Noise", "Randomsource", "Packetloss", "Networkchannel"})


#: Blocks that keep a sample clock of their own (``input_sample_time``,
#: ``output_sample_time``) while the interpreter calls them at every step.
OWN_CLOCK_FNS = frozenset({"Firstorderhold", "Ratetransition"})


def own_clock(fn, params, rate=-1.0):
    """``(period, reason)`` of a block in :data:`OWN_CLOCK_FNS`: the reason is
    None, or why it cannot run as a sampled holder. ``rate`` is its resolved
    ``sampling_time``."""
    if rate > 0:
        return -1.0, "it has a sample time on top of its own sample clock"
    if fn == "Firstorderhold":
        default, name = 0.1, "input_sample_time"
        period = safe_float(params.get(name, params.get("sampling_time", default)), default)
        period = default if period < 0 else period  # as FirstOrderHoldBlock.execute
    else:
        name = "output_sample_time"
        period = safe_float(params.get(name, 0.1), 0.0)
        mode = str(params.get("transition_mode", "ZOH"))
        if mode not in ("ZOH", "Sample", "Filter"):
            return -1.0, f"its {mode} mode uses the input at every solver step"
    if not (np.isfinite(period) and period > 0):
        return -1.0, f"its {name} is not positive"
    return period, None


def _own_clock(block):
    return own_clock(canonical_fn(block.block_fn), runtime_params(block), _resolved_rate(block))


def own_clock_refusal(block):
    """Why a FirstOrderHold or RateTransition needs the interpreter, or None."""
    return _own_clock(block)[1] if _has_own_clock(block) else None


def _has_own_clock(block) -> bool:
    # A custom block with the same name must still pass the user-kernel gate.
    return canonical_fn(getattr(block, "block_fn", "")) in OWN_CLOCK_FNS and not is_user_block(
        type(getattr(block, "block_instance", None))
    )


def sample_rate(block) -> float:
    """The block's resolved rate (> 0) or its declared one; <= 0 means none."""
    return _own_clock(block)[0] if _has_own_clock(block) else _resolved_rate(block)


def _resolved_rate(block) -> float:
    rate = getattr(block, "effective_sample_time", -1.0)
    if isinstance(rate, (int, float)) and rate > 0:
        return float(rate)
    try:
        return float(block.resolve_sample_time())
    except (AttributeError, TypeError, ValueError):
        return -1.0


def is_sampled_block(block) -> bool:
    """True for a block the hybrid path runs as a sampled holder."""
    fn = canonical_fn(getattr(block, "block_fn", ""))
    if fn in DISCRETE_FNS:
        return True
    if fn in STOCHASTIC_FNS:
        # A custom block with the same name must still pass the user-kernel gate.
        instance = getattr(block, "block_instance", None)
        return not is_user_block(type(instance)) and sample_rate(block) > 0
    if _has_own_clock(block):
        return sample_rate(block) > 0
    return fn in RATED_FNS and sample_rate(block) > 0


def is_strictly_proper(block) -> bool:
    """True when a sampled block's output y[k] does not depend on u[k].

    Such a block (D = 0, an Integrator, which holds its pre-advance state, or a
    NetworkChannel whose packets all take a positive time) has its output ready
    at the sample instant before any input is read. The discretization of a
    rated TranFn/StateSpace is a zero-order hold, which keeps the continuous D.
    """
    fn = canonical_fn(block.block_fn)
    params = runtime_params(block)
    if fn == "Integrator":
        return True
    if fn == "Networkchannel":
        # The block swaps an inverted window, so the shorter delay counts.
        delays = float(params.get("min_delay", 0.0)), float(params.get("max_delay", 0.1))
        return min(delays) > SAMPLE_TIME_EPS
    if fn in ("Discretetranfn", "TransferFcn"):
        D = signal.tf2ss(params["numerator"], params["denominator"])[3]
    elif fn in ("Discretestatespace", "StateSpace"):
        D = np.asarray(params["D"], dtype=float)
    else:
        return False
    return not np.any(D)


def _signal_key(b_name, port):
    return b_name if port == 0 else f"{b_name}_out{port}"


@kernel(*sorted(DISCRETE_FNS | STOCHASTIC_FNS))
def build_sampled(ctx):
    b_name = ctx.b_name
    block = ctx.block
    rate = sample_rate(block)
    if not rate > 0:
        raise ValueError(f"{b_name}: sampled block without a resolved sample time")
    template = copy.deepcopy(dict(ctx.params))
    holder = ctx.latch(mode=None, init=None)
    holder.update(
        kind="sampled",
        event_driven=True,
        ts=rate,
        block=block,
        input_sources=list(ctx.input_sources),
        template=template,
        params=None,
        blank=None,
        strictly_proper=is_strictly_proper(block),
        reset=reset_sampled,
    )
    reset_sampled(holder)

    def exec_sampled(t, y, dy_vec, signals, _holder=holder):
        outs = _holder["mode"]
        if outs is None:  # not sampled yet: zeros, of the output's width once known
            outs = _holder["blank"]
        if outs is None:
            signals[b_name] = 0.0
            return
        for port, value in outs.items():
            signals[_signal_key(b_name, port)] = value

    def exec_ramp(t, y, dy_vec, signals, _holder=holder):
        outs = _holder["mode"] or _holder["blank"]
        # A FirstOrderHold extrapolates from its last sample until the next one.
        signals[b_name] = outs[0] + outs["slope"] * (t - outs["t"]) if outs else 0.0

    return exec_ramp if ctx.fn == "Firstorderhold" else exec_sampled


def prepare_sampled_run(sampled):
    """Reset cached holders before any t0 probes, including RateLimiter seeding.

    For seed zero, choose entropy once per run. The probe and the subsequent
    solver reset must see the same random realization within that run.
    """
    for holder in sampled:
        if canonical_fn(holder["block"].block_fn) in STOCHASTIC_FNS:
            if int(holder["template"].get("seed", 0)) == 0:
                holder["run_seed"] = np.random.SeedSequence().entropy or 1
        reset_sampled(holder)


def reset_sampled(holder):
    """Fresh run-local params and no output yet (seeded at t0 by the runner)."""
    params = copy.deepcopy(holder["template"])
    if "run_seed" in holder:
        params["seed"] = holder["run_seed"]
    params["_init_start_"] = True
    holder["params"] = params
    holder["mode"] = None


def is_sampled(holder):
    return holder.get("kind") == "sampled"


def _rearm(params, t):
    """Make the block's own schedule due at ``t``: every call from the runner
    is a sample instant."""
    if params.get("_init_start_", True):
        return
    for key in ("_next_sample_time_", "_next_output_time_"):
        if key in params:
            params[key] = min(float(params[key]), float(t))


def _latch(holder, out):
    holder["mode"] = {
        port: np.array(value, dtype=float, copy=True)
        for port, value in out.items()
        if isinstance(port, int)
    }


def _peek(holder, t, inputs):
    """The block's checked ``output_only`` result: y[k] before the state advances."""
    block = holder["block"]
    params = holder["params"]
    if canonical_fn(block.block_fn) in STOCHASTIC_FNS:
        # These ignore ``output_only``: the call would draw a random number and
        # queue a packet, so it runs on a copy.
        params = copy.deepcopy(params)
    return _checked(
        block,
        t,
        block.block_instance.execute(
            time=t,
            inputs=inputs,
            params=params,
            output_only=True,
            next_add_in_memory=False,
            dtime=holder["ts"],
        ),
    )


def publish_output(holder, t):
    """Latch a strictly proper block's y[k], formed from its state alone.

    The state advances later in the same instant, in :func:`sample_update`,
    which latches the same value again.
    """
    _rearm(holder["params"], t)
    _latch(holder, _peek(holder, t, {}))


def sample_update(holder, t, signals):
    """Take one sample at ``t``: run the block on ``signals``, latch its outputs.

    Raises RuntimeError when the block reports an error, so the run stops
    instead of silently holding a stale value.
    """
    block = holder["block"]
    inputs = {
        port: signals.get(key, 0.0)
        for port, key in enumerate(holder["input_sources"])
        if key is not None
    }
    params = holder["params"]
    _rearm(params, t)
    instance = block.block_instance
    held = None
    if getattr(instance, "output_is_post_update", False):
        # An Integrator returns its advanced state; the interpreter holds the
        # output_only value taken before the advance (stamp_held_outputs).
        held = _peek(holder, t, inputs)
    out = _checked(block, t, instance.execute(time=t, inputs=inputs, params=params))
    if "mem" in params and canonical_fn(block.block_fn) == "Integrator":
        # SimulationEngine.sync_integrator_output: the next output_only call
        # reports a copy of the advanced state.
        params["output"] = np.array(params["mem"], copy=True)
    _latch(holder, held or out)
    if canonical_fn(block.block_fn) == "Firstorderhold":
        holder["mode"].update(_ramp(params))


def _ramp(params):
    """Time and slope of a FirstOrderHold's extrapolation after a sample."""
    t = params["_sample_time_curr_"]
    slope = np.zeros_like(np.asarray(params["_value_curr_"], dtype=float))
    if t > params["_sample_time_prev_"]:
        rise = np.subtract(params["_value_curr_"], params["_value_prev_"], dtype=float)
        slope = rise / (t - params["_sample_time_prev_"])
    return {"t": np.asarray(t, dtype=float), "slope": slope}


def _checked(block, t, out):
    """``out`` if the block reported no error, else RuntimeError, so the run
    stops instead of silently holding a stale value."""
    if not isinstance(out, dict) or out.get("E"):
        msg = out.get("error", "block error") if isinstance(out, dict) else repr(out)
        raise RuntimeError(f"{block.name} failed at its sample t={t:.6g}: {msg}")
    return out
