"""One-period map of a deterministic, single-clock compiled diagram."""

from copy import deepcopy
from graphlib import TopologicalSorter, CycleError

import numpy as np
from scipy.integrate import solve_ivp

from diablos.core.engine.block_names import canonical_fn


def _controller(holder):
    """Return initial memory, instantaneous output (if strictly proper), and update."""
    block = holder["block"]
    fn = canonical_fn(block.block_fn)
    ts = holder["ts"]
    params = deepcopy(holder["template"])
    params.update(_init_start_=True, dtime=ts)
    if fn == "Zeroorderhold" or (
        fn == "Ratetransition" and params.get("transition_mode", "ZOH") in ("ZOH", "Sample")
    ):
        return [], None, lambda x, u: (u[0], [])
    if fn in ("Pid", "PID"):
        fields = [key for gain, key in (("Ki", "_int"), ("Kd", "_d_state")) if params.get(gain)]

        def pid(x, u):
            # Linearize the recurring update, not the special first tick at startup.
            p = dict(params, _init_start_=False, _int=0.0, _d_state=0.0)
            p.update(zip(fields, x))
            value = block.block_instance.execute(time=0.0, inputs=u, params=p)[0]
            return value, [p[key] for key in fields]

        return np.zeros(len(fields)), None, pid
    if fn not in ("Discretetranfn", "Discretestatespace", "TransferFcn", "StateSpace"):
        raise ValueError(f"{block.name}: unsupported sampled block for linearization")
    # Use the same realization and discretization as the simulation.
    width = np.atleast_2d(params["B"]).shape[1] if "B" in params else 1
    out = block.block_instance.execute(
        time=0.0, inputs={0: np.zeros(width)}, params=params, output_only=True, dtime=ts
    )
    if out.get("E"):
        raise ValueError(f"{block.name}: {out.get('error')}")
    a, b, c, d = (params[key] for key in ("_Ad_", "_Bd_", "_Cd_", "_Dd_"))

    def advance(x, u):
        v = np.asarray(u[0]).ravel()
        return c @ x + d @ v, a @ x + b @ v

    return np.ravel(params["_x_"]), None if np.any(d) else c, advance


def _update_order(updates, blocks, wiring, matrices):
    """Strictly proper outputs use pre-tick state, breaking instantaneous cycles."""
    from diablos.core.engine.system_compiler import _is_d0_state_block

    parents = {b.name: set() for b in blocks}
    for line in wiring:
        parents[line.dstblock].add(line.srcblock)
    stops = {
        b.name
        for b in blocks
        if b.name not in updates and _is_d0_state_block(b, canonical_fn(b.block_fn), matrices)
    }
    graph = TopologicalSorter()
    for name in updates:
        seen, pending = set(), list(parents[name])
        graph.add(name)
        while pending:
            src = pending.pop()
            if src in seen or src in stops:
                continue
            seen.add(src)
            if src in updates:
                if updates[src][1] is None:
                    graph.add(name, src)
            else:
                pending.extend(parents.get(src, ()))
    try:
        return list(graph.static_order())
    except CycleError as exc:
        raise ValueError("Cannot linearize a sampled direct-feedthrough cycle.") from exc


def sampled_map(model, initial, state_map, blocks, wiring, matrices):
    """Hold external sources fixed, sample in signal flow order, then evolve the plant."""
    periods = {h["ts"] for h in model.sampled}
    if len(periods) != 1 or model.delays:
        raise ValueError(
            "Sampled linearization requires one common sample time and no transport delays. "
            "A continuous model approximates a delay; a sampled one needs it as a DiscreteTranFn."
        )
    dt = periods.pop()
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a finite positive sample time.")
    n = len(initial)
    memory = list(initial)
    states = dict(state_map)
    updates = {}
    for holder in sorted(model.sampled, key=lambda h: h["block"].name):
        name = holder["block"].name
        x0, preload, advance = _controller(holder)
        start = len(memory)
        if len(x0):
            states[name] = (start, len(x0))
            memory.extend(x0)
        updates[name] = (slice(start, len(memory)), preload, advance, holder["input_sources"])

    order = _update_order(updates, blocks, wiring, matrices)

    def evaluate(t, x, overrides=None):
        held = dict(overrides or {})
        for name, (seg, c, _, _) in updates.items():
            if c is not None:
                held[name] = c @ x[seg]
        next_x = np.empty_like(x)
        for name in order:
            seg, _, advance, keys = updates[name]
            signals = model.evaluate(t, x[:n], held)[1]
            inputs = {i: signals[key] for i, key in enumerate(keys) if key is not None}
            value, next_x[seg] = advance(x[seg], inputs)
            held[name] = value
        _, signals = model.evaluate(t, x[:n], held)
        if n:

            def rhs(_, plant):
                return model.evaluate(t, plant, held)[0]

            sol = solve_ivp(rhs, (0.0, dt), x[:n], method="DOP853", rtol=1e-11, atol=1e-13)
            if not sol.success:
                raise ValueError(sol.message)
            next_x[:n] = sol.y[:, -1]
        return next_x, signals

    def transition(t, x):
        return evaluate(t, x)[0]

    transition.source_names = [name for name in model.source_names if name not in updates]
    transition.sample_time = dt
    transition.evaluate = evaluate
    return transition, np.asarray(memory, dtype=float), states
