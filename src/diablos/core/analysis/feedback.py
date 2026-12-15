"""Identify scalar negative returns and probe one branch at its closed-loop bias."""

from types import SimpleNamespace

import numpy as np

from diablos.core.engine.block_names import canonical_fn

PROBE = "__loop_probe__"


def feedback_candidates(blocks, lines):
    """Map (junction, input port) to a return signal. Exclude feedforward subtraction."""
    successors = {b.name: set() for b in blocks}
    negative = set()
    for block in blocks:
        fn = canonical_fn(getattr(block, "block_fn", ""))
        if fn == "Sum":
            signs = (getattr(block, "params", None) or {}).get("sign", "")
            negative.update((block.name, i) for i, sign in enumerate(str(signs)) if sign == "-")
        elif fn in ("PID", "Pid"):
            negative.add((block.name, 1))
    for line in lines:
        successors.setdefault(line.srcblock, set()).add(line.dstblock)
    candidates = {}
    for line in lines:
        key = line.dstblock, line.dstport
        if key not in negative or line.srcport != 0:
            continue
        queue, visited = [line.dstblock], set()
        while queue:
            name = queue.pop()
            if name == line.srcblock:
                candidates[key] = name
                break
            if name not in visited:
                visited.add(name)
                queue.extend(successors.get(name, ()))
    return candidates


def cut_return(blocks, lines, selection):
    candidates = feedback_candidates(blocks, lines)
    if selection is True and len(candidates) == 1:
        selection = next(iter(candidates))
    if selection not in candidates:
        raise ValueError(f"Select one negative feedback return from {list(candidates)}")
    if any(b.name == PROBE for b in blocks):
        raise ValueError(f"Reserved probe name: {PROBE}")
    opened = [
        SimpleNamespace(srcblock=PROBE, srcport=0, dstblock=line.dstblock, dstport=line.dstport)
        if (line.dstblock, line.dstport) == selection
        else line
        for line in lines
    ]
    return opened, selection, candidates[selection]


def probe_model(opened, closed, returned, t, x):
    bias = np.asarray(closed.evaluate(t, x)[1][returned])
    if bias.size != 1:
        raise ValueError("Opening feedback requires a scalar return signal.")

    def evaluate(t, x, overrides=None):
        # Inject at a negative port, so subtract the perturbation to obtain L.
        delta = (overrides or {}).get(PROBE, 0.0)
        dx, signals = opened.evaluate(t, x, {PROBE: bias.item() - delta})
        signals[PROBE] = delta
        return dx, signals

    def model(t, x):
        return evaluate(t, x)[0]

    model.evaluate = evaluate
    model.source_names = [PROBE]
    return model
