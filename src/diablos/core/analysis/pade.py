"""Linear models of diagrams with transport delays, by Pade approximation.

``exp(-s*tau)`` has no finite state-space form. Every transport delay is replaced
by its Pade approximation with a numerator one degree below the denominator. That
form has no direct feedthrough, so a delay in a loop never becomes an algebraic
loop, its poles are stable, and its step response starts at zero instead of
jumping. Its magnitude falls below 1 at high frequency, where the usual
equal-degree form keeps 1 but has the wrong phase as well.

With the default order 4 the error at ``w*tau = pi`` (180 degrees of delay) is
0.04 dB and 0.1 degrees; at ``w*tau = 2*pi`` it is 2 dB and 18 degrees.
"""

from math import comb, factorial

import numpy as np

DEFAULT_ORDER = 4
MAX_ORDER = 10


def pade_delay(order):
    """``(A, B, C)`` of the approximation of ``exp(-s)``, for one channel."""
    n = int(order)
    if n != order or not 1 <= n <= MAX_ORDER:
        raise ValueError(f"The Pade order must be an integer from 1 to {MAX_ORDER}, got {order!r}")
    total = 2 * n - 1
    # Ascending powers of s, scaled so that the denominator is monic.
    num = [(-1) ** j * comb(n - 1, j) * factorial(total - j) / factorial(n - 1) for j in range(n)]
    den = [comb(n, j) * factorial(total - j) / factorial(n - 1) for j in range(n + 1)]
    A = np.diag(np.ones(n - 1), 1)
    A[-1] = -np.array(den[:-1])
    B = np.zeros((n, 1))
    B[-1] = 1.0
    # Scale the states to the size of the signal: the linearizer perturbs every
    # state by the same small step.
    scale = den[0] / den[0] ** (np.arange(n) / n)
    return A * scale[:, None] / scale, B * scale[:, None], np.array([num]) / scale


def pade_model(model, initial, state_map, order):
    """``(model, initial, state_map)`` with a Pade approximation per delay.

    ``model`` is the compiled model. The new one has the same ``evaluate``
    contract, and the states of the delays after the diagram's own.
    ``model.settle(x, operating_point)`` gives every delay that is not named in
    ``operating_point`` the state in which its output equals its input.
    """
    history = model.delays
    delays = history.delays
    A, B, C = pade_delay(order)
    rest = -np.linalg.solve(A, B)  # state for a constant input 1
    n_plant = len(initial)

    def signals_for(t, plant, outputs, overrides=None):
        history.forced = outputs
        return model.evaluate(t, plant, overrides)

    def delayed_inputs(signals):
        return [
            np.zeros(1)
            if d.source is None
            else np.ravel(np.asarray(signals.get(d.source, 0.0), dtype=float))
            for d in delays
        ]

    # A delay can feed another one, so the widths settle in as many rounds.
    history.forced = None
    history.reset()
    for _ in delays:
        if not history.find_widths(model, 0.0, initial):
            break

    slots, states, start = [], dict(state_map), n_plant
    for d in delays:
        size = A.shape[0] * d.width
        slots.append((slice(start, start + size), d.width))
        states[d.name] = (start, size)
        start += size

    def output_of(x):
        return [(C @ x[slot].reshape(-1, width))[0] for slot, width in slots]

    def evaluate(t, x, overrides=None):
        x = np.asarray(x, dtype=float)
        dy, signals = signals_for(t, x[:n_plant], output_of(x), overrides)
        dx = np.zeros_like(x)
        dx[:n_plant] = dy
        for d, u, (slot, width) in zip(delays, delayed_inputs(signals), slots):
            lag = d.lag(signals)
            if not lag > 0:
                raise ValueError(
                    f"Cannot linearize: the delay of {d.name} is {lag:g} s at the operating point."
                )
            dx[slot] = ((A @ x[slot].reshape(-1, width) + B @ u.reshape(1, -1)) / lag).ravel()
        return dx, signals

    def settle(x, operating_point=None, t=0.0):
        x = np.array(x, dtype=float)
        given = operating_point or {}
        free = [i for i, d in enumerate(delays) if d.name not in given]
        for i, d in enumerate(delays):
            if d.name in given and np.size(given[d.name]) == 1:  # the delay's output
                slot, width = slots[i]
                x[slot] = (rest * float(np.ravel(given[d.name])[0]) @ np.ones((1, width))).ravel()
        for _ in range(200):
            before = x.copy()
            inputs = delayed_inputs(evaluate(t, x)[1])
            for i in free:
                x[slots[i][0]] = (rest @ inputs[i].reshape(1, -1)).ravel()
            if not np.all(np.isfinite(x)):
                return before
            if np.allclose(x, before, rtol=1e-13, atol=1e-13):
                break
        return x

    def lags(t, x):
        signals = evaluate(t, x)[1]
        return {d.name: float(d.lag(signals)) for d in delays}

    def approximated(t, x):
        return evaluate(t, x)[0]

    names = {d.name for d in delays}
    approximated.evaluate = evaluate
    approximated.settle = settle
    approximated.lags = lags
    approximated.source_names = [name for name in model.source_names if name not in names]
    x0 = np.concatenate([np.asarray(initial, dtype=float), np.zeros(start - n_plant)])
    return approximated, x0, states
