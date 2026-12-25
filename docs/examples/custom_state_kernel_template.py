"""Template for a custom block with continuous states on the compiled path.

``custom_kernel_template.py`` shows an algebraic kernel. This one integrates:
the block declares its ODE states with ``continuous_states()``, the compiled
solver integrates them together with the rest of the diagram, and the kernel
writes the output and the state derivatives.

The block is a first-order lag,

    x' = (gain * u - x) / tau,    x(0) = x0,    y = x.

``execute()`` and the kernel are two implementations of the same ODE.
``execute()`` steps it on the interpreter with a scheme of your choice
(forward Euler here); keeping the two in agreement is up to you. See section 7
of ``docs/BLOCK_API.md``.
"""

import numpy as np

from diablos.blocks.base_block import BaseBlock
from diablos.core.engine.compiler_kernels import kernel, signal_scalar

BLOCK_API_VERSION = 1


class LagExampleBlock(BaseBlock):
    """``x' = (gain * u - x) / tau``, ``y = x``."""

    @property
    def block_name(self):
        return "LagExample"

    @property
    def category(self):
        return "Control"

    @property
    def doc(self):
        return "First-order lag: x' = (gain*u - x)/tau, y = x."

    @property
    def params(self):
        return {
            "gain": {"type": "float", "default": 1.0, "doc": "Steady-state gain"},
            "tau": {"type": "float", "default": 1.0, "doc": "Time constant (s)"},
            "x0": {"type": "float", "default": 0.0, "doc": "Initial state"},
            "_init_start_": {
                "type": "bool",
                "default": True,
                "doc": "Internal: initialization flag",
            },
        }

    @property
    def inputs(self):
        return [{"name": "in", "type": "any"}]

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    # ----------------------------------------------------------------------- #
    # Compiled path: the state declaration
    # ----------------------------------------------------------------------- #

    def continuous_states(self, params):
        """Initial state vector; its length is the number of states.

        Use only parameters whose names do not start with "_". Return None for
        a block (or a parameter choice) without states.
        """
        return [float(params["x0"])]

    @property
    def direct_feedthrough(self):
        """False: ``y = x`` does not depend on ``u``.

        Keep the default (True) when an output reads an input. The compiled
        run stops with an error when this says False and the kernel's output
        changes with its input.
        """
        return False

    # ----------------------------------------------------------------------- #
    # Interpreted path
    # ----------------------------------------------------------------------- #

    def execute(self, time, inputs, params, **kwargs):
        if params.get("_init_start_", True):
            params["_x_state_"] = np.array([float(params["x0"])])
            params["_u_old_"] = np.zeros(1)
            params["_t_old_"] = time
            params["_init_start_"] = False

        if 0 not in inputs:  # output-only probe: do not advance
            return {0: np.array(params["_x_state_"])}

        # Forward Euler over the step that just ended, with the input it had.
        step = time - params["_t_old_"]
        x = params["_x_state_"]
        slope = (float(params["gain"]) * params["_u_old_"] - x) / float(params["tau"])
        params["_x_state_"] = x + step * slope
        params["_u_old_"] = np.atleast_1d(inputs[0]).astype(float)
        params["_t_old_"] = time
        return {0: np.array(params["_x_state_"])}


# --------------------------------------------------------------------------- #
# Compiled path: the kernel
#
# Four rules for a kernel with states:
#   * accept a missing input. The kernel of a ``direct_feedthrough = False``
#     block is called once before its inputs exist, to publish its outputs, and
#     once more with the real inputs. ``signal_scalar`` reads 0.0 for a missing
#     (or unconnected) input and reduces a 1-element array to a float;
#   * assign the derivatives (``dy_vec[i] = ...``); never accumulate (``+=``),
#     because one evaluation may call the kernel several times;
#   * depend on ``t``, ``y`` and ``signals`` only. The adaptive solver calls it
#     at trial times, out of order, so it cannot remember earlier calls;
#   * do not modify ``y``.
# --------------------------------------------------------------------------- #


@kernel("Lagexample")
def build_lag_example(ctx):
    b_name = ctx.b_name
    src = ctx.input_sources[0] if ctx.input_sources else None
    gain = float(ctx.params["gain"])
    tau = float(ctx.params["tau"])
    # Where this block's states sit in the diagram's state vector.
    start, _size = ctx.state_map[b_name]

    def exec_lag_example(t, y, dy_vec, signals):
        x = y[start]
        signals[b_name] = x
        dy_vec[start] = (gain * signal_scalar(signals, src) - x) / tau

    return exec_lag_example
