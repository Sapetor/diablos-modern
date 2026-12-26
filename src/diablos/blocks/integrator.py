from diablos.blocks.base_block import BaseBlock
from diablos.blocks.param_templates import init_conds_param, method_param, init_flag_param
from diablos.blocks.input_helpers import InitStateManager, input_error
import numpy as np
from scipy.integrate import solve_ivp
import logging

logger = logging.getLogger(__name__)

# Integration method choices.
#
# NOTE ON THE "RK4" LABEL: this strategy is a *fixed-step* classical 4-stage
# Runge-Kutta scheme, and that is what it is now called. It shipped for years
# mislabelled "RK45" -- scipy's adaptive Runge-Kutta 4(5), which it is not --
# so every diagram saved before the rename stores that spelling. "RK45" is
# therefore kept as a legacy alias: `resolve_method` maps it onto "RK4", which
# is the only name execute() (and the interpreter's four-sub-step gate in
# SimulationEngine.count_rk45_integrators) matches against.
INTEGRATOR_METHODS = ["FWD_EULER", "BWD_EULER", "TUSTIN", "RK4", "SOLVE_IVP"]

# Legacy spellings -> the canonical strategy name used by execute().
METHOD_ALIASES = {"RK45": "RK4"}


def resolve_method(method):
    """Map a stored ``method`` string onto the canonical strategy name.

    Saved diagrams predating the rename hold "RK45" for what is really
    fixed-step RK4; both spellings resolve to "RK4".
    """
    name = str(method)
    return METHOD_ALIASES.get(name, name)


# scipy.integrate.solve_ivp ODE methods exposed for the SOLVE_IVP strategy.
# "RK45" matches scipy's own default, so the default behaviour is unchanged.
SOLVE_IVP_METHODS = ["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]


# Edges of the reset input that reset the state. The trigger is a two-level
# signal, positive or not positive: "rising" is the change from <= 0 to > 0,
# "falling" the change from > 0 to <= 0. A 0/1 pulse therefore has both edges,
# and the value at the start of the run is never an edge by itself.
RESET_EDGES = ["none", "rising", "falling", "either"]
RESET_SOURCES = ["init_conds", "input"]

_RESET_DIRECTIONS = {"rising": 1, "falling": -1, "either": 0}


def has_reset(params):
    """True when the Integrator's state is reset by a trigger input.

    Files saved before the setting existed have no ``reset`` key: no reset.
    """
    return str((params or {}).get("reset", "none")) != "none"


def resets_to_input(params):
    """True when the reset value comes from the ``x0`` input port."""
    return str((params or {}).get("reset_to", "init_conds")) == "input"


def reset_direction(params):
    """Trigger direction of the reset: +1 rising, -1 falling, 0 either edge."""
    edge = str(params.get("reset", "none"))
    source = str(params.get("reset_to", "init_conds"))
    if edge not in _RESET_DIRECTIONS:
        raise ValueError(f"unknown reset edge {edge!r}; use one of {', '.join(RESET_EDGES)}")
    if source not in RESET_SOURCES:
        raise ValueError(f"unknown reset_to {source!r}; use one of {', '.join(RESET_SOURCES)}")
    return _RESET_DIRECTIONS[edge]


def reset_value(value, size):
    """``value`` as a new vector of ``size`` states; a scalar applies to all."""
    x = np.array(value, dtype=float).ravel()
    if x.size == 1:
        return np.full(size, x[0])
    if x.size != size:
        raise ValueError(f"the reset value has {x.size} elements for {size} state(s)")
    return x


def _ivp_constant_rhs(t, y, u):
    """RHS for the SOLVE_IVP integrator strategy.

    The Integrator's input is held constant over a single [t, t+dtime] step,
    so dy/dt is simply the (constant) input vector ``u``. Defining this at
    module scope (and passing ``u`` via solve_ivp's ``args``) avoids rebuilding
    a closure on every time step while producing identical RHS values.
    """
    return u


class IntegratorBlock(BaseBlock):
    def __init__(self):
        super().__init__()

    @property
    def block_name(self):
        return "Integrator"

    @property
    def b_type(self):
        """Memory block - Integrator (accumulates state)."""
        return 1

    @property
    def output_is_post_update(self):
        """execute() returns params['mem'] *after* integrating this step, i.e.
        x[k+1].  The value to hold between samples is the pre-update state
        (params['output'], what the output_only path returns)."""
        return True

    @property
    def category(self):
        return "Control"

    @property
    def color(self):
        return "magenta"

    @property
    def params(self):
        return {
            **init_conds_param(default=0.0, doc="Initial condition value"),
            **method_param(
                INTEGRATOR_METHODS,
                default="SOLVE_IVP",
                doc=(
                    "Integration method, applied by the interpreted solver only. "
                    "FWD_EULER: explicit Euler. BWD_EULER: explicit Euler on the "
                    "previous input sample (see the block doc -- it is NOT implicit "
                    "Euler). TUSTIN: trapezoidal. RK4: fixed-step classical 4-stage "
                    'Runge-Kutta; "RK45" is accepted as a legacy alias for it in '
                    "diagrams saved before the rename. SOLVE_IVP: hands the step to "
                    "scipy. The compiled (fast) solver assembles the whole diagram "
                    "into one ODE system and integrates it with the solver method set "
                    "in Simulation settings, which offers Euler and RK4 as well."
                ),
            ),
            **method_param(
                SOLVE_IVP_METHODS,
                default="RK45",
                param_name="ivp_method",
                doc="scipy ODE solver used when Method is SOLVE_IVP",
            ),
            **init_flag_param(),
            "sampling_time": {
                "default": -1.0,
                "type": "float",
                "doc": "Sample time (-1=continuous, 0=inherited, >0=discrete)",
            },
            "reset": {
                "default": "none",
                "type": "string",
                "options": RESET_EDGES,
                "show_if_missing": True,
                "doc": (
                    "Reset the state on an edge of the reset input. "
                    "rising: from zero or negative to positive. "
                    "falling: from positive to zero or negative. "
                    "Any setting but none adds the reset port."
                ),
            },
            "reset_to": {
                "default": "init_conds",
                "type": "string",
                "options": RESET_SOURCES,
                "show_if_missing": True,
                "doc": (
                    "Value the state takes at a reset: the initial condition, or the x0 input port."
                ),
            },
        }

    @property
    def doc(self):
        return (
            "Continuous-time Integrator (1/s)."
            "\n\nComputes the time integral of the input signal."
            "\ny(t) = y(0) + integral(u(t) dt)"
            "\n\nParameters:"
            "\n- Initial Condition: Value of the output at start time."
            "\n- Limit Output: Enable saturation limits on the integral."
            "\n- Method: Integration method, used by the interpreted solver only;"
            "\n  the compiled solver integrates the whole diagram with the method"
            "\n  from Simulation settings."
            "\n\nMethods (interpreted solver):"
            "\n- FWD_EULER: y[k+1] = y[k] + h*u[k]  (explicit Euler)."
            "\n- BWD_EULER: y[k+1] = y[k] + h*u[k-1]. Despite the name this is NOT"
            "\n  implicit Euler: a plain integrator cannot form y[k+1] = y[k] +"
            "\n  h*u[k+1], because u at the new time is produced by the rest of the"
            "\n  diagram from the new state, so the implicit step would have to be"
            "\n  solved across the whole diagram at once. It is explicit Euler on the"
            "\n  previous input sample, i.e. first order with one extra step of lag."
            "\n  For stiff systems use SOLVE_IVP (Radau/BDF/LSODA) or the compiled"
            "\n  solver instead."
            "\n- TUSTIN: y[k+1] = y[k] + (h/2)*(u[k] + u[k-1])  (trapezoidal)."
            "\n- RK4: fixed-step classical 4-stage Runge-Kutta. It is not scipy's"
            "\n  adaptive RK4(5); the historical label 'RK45' is still accepted for"
            "\n  diagrams saved before the rename."
            "\n- SOLVE_IVP: hands each step to scipy.integrate.solve_ivp using the"
            "\n  method chosen in 'ivp_method'."
            "\n\nReset (parameter 'reset', default none):"
            "\n- rising, falling or either adds a scalar reset port. On that edge"
            "\n  the state jumps to the initial condition, or to the x0 port when"
            "\n  'reset_to' is input."
            "\n- The compiled solver locates the edge and resets there. The"
            "\n  interpreter sees the edge at the next time step, so its reset time"
            "\n  has an error of up to one step."
            "\n- x0 is read just before the reset: a Gain of -0.8 on the block's own"
            "\n  output reverses a velocity at an impact."
            "\n\nUsage:"
            "\nFundamental block for building dynamic system models."
        )

    @property
    def inputs(self):
        return [{"name": "in", "type": "any"}]

    def get_inputs(self, params=None):
        """One port, plus ``reset`` and ``x0`` when the reset settings use them.

        A subclass that overrides ``inputs`` keeps its own ports.
        """
        if type(self).inputs is not IntegratorBlock.inputs:
            return self.inputs
        ports = self.inputs
        if has_reset(params):
            ports.append({"name": "reset", "type": "any"})
            if resets_to_input(params):
                ports.append({"name": "x0", "type": "any"})
        return ports

    def all_inputs(self):
        """The ports with every reset setting that adds one."""
        return self.get_inputs({"reset": "either", "reset_to": "input"})

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    def draw_icon(self, block_rect):
        """Integrator uses 1/s text rendering - handled in DBlock switch."""
        return None

    def symbolic_execute(self, inputs, params):
        """
        Symbolic execution for equation extraction.

        In Laplace domain: Y(s) = U(s) / s

        Args:
            inputs: Dict of symbolic input expressions {port_idx: sympy_expr}
            params: Dict of block parameters

        Returns:
            Dict of symbolic output expressions {0: u/s}

        Raises:
            ValueError: the state has an event-triggered reset, which has no
                transfer function.
        """
        if has_reset(params):
            raise ValueError("an Integrator with an event-triggered state reset is not linear")
        try:
            from sympy import Symbol
        except ImportError:
            return None

        s = Symbol("s")
        u = inputs.get(0, Symbol("u"))

        # Y(s) = U(s) / s (Laplace domain integrator)
        return {0: u / s}

    def _apply_reset(self, inputs, params, method):
        """Reset ``params["mem"]`` on a trigger edge; return whether it did.

        The edge is the trigger's change since the previous step (for RK4, the
        previous cycle: the stages in between are not samples). The step that
        sees the edge does not integrate, so the reset value is the state at
        the next time step.
        """
        if method == "RK4" and params["nb_loop"] != 0:
            return params["_reset_step_"]
        direction = reset_direction(params)
        if inputs.get(1) is None:
            raise ValueError("the reset input has no value")
        positive = bool(np.ravel(np.asarray(inputs[1], dtype=float))[0] > 0.0)
        previous = params.get("_reset_level_")
        params["_reset_level_"] = positive
        fired = (
            previous is not None
            and positive != previous
            and (direction == 0 or (direction > 0) == positive)
        )
        params["_reset_step_"] = fired
        if fired:
            value = params["init_conds"]
            if resets_to_input(params):
                value = inputs.get(2)
                if value is None:
                    raise ValueError("the x0 input has no value")
            mem = params["mem"]
            params["mem"] = reset_value(value, mem.size).reshape(mem.shape)
        return fired

    def execute(self, time, inputs, params, **kwargs):
        """
        Integrator block with multiple integration methods.
        """
        output_only = kwargs.get("output_only", False)
        dtime = kwargs.get("dtime", params.get("dtime", 0.01))
        # Diagrams saved before the rename store "RK45" for what is really
        # fixed-step RK4; accept both here so either name selects the same path.
        method = resolve_method(params.get("method", "SOLVE_IVP"))
        if method == "RK4" and params.get("_sampled_"):
            # The input is held over the sample period, so the four stages are
            # equal and add up to one Euler step. There is one call per sample.
            method = "FWD_EULER"

        # Initialization
        init_mgr = InitStateManager(params)
        if init_mgr.needs_init():
            params["dtime"] = dtime
            params["mem"] = np.atleast_1d(np.array(params["init_conds"], dtype=float))
            params["output"] = np.atleast_1d(np.array(params["init_conds"], dtype=float))
            params["mem_list"] = [np.zeros_like(params["mem"])]
            params["mem_len"] = 5.0
            init_mgr.mark_initialized()
            params["aux"] = np.zeros_like(params["mem"])
            params["_reset_level_"] = None

            if method == "RK4":
                params["nb_loop"] = 0
                params["RK45_Klist"] = [0, 0, 0, 0]

        if output_only:
            if method == "RK4" and params.get("nb_loop", 0) != 0:
                # Mid-cycle: publish the RK4 stage state (x_n + K1/2, then
                # x_n + K2/2, then x_n + K3) so the rest of the diagram
                # evaluates the derivative at the stage point.  Publishing the
                # step's start state here instead made all four stages see the
                # same state: K1 = K2 = K3 = K4, and the weighted average
                # (K1 + 2K2 + 2K3 + K4)/6 collapses to K1 -- forward Euler at
                # four times the cost.
                return {0: params["aux"], "E": False}
            result = {0: params.get("output", params["mem"]), "E": False}
            return result

        # Normalise the input to at least 1-D before anything reads its shape.
        # `mem`, `mem_list` and `aux` are all allocated 1-D at init, and the
        # four fixed-step branches below mix them in place ("mem += ..."), so a
        # 0-d input reaching the shape check would re-allocate `mem` as 0-d and
        # then fail to broadcast against the (1,) entries of `mem_list`
        # (ValueError: non-broadcastable output operand).  Sources are free to
        # return a bare scalar or a 0-d array -- Sine, WaveGenerator, Noise and
        # Chirp all do -- so the promotion belongs here, at the consumer, and
        # has to cover every scalar-ish spelling rather than float/int alone.
        if inputs.get(0) is None:
            return input_error(
                "Integrator", f"input 0 missing or None in {params.get('_name_', 'Integrator')}"
            )
        inputs[0] = np.atleast_1d(inputs[0])

        if params["mem"].shape != inputs.get(0, params["mem"]).shape:
            if params["mem"].size == 1:
                logger.warning(
                    f"Expanding initial conditions for {params['_name_']} to match input dimensions."
                )
                params["mem"] = np.full(inputs[0].shape, params["mem"].item())
            else:
                logger.error(f"Dimension Error in initial conditions in {params['_name_']}")
                init_mgr.reset()
                return {"E": True, "error": f"Dimension mismatch in {params['_name_']}"}

        u = inputs[0]
        if has_reset(params):
            try:
                fired = self._apply_reset(inputs, params, method)
            except ValueError as e:
                return {"E": True, "error": f"{params.get('_name_', 'Integrator')}: {e}"}
            if fired:
                if method != "RK4":
                    params["mem_list"].append(inputs[0])
                    return {0: params["mem"], "E": False}
                # RK4 finishes its four stages, all with a zero derivative, so
                # the other blocks see the reset value from the second stage on.
                u = np.zeros_like(inputs[0], dtype=float)

        # Integration by method
        if method == "FWD_EULER":
            params["mem"] += params["dtime"] * inputs[0]
        elif method == "BWD_EULER":
            # Explicit Euler on the *previous* input sample, not implicit Euler --
            # see the block doc for why a plain integrator cannot take an implicit
            # step on the interpreted path.
            params["mem"] += params["dtime"] * params["mem_list"][-1]
        elif method == "TUSTIN":
            params["mem"] += 0.5 * params["dtime"] * (inputs[0] + params["mem_list"][-1])
        elif method == "RK4":
            K_list = params["RK45_Klist"]
            K_list[params["nb_loop"]] = params["dtime"] * np.array(u, dtype=float)
            params["RK45_Klist"] = K_list
            K1, K2, K3, K4 = K_list

            if params["nb_loop"] == 0:
                params["nb_loop"] += 1
                params["aux"] = params["mem"] + 0.5 * K1
                return {"E": False}
            elif params["nb_loop"] == 1:
                params["nb_loop"] += 1
                params["aux"] = params["mem"] + 0.5 * K2
                return {"E": False}
            elif params["nb_loop"] == 2:
                params["nb_loop"] += 1
                params["aux"] = params["mem"] + K3
                return {"E": False}
            elif params["nb_loop"] == 3:
                params["nb_loop"] = 0
                params["mem"] += (1 / 6) * (K1 + 2 * K2 + 2 * K3 + K4)
        elif method == "SOLVE_IVP":
            mem_shape = params["mem"].shape
            y0 = np.atleast_1d(params["mem"]).flatten()

            # Input is constant over the step, so dy/dt = u. Pass u through
            # solve_ivp's args to a module-level RHS instead of rebuilding a
            # closure each call, and honor the configured ODE method (defaults
            # to scipy's own default, RK45, so results are unchanged).
            u = np.atleast_1d(inputs[0]).flatten()
            ivp_method = params.get("ivp_method", "RK45")

            sol = solve_ivp(
                _ivp_constant_rhs, [time, time + dtime], y0, method=ivp_method, args=(u,)
            )
            params["mem"] = sol.y[:, -1].reshape(mem_shape)
            return {0: params["mem"], "E": False}
        else:
            logger.error(f"Unknown integration method {method} in {params.get('_name_', '?')}")
            return {"E": True, "error": f"Unknown method: {method}"}

        aux_list = params["mem_list"]
        aux_list.append(inputs[0])
        if len(aux_list) > params["mem_len"]:
            aux_list = aux_list[-int(params["mem_len"]) :]
        params["mem_list"] = aux_list

        result = {0: params["mem"], "E": False}
        return result
