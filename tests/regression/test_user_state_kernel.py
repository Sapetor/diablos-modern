"""User blocks with continuous states run on the compiled solver.

``BaseBlock.continuous_states()`` declares a user block's ODE states and their
initial value; the block's ``@kernel`` writes the derivatives. Before the hook
the compiler allocated states for built-ins only, so an integrating user block
had to stay on the interpreter (docs/BLOCK_API.md, section 7).

The expected values are closed-form solutions of the user ODEs. They are
independent of both the kernel and ``execute()``.

The interpreter versions below use forward Euler, so their error against the
closed form is first order in ``dt``.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

import diablos.core.user_blocks as ub

pytestmark = [pytest.mark.regression, pytest.mark.qt]

ROOT = Path(__file__).parent.parent.parent
TEMPLATE = ROOT / "docs" / "examples" / "custom_state_kernel_template.py"

TIGHT = {"rtol": 1e-10, "atol": 1e-12}

# One module, several blocks. Every block steps its ODE with forward Euler in
# execute() through the shared ``euler`` helper.
BLOCKS_SOURCE = '''
import numpy as np

from diablos.blocks.base_block import BaseBlock
from diablos.core.engine.compiler_kernels import kernel, signal_scalar


def euler(params, time, inputs, x0, slope):
    """Advance params["_xs_"] to ``time`` with the input of the step that ended."""
    if params.get("_init_start_", True):
        params.update(_xs_=np.array(x0, dtype=float), _uo_=0.0, _to_=time, _init_start_=False)
    if 0 in inputs:
        step = time - params["_to_"]
        params["_xs_"] = params["_xs_"] + step * np.asarray(slope(params["_xs_"], params["_uo_"]))
        params["_uo_"] = float(np.ravel(inputs[0])[0])
        params["_to_"] = time
    return params["_xs_"]


class OnePort(BaseBlock):
    defaults = {}
    category = "Control"

    @property
    def block_name(self):
        return type(self).__name__

    @property
    def params(self):
        spec = {k: {"type": "float", "default": v} for k, v in self.defaults.items()}
        spec["_init_start_"] = {"type": "bool", "default": True}
        return spec

    @property
    def inputs(self):
        return [{"name": "in", "type": "any"}]

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    def execute(self, time, inputs, params, **kwargs):
        return {}


class Lag(OnePort):
    """x' = (u - x)/tau, y = scale*x + d*u, direct feedthrough left at True."""

    defaults = {"tau": 0.5, "x0": 0.0, "scale": 1.0, "d": 0.0}

    def continuous_states(self, params):
        return [params["x0"]]

    def execute(self, time, inputs, params, **kwargs):
        x = euler(params, time, inputs, [params["x0"]], lambda x, u: (u - x) / params["tau"])
        return {0: params["scale"] * x + params["d"] * np.atleast_1d(inputs.get(0, 0.0))}


class StrictLag(Lag):
    """The same block with ``d`` promised to be zero."""

    direct_feedthrough = False


@kernel("Lag", "Strictlag")
def build_lag(ctx):
    name, src = ctx.b_name, ctx.input_sources[0]
    tau, scale, d = (float(ctx.params[k]) for k in ("tau", "scale", "d"))
    start, size = ctx.state_map[name]
    assert size == 1

    def run(t, y, dy, signals):
        u = signal_scalar(signals, src)
        signals[name] = scale * y[start] + d * u
        dy[start] = (u - y[start]) / tau

    return run


class Oscillator(OnePort):
    """p' = v, v' = w^2 (u - p); outputs p and v."""

    defaults = {"w": 2.0, "p0": 0.0, "v0": 0.0}
    direct_feedthrough = False
    optional_outputs = {0, 1}

    @property
    def outputs(self):
        return [{"name": "p", "type": "any"}, {"name": "v", "type": "any"}]

    def continuous_states(self, params):
        return np.array([params["p0"], params["v0"]])

    def execute(self, time, inputs, params, **kwargs):
        w = params["w"]
        x = euler(
            params, time, inputs, [params["p0"], params["v0"]],
            lambda x, u: [x[1], w * w * (u - x[0])],
        )
        return {0: x[:1].copy(), 1: x[1:].copy()}


@kernel("Oscillator")
def build_oscillator(ctx):
    name, src, w = ctx.b_name, ctx.input_sources[0], float(ctx.params["w"])
    start, size = ctx.state_map[name]

    def run(t, y, dy, signals):
        p, v = y[start], y[start + 1]
        signals[name] = p
        signals[name + "_out1"] = v
        dy[start] = v
        dy[start + 1] = w * w * (signal_scalar(signals, src) - p)

    return run


class NoKernelLag(Lag):
    """Declares a state, registers no kernel."""


class BadStates(Lag):
    """continuous_states() returns the invalid value selected by ``kind``."""

    defaults = dict(Lag.defaults, kind=0.0)

    def continuous_states(self, params):
        kind = int(params["kind"])
        if kind == 0:
            raise RuntimeError("no states today")
        return {1: [], 2: [float("nan")], 3: [[0.0, 0.0]], 4: 0.0}[kind]


class LowerIntegrator(Lag):
    """Shares the canonical name of the built-in Integrator."""

    @property
    def block_name(self):
        return "integrator"


class PidLag(StrictLag):
    """Canonical name "Pid", which the compiler also classifies as a built-in state block."""

    @property
    def block_name(self):
        return "Pid"


# The built-in "Integrator" kernel cannot be replaced; the loader ignores that one.
kernel("Badstates", "Integrator", "Pid")(build_lag)


class Clocked(StrictLag):
    """A lag that follows its input's rate."""

    @property
    def params(self):
        return dict(super().params, sampling_time={"type": "float", "default": 0.0})


kernel("Clocked")(build_lag)
'''


@pytest.fixture
def project(tmp_path, monkeypatch, qapp):
    """``project(blocks, wires)`` -> an api.Diagram that can use the blocks above."""
    from diablos.core import api
    from diablos.core.diagram_builder import DiagramBuilder

    blocks = tmp_path / "blocks"
    blocks.mkdir()
    (blocks / "state_blocks.py").write_text(BLOCKS_SOURCE, encoding="utf-8")
    shutil.copy(TEMPLATE, blocks / "lag_example.py")
    monkeypatch.setenv(ub.BLOCKS_ENV_VAR, str(blocks))
    monkeypatch.setattr(ub, "get_user_data_dir", lambda: str(tmp_path / "no_user_dir"))
    ub.purge_user_modules()

    def make(blocks_spec, wires):
        """``blocks_spec``: (name, fn, params); ``wires``: ("a", "b") or with ports."""
        builder = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
        ports = {"Scope": {"in_ports": 1, "out_ports": 0}, "Oscillator": {"out_ports": 2}}
        for i, (name, fn, params) in enumerate(blocks_spec):
            builder.add_block(fn, 50 + 150 * i, 100, name=name, params=params, **ports.get(fn, {}))
        for src, dst in wires:
            src, src_port = src if isinstance(src, tuple) else (src, 0)
            dst, dst_port = dst if isinstance(dst, tuple) else (dst, 0)
            builder.connect(src, src_port, dst, dst_port)
        return api.from_builder(builder)

    yield make
    ub.purge_user_modules()


STEP_1 = ("u", "Constant", {"value": 1.0})
SCOPE = ("s", "Scope", {})


def chain(project, fn, **params):
    """Constant(1) -> block -> Scope."""
    return project([STEP_1, ("b", fn, params), SCOPE], [("u", "b"), ("b", "s")])


def run(diagram, engine="compiled", solver=None, **kwargs):
    solver = solver or engine
    settings = dict(TIGHT, **kwargs) if solver == "compiled" else kwargs
    result = diagram.run(solver=solver, **settings)
    assert result.engine == engine, result.fallback_reason
    (trace,) = result.signals.values()
    trace = np.asarray(trace, dtype=float).ravel()
    assert trace.size == result.time.size > 100
    return result.time, trace


def lag_step(t, tau=0.5, x0=0.0, u=1.0):
    return u + (x0 - u) * np.exp(-t / tau)


@pytest.mark.parametrize("fn", ["Lag", "StrictLag"])
def test_lag_matches_closed_form(project, fn):
    t, y = run(chain(project, fn, tau=0.5, x0=0.2))
    assert np.max(np.abs(y - lag_step(t, 0.5, 0.2))) < 1e-8


def test_template_matches_closed_form_and_interpreter_order(project):
    diagram = chain(project, "LagExample", gain=2.0, tau=0.5, x0=0.5)
    t, y = run(diagram)
    assert np.max(np.abs(y - lag_step(t, 0.5, 0.5, u=2.0))) < 1e-8
    t, y = run(diagram, "interpreter")
    assert np.max(np.abs(y - lag_step(t, 0.5, 0.5, u=2.0))) < 2e-2


def oscillator(project, port):
    return project(
        [
            ("u", "Constant", {"value": 0.0}),
            ("b", "Oscillator", {"w": 3.0, "p0": 0.7, "v0": -1.5}),
            SCOPE,
        ],
        [("u", "b"), (("b", port), "s")],
    )


@pytest.mark.parametrize("port", [0, 1])
def test_oscillator_matches_closed_form(project, port):
    t, y = run(oscillator(project, port))
    w, p0, v0 = 3.0, 0.7, -1.5
    exact = (
        p0 * np.cos(w * t) + v0 / w * np.sin(w * t),
        v0 * np.cos(w * t) - p0 * w * np.sin(w * t),
    )[port]
    assert np.max(np.abs(y - exact)) < 1e-7


@pytest.mark.parametrize("which", ["lag", "oscillator"])
def test_interpreter_converges_to_the_same_solution_at_first_order(project, which):
    if which == "lag":
        diagram = chain(project, "StrictLag", tau=0.5, x0=0.2)
    else:
        diagram = oscillator(project, 0)

    def exact(t):
        if which == "lag":
            return lag_step(t, 0.5, 0.2)
        return 0.7 * np.cos(3 * t) - 0.5 * np.sin(3 * t)

    errors = []
    for dt in (0.004, 0.002, 0.001):
        t, y = run(diagram, "interpreter", dt=dt)
        errors.append(np.max(np.abs(y - exact(t))))
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 1.8) & (ratios < 2.2)), (errors, ratios)


def test_repeat_run_is_identical_and_hits_the_compile_cache(project):
    diagram = chain(project, "StrictLag", x0=0.3)
    engine = diagram.dsim.engine
    _, first = run(diagram)
    hits = engine.compile_cache_hits
    _, second = run(diagram)
    assert engine.compile_cache_hits == hits + 1
    assert np.array_equal(first, second)


@pytest.mark.parametrize("engine", ["compiled", "interpreter"])
def test_initial_state_parameter_change_is_used(project, engine):
    diagram = chain(project, "StrictLag", tau=0.5, x0=0.0)
    tol = 1e-8 if engine == "compiled" else 2e-2
    for x0 in (0.0, 0.7, 0.0):
        diagram.set_param("b", "x0", x0)
        t, y = run(diagram, engine)
        assert y[0] == pytest.approx(x0, abs=1e-12)
        assert np.max(np.abs(y - lag_step(t, 0.5, x0))) < tol


def test_initial_state_from_a_workspace_variable(project):
    diagram = chain(project, "StrictLag", tau=0.5, x0="start")
    for x0 in (0.4, -0.6):
        diagram.set_variable("start", x0)
        t, y = run(diagram)
        assert np.max(np.abs(y - lag_step(t, 0.5, x0))) < 1e-8


@pytest.mark.parametrize("fn", ["Lag", "StrictLag"])
def test_linearize_lag(project, fn):
    diagram = chain(project, fn, tau=0.5, scale=3.0)
    lin = diagram.linearize(inputs=["u"], outputs=["b"])
    assert np.allclose(lin["A"], [[-2.0]], atol=1e-6)
    assert np.allclose(lin["B"], [[2.0]], atol=1e-6)
    assert np.allclose(lin["C"], [[3.0]], atol=1e-6)
    assert np.allclose(lin["D"], [[0.0]], atol=1e-6)


def test_linearize_oscillator(project):
    diagram = oscillator(project, 0)
    lin = diagram.linearize(inputs=["u"], outputs=["b"])
    assert np.allclose(lin["A"], [[0.0, 1.0], [-9.0, 0.0]], atol=1e-6)
    assert np.allclose(lin["B"], [[0.0], [9.0]], atol=1e-6)
    assert np.allclose(lin["C"], [[1.0, 0.0]], atol=1e-6)
    assert np.allclose(lin["D"], [[0.0]], atol=1e-6)
    eig = sorted(np.linalg.eigvals(lin["A"]), key=lambda z: z.imag)
    assert np.allclose(eig, [-3j, 3j], atol=1e-6)


def loop(project, plant_fn, **params):
    """Constant(1) -> Sum(+-) -> Gain(3) -> plant -> Scope, plant fed back."""
    return project(
        [
            STEP_1,
            ("e", "Sum", {"sign": "+-"}),
            ("k", "Gain", {"gain": 3.0}),
            ("b", plant_fn, params),
            SCOPE,
        ],
        [("u", ("e", 0)), ("b", ("e", 1)), ("e", "k"), ("k", "b"), ("b", "s")],
    )


@pytest.mark.parametrize("fn, n_loops", [("StrictLag", 0), ("Lag", 1)])
def test_feedback_loop_matches_closed_form(project, fn, n_loops):
    """Closed loop: pole -(1+K)/tau, final value K/(1+K)."""
    diagram = loop(project, fn, tau=0.5, x0=0.2)
    t, y = run(diagram)
    assert np.max(np.abs(y - (0.75 + (0.2 - 0.75) * np.exp(-8.0 * t)))) < 1e-8
    # Only the block that leaves direct_feedthrough at True needs a loop solve.
    model_func = diagram.dsim.engine._compiled_system_cache_value[0]
    assert len(model_func.loops) == n_loops


def test_feedback_loop_matches_a_transfer_function(project):
    t, user = run(loop(project, "StrictLag", tau=0.5))
    _, builtin = run(loop(project, "TranFn", numerator=[1.0], denominator=[0.5, 1.0]))
    assert np.max(np.abs(user - builtin)) < 1e-8


def test_feedthrough_block_in_a_loop(project):
    """y = x + d u in the loop: u = 3(1 - y), so u = 3(1 - x)/(1 + 3d)."""
    d, tau = 0.5, 0.5
    t, y = run(loop(project, "Lag", tau=tau, x0=0.2, d=d))
    g = 3.0 / (1.0 + 3.0 * d)
    x = g / (1 + g) + (0.2 - g / (1 + g)) * np.exp(-(1 + g) / tau * t)
    assert np.max(np.abs(y - (x + d * g * (1 - x)))) < 1e-8


def test_downstream_blocks_see_the_output_not_the_state(project):
    """y = 2x feeds Gain(5) and an Integrator: 10 * integral of (1 - e^(-t/tau))."""
    diagram = project(
        [
            STEP_1,
            ("b", "StrictLag", {"tau": 0.5, "scale": 2.0}),
            ("k", "Gain", {"gain": 5.0}),
            ("i", "Integrator", {"init_conds": 0.0}),
            SCOPE,
        ],
        [("u", "b"), ("b", "k"), ("k", "i"), ("i", "s")],
    )
    t, y = run(diagram)
    assert np.max(np.abs(y - 10.0 * (t - 0.5 * (1 - np.exp(-t / 0.5))))) < 1e-7


def test_chain_of_strictly_proper_user_blocks(project):
    """Second lag's derivative uses the first one's output: 1 - (1 + t/tau) e^(-t/tau)."""
    diagram = project(
        [
            STEP_1,
            ("a", "StrictLag", {"tau": 0.5}),
            ("b", "StrictLag", {"tau": 0.5}),
            SCOPE,
        ],
        [("u", "a"), ("a", "b"), ("b", "s")],
    )
    t, y = run(diagram)
    assert np.max(np.abs(y - (1 - (1 + t / 0.5) * np.exp(-t / 0.5)))) < 1e-8


def test_false_direct_feedthrough_declaration_is_reported(project):
    """The input reaches y although the block promises it does not. The kernel's
    result is dropped: ``execute()`` runs instead, and the reason names the block."""
    diagram = chain(project, "StrictLag", d=0.5)
    t, y = run(diagram, "interpreter", solver="compiled")
    reference = chain(project, "StrictLag", d=0.5)
    np.testing.assert_array_equal(y, run(reference, "interpreter", solver="interpreter")[1])
    reason = diagram.dsim.engine.get_compile_fallback_reason()
    assert "b (StrictLag) declares direct_feedthrough" in reason


def test_states_without_a_kernel_stay_on_the_interpreter(project):
    diagram = chain(project, "NoKernelLag", tau=0.5, x0=0.2)
    t, y = run(diagram, "interpreter", solver="compiled")
    assert np.max(np.abs(y - lag_step(t, 0.5, 0.2))) < 2e-2
    reason = diagram.dsim.engine.get_compile_fallback_reason()
    assert reason.startswith("b (NoKernelLag)")
    assert "1 continuous state(s)" in reason and "kernel" in reason


@pytest.mark.parametrize(
    "kind, message",
    [
        (0, "RuntimeError: no states today"),
        (1, "shape (0,)"),
        (2, "not finite"),
        (3, "shape (1, 2)"),
        (4, "shape ()"),
    ],
)
def test_invalid_state_declaration_falls_back_with_a_reason(project, kind, message):
    diagram = chain(project, "BadStates", tau=0.5, kind=float(kind))
    t, y = run(diagram, "interpreter", solver="compiled")
    assert np.max(np.abs(y - lag_step(t, 0.5))) < 2e-2
    reason = diagram.dsim.engine.get_compile_fallback_reason()
    assert reason.startswith("b (BadStates)")
    assert "continuous_states()" in reason and message in reason


@pytest.mark.parametrize(
    "fn, engine, tol", [("Pid", "compiled", 1e-8), ("integrator", "interpreter", 0.1)]
)
def test_block_named_like_a_builtin_runs_its_own_ode(project, fn, engine, tol):
    """Never the built-in's states: its kernel cannot be replaced, so that one interprets."""
    diagram = chain(project, fn, tau=0.5, x0=0.3, scale=2.0)
    t, y = run(diagram, engine, solver="compiled")
    assert np.max(np.abs(y - 2.0 * lag_step(t, 0.5, 0.3))) < tol


@pytest.mark.parametrize("method, order", [("Euler", 1), ("RK4", 4)])
def test_fixed_step_methods_keep_their_order(project, method, order):
    diagram = chain(project, "StrictLag", tau=0.5, x0=0.2)
    errors = []
    for dt in (0.04, 0.02, 0.01):
        t, y = run(diagram, method=method, dt=dt, t=8.0)
        errors.append(np.max(np.abs(y - lag_step(t, 0.5, 0.2))))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.allclose(orders, order, atol=0.2), (errors, orders)


def test_block_at_an_inherited_rate_stays_on_the_interpreter(project):
    """A stateful block gated to a clock is not a continuous ODE."""
    diagram = project(
        [
            STEP_1,
            ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
            ("b", "Clocked", {"tau": 0.5}),
            SCOPE,
        ],
        [("u", "z"), ("z", "b"), ("b", "s")],
    )
    run(diagram, "interpreter", solver="compiled")
    assert "discrete sample time" in diagram.dsim.engine.get_compile_fallback_reason()


def test_behind_a_sampled_block(project):
    """ZOH(0.1) of a ramp, then the lag: exact step-invariant recursion."""
    diagram = project(
        [
            ("u", "Ramp", {"slope": 1.0, "delay": 0.0}),
            ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
            ("b", "StrictLag", {"tau": 0.5, "x0": 0.2}),
            SCOPE,
        ],
        [("u", "z"), ("z", "b"), ("b", "s")],
    )
    t, y = run(diagram)
    a, x = np.exp(-0.1 / 0.5), 0.2
    for k in range(1, 20):
        x = a * x + (1 - a) * (k - 1) * 0.1
        assert y[10 * k] == pytest.approx(x, abs=1e-7)


def _digital_loop(project, plant_fn, direct_controller=True, **plant):
    """1 -> Sum -> sampled (1.2 z - d)/(z - 1) -> plant, fed back to the Sum."""
    num = [1.2, -1.0] if direct_controller else [0.2]
    pi = {"numerator": num, "denominator": [1.0, -1.0], "sampling_time": 0.1}
    return project(
        [STEP_1, ("e", "Sum", {"sign": "+-"}), ("c", "DiscreteTranFn", pi), ("b", plant_fn, plant)]
        + [SCOPE],
        [("u", ("e", 0)), ("b", ("e", 1)), ("e", "c"), ("c", "b"), ("b", "s")],
    )


def _digital_loop_exact(tau, x0):
    """Plant output at the sample instants: x[k+1] = a x[k] + (1 - a) u[k]."""
    a, x, u, e_old = np.exp(-0.1 / tau), [x0], 0.0, 0.0
    for _ in range(20):
        e = 1.0 - x[-1]
        u, e_old = u + 1.2 * e - e_old, e
        x.append(a * x[-1] + (1.0 - a) * u)
    return np.array(x)


@pytest.mark.parametrize("fn", ["StrictLag", "LagExample"])
def test_loop_with_a_sampled_feedthrough_controller(project, fn):
    """The declaration breaks the loop. Execution init used to refuse it."""
    if fn == "LagExample":
        plant = {"tau": 0.5, "x0": 0.2, "gain": 1.0}
    else:
        plant = {"tau": 0.5, "x0": 0.2}
    _, y = run(_digital_loop(project, fn, **plant))
    assert np.max(np.abs(y[::10] - _digital_loop_exact(0.5, 0.2))) < 1e-7


def test_loop_with_a_sampled_controller_on_the_interpreter(project):
    """The same loop with execute()'s forward Euler: first order in dt."""
    errors = []
    for dt in (0.01, 0.005):
        diagram = _digital_loop(project, "StrictLag", tau=0.5, x0=0.2)
        _, y = run(diagram, "interpreter", dt=dt)
        errors.append(np.max(np.abs(y[:: round(0.1 / dt)] - _digital_loop_exact(0.5, 0.2))))
    assert errors[0] < 0.02 and errors[0] / errors[1] == pytest.approx(2.0, abs=0.2)


def test_loop_with_a_sampled_controller_needs_the_declaration(project):
    """A block that may read its input directly cannot break the loop."""
    with pytest.raises(Exception, match="direct_feedthrough = False"):
        run(_digital_loop(project, "Lag", tau=0.5, x0=0.2))


def test_inside_a_masked_subsystem(project):
    """The initial state is a mask parameter, unresolved in the stored block."""
    from diablos.core.masks import set_mask

    diagram = chain(project, "StrictLag", tau=0.5, x0="start")
    dsim = diagram.dsim
    subsystem = dsim.create_subsystem_from_selection(
        [b for b in dsim.blocks_list if b.block_fn == "StrictLag"]
    )
    set_mask(
        subsystem,
        {"name": "Plant", "parameters": [{"name": "start", "type": "float", "default": 0.3}]},
    )
    for x0 in (0.3, -0.4):
        subsystem.params["start"] = x0
        t, y = run(diagram)
        assert np.max(np.abs(y - lag_step(t, 0.5, x0))) < 1e-8


def test_sampled_linearization_of_a_user_plant(project):
    """x+ = a x + (1-a)(u - x) over one ZOH period, so the pole is 2a - 1."""
    diagram = project(
        [
            STEP_1,
            ("e", "Sum", {"sign": "+-"}),
            ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
            ("b", "StrictLag", {"tau": 0.5}),
            SCOPE,
        ],
        [("u", ("e", 0)), ("b", ("e", 1)), ("e", "z"), ("z", "b"), ("b", "s")],
    )
    lin = diagram.linearize(inputs=["u"], outputs=["b"], sampled=True)
    a = np.exp(-0.1 / 0.5)
    assert np.allclose(lin["A"], [[2 * a - 1]], atol=1e-8)
    assert np.allclose(lin["B"], [[1 - a]], atol=1e-8)
    assert np.allclose(lin["C"], [[1.0]], atol=1e-8)
    assert np.allclose(lin["D"], [[0.0]], atol=1e-8)


def test_monte_carlo_clone_uses_the_state_kernel(project):
    diagram = chain(project, "StrictLag", tau=0.5, x0=0.2)
    diagram.dsim.use_fast_solver = True
    clone = diagram.dsim.clone_for_analysis()
    clone.use_fast_solver = True
    ok, err = clone.run_tuning_simulation(1.0, 0.01)
    assert ok, err
    assert clone.engine.get_solver_diagnostics()["n_states"] == 1
