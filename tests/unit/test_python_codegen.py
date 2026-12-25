"""Standalone Python script export (``src/diablos/core/export/python_codegen.py``).

Three levels of checking:

* the emitted text is valid Python and only imports numpy/scipy/stdlib;
* the emitted script *runs* and reproduces what the headless compiled path
  produces for the same diagram (examples + an in-memory PID/tank loop);
* diagrams the exporter cannot express raise ``CodegenUnsupportedError`` naming
  the offending blocks instead of emitting broken code.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from diablos.core.export.python_codegen import (
    CodegenError,
    CodegenUnsupportedError,
    PythonCodeGenerator,
    generate_python_script,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES = os.path.join(REPO_ROOT, "examples")


# ---------------------------------------------------------------------------
# Lightweight stand-ins for DBlock / DLine (the generator only duck-types).
# ---------------------------------------------------------------------------


class FakeBlock:
    def __init__(self, name, block_fn, params=None, in_ports=1, out_ports=1, username=""):
        self.name = name
        self.block_fn = block_fn
        self.params = params or {}
        self.in_ports = in_ports
        self.out_ports = out_ports
        self.username = username or name


class FakeLine:
    def __init__(self, srcblock, srcport, dstblock, dstport):
        self.srcblock = srcblock
        self.srcport = srcport
        self.dstblock = dstblock
        self.dstport = dstport


def _first_order_loop():
    """Step -> Sum(+-) -> Gain -> TranFn 1/(s+0.5) -> Scope, with feedback."""
    blocks = [
        FakeBlock("step0", "Step", {"value": 2.0, "delay": 1.0, "type": "up"}, 0, 1, "ref"),
        FakeBlock("sum1", "Sum", {"sign": "+-"}, 2, 1, "error"),
        FakeBlock("gain2", "Gain", {"gain": 3.0}, 1, 1, "Kp"),
        FakeBlock(
            "tranfn3",
            "TranFn",
            {"numerator": [1.0], "denominator": [1.0, 0.5]},
            1,
            1,
            "plant",
        ),
        FakeBlock("scope4", "Scope", {"labels": "ref,y"}, 2, 0, "scope"),
    ]
    lines = [
        FakeLine("step0", 0, "sum1", 0),
        FakeLine("tranfn3", 0, "sum1", 1),
        FakeLine("sum1", 0, "gain2", 0),
        FakeLine("gain2", 0, "tranfn3", 0),
        FakeLine("step0", 0, "scope4", 0),
        FakeLine("tranfn3", 0, "scope4", 1),
    ]
    return blocks, lines


def _block_data(fn, sid, username, params, ins, outs, b_type=2, io_edit="none"):
    """One entry of a ``.diablos`` file's ``blocks_data``."""
    return {
        "block_fn": fn,
        "sid": sid,
        "username": username,
        "coords_left": 50 + 90 * sid,
        "coords_top": 100 + 40 * sid,
        "coords_width": 60,
        "coords_height": 50,
        "coords_height_base": 50,
        "in_ports": ins,
        "out_ports": outs,
        "dragging": False,
        "selected": False,
        "b_color": "#1e3a8a",
        "b_type": b_type,
        "io_edit": io_edit,
        "fn_name": fn.lower(),
        "params": params,
        "external": False,
        "flipped": False,
    }


def _line_data(sid, src, srcport, dst, dstport):
    """One entry of a ``.diablos`` file's ``lines_data``."""
    return {
        "name": "L%d" % sid,
        "sid": sid,
        "srcblock": src,
        "srcport": srcport,
        "dstblock": dst,
        "dstport": dstport,
        "points": [[0, 0], [1, 1]],
        "cptr": 0,
        "selected": False,
    }


def _diagram(blocks_data, lines_data, sim_time=10.0, sim_dt=0.01):
    return {
        "sim_data": {
            "wind_width": 1280,
            "wind_height": 770,
            "fps": 60,
            "sim_time": sim_time,
            "sim_dt": sim_dt,
            "sim_trange": 100,
        },
        "blocks_data": blocks_data,
        "lines_data": lines_data,
        "version": "2.0",
    }


def _pid_tank_diagram():
    """PID/tank feedback loop as a ``.diablos``-format dict.

    Wired the way the compiled PID kernel expects: port 0 = setpoint,
    port 1 = measurement.
    """
    return _diagram(
        [
            _block_data("Step", 0, "ref", {"value": 1.0, "delay": 1.0, "type": "up"}, 0, 1, 0),
            _block_data("PID", 1, "ctrl", {"Kp": 2.0, "Ki": 1.0, "Kd": 0.1, "N": 20.0}, 2, 1),
            _block_data("TranFn", 2, "tank", {"numerator": [1.0], "denominator": [1.0, 0.5]}, 1, 1),
            _block_data("Scope", 3, "scope", {"labels": "ref,level"}, 2, 0, 3, "in"),
        ],
        [
            _line_data(0, "step0", 0, "pid1", 0),
            _line_data(1, "tranfn2", 0, "pid1", 1),
            _line_data(2, "pid1", 0, "tranfn2", 0),
            _line_data(3, "step0", 0, "scope3", 0),
            _line_data(4, "tranfn2", 0, "scope3", 1),
        ],
    )


def _kitchen_sink_diagram():
    """One diagram touching every emitter the example diagrams don't.

    Constant, Sine, Ramp, Product (with a division), Abs, Saturation, Mux,
    Demux (secondary output port), Integrator and SgProd, all landing on one
    seven-port Scope.
    """
    return _diagram(
        [
            _block_data("Constant", 0, "c", {"value": 2.0}, 0, 1, 0),
            _block_data(
                "Sine", 1, "s", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.3}, 0, 1, 0
            ),
            _block_data("Ramp", 2, "r", {"slope": 0.5, "delay": 0.2}, 0, 1, 0),
            _block_data("Product", 3, "div", {"ops": "*/"}, 2, 1),
            _block_data("Abs", 4, "a", {}, 1, 1),
            _block_data("Saturation", 5, "sat", {"min": -0.5, "max": 0.5}, 1, 1),
            _block_data("Mux", 6, "mx", {}, 2, 1),
            _block_data("Demux", 7, "dm", {"output_shape": 1, "_outputs_": 2}, 1, 2),
            _block_data("Integrator", 8, "itg", {"init_conds": 0.0, "method": "SOLVE_IVP"}, 1, 1),
            _block_data("SgProd", 9, "prod", {}, 2, 1),
            _block_data(
                "Scope", 10, "scope", {"labels": "div,abs,sat,d0,d1,itg,prod"}, 7, 0, 3, "in"
            ),
        ],
        [
            _line_data(0, "sine1", 0, "product3", 0),
            _line_data(1, "constant0", 0, "product3", 1),
            _line_data(2, "ramp2", 0, "abs4", 0),
            _line_data(3, "sine1", 0, "saturation5", 0),
            _line_data(4, "sine1", 0, "mux6", 0),
            _line_data(5, "constant0", 0, "mux6", 1),
            _line_data(6, "mux6", 0, "demux7", 0),
            _line_data(7, "demux7", 1, "integrator8", 0),
            _line_data(8, "sine1", 0, "sgprod9", 0),
            _line_data(9, "ramp2", 0, "sgprod9", 1),
            _line_data(10, "product3", 0, "scope10", 0),
            _line_data(11, "abs4", 0, "scope10", 1),
            _line_data(12, "saturation5", 0, "scope10", 2),
            _line_data(13, "demux7", 0, "scope10", 3),
            _line_data(14, "demux7", 1, "scope10", 4),
            _line_data(15, "integrator8", 0, "scope10", 5),
            _line_data(16, "sgprod9", 0, "scope10", 6),
        ],
        sim_time=5.0,
    )


# ---------------------------------------------------------------------------
# Generated source
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGeneratedSource:
    def test_source_compiles(self):
        blocks, lines = _first_order_loop()
        source = generate_python_script(blocks, lines, sim_time=5.0, sim_dt=0.01)
        compile(source, "<generated>", "exec")

    def test_has_the_documented_structure(self):
        blocks, lines = _first_order_loop()
        source = generate_python_script(blocks, lines, diagram_name="loop.diablos")
        assert "def evaluate(t, x):" in source
        assert "def rhs(t, x):" in source
        assert "solve_ivp(" in source
        assert "X0 = np.array(" in source
        # State-space matrices for the transfer function, named after the block.
        assert "A_plant = np.array(" in source
        assert "B_plant = np.array(" in source
        assert "C_plant = np.array(" in source
        # Parameters are hoisted into named constants, not inlined magic numbers.
        assert "KP_GAIN = 3.0" in source
        assert "REF_VALUE = 2.0" in source
        assert "REF_DELAY = 1.0" in source
        # The feedback sum keeps its sign convention.
        assert "error = ref - plant" in source

    def test_only_needs_numpy_and_scipy(self):
        blocks, lines = _first_order_loop()
        source = generate_python_script(blocks, lines)
        imports = [ln.strip() for ln in source.splitlines() if ln.startswith(("import ", "from "))]
        assert imports == [
            "import argparse",
            "import os",
            "import sys",
            "import numpy as np",
            "from scipy.integrate import solve_ivp",
        ]
        assert "import lib" not in source and "from lib" not in source

    def test_stateless_diagram_and_sinks(self):
        blocks = [
            FakeBlock("step0", "Step", {"value": 1.0, "delay": 0.0, "type": "up"}, 0, 1, "u"),
            FakeBlock("gain1", "Gain", {"gain": 2.0}, 1, 1, "K"),
            FakeBlock("term2", "Terminator", {}, 1, 0, "term"),
            FakeBlock("disp3", "Display", {}, 1, 0, "disp"),
            FakeBlock("scope4", "Scope", {"labels": "y"}, 1, 0, "scope"),
        ]
        lines = [
            FakeLine("step0", 0, "gain1", 0),
            FakeLine("gain1", 0, "term2", 0),
            FakeLine("gain1", 0, "disp3", 0),
            FakeLine("gain1", 0, "scope4", 0),
        ]
        source = generate_python_script(blocks, lines)
        compile(source, "<generated>", "exec")
        assert "X0 = np.array([])" in source  # purely algebraic: no ODE state
        # Sinks consume signals but contribute none.
        signals = source.split("signals = {")[1].split("}")[0]
        assert '"u": u,' in signals and '"K": K,' in signals
        assert "term" not in signals and "disp" not in signals

    def test_fixed_step_solver_emits_its_own_loop(self):
        blocks, lines = _first_order_loop()
        source = generate_python_script(blocks, lines, solver="RK4")
        compile(source, "<generated>", "exec")
        assert "solve_ivp(" not in source.split("def simulate")[1].split("def ")[0]
        assert "k1 = np.asarray(rhs(" in source


# ---------------------------------------------------------------------------
# Unsupported diagrams
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUnsupportedDiagrams:
    def test_unsupported_block_is_named(self):
        blocks, lines = _first_order_loop()
        blocks.append(FakeBlock("noise5", "Noise", {"mu": 0.0, "sigma": 1.0}, 0, 1))
        blocks.append(FakeBlock("hyst6", "Hysteresis", {}, 1, 1, "relay"))
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines)
        names = {name for name, _fn, _reason in excinfo.value.blocks}
        assert names == {"noise5", "hyst6"}
        message = str(excinfo.value)
        assert "noise5" in message and "Noise" in message
        assert "hyst6" in message and "Hysteresis" in message
        # The message tells the user what *is* supported.
        assert "Supported blocks:" in message

    def test_unsupported_error_is_a_codegen_error(self):
        blocks = [FakeBlock("noise0", "Noise", {}, 0, 1)]
        with pytest.raises(CodegenError):
            generate_python_script(blocks, [])

    def test_impulse_step_is_rejected(self):
        # Step(type='impulse') runs on the interpreter, not the compiled path,
        # so exporting it would silently change the answer.
        blocks, lines = _first_order_loop()
        blocks[0].params["type"] = "impulse"
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines)
        assert "step0" in str(excinfo.value)

    def test_sample_time_on_an_unsampled_block_is_rejected(self):
        blocks, lines = _first_order_loop()
        blocks[2].params["sampling_time"] = 0.1
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines)
        assert "gain2" in str(excinfo.value)
        assert "cannot sample" in str(excinfo.value)

    @pytest.mark.parametrize(
        "fn, params, reason",
        [
            ("ZeroOrderHold", {"sampling_time": 0.0}, "no sample time"),
            ("Deriv", {}, "no sample time"),
            (
                "Integrator",
                {"init_conds": 0.0, "method": "HEUN", "sampling_time": 0.1},
                "sampled Integrator",
            ),
        ],
    )
    def test_unexportable_sampled_blocks_are_named(self, fn, params, reason):
        blocks = [
            FakeBlock("const0", "Constant", {"value": 1.0}, 0, 1),
            FakeBlock("blk1", fn, params, 1, 1),
            FakeBlock("scope2", "Scope", {}, 1, 0),
        ]
        lines = [FakeLine("const0", 0, "blk1", 0), FakeLine("blk1", 0, "scope2", 0)]
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines)
        assert "blk1" in str(excinfo.value) and reason in str(excinfo.value)

    @pytest.mark.parametrize(
        "delay, solver, reason",
        [
            (0.0, "RK45", "not positive"),
            (-0.1, "RK45", "not positive"),
            ("tau", "RK45", "not a number"),
            (0.1, "RK4", "fixed-step RK4"),
            (0.1, "Euler", "fixed-step Euler"),
        ],
    )
    def test_delays_the_compiled_path_refuses_are_named(self, delay, solver, reason):
        blocks = [
            FakeBlock("sine0", "Sine", {}, 0, 1),
            FakeBlock("delay1", "TransportDelay", {"delay_time": delay}, 1, 1),
            FakeBlock("scope2", "Scope", {}, 1, 0),
        ]
        lines = [FakeLine("sine0", 0, "delay1", 0), FakeLine("delay1", 0, "scope2", 0)]
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines, solver=solver)
        assert [name for name, _, _ in excinfo.value.blocks] == ["delay1"]
        assert reason in excinfo.value.blocks[0][2]

    def test_delay_free_sampled_loop_is_refused_without_its_consumers(self):
        """Two ZOHs round a Gain have no sample order at all. A third ZOH that
        only listens to the loop is not part of the problem."""
        blocks = [
            FakeBlock("zoh0", "ZeroOrderHold", {"sampling_time": 0.1}, 1, 1),
            FakeBlock("gain1", "Gain", {"gain": 0.5}, 1, 1),
            FakeBlock("zoh2", "ZeroOrderHold", {"sampling_time": 0.1}, 1, 1),
            FakeBlock("zoh3", "ZeroOrderHold", {"sampling_time": 0.1}, 1, 1),
        ]
        lines = [
            FakeLine("zoh0", 0, "gain1", 0),
            FakeLine("gain1", 0, "zoh2", 0),
            FakeLine("zoh2", 0, "zoh0", 0),
            FakeLine("zoh2", 0, "zoh3", 0),
        ]
        with pytest.raises(CodegenUnsupportedError) as excinfo:
            generate_python_script(blocks, lines)
        assert [name for name, _, _ in excinfo.value.blocks] == ["zoh0", "zoh2"]
        assert "no defined update order" in excinfo.value.blocks[0][2]

    def test_sampled_blocks_feeding_each_other_are_refused(self):
        """Neither block delays its input, so there is no order to update them in.
        With a strictly proper block in the loop there is: see TestSampledLoops."""
        blocks = [
            FakeBlock("const0", "Constant", {"value": 1.0}, 0, 1),
            FakeBlock("sum1", "Sum", {"sign": "+-"}, 2, 1),
            FakeBlock("zoh2", "ZeroOrderHold", {"sampling_time": 0.1}, 1, 1),
            FakeBlock(
                "tf3",
                "TranFn",
                {"numerator": [1.0, 0.0], "denominator": [1.0, 1.0], "sampling_time": 0.1},
                1,
                1,
            ),
        ]
        lines = [
            FakeLine("const0", 0, "sum1", 0),
            FakeLine("sum1", 0, "zoh2", 0),
            FakeLine("zoh2", 0, "tf3", 0),
            FakeLine("tf3", 0, "sum1", 1),
        ]
        with pytest.raises(CodegenUnsupportedError, match="feed each other") as excinfo:
            generate_python_script(blocks, lines)
        assert [name for name, _, _ in excinfo.value.blocks] == ["zoh2", "tf3"]
        assert "no defined update order" in excinfo.value.blocks[0][2]

    def test_continuous_diagram_has_no_sampled_machinery(self):
        blocks, lines = _first_order_loop()
        source = generate_python_script(blocks, lines)
        assert "_HELD" not in source and "sample_hook" not in source
        assert "_delayed" not in source and "CubicSpline" not in source

    def test_algebraic_loop_is_solved_in_evaluate(self):
        """A loop becomes a nested step function solved by _solve_loop
        (exported since the compiled path solves loops, 2026-10-10)."""
        blocks = [
            FakeBlock("const0", "Constant", {"value": 1.0}, 0, 1),
            FakeBlock("sum0", "Sum", {"sign": "+-"}, 2, 1),
            FakeBlock("gain1", "Gain", {"gain": 2.0}, 1, 1),
        ]
        lines = [
            FakeLine("const0", 0, "sum0", 0),
            FakeLine("sum0", 0, "gain1", 0),
            FakeLine("gain1", 0, "sum0", 1),
        ]
        source = generate_python_script(blocks, lines)
        assert "def _loop0(_parts):" in source and "_solve_loop(_loop0" in source
        namespace = {"__name__": "exported"}
        exec(compile(source, "exported.py", "exec"), namespace)
        _, signals = namespace["evaluate"](0.0, np.zeros(0))
        # s = 1 - 2 s  ->  s = 1/3
        assert signals["sum0"] == pytest.approx(1.0 / 3.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Numeric parity with the headless compiled path
# ---------------------------------------------------------------------------


def _run_generated(script_path, out_path, extra_args=(), env_extra=None):
    """Execute a generated script headlessly; return the loaded .npz."""
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env.update(env_extra or {})
    proc = subprocess.run(
        [sys.executable, script_path, "--out", out_path] + list(extra_args),
        capture_output=True,
        text=True,
        env=env,
        cwd=os.path.dirname(script_path),
        timeout=300,
    )
    assert proc.returncode == 0, "generated script failed:\n{}\n{}".format(proc.stdout, proc.stderr)
    return np.load(out_path)


def _reference_signals(diagram_path):
    """Run the diagram on the existing headless compiled path."""
    from diablos.core import cli
    from diablos.core.analysis.resim import harvest_scope_signals

    dsim = cli.run_diagram(diagram_path)
    result = harvest_scope_signals(dsim)
    assert result is not None and result["signals"], "reference run produced no Scope data"
    return result


def _assert_matches(generated, reference, rtol=1e-3, atol=1e-6):
    """Compare a generated .npz against harvest_scope_signals output."""
    t_ref = np.asarray(reference["timeline"], dtype=float).ravel()
    t_gen = np.asarray(generated["t"], dtype=float).ravel()
    assert t_gen[0] == pytest.approx(t_ref[0])
    assert t_gen[-1] == pytest.approx(t_ref[-1])

    for label, ref_trace in reference["signals"].items():
        assert label in generated.files, "missing signal {!r} (have {})".format(
            label, generated.files
        )
        gen_trace = np.asarray(generated[label], dtype=float).ravel()
        ref_trace = np.asarray(ref_trace, dtype=float).ravel()
        if len(gen_trace) != len(ref_trace):
            # Align on the reference grid before comparing (RK45 output grids
            # agree in practice; this keeps the check honest if they ever don't).
            gen_trace = np.interp(t_ref, t_gen[: len(gen_trace)], gen_trace)
        np.testing.assert_allclose(gen_trace, ref_trace, rtol=rtol, atol=atol)


@pytest.mark.unit
@pytest.mark.slow
class TestMatchesHeadlessRun:
    """The exported script must reproduce the app's own compiled solver."""

    def _export(self, diagram_path, tmp_path):
        from diablos.core import cli

        script = str(tmp_path / "model.py")
        cli.export_python(diagram_path, out_path=script)
        return script

    def test_tank_feedback_example(self, qapp, tmp_path):
        # Closed loop: Step -> Sum -> Gain -> TranFn -> Scope (+ feedback).
        diagram = os.path.join(EXAMPLES, "c01_tank_feedback.diablos")
        script = self._export(diagram, tmp_path)
        data = _run_generated(script, str(tmp_path / "gen.npz"), ["--no-plot"])
        _assert_matches(data, _reference_signals(diagram))

    def test_first_order_step_response_example(self, qapp, tmp_path):
        # Step -> TranFn 1/(s+1) -> Integrator, both traces on one Scope.
        diagram = os.path.join(EXAMPLES, "c02_vehicle_single_agent.diablos")
        script = self._export(diagram, tmp_path)
        data = _run_generated(script, str(tmp_path / "gen.npz"), ["--no-plot"])
        _assert_matches(data, _reference_signals(diagram))

    def test_pid_tank_loop(self, qapp, tmp_path):
        diagram = str(tmp_path / "pid_tank.diablos")
        with open(diagram, "w") as fp:
            json.dump(_pid_tank_diagram(), fp)
        script = self._export(diagram, tmp_path)
        data = _run_generated(script, str(tmp_path / "gen.npz"), ["--no-plot"])
        reference = _reference_signals(diagram)
        _assert_matches(data, reference)
        # Sanity: the loop actually tracks the unit setpoint.
        assert data["level"][-1] == pytest.approx(1.0, abs=1e-2)

    def test_every_other_emitter(self, qapp, tmp_path):
        # Constant/Sine/Ramp/Product/Abs/Saturation/Mux/Demux/Integrator/SgProd.
        diagram = str(tmp_path / "kitchen_sink.diablos")
        with open(diagram, "w") as fp:
            json.dump(_kitchen_sink_diagram(), fp)
        script = self._export(diagram, tmp_path)
        data = _run_generated(script, str(tmp_path / "gen.npz"), ["--no-plot"])
        _assert_matches(data, _reference_signals(diagram))


@pytest.mark.unit
@pytest.mark.slow
class TestGeneratedScriptCli:
    def _write(self, tmp_path):
        blocks, lines = _first_order_loop()
        source = PythonCodeGenerator(
            blocks, lines, sim_time=2.0, sim_dt=0.01, diagram_name="loop.diablos"
        ).generate()
        script = str(tmp_path / "loop.py")
        with open(script, "w") as fp:
            fp.write(source)
        return script

    def test_env_var_disables_plotting(self, tmp_path):
        # No --no-plot flag: DIABLOS_NO_PLOT=1 must be enough.
        script = self._write(tmp_path)
        data = _run_generated(script, str(tmp_path / "out.npz"), env_extra={"DIABLOS_NO_PLOT": "1"})
        assert set(data.files) == {"t", "ref", "y"}
        assert len(data["t"]) == 201  # 0 .. 2 s at dt = 0.01

    def test_csv_output_and_time_override(self, tmp_path):
        script = self._write(tmp_path)
        out_csv = str(tmp_path / "out.csv")
        env = dict(os.environ, MPLBACKEND="Agg")
        proc = subprocess.run(
            [sys.executable, script, "--no-plot", "--time", "1", "--dt", "0.1", "--out", out_csv],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stderr
        rows = open(out_csv).read().strip().splitlines()
        assert rows[0] == "t,ref,y"
        assert len(rows) - 1 == 11  # header + t = 0.0 .. 1.0 step 0.1


# ---------------------------------------------------------------------------
# Sampled-data blocks (the compiled hybrid path)
# ---------------------------------------------------------------------------


def _rated_loop(method="FWD_EULER", anti_windup="clamping"):
    """Every rated block on one diagram: PID and TranFn at 0.05 s driving a
    continuous plant, and an Integrator, a Derivative and a StateSpace sampling
    it at their own rates."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=3.0, sim_dt=0.01)
    r = b.add_block("Step", 0, 0, name="r", params={"value": 1.0, "delay": 0.33, "type": "up"})
    e = b.add_block("Sum", 0, 0, name="e", params={"sign": "+-"}, in_ports=2)
    pid = b.add_block(
        "PID",
        0,
        0,
        name="pid",
        params={
            "Kp": 2.0,
            "Ki": 1.5,
            "Kd": 0.1,
            "N": 20.0,
            "u_min": -1.5,
            "u_max": 1.5,
            "anti_windup": anti_windup,
            "sampling_time": 0.05,
        },
        in_ports=2,
    )
    g = b.add_block(
        "TranFn",
        0,
        0,
        name="g",
        params={"numerator": [1.0], "denominator": [1.0, 1.0], "sampling_time": 0.05},
    )
    plant = b.add_block(
        "TranFn", 0, 0, name="plant", params={"numerator": [2.0], "denominator": [1.0, 3.0, 2.0]}
    )
    i = b.add_block(
        "Integrator",
        0,
        0,
        name="i",
        params={"init_conds": 0.5, "method": method, "sampling_time": 0.1},
    )
    dv = b.add_block("Deriv", 0, 0, name="dv", params={"sampling_time": 0.1})
    ss = b.add_block(
        "StateSpace",
        0,
        0,
        name="ss",
        params={
            "A": [[-1.0, 0.5], [0.0, -2.0]],
            "B": [[1.0], [1.0]],
            "C": [[1.0, 1.0]],
            "D": [[0.2]],
            "sampling_time": 0.02,
        },
    )
    sc = b.add_block(
        "Scope",
        0,
        0,
        name="sc",
        params={"labels": "y, u, gi, iv, dv, ss"},
        in_ports=6,
        out_ports=0,
    )
    b.connect(r, 0, e, 0)
    b.connect(plant, 0, e, 1)
    b.connect(r, 0, pid, 0)
    b.connect(plant, 0, pid, 1)
    b.connect(pid, 0, g, 0)
    b.connect(g, 0, plant, 0)
    b.connect(plant, 0, i, 0)
    b.connect(plant, 0, dv, 0)
    b.connect(e, 0, ss, 0)
    for k, src in enumerate([plant, pid, g, i, dv, ss]):
        b.connect(src, 0, sc, k)
    return b


def _export_and_reference(builder, tmp_path, solver=None, edit=None):
    """Export ``builder``'s diagram, run the script, run the compiled path."""
    from diablos.core import cli

    path = str(tmp_path / "sampled.diablos")
    builder.save(path)
    if solver is not None or edit is not None:
        with open(path) as fp:
            data = json.load(fp)
        if solver is not None:
            data["sim_data"]["solver_method"] = solver
        if edit is not None:
            edit(data)
        with open(path, "w") as fp:
            json.dump(data, fp)
    script = str(tmp_path / "sampled.py")
    cli.export_python(path, out_path=script)
    generated = _run_generated(script, str(tmp_path / "gen.npz"), ["--no-plot"])
    return generated, _reference_signals(path)


def _max_diff(generated, reference):
    assert set(reference["signals"]) <= set(generated.files)
    return max(
        float(np.max(np.abs(np.ravel(generated[k]) - np.ravel(v))))
        for k, v in reference["signals"].items()
    )


@pytest.mark.unit
@pytest.mark.slow
class TestSampledExport:
    """The exported script reproduces the compiled hybrid path: integration
    stops at every sample instant, the sampled blocks update feeders-first, and
    their outputs hold in between."""

    @pytest.mark.parametrize("discrete", ["tf", "ss"])
    @pytest.mark.parametrize("sim_dt", [0.1, 0.05])
    def test_staircase(self, qapp, tmp_path, sim_dt, discrete):
        from tests.regression.test_hybrid_compiled_path import _DSS, _DTF, _staircase

        builder = _staircase(sim_dt=sim_dt, discrete=_DTF if discrete == "tf" else _DSS)
        generated, reference = _export_and_reference(builder, tmp_path)
        t = np.ravel(generated["t"])
        y = np.ravel(generated["y"])
        for k, expected in enumerate([0.0, 0.0, 0.2, 0.5, 0.85, 1.225]):
            i = int(np.argmin(np.abs(t - 0.2 * k)))
            assert y[i] == pytest.approx(expected, abs=1e-12), (k, t[i])
        assert _max_diff(generated, reference) <= 1e-12

    def test_s1a_benchmark_diagram(self, qapp, tmp_path):
        """examples/discrete_pi_zoh.diablos with the step off the sample grid,
        as scripts/benchmarks/pathsim/s1_sampled_data.py runs it."""

        class _S1a:
            def save(self, path):
                with open(os.path.join(EXAMPLES, "discrete_pi_zoh.diablos")) as fp:
                    data = json.load(fp)
                for blk in data["blocks_data"]:
                    if blk.get("block_fn") == "Step":
                        blk["params"]["delay"] = 0.93
                with open(path, "w") as fp:
                    json.dump(data, fp)

        generated, reference = _export_and_reference(_S1a(), tmp_path)
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize("solver", ["RK45", "RK4", "Euler"])
    def test_sampled_loop(self, qapp, tmp_path, solver):
        from tests.regression.test_hybrid_compiled_path import _sampled_loop

        generated, reference = _export_and_reference(_sampled_loop(), tmp_path, solver=solver)
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize(
        "method, anti_windup",
        [
            ("FWD_EULER", "clamping"),
            ("BWD_EULER", "none"),
            ("TUSTIN", "back_calculation"),
            ("SOLVE_IVP", "clamping"),
        ],
    )
    def test_rated_blocks(self, qapp, tmp_path, method, anti_windup):
        generated, reference = _export_and_reference(_rated_loop(method, anti_windup), tmp_path)
        assert _max_diff(generated, reference) <= 1e-9
        # The PID saturates, so the anti-windup branch is exercised.
        assert np.max(np.abs(np.ravel(generated["u"]))) == pytest.approx(1.5)


def _wire(blocks, wires, sim_time, sim_dt=0.01):
    """DiagramBuilder from ``(name, fn, params[, ins, outs])`` and ``(src, dst, port)``."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=sim_time, sim_dt=sim_dt)
    made = {}
    for name, fn, params, *ports in blocks:
        kwargs = dict(zip(("in_ports", "out_ports"), ports))
        made[name] = b.add_block(fn, 0, 0, name=name, params=params, **kwargs)
    for src, dst, port in wires:
        b.connect(made[src], 0, made[dst], port)
    return b


def _rk4_stage_sequence(n, ts, x0, feed):
    """Held outputs of a sampled RK4 Integrator at instants ``0 .. n - 1``.

    Written from the scheme, not from the block: samples come in groups of
    four, ``feed(k, held)`` is the input read at instant ``k``, and the holder
    shows ``x``, ``x + K1/2``, ``x + K2/2``, ``x + K3`` over the group.
    """
    held, x, stages = [], np.asarray(x0, dtype=float), []
    for k in range(n):
        weight = (0.0, 0.5, 0.5, 1.0)[k % 4]
        held.append(x + weight * stages[-1] if stages else x)
        stages.append(ts * np.asarray(feed(k, held[-1]), dtype=float))
        if len(stages) == 4:
            x = x + (stages[0] + 2 * stages[1] + 2 * stages[2] + stages[3]) / 6
            stages = []
    return np.array(held)


@pytest.mark.unit
@pytest.mark.slow
class TestSampledRk4Integrator:
    """One Runge-Kutta stage per sample instant, as the app runs the block."""

    TS = 0.1

    def _at_instants(self, generated, label):
        t = np.ravel(generated["t"])
        k = np.arange(int(round(t[-1] / self.TS)) + 1)
        return np.ravel(generated[label])[np.searchsorted(t, k * self.TS - 1e-9)]

    @pytest.mark.parametrize("method", ["RK4", "RK45"])  # RK45: the legacy spelling
    def test_open_loop_matches_the_stage_recursion(self, qapp, tmp_path, method):
        b = _wire(
            [
                ("u", "Sine", {"amplitude": 1.0, "omega": 3.0, "init_angle": 0.4}),
                (
                    "i",
                    "Integrator",
                    {"init_conds": 0.5, "method": method, "sampling_time": self.TS},
                ),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [("u", "i", 0), ("i", "sc", 0)],
            sim_time=3.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        y = self._at_instants(generated, "y")
        exact = _rk4_stage_sequence(
            y.size, self.TS, 0.5, lambda k, _: np.sin(3.0 * k * self.TS + 0.4)
        )
        # Difference equations only: nothing but rounding separates them.
        assert np.max(np.abs(y - exact)) <= 1e-12
        assert _max_diff(generated, reference) <= 1e-12

    @pytest.mark.parametrize("solver", ["RK45", "RK4"])
    def test_loop_through_a_continuous_plant(self, qapp, tmp_path, solver):
        """v = I[r - p], p' = -p + v, propagated exactly over each held v."""
        b = _wire(
            [
                ("r", "Constant", {"value": 1.0}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                (
                    "i",
                    "Integrator",
                    {"init_conds": 0.0, "method": "RK4", "sampling_time": self.TS},
                ),
                ("p", "TranFn", {"numerator": [1.0], "denominator": [1.0, 1.0]}),
                ("sc", "Scope", {"labels": "v, p"}, 2, 0),
            ],
            [
                ("r", "e", 0),
                ("p", "e", 1),
                ("e", "i", 0),
                ("i", "p", 0),
                ("i", "sc", 0),
                ("p", "sc", 1),
            ],
            sim_time=8.0,
        )
        generated, reference = _export_and_reference(b, tmp_path, solver=solver)
        plant = [0.0]

        def feed(k, held):
            decay = np.exp(-self.TS)
            plant.append(decay * plant[-1] + (1.0 - decay) * float(held))
            return 1.0 - plant[-2]

        v = self._at_instants(generated, "v")
        exact = _rk4_stage_sequence(v.size, self.TS, 0.0, feed)
        # rtol 1e-9 for RK45; dt^4 / 120 = 8e-11 per time constant for RK4.
        assert np.max(np.abs(v - exact)) <= 1e-8
        assert np.max(np.abs(self._at_instants(generated, "p") - plant[:-1])) <= 1e-8
        assert _max_diff(generated, reference) <= 1e-9

    def test_vector_input_expands_a_scalar_initial_condition(self, qapp, tmp_path):
        b = _wire(
            [
                ("u", "Constant", {"value": [1.0, -2.0]}),
                (
                    "i",
                    "Integrator",
                    {"init_conds": 0.5, "method": "RK4", "sampling_time": self.TS},
                ),
                ("g", "Gain", {"gain": 1.0}),
                ("sc", "Scope", {"labels": "a, b"}, 1, 0),
            ],
            [("u", "i", 0), ("i", "g", 0), ("g", "sc", 0)],
            sim_time=0.4,
            sim_dt=0.1,
        )
        path = str(tmp_path / "vector.diablos")
        b.save(path)
        from diablos.core import cli

        dsim, _ = cli.load_diagram(path)
        namespace = {"__name__": "exported"}
        source = PythonCodeGenerator(dsim.blocks_list, dsim.line_list, sim_time=0.4, sim_dt=0.1)
        exec(source.generate(), namespace)
        namespace["simulate"]()
        held = [list(h.values())[0] for _, h in namespace["HELD_HISTORY"]]
        exact = _rk4_stage_sequence(5, self.TS, [0.5, 0.5], lambda k, _: [1.0, -2.0])
        for k in range(1, 5):
            np.testing.assert_allclose(held[k], exact[k], atol=1e-14)

    def test_a_scope_on_a_vector_with_a_scalar_initial_condition(self, qapp, tmp_path):
        """The first held value has width 1, the later ones 2: like the app, the
        Scope keeps its first width, over all its ports."""
        b = _wire(
            [
                ("u", "Constant", {"value": [1.0, -2.0]}),
                ("k", "Constant", {"value": 7.0}),
                (
                    "i",
                    "Integrator",
                    {"init_conds": 0.1, "method": "RK4", "sampling_time": self.TS},
                ),
                ("one", "Scope", {"labels": "a"}, 1, 0),
                ("two", "Scope", {"labels": "b, c"}, 2, 0),
            ],
            [("u", "i", 0), ("i", "one", 0), ("i", "two", 0), ("k", "two", 1)],
            sim_time=1.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        assert set(generated.files) == {"t"} | set(reference["signals"])
        exact = _rk4_stage_sequence(11, self.TS, 0.1, lambda k, _: 1.0)
        np.testing.assert_allclose(self._at_instants(generated, "a"), exact, atol=1e-14)
        assert _max_diff(generated, reference) <= 1e-14

    def test_a_run_ending_off_the_output_grid(self, qapp, tmp_path):
        """No output point is left after the last sample instant."""
        b = _wire(
            [
                ("u", "Constant", {"value": 1.0}),
                (
                    "i",
                    "Integrator",
                    {"init_conds": 0.0, "method": "RK4", "sampling_time": 0.25},
                ),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("sc", "Scope", {"labels": "x"}, 1, 0),
            ],
            [("u", "i", 0), ("i", "x", 0), ("x", "sc", 0)],
            sim_time=1.05,
            sim_dt=0.1,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        held = _rk4_stage_sequence(5, 0.25, 0.0, lambda k, _: 1.0)
        assert np.ravel(generated["x"])[-1] == pytest.approx(0.25 * held[:4].sum(), abs=1e-9)
        assert _max_diff(generated, reference) <= 1e-12

    def test_the_quarter_rate_is_reported(self):
        """Four samples per Ts of integration: right for the app, worth a warning."""
        blocks = [
            FakeBlock("const0", "Constant", {"value": 1.0}, 0, 1),
            FakeBlock(
                "int1", "Integrator", {"init_conds": 0.0, "method": "RK4", "sampling_time": 0.1}
            ),
        ]
        generator = PythonCodeGenerator(blocks, [FakeLine("const0", 0, "int1", 0)])
        generator.generate()
        assert len(generator.warnings) == 1
        assert "int1" in generator.warnings[0] and "every four samples" in generator.warnings[0]


@pytest.mark.unit
@pytest.mark.slow
class TestSampledLoops:
    """Loops of sampled blocks with no continuous state in between. A strictly
    proper block's output at an instant depends on its state only, so it is
    latched before any block updates, in the app and in the script."""

    @staticmethod
    def _self_loop(fn, params, gain=-3.0):
        return _wire(
            [
                ("i", fn, dict(params, sampling_time=0.1)),
                ("g", "Gain", {"gain": gain}),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [("i", "g", 0), ("g", "i", 0), ("i", "sc", 0)],
            sim_time=1.0,
        )

    @staticmethod
    def _warnings(tmp_path):
        from diablos.core import cli

        dsim, _ = cli.load_diagram(str(tmp_path / "sampled.diablos"))
        generator = PythonCodeGenerator(dsim.blocks_list, dsim.line_list)
        generator.generate()
        return generator.warnings

    @pytest.mark.parametrize(
        "fn, params, exact",
        [
            # y[k+1] = y[k] - 0.3 y[k]
            ("Integrator", {"init_conds": 1.0, "method": "FWD_EULER"}, 0.7 ** np.arange(11)),
            (
                "Integrator",
                {"init_conds": 1.0, "method": "RK4"},
                _rk4_stage_sequence(11, 0.1, 1.0, lambda k, held: -3.0 * held),
            ),
            # x[k+1] = 0.5 x[k] - 3 x[k]
            (
                "DiscreteStateSpace",
                {"A": [[0.5]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "init_conds": [1.0]},
                (-2.5) ** np.arange(11),
            ),
        ],
    )
    def test_a_strictly_proper_block_round_a_gain(self, qapp, tmp_path, fn, params, exact):
        generated, reference = _export_and_reference(self._self_loop(fn, params), tmp_path)
        np.testing.assert_allclose(np.ravel(generated["y"])[::10], exact, rtol=1e-12)
        assert _max_diff(generated, reference) <= 1e-9
        assert not any("feeds itself" in w for w in self._warnings(tmp_path))

    def test_a_hold_round_a_gain_exports_with_a_warning(self, qapp, tmp_path):
        """It has no delay, so the script and the app read its previous sample."""
        generated, reference = _export_and_reference(self._self_loop("ZeroOrderHold", {}), tmp_path)
        assert _max_diff(generated, reference) <= 1e-12
        (warning,) = self._warnings(tmp_path)
        assert "feeds itself" in warning

    @pytest.mark.parametrize("n_vector", [1, 2])
    def test_controller_and_hold_in_a_digital_loop(self, qapp, tmp_path, n_vector):
        """G(z) = 1/(z - 0.5) behind a ZOH with unit feedback: y[k+1] = 1 - 0.5 y[k]."""
        eye = np.eye(n_vector)
        system = {
            "A": (0.5 * eye).tolist(),
            "B": eye.tolist(),
            "C": eye.tolist(),
            "D": (0.0 * eye).tolist(),
            "sampling_time": 0.1,
        }
        b = _wire(
            [
                ("r", "Constant", {"value": 1.0 if n_vector == 1 else [1.0] * n_vector}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("g", "DiscreteStateSpace", system),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [("r", "e", 0), ("g", "e", 1), ("e", "z", 0), ("z", "g", 0), ("g", "sc", 0)],
            sim_time=1.0,
            sim_dt=0.1,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        exact = [0.0]
        for _ in range(10):
            exact.append(1.0 - 0.5 * exact[-1])
        signals = [np.ravel(generated[key]) for key in generated.files if key != "t"]
        assert len(signals) == n_vector
        for y in signals:
            np.testing.assert_allclose(y, exact, rtol=0, atol=1e-12)
        assert _max_diff(generated, reference) <= 1e-12

    @pytest.mark.parametrize("kind", ["down", "constant"])
    def test_step_types(self, qapp, tmp_path, kind):
        blocks = [
            ("u", "Step", {"value": 2.0, "delay": 0.35, "type": kind}),
            ("x", "Integrator", {"init_conds": 0.0}),
            ("sc", "Scope", {"labels": "y"}, 1, 0),
        ]
        b = _wire(blocks, [("u", "x", 0), ("x", "sc", 0)], sim_time=1.0, sim_dt=0.1)
        generated, app = _export_and_reference(b, tmp_path)
        t = np.ravel(generated["t"])
        exact = 2.0 * (np.minimum(t, 0.35) if kind == "down" else t)
        np.testing.assert_allclose(np.ravel(generated["y"]), exact, atol=1e-6)
        assert _max_diff(generated, app) <= 1e-6

    def test_a_pulse_is_refused(self, qapp, tmp_path):
        blocks = [
            ("u", "Step", {"value": 1.0, "delay": 0.3, "type": "pulse"}),
            ("x", "Integrator", {"init_conds": 0.0}),
            ("sc", "Scope", {"labels": "y"}, 1, 0),
        ]
        b = _wire(blocks, [("u", "x", 0), ("x", "sc", 0)], sim_time=1.0, sim_dt=0.1)
        with pytest.raises(Exception, match="repeating pulse"):
            _export_and_reference(b, tmp_path)

    @pytest.mark.parametrize("reference", [1.0, [1.0, 0.5]], ids=["off-grid end", "vector"])
    def test_a_sampled_integrator_behind_a_hold(self, qapp, tmp_path, reference):
        """i[k+1] = i[k] + 0.1 (r - i[k]), also with a scalar initial value for a
        vector, and with a last sample instant after the last output point."""
        off_grid = np.ndim(reference) == 0
        blocks = [
            ("r", "Constant", {"value": reference}),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
            ("i", "Integrator", {"init_conds": 0.0, "method": "FWD_EULER", "sampling_time": 0.1}),
            ("sc", "Scope", {"labels": "y"}, 1, 0),
        ]
        wires = [("r", "e", 0), ("i", "e", 1), ("e", "z", 0), ("z", "i", 0), ("i", "sc", 0)]
        if off_grid:
            blocks.append(("x", "Integrator", {"init_conds": 0.0}))
            blocks.append(("sx", "Scope", {"labels": "x"}, 1, 0))
            wires += [("i", "x", 0), ("x", "sx", 0)]
        b = _wire(blocks, wires, sim_time=1.05 if off_grid else 1.0, sim_dt=0.1)
        generated, app = _export_and_reference(b, tmp_path)
        assert _max_diff(generated, app) <= 1e-9
        # The app shows the first channel only, see tasks/todo.md.
        y = np.ravel(generated["y"])
        np.testing.assert_allclose(y, 1.0 - 0.9 ** np.arange(y.size), atol=1e-12)

    def test_holds_that_feed_each_other_are_refused(self, qapp, tmp_path):
        from diablos.core import cli

        b = _wire(
            [
                ("r", "Constant", {"value": 1.0}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("z1", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("z2", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [("r", "e", 0), ("z2", "e", 1), ("e", "z1", 0), ("z1", "z2", 0), ("z2", "sc", 0)],
            sim_time=1.0,
        )
        path = str(tmp_path / "cycle.diablos")
        b.save(path)
        with pytest.raises(CodegenError, match="no defined update order"):
            cli.export_python(path, out_path=str(tmp_path / "cycle.py"))

    def test_other_scripts_do_not_get_the_extra_pass(self, qapp, tmp_path):
        from diablos.core import cli

        path = str(tmp_path / "rated.diablos")
        _rated_loop().save(path)
        script = tmp_path / "rated.py"
        cli.export_python(path, out_path=str(script))
        assert "PUBLISHED" not in script.read_text(encoding="utf-8")


def _held_input_exact(t):
    """ZOH(0.2) of a unit ramp, delayed 0.2, integrated: u = 0.2 (k - 1) on
    [0.2 k, 0.2 (k + 1)), 0 before 0.4."""
    k = np.floor(t / 0.2 + 1e-9)
    u = np.maximum(0.2 * (k - 1), 0.0)
    return 0.04 * np.maximum(k - 2, 0) * np.maximum(k - 1, 0) / 2 + (t - 0.2 * k) * u


def _delay_cases():
    from tests.regression.test_compiled_transport_delay import _dde, _dde_exact, _delayed_source

    ramp = [
        ("r", "Ramp", {"slope": 1.0, "delay": 0.0}),
        ("z", "ZeroOrderHold", {"sampling_time": 0.2}),
        ("d", "TransportDelay", {"delay_time": 0.2, "initial_value": 0.0}),
        ("x", "Integrator", {"init_conds": 0.0}),
        ("sc", "Scope", {"labels": "x"}, 1, 0),
    ]
    step = [
        ("s", "Step", {"value": 2.0, "delay": 0.5, "type": "up"}),
        ("d", "TransportDelay", {"delay_time": 0.3, "initial_value": 0.0}),
        ("x", "Integrator", {"init_conds": 0.0}),
        ("sc", "Scope", {"labels": "x, d"}, 2, 0),
    ]
    two = [
        ("s", "Sine", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.0}),
        ("d1", "TransportDelay", {"delay_time": 0.25, "initial_value": 0.0}),
        ("d2", "TransportDelay", {"delay_time": 0.4, "initial_value": 0.0}),
        ("x", "Integrator", {"init_conds": 1.0}),
        ("sc", "Scope", {"labels": "x, d2"}, 2, 0),
    ]
    return {
        # x' = -x(t - 1), a polynomial on every [k, k + 1].
        "dde": lambda: (_dde(), {"x": _dde_exact}),
        # No continuous state at all.
        "sine": lambda: (
            _delayed_source("Sine", {"amplitude": 1.0, "omega": 3.0, "init_angle": 0.0}),
            {"y": lambda t: np.where(t > 0.3 + 1e-9, np.sin(3.0 * (t - 0.3)), 0.5)},
        ),
        # Sample instants and k*tau coincide; segments exactly tau long.
        "held": lambda: (
            _wire(ramp, [("r", "z", 0), ("z", "d", 0), ("d", "x", 0), ("x", "sc", 0)], 2.0),
            {"x": _held_input_exact},
        ),
        # A source edge inside a tau segment.
        "step": lambda: (
            _wire(step, [("s", "d", 0), ("d", "x", 0), ("x", "sc", 0), ("d", "sc", 1)], 2.0),
            {"x": lambda t: 2.0 * np.maximum(t - 0.8, 0.0)},
        ),
        # Two delays on one history, one feeding an integrator.
        "two": lambda: (
            _wire(
                two,
                [("s", "d1", 0), ("s", "d2", 0), ("d1", "x", 0), ("x", "sc", 0), ("d2", "sc", 1)],
                3.0,
            ),
            {
                "x": lambda t: 1.0 + 0.5 * (1.0 - np.cos(2.0 * np.maximum(t - 0.25, 0.0))),
                "d2": lambda t: np.sin(2.0 * np.maximum(t - 0.4, 0.0)),
            },
        ),
    }


@pytest.mark.unit
@pytest.mark.slow
class TestDelayExport:
    """A constant TransportDelay runs by the method of steps, as compiled."""

    @pytest.mark.parametrize("solver", ["RK45", "LSODA"])
    @pytest.mark.parametrize("case", ["dde", "sine", "held", "step", "two"])
    def test_matches_analytical_and_app(self, qapp, tmp_path, case, solver):
        builder, exact = _delay_cases()[case]()
        generated, reference = _export_and_reference(builder, tmp_path, solver=solver)
        t = np.ravel(generated["t"])
        # rtol 1e-9 accumulated over at most ~10 segments and 5 s.
        for label, fn in exact.items():
            np.testing.assert_allclose(np.ravel(generated[label]), fn(t), atol=1e-7, err_msg=label)
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize(
        "corner", [("Abs", {}), ("Saturation", {"min": 0.0, "max": 10.0})], ids=["abs", "sat"]
    )
    def test_a_signal_that_decays_to_a_corner(self, qapp, tmp_path, corner):
        """exp(-50 t) ends far below 1e-162, where the product of two samples
        underflows to 0. That is not a crossing."""
        lag = {"A": [[-50.0]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "init_conds": [1.0]}
        b = _wire(
            [
                ("u", "Constant", {"value": 0.0}),
                ("p", "StateSpace", lag),
                ("c", *corner),
                ("d", "TransportDelay", {"delay_time": 0.5, "initial_value": 0.0}),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("sc", "Scope", {"labels": "x"}, 1, 0),
            ],
            [("u", "p", 0), ("p", "c", 0), ("c", "d", 0), ("d", "x", 0), ("x", "sc", 0)],
            sim_time=10.0,
        )
        generated, _reference = _export_and_reference(b, tmp_path)
        t = np.ravel(generated["t"])
        exact = np.where(t > 0.5, (1.0 - np.exp(-50.0 * (t - 0.5))) / 50.0, 0.0)
        np.testing.assert_allclose(np.ravel(generated["x"]), exact, atol=1e-6)

    def test_simulate_can_be_called_again(self, qapp, tmp_path):
        """The delay history of the first call must not reach the second."""
        import runpy

        from diablos.core import cli

        path, script = str(tmp_path / "again.diablos"), str(tmp_path / "again.py")
        _delay_cases()["dde"]()[0].save(path)
        cli.export_python(path, out_path=script)
        simulate = runpy.run_path(script)["simulate"]
        first, second = simulate(), simulate()
        for a, b in zip(first, second):
            if isinstance(a, dict):
                assert set(a) == set(b)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
            else:
                np.testing.assert_array_equal(a, b)

    def test_an_incomplete_jump_check_is_reported(self, qapp, tmp_path, monkeypatch):
        from diablos.core import cli
        from diablos.core.export import python_codegen

        path = str(tmp_path / "held.diablos")
        _delay_cases()["held"]()[0].save(path)
        dsim, _ = cli.load_diagram(path)
        for limit, reported in ((20000, False), (2, True)):
            monkeypatch.setattr(python_codegen, "_MAX_JUMPS", limit)
            generator = PythonCodeGenerator(dsim.blocks_list, dsim.line_list)
            generator.generate()
            assert any("stopped after 2 jumps" in w for w in generator.warnings) is reported

    def test_networked_loop_matches_exact_propagation(self, qapp, tmp_path):
        """Sampled P control (Ts = 0.1) of 1/s through a 0.15 s actuator delay.

        The delayed staircase switches halfway through each period, so
        x[k+1] = x[k] + 0.05 u[k-2] + 0.05 u[k-1] exactly, u[k] = 3 (1 - x[k]).
        """
        b = _wire(
            [
                ("r", "Constant", {"value": 1.0}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("k", "Gain", {"gain": 3.0}),
                ("z", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("d", "TransportDelay", {"delay_time": 0.15, "initial_value": 0.0}),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("sc", "Scope", {"labels": "x"}, 1, 0),
            ],
            [
                ("r", "e", 0),
                ("x", "e", 1),
                ("e", "k", 0),
                ("k", "z", 0),
                ("z", "d", 0),
                ("d", "x", 0),
                ("x", "sc", 0),
            ],
            sim_time=4.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        x, u = [0.0], [0.0, 0.0]  # u[-2], u[-1]: the delay's initial value
        for k in range(40):
            u.append(3.0 * (1.0 - x[k]))
            x.append(x[k] + 0.05 * u[k] + 0.05 * u[k + 1])
        # The delayed jumps fall inside solver segments, where the step-size control
        # leaves errors of 1e-7 at rtol 1e-9 (they shrink with rtol), not 1e-9.
        np.testing.assert_allclose(np.ravel(generated["x"])[::10], x, rtol=0, atol=1e-6)
        assert _max_diff(generated, reference) <= 1e-9

    def test_a_delay_separates_sampled_blocks_in_a_loop(self, qapp, tmp_path):
        """z1[k] = 1 - 0.5 z2[k], z2[k] = z1(t_k - 0.15) = z1[k-2]: the delay
        carries no same-instant dependency, so this loop has an update order."""
        b = _wire(
            [
                ("r", "Constant", {"value": 1.0}),
                ("g", "Gain", {"gain": 0.5}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("z1", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("d", "TransportDelay", {"delay_time": 0.15, "initial_value": 0.0}),
                ("z2", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("sc", "Scope", {"labels": "z1"}, 1, 0),
            ],
            [
                ("r", "e", 0),
                ("g", "e", 1),
                ("e", "z1", 0),
                ("z1", "d", 0),
                ("d", "z2", 0),
                ("z2", "g", 0),
                ("z1", "sc", 0),
            ],
            sim_time=2.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        z = [1.0, 1.0]
        for _ in range(19):
            z.append(1.0 - 0.5 * z[-2])
        np.testing.assert_allclose(np.ravel(generated["z1"])[::10], z, atol=1e-12)
        assert _max_diff(generated, reference) <= 1e-12

    def test_saturated_delayed_feedback_matches_the_app(self, qapp, tmp_path):
        """x' = sat(4 (1 - x(t - 0.25))): the app locates the clip crossings, the
        script only caps its step at dt, so they agree to solver tolerance.
        Until t = 1 the input is clipped at 1 and x = t."""
        b = _wire(
            [
                ("r", "Constant", {"value": 1.0}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("k", "Gain", {"gain": 4.0}),
                ("sat", "Saturation", {"min": -1.0, "max": 1.0}),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("d", "TransportDelay", {"delay_time": 0.25, "initial_value": 0.0}),
                ("sc", "Scope", {"labels": "x"}, 1, 0),
            ],
            [
                ("r", "e", 0),
                ("d", "e", 1),
                ("e", "k", 0),
                ("k", "sat", 0),
                ("sat", "x", 0),
                ("x", "d", 0),
                ("x", "sc", 0),
            ],
            sim_time=5.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        t, x = np.ravel(generated["t"]), np.ravel(generated["x"])
        # 4 (1 - x(t - 0.25)) = 5 - 4 t reaches the clip level 1 at t = 1; then
        # x = 1 + s - 2 s^2 with s = t - 1, until the delayed input leaves the ramp.
        s = np.clip(t - 1.0, 0.0, None)
        exact = np.minimum(t, 1.0) + s - 2.0 * s**2
        np.testing.assert_allclose(x[t <= 1.25], exact[t <= 1.25], atol=1e-7)
        assert _max_diff(generated, reference) <= 1e-7

    @staticmethod
    def _through_a_delay(source, tau, sim_time, sim_dt, shaper=None):
        """source -> [shaper ->] TransportDelay -> Integrator, both in a Scope."""
        blocks = [("s",) + source, ("d", "TransportDelay", {"delay_time": tau})]
        wires = [("s", "d", 0)]
        if shaper is not None:
            blocks.append(("n",) + shaper)
            wires = [("s", "n", 0), ("n", "d", 0)]
        blocks += [
            ("x", "Integrator", {"init_conds": 0.0}),
            ("sc", "Scope", {"labels": "x, d"}, 2, 0),
        ]
        wires += [("d", "x", 0), ("x", "sc", 0), ("d", "sc", 1)]
        return _wire(blocks, wires, sim_time, sim_dt)

    @pytest.mark.parametrize("solver", ["RK45", "LSODA"])
    @pytest.mark.parametrize(
        "sim_time, sim_dt, tau",
        [(1.05, 0.1, 0.5), (1.05, 0.1, 0.35), (1.0, 0.3, 0.45), (1.0, 0.07, 0.49)],
    )
    def test_a_run_ending_off_the_output_grid(self, qapp, tmp_path, solver, sim_time, sim_dt, tau):
        """The last k*tau can fall after the last output point (1.05 with tau
        0.35 leaves a remainder of rounding size only)."""
        sine = ("Sine", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.0})
        b = self._through_a_delay(sine, tau, sim_time, sim_dt)
        generated, reference = _export_and_reference(b, tmp_path, solver=solver)
        q = np.maximum(np.ravel(generated["t"]) - tau, 0.0)
        # Spline of sin(2 t) on nodes up to 0.1 apart: 5/384 h^4 16 = 2e-5.
        np.testing.assert_allclose(np.ravel(generated["d"]), np.sin(2 * q), atol=2e-5)
        np.testing.assert_allclose(np.ravel(generated["x"]), np.sin(q) ** 2, atol=1e-6)
        assert _max_diff(generated, reference) <= 1e-9

    def test_the_time_option_accepts_an_end_off_the_grid(self, qapp, tmp_path):
        from diablos.core import cli

        sine = ("Sine", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.0})
        path, script = str(tmp_path / "d.diablos"), str(tmp_path / "d.py")
        self._through_a_delay(sine, 0.5, 2.0, 0.01).save(path)
        cli.export_python(path, out_path=script)
        out = _run_generated(script, str(tmp_path / "o.npz"), ["--no-plot", "--time", "2.005"])
        assert np.ravel(out["t"])[-1] == pytest.approx(2.0)
        assert np.ravel(out["x"])[-1] == pytest.approx(np.sin(1.5) ** 2, abs=1e-7)

    @pytest.mark.parametrize("sim_dt", [0.01, 0.05])
    @pytest.mark.parametrize("shaper", ["Saturation", "Abs"])
    def test_a_corner_in_the_delayed_input(self, qapp, tmp_path, shaper, sim_dt):
        """The recorded spline must not run across a clip or a zero crossing: that
        leaves 2e-4 to 2e-3 here, whatever RTOL is."""
        params, corner = {
            "Saturation": ({"min": -0.5, "max": 0.5}, lambda u: np.clip(u, -0.5, 0.5)),
            "Abs": ({}, np.abs),
        }[shaper]
        sine = ("Sine", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.0})
        b = self._through_a_delay(sine, 0.3, 3.0, sim_dt, shaper=(shaper, params))
        generated, reference = _export_and_reference(b, tmp_path)
        q = np.maximum(np.ravel(generated["t"]) - 0.3, 0.0)
        # Interpolation error of the smooth pieces at dt = 0.05: up to 2e-8.
        np.testing.assert_allclose(np.ravel(generated["d"]), corner(np.sin(2 * q)), atol=2e-8)
        assert _max_diff(generated, reference) <= 2e-8

    def test_a_corner_exactly_on_a_node(self, qapp, tmp_path):
        """A ramp through the clip level at t = 0.5, a k*dt/3 of the first segment."""
        ramp = ("Ramp", {"slope": 1.0, "delay": 0.0})
        sat = ("Saturation", {"min": -1.0, "max": 0.5})
        b = self._through_a_delay(ramp, 0.75, 2.0, 0.125, shaper=sat)
        generated, reference = _export_and_reference(b, tmp_path)
        q = np.maximum(np.ravel(generated["t"]) - 0.75, 0.0)
        np.testing.assert_allclose(np.ravel(generated["d"]), np.minimum(q, 0.5), atol=1e-12)
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize("sim_dt", [0.01, 0.05])
    def test_a_saturated_actuator_with_dead_time(self, qapp, tmp_path, sim_dt):
        """Step -> PI -> Saturation -> delay -> 1/(s + 1), loop closed."""
        b = _wire(
            [
                ("r", "Step", {"value": 1.0, "delay": 0.1, "type": "up"}),
                ("pi", "PID", {"Kp": 2.0, "Ki": 1.0, "Kd": 0.0, "N": 20.0}, 2, 1),
                ("n", "Saturation", {"min": -1.5, "max": 1.5}),
                ("d", "TransportDelay", {"delay_time": 0.25}),
                ("p", "TranFn", {"numerator": [1.0], "denominator": [1.0, 1.0]}),
                ("sc", "Scope", {"labels": "y, d, u"}, 3, 0),
            ],
            [
                ("r", "pi", 0),
                ("p", "pi", 1),
                ("pi", "n", 0),
                ("n", "d", 0),
                ("d", "p", 0),
                ("p", "sc", 0),
                ("d", "sc", 1),
                ("n", "sc", 2),
            ],
            5.0,
            sim_dt,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        t, y = np.ravel(generated["t"]), np.ravel(generated["y"])
        assert np.max(np.ravel(generated["u"])) == 1.5  # it does clip
        # Clipped at 1.5 from the step on, so y = 1.5 (1 - exp(-(t - 0.35))) at first.
        first = t <= 0.6
        exact = 1.5 * (1.0 - np.exp(-np.maximum(t - 0.35, 0.0)))
        np.testing.assert_allclose(y[first], exact[first], atol=1e-8)
        assert _max_diff(generated, reference) <= 1e-8

    @pytest.mark.parametrize(
        "edge, tau, sim_dt", [(0.45, 0.15, 0.1), (1.05, 0.35, 0.1), (0.9, 0.3, 0.04)]
    )
    def test_a_step_edge_just_above_a_multiple_of_the_delay(
        self, qapp, tmp_path, edge, tau, sim_dt
    ):
        """3 * 0.15 = 0.44999999999999996 < 0.45: the segment after it must start
        on the edge, or its first node records the value before the step."""
        assert 0 < edge - 3 * tau < 1e-15
        step = ("Step", {"value": 1.0, "delay": edge, "type": "up"})
        b = self._through_a_delay(step, tau, 2.0, sim_dt)
        generated, reference = _export_and_reference(b, tmp_path)
        t = np.ravel(generated["t"])
        np.testing.assert_allclose(
            np.ravel(generated["x"]), np.maximum(t - edge - tau, 0.0), atol=1e-9
        )
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize(
        "feeder_ts, edge, sim_dt, final", [(0.4, 0.6, 0.05, 1.28), (0.5, 0.7, 0.01, 1.2)]
    )
    def test_an_unrelated_step_edge_does_not_move_a_sample(
        self, qapp, tmp_path, feeder_ts, edge, sim_dt, final
    ):
        """The edge rounds to just below the instant k*0.1. Sampled at the edge, the
        delay is read just before the feeder's update and z2 is a level low."""
        assert 0 < round(edge / 0.1) * 0.1 - edge < 1e-15
        b = _wire(
            [
                ("r", "Ramp", {"slope": 1.0, "delay": 0.0}),
                ("z1", "ZeroOrderHold", {"sampling_time": feeder_ts}),
                ("d", "TransportDelay", {"delay_time": 0.2}),
                ("z2", "ZeroOrderHold", {"sampling_time": 0.1}),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("s", "Step", {"value": 1.0, "delay": edge, "type": "up"}),
                ("sc", "Scope", {"labels": "x, z2, s"}, 3, 0),
            ],
            [
                ("r", "z1", 0),
                ("z1", "d", 0),
                ("d", "z2", 0),
                ("z2", "x", 0),
                ("x", "sc", 0),
                ("z2", "sc", 1),
                ("s", "sc", 2),
            ],
            2.0,
            sim_dt,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        q = np.floor(np.ravel(generated["t"]) / 0.1 + 1e-9) * 0.1 - 0.2
        exact = np.maximum(np.floor(q / feeder_ts + 1e-9) * feeder_ts, 0.0)
        np.testing.assert_allclose(np.ravel(generated["z2"]), exact, atol=1e-12)
        # The app restarts 1e-11 of the run after the edge: 2e-11 times a jump of 0.5.
        assert np.ravel(generated["x"])[-1] == pytest.approx(final, abs=1e-10)
        assert _max_diff(generated, reference) <= 1e-10

    @staticmethod
    def _two_delays(source, tau1, tau2, sim_time, sim_dt, middle=()):
        chain = [("s",) + source, ("d1", "TransportDelay", {"delay_time": tau1}), *middle]
        chain += [
            ("d2", "TransportDelay", {"delay_time": tau2}),
            ("x", "Integrator", {"init_conds": 0.0}),
            ("sc", "Scope", {"labels": "x"}, 1, 0),
        ]
        names = [block[0] for block in chain]
        return _wire(chain, [(a, b, 0) for a, b in zip(names, names[1:])], sim_time, sim_dt)

    @pytest.mark.parametrize("solver, sim_dt", [("RK45", 0.05), ("LSODA", 0.01)])
    @pytest.mark.parametrize("tau1, tau2", [(0.33, 0.27), (0.1, 0.3)])
    @pytest.mark.parametrize("shaper", ["Saturation", "Abs"])
    def test_a_jump_across_a_corner(self, qapp, tmp_path, solver, sim_dt, tau1, tau2, shaper):
        """The Saturation's (Abs's) own input jumps, inside a segment (0.83) or right
        behind its start (0.6): the splines on either side of the jump must each end
        on their own side's value. One shared value left 1e-6 to 4e-3."""
        params = {"min": -0.5, "max": 0.5} if shaper == "Saturation" else {}
        middle = [("n", shaper, params)]
        if shaper == "Abs":  # a jump from -0.2 to 0.8 crosses zero
            middle.insert(0, ("o", "Sum", {"sign": "+-"}, 2, 1))
        step = ("Step", {"value": 1.0, "delay": 0.5, "type": "up"})
        b = self._two_delays(step, tau1, tau2, 2.0, sim_dt, middle)
        before, after = 0.0, 0.5
        if shaper == "Abs":
            offset = b.add_block("Constant", 0, 0, name="c", params={"value": 0.2})
            b.connect(offset, 0, "o", 1)
            before, after = 0.2, 0.8
        generated, reference = _export_and_reference(b, tmp_path, solver=solver)
        t = np.ravel(generated["t"])
        exact = before * np.maximum(t - tau2, 0.0)
        exact += (after - before) * np.maximum(t - 0.5 - tau1 - tau2, 0.0)
        np.testing.assert_allclose(np.ravel(generated["x"]), exact, atol=1e-9)
        assert _max_diff(generated, reference) <= 1e-9

    @pytest.mark.parametrize("sim_dt", [0.01, 0.05])
    def test_a_jump_onto_the_clip_level(self, qapp, tmp_path, sim_dt):
        """A delayed step of exactly the limit. The fast solver stops with an error
        here (tasks/todo.md), so only the closed form is compared."""
        from diablos.core import cli

        sat = [("n", "Saturation", {"min": -0.5, "max": 0.5})]
        step = ("Step", {"value": 0.5, "delay": 0.5, "type": "up"})
        path, script = str(tmp_path / "d.diablos"), str(tmp_path / "d.py")
        self._two_delays(step, 0.33, 0.27, 2.0, sim_dt, sat).save(path)
        cli.export_python(path, out_path=script)
        out = _run_generated(script, str(tmp_path / "o.npz"), ["--no-plot"])
        exact = 0.5 * np.maximum(np.ravel(out["t"]) - 1.1, 0.0)
        np.testing.assert_allclose(np.ravel(out["x"]), exact, atol=1e-9)

    @pytest.mark.parametrize("solver", ["RK45", "LSODA"])
    @pytest.mark.parametrize("sim_dt", [0.01, 0.05])
    def test_a_saturated_loop_with_a_delay_on_both_sides(self, qapp, tmp_path, solver, sim_dt):
        """Step -> gain 2 -> delay 0.33 -> Saturation -> delay 0.27 -> 1/(s + 1), closed."""
        b = _wire(
            [
                ("r", "Step", {"value": 1.0, "delay": 0.5, "type": "up"}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("k", "Gain", {"gain": 2.0}),
                ("d1", "TransportDelay", {"delay_time": 0.33}),
                ("n", "Saturation", {"min": -1.5, "max": 1.5}),
                ("d2", "TransportDelay", {"delay_time": 0.27}),
                ("p", "TranFn", {"numerator": [1.0], "denominator": [1.0, 1.0]}),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [
                ("r", "e", 0),
                ("p", "e", 1),
                ("e", "k", 0),
                ("k", "d1", 0),
                ("d1", "n", 0),
                ("n", "d2", 0),
                ("d2", "p", 0),
                ("p", "sc", 0),
            ],
            5.0,
            sim_dt,
        )
        generated, reference = _export_and_reference(b, tmp_path, solver=solver)
        t, y = np.ravel(generated["t"]), np.ravel(generated["y"])
        first = t <= 1.55  # still clipped at 1.5
        exact = 1.5 * (1.0 - np.exp(-np.maximum(t - 1.1, 0.0)))
        np.testing.assert_allclose(y[first], exact[first], atol=2e-9)
        # Smooth after that; the two runs stop their solvers at different points.
        assert _max_diff(generated, reference) <= 1e-8

    @staticmethod
    def _warnings(builder, tmp_path):
        from diablos.core import cli

        path = str(tmp_path / "w.diablos")
        builder.save(path)
        dsim, sim = cli.load_diagram(path)
        generator = PythonCodeGenerator(
            dsim.blocks_list, dsim.line_list, sim_time=sim["sim_time"], sim_dt=sim["sim_dt"]
        )
        generator.generate()
        return generator.warnings

    @pytest.mark.parametrize(
        "source, ts1, tau, late",
        [
            ("Ramp", 0.1, 0.1, True),
            ("Ramp", 0.2, 0.1, True),
            ("Ramp", 0.1, 0.15, False),
            ("Ramp", 0.4, 0.2, False),
            ("Step", None, 0.1, True),
            ("Step", None, 0.15, False),
        ],
    )
    def test_a_jump_delayed_onto_a_sample_instant_warns(
        self, qapp, tmp_path, source, ts1, tau, late
    ):
        """The fast solver samples the value from before the jump when t - tau falls
        just below it. The script repeats that; the export must say so."""
        if source == "Ramp":
            blocks = [("s", "Ramp", {"slope": 1.0, "delay": 0.0})]
        else:
            blocks = [("s", "Step", {"value": 1.0, "delay": 0.3, "type": "up"})]
        if ts1 is not None:
            blocks.append(("z1", "ZeroOrderHold", {"sampling_time": ts1}))
        blocks += [
            ("d", "TransportDelay", {"delay_time": tau}),
            ("z2", "ZeroOrderHold", {"sampling_time": 0.1}),
            ("sc", "Scope", {"labels": "z"}, 1, 0),
        ]
        names = [blk[0] for blk in blocks]
        b = _wire(blocks, [(p, q, 0) for p, q in zip(names, names[1:])], 2.0, 0.05)
        generated, reference = _export_and_reference(b, tmp_path)
        q = np.floor(np.ravel(generated["t"]) / 0.1 + 1e-9) * 0.1 - tau
        if ts1 is None:
            exact = (q >= 0.3 - 1e-9).astype(float)
        else:
            exact = np.maximum(np.floor(q / ts1 + 1e-9) * ts1, 0.0)
        assert _max_diff(generated, reference) <= 1e-12
        wrong = np.max(np.abs(np.ravel(reference["signals"]["z"]) - exact)) > 1e-6
        # If this fails because the fast solver was fixed, drop the warning
        # (PythonCodeGenerator._warn_delayed_jumps).
        assert bool(wrong) == late
        found = self._warnings(b, tmp_path)
        assert len(found) == (1 if late else 0)
        assert not late or "one sample period late" in found[0]

    def test_a_jump_through_two_delays_warns(self, qapp, tmp_path):
        """The second delay's spline runs across the first one's jump, in the fast
        solver as in the script."""
        step = ("Step", {"value": 1.0, "delay": 0.6, "type": "up"})
        b = self._two_delays(step, 0.07, 0.1, 2.0, 0.05)
        generated, reference = _export_and_reference(b, tmp_path)
        exact = np.maximum(np.ravel(generated["t"]) - 0.77, 0.0)
        assert np.max(np.abs(np.ravel(reference["signals"]["x"]) - exact)) > 1e-3
        assert _max_diff(generated, reference) <= 1e-9
        found = self._warnings(b, tmp_path)
        assert len(found) == 1 and "smooth curve" in found[0]
        # No jump, or a continuous state in between: nothing to report.
        sine = ("Sine", {"amplitude": 1.0, "omega": 2.0, "init_angle": 0.0})
        assert not self._warnings(self._two_delays(sine, 0.07, 0.1, 2.0, 0.05), tmp_path)
        lag = [("p", "TranFn", {"numerator": [1.0], "denominator": [1.0, 1.0]})]
        assert not self._warnings(self._two_delays(step, 0.07, 0.1, 2.0, 0.05, lag), tmp_path)

    def test_a_long_loop_through_a_short_delay_is_examined_quickly(self, qapp, tmp_path):
        """Every sample recirculates through the delay; the search is bounded."""
        b = _wire(
            [
                ("r", "Ramp", {"slope": 1.0, "delay": 0.0}),
                ("z", "ZeroOrderHold", {"sampling_time": 0.01}),
                ("e", "Sum", {"sign": "++"}, 2, 1),
                ("d", "TransportDelay", {"delay_time": 0.0137}),
                ("g", "Gain", {"gain": 0.5}),
                ("sc", "Scope", {"labels": "y"}, 1, 0),
            ],
            [
                ("r", "z", 0),
                ("z", "e", 0),
                ("g", "e", 1),
                ("e", "d", 0),
                ("d", "g", 0),
                ("d", "sc", 0),
            ],
            200.0,
        )
        assert any("smooth curve" in w for w in self._warnings(b, tmp_path))

    def test_vector_through_a_delay_keeps_the_scope_width(self, qapp, tmp_path):
        """The delay's initial value is a scalar; both Scopes keep that width."""
        b = _wire(
            [
                ("c", "Constant", {"value": [1.0, 2.0]}),
                ("d", "TransportDelay", {"delay_time": 0.3, "initial_value": 0.5}),
                ("sc", "Scope", {"labels": "a, b"}, 1, 0),
            ],
            [("c", "d", 0), ("d", "sc", 0)],
            sim_time=1.0,
        )
        generated, reference = _export_and_reference(b, tmp_path)
        t = np.ravel(generated["t"])
        np.testing.assert_allclose(np.ravel(generated["a"]), np.where(t > 0.3 + 1e-9, 1.0, 0.5))
        assert _max_diff(generated, reference) == 0.0

    def test_only_needs_numpy_and_scipy(self):
        blocks = [
            FakeBlock("sine0", "Sine", {}, 0, 1),
            FakeBlock("delay1", "TransportDelay", {"delay_time": 0.1}, 1, 1),
            FakeBlock("scope2", "Scope", {}, 1, 0),
        ]
        lines = [FakeLine("sine0", 0, "delay1", 0), FakeLine("delay1", 0, "scope2", 0)]
        source = generate_python_script(blocks, lines)
        imports = {
            line.split()[1].split(".")[0]
            for line in source.splitlines()
            if line.startswith(("import ", "from "))
        }
        assert imports == {"argparse", "os", "sys", "bisect", "numpy", "scipy"}


# ---------------------------------------------------------------------------
# Time-driven discontinuities (the compiled path's zero-crossing events)
# ---------------------------------------------------------------------------

_PULSE_START, _PULSE_END = 0.5, 0.51


def _add_pulse(b, amplitude=1.0):
    """Step(start) - Step(end): a pulse far shorter than a free RK45 stride."""
    on = b.add_block(
        "Step", 0, 0, name="on", params={"value": amplitude, "delay": _PULSE_START, "type": "up"}
    )
    off = b.add_block(
        "Step", 0, 0, name="off", params={"value": amplitude, "delay": _PULSE_END, "type": "up"}
    )
    p = b.add_block("Sum", 0, 0, name="p", params={"sign": "+-"}, in_ports=2)
    b.connect(on, 0, p, 0)
    b.connect(off, 0, p, 1)
    return p


def _integrator(b, name="x"):
    return b.add_block(
        "Integrator", 0, 0, name=name, params={"init_conds": 0.0, "method": "SOLVE_IVP"}
    )


def _scope(b, labels, sources):
    sc = b.add_block(
        "Scope",
        0,
        0,
        name="sc",
        params={"labels": ", ".join(labels)},
        in_ports=len(sources),
        out_ports=0,
    )
    for k, src in enumerate(sources):
        b.connect(src, 0, sc, k)


def _pulse_into_integrator():
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=10.0, sim_dt=0.01)
    p = _add_pulse(b)
    x = _integrator(b)
    b.connect(p, 0, x, 0)
    _scope(b, ["x"], [x])
    return b, {"x": lambda t: np.clip(t - _PULSE_START, 0.0, _PULSE_END - _PULSE_START)}


def _step_switch():
    """Integrator input switches from +1 to -2 at t = 0.7 (Constant + Step)."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=20.0, sim_dt=0.01)
    c = b.add_block("Constant", 0, 0, name="c", params={"value": 1.0})
    s = b.add_block("Step", 0, 0, name="s", params={"value": -3.0, "delay": 0.7, "type": "up"})
    u = b.add_block("Sum", 0, 0, name="u", params={"sign": "++"}, in_ports=2)
    x = _integrator(b)
    b.connect(c, 0, u, 0)
    b.connect(s, 0, u, 1)
    b.connect(u, 0, x, 0)
    _scope(b, ["x"], [x])
    return b, {"x": lambda t: np.where(t < 0.7, t, 0.7 - 2.0 * (t - 0.7))}


def _pulse_feedback(k=2.0, amplitude=50.0):
    """x' = k (r - x) driven by a short pulse r."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=10.0, sim_dt=0.01)
    r = _add_pulse(b, amplitude)
    e = b.add_block("Sum", 0, 0, name="e", params={"sign": "+-"}, in_ports=2)
    g = b.add_block("Gain", 0, 0, name="g", params={"gain": k})
    x = _integrator(b)
    b.connect(r, 0, e, 0)
    b.connect(x, 0, e, 1)
    b.connect(e, 0, g, 0)
    b.connect(g, 0, x, 0)
    _scope(b, ["x"], [x])

    def exact(t):
        width = _PULSE_END - _PULSE_START
        peak = amplitude * (1.0 - np.exp(-k * width))
        rising = amplitude * (1.0 - np.exp(-k * (t - _PULSE_START)))
        decaying = peak * np.exp(-k * (t - _PULSE_END))
        return np.where(t < _PULSE_START, 0.0, np.where(t < _PULSE_END, rising, decaying))

    return b, {"x": exact}


def _pulse_sampled():
    """The pulse integrated, and a ZOH(1 s) sampling it: the hybrid path."""
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=5.0, sim_dt=0.01)
    p = _add_pulse(b)
    x = _integrator(b)
    z = b.add_block("ZeroOrderHold", 0, 0, name="z", params={"sampling_time": 1.0})
    b.connect(p, 0, x, 0)
    b.connect(x, 0, z, 0)
    _scope(b, ["x", "z"], [x, z])
    width = _PULSE_END - _PULSE_START
    return b, {
        "x": lambda t: np.clip(t - _PULSE_START, 0.0, width),
        "z": lambda t: np.where(t >= 1.0 - 1e-9, width, 0.0),
    }


@pytest.mark.unit
@pytest.mark.slow
class TestSwitchingSources:
    """A Step edge is a zero-crossing event on the compiled path, so the solver
    stops on it; the exported script must stop there too, or an adaptive step
    can stride over a short pulse entirely. App and script are both checked
    against the closed-form response."""

    @pytest.mark.parametrize(
        "case", [_pulse_into_integrator, _step_switch, _pulse_feedback, _pulse_sampled]
    )
    @pytest.mark.parametrize("solver", ["RK45", "LSODA"])
    def test_matches_analytical(self, qapp, tmp_path, case, solver):
        builder, exact = case()
        generated, reference = _export_and_reference(builder, tmp_path, solver=solver)
        t_gen = np.ravel(generated["t"])
        t_ref = np.ravel(reference["timeline"])
        for label, fn in exact.items():
            np.testing.assert_allclose(
                np.ravel(generated[label]), fn(t_gen), atol=1e-6, err_msg="export " + label
            )
            np.testing.assert_allclose(
                np.ravel(reference["signals"][label]), fn(t_ref), atol=1e-6, err_msg="app " + label
            )
        assert _max_diff(generated, reference) <= 1e-6

    def test_switch_times_are_named_constants(self, qapp, tmp_path):
        from diablos.core import cli

        builder, _ = _pulse_into_integrator()
        path = str(tmp_path / "pulse.diablos")
        builder.save(path)
        script = str(tmp_path / "pulse.py")
        cli.export_python(path, out_path=script)
        with open(script) as fp:
            source = fp.read()
        assert "SWITCH_TIMES = [ON_DELAY, OFF_DELAY]" in source
        assert "max_step" not in source  # Step edges are monotonic: no step cap

    def test_fixed_step_ignores_switch_times(self):
        # The compiled fixed-step path has no events: it steps the output grid.
        blocks, lines = _first_order_loop()
        source = PythonCodeGenerator(blocks, lines, solver="RK4").generate()
        assert "SWITCH_TIMES" not in source

    def test_state_event_caps_the_step(self):
        # A Saturation's clip levels are non-monotonic events: max_step = dt.
        blocks, lines = _first_order_loop()
        blocks.append(FakeBlock("sat5", "Saturation", {"min": -1.0, "max": 1.0}, 1, 1))
        lines.append(FakeLine("tranfn3", 0, "sat5", 0))
        source = PythonCodeGenerator(blocks, lines).generate()
        assert "max_step=dt" in source
