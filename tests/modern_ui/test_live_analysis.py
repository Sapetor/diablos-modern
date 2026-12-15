from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest

from diablos.api import load
from diablos.core.analysis.linearization_export import to_matlab_code, to_python_code, save_data
from diablos.core.plotting.scope_traces import get_scope_traces
from diablos.gui.controllers.analysis_controller import AnalysisController
from diablos.gui.widgets.linearization_result_window import LinearizationResultWindow
from diablos.gui.widgets.linearize_dialog import LinearizeDialog
from diablos.gui.widgets.modern_canvas import ModernCanvas
from diablos.gui.widgets.waveform_inspector import WaveformInspector, step_metrics

pytestmark = pytest.mark.qt
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_sampled_dialog_and_exports(qapp, tmp_path):
    sim = load(EXAMPLES / "discrete_pi_zoh.diablos")._dsim
    dialog = LinearizeDialog(sim)
    assert dialog.sampled.isChecked()
    assert not dialog.trim_checkbox.isEnabled()
    dialog.feedback.setCurrentIndex(1)
    result = AnalysisController(sim).analyze(**dialog.get_selection())
    assert result["ok"], result["error"]
    assert result["loop_transfer"] and result["loop_break"] == ("sum1", 1)
    assert result["phase_margin_deg"] == pytest.approx(37.10, abs=0.03)
    assert result["gain_margin_db"] == pytest.approx(20.98, abs=0.03)
    assert max(result["bode"]["w"]) <= np.pi / 0.1
    assert result["step_response"]["t"][1] == pytest.approx(0.1)
    assert result["step_response"]["y"][1] == pytest.approx(0.0108671, abs=1e-7)
    assert "ss(A, B, C, D, 0.1)" in to_matlab_code(result)
    assert "control.tf(num, den, 0.1)" in to_python_code(result)
    save_data(result, tmp_path / "model.npz")
    with np.load(tmp_path / "model.npz") as archive:
        assert archive["sample_time"] == 0.1
    window = LinearizationResultWindow(result)
    window.show()
    qapp.processEvents()
    window.close()
    dialog.close()


def test_delayed_step_metrics(qapp):
    t = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    assert step_metrics(t, [10, 0, 1.2, 1.0, 1.0], 1.0, 0.4) == pytest.approx((1.0, 20.0, 0.4, 0.0))
    assert step_metrics(t, [10, 2, -0.2, 0.0, 0.0], 0.0, 0.5) == pytest.approx(
        (0.0, 10.0, 0.3, 0.0)
    )
    traces = [dict(name="reference", y=[0, 0, 1, 1, 1]), dict(name="out", y=[0, 0, 0, 1, 1])]
    view = WaveformInspector(
        SimpleNamespace(run_history=[dict(name="run", timeline=t, traces=traces)])
    )
    view.compare.click()
    assert view.table.item(1, 3).text() == "0.3"
    view.onset.setValue(0.4)
    assert view.table.item(1, 3).text() == "0.4"
    view.close()


def test_adjust_running_controls(qapp):
    diagram = load(EXAMPLES / "live_controls.diablos")
    sim = diagram._dsim
    canvas = ModernCanvas(sim)
    canvas.resize(1100, 600)
    canvas.show()
    qapp.processEvents()
    slider, knob, switch = sim.blocks_list[:3]
    sim.real_time = True
    assert sim.execution_init(ask=False)

    def step():
        for _ in range(3):
            sim.execution_loop_headless()
        return np.asarray(sim.engine.active_blocks_list[-1].exec_params["vector"]).reshape(-1, 2)[
            -1, 0
        ]

    def position(block):
        return canvas.zoom_pan_manager.world_to_screen(block.rect.center())

    assert step() == pytest.approx(0.5)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=position(slider))
    assert slider.params["value"] == pytest.approx(1.0, abs=0.05)
    assert step() == pytest.approx(slider.params["value"])
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=position(switch))
    assert step() == pytest.approx(1.5)
    point = position(knob)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=point)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=point - QPoint(0, 30))
    assert step() == pytest.approx(2.0)
    sim.execution_initialized = False
    assert canvas.undo()
    assert sim.blocks_list[1].params["value"] == 1.5
    canvas.close()


def test_delay_recorded_before_edit(qapp):
    diagram = load(EXAMPLES / "discrete_pi_zoh.diablos")
    diagram.set_param("step0", "delay", 0.37)
    sim = diagram._dsim
    sim.sim_time = 0.8
    assert sim.execution_init(ask=False)
    sim.execution_batch(defer_plots=True)
    _, traces = get_scope_traces(sim, with_onset=True)
    assert traces and all(trace["step_time"] == 0.37 for trace in traces)
    diagram.set_param("step0", "delay", 0.7)
    assert sim.run_history[-1]["traces"][0]["step_time"] == 0.37
