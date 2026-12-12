"""Student workflows across the canvas, linearization and run comparison."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QPainterPathStroker
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialogButtonBox, QFileDialog

from diablos.gui.controllers.analysis_controller import AnalysisController
from diablos.gui.main_window import ModernDiaBloSWindow
from diablos.gui.transfer_labels import polynomial, transfer_terms
from diablos.gui.widgets.linearization_result_window import LinearizationResultWindow
from diablos.gui.widgets.linearize_dialog import LinearizeDialog
from diablos.gui.widgets.waveform_inspector import WaveformInspector, step_metrics

pytestmark = pytest.mark.qt
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def tank(qapp):
    window = ModernDiaBloSWindow()
    window.resize(1280, 800)
    window.show()
    window.open_example(str(EXAMPLES / "c01_tank_feedback.diablos"))
    qapp.processEvents()
    yield window
    window.dsim.dirty = False
    window.close()


def test_load_duration_and_restore_presentation(tank, qapp, tmp_path):
    assert tank.toolbar.transport._last_time == (0, 20)
    assert tank.toolbar.transport.settings_btn.text() == tank.dsim.solver_method
    sizes = tank.main_splitter.sizes()
    zoom, pan = tank.canvas.zoom_factor, tank.canvas.pan_offset
    tank.presentation_action.trigger()
    qapp.processEvents()
    assert tank.left_panel.isHidden() and tank.property_panel.isHidden()
    import json

    path = tmp_path / "lecture.diablos"
    tank.project_manager.diagram_service.save_diagram(str(path))
    assert json.loads(path.read_text())["ui_state"]["main_splitter_sizes"] == sizes
    tank.presentation_action.trigger()
    qapp.processEvents()
    assert not tank.left_panel.isHidden() and not tank.property_panel.isHidden()
    assert tank.canvas.zoom_factor == zoom
    assert tank.canvas.pan_offset == pan


def test_tank_reference_and_new_wires_avoid_obstacles(tank):
    lines = tank.dsim.line_list
    ref = next(line for line in lines if line.srcblock == "step0" and line.dstblock == "scope4")
    obstacles = [
        QRectF(b.left, b.top, b.width, b.height)
        for b in tank.dsim.blocks_list
        if b.name not in (ref.srcblock, ref.dstblock)
    ]

    def crosses():
        stroke = QPainterPathStroker().createStroke(ref.path)
        return any(stroke.intersects(rect) for rect in obstacles)

    manager = tank.canvas.connection_manager
    assert not crosses()
    assert not manager.avoid_block_crossings(ref)
    manager.route_line_for_mode(ref, "bezier")
    assert crosses()
    assert manager.avoid_block_crossings(ref)
    assert not crosses()


def test_visual_picker_and_analysis_stay_idle(tank, qapp):
    dialog = LinearizeDialog(tank.dsim, tank)
    dialog.show()
    qapp.processEvents()
    picker = dialog.picker

    def click(index):
        rect = picker._rect(tank.dsim.blocks_list[index])
        point = picker.mapping.map(rect.center()).toPoint()
        QTest.mouseClick(picker, Qt.MouseButton.LeftButton, pos=point)

    click(0)
    ok = dialog.button_box.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isEnabled()
    click(3)
    assert ok.isEnabled() and dialog.loop_checkbox.isEnabled()
    selection = dialog.get_selection()
    assert selection["input_blocks"] == ["step0"]
    assert selection["output_blocks"] == ["tranfn3"]
    dialog.loop_checkbox.setChecked(True)
    click(3)
    assert not dialog.loop_checkbox.isChecked()
    dialog.close()
    controller = AnalysisController(tank.dsim)
    result = controller.analyze(**selection)
    assert result["ok"], result["error"]
    assert not tank.canvas.is_simulation_running()
    win = LinearizationResultWindow(result)
    assert win._compose_summary_text().count("num=") == 1
    win.close()
    assert controller.find_trim()["ok"]
    assert not tank.dsim.execution_initialized
    assert not controller.analyze(["missing"], ["tranfn3"])["ok"]
    tank.safe_update()
    assert not tank.dsim.execution_initialized and not tank.dsim.error_msg


def test_transfer_label_typography():
    assert polynomial([1.0, -2.0, 0.0, 1.0]) == "s³−2s²+1"
    assert transfer_terms([1, 0], [1, -0.5], "z") == ("z", "z−0.5")
    assert transfer_terms([0], [2, 1]) == ("0", "2s+1")
    assert transfer_terms("K", [1, 1]) is None
    assert transfer_terms([1], [0]) is None
    assert polynomial([np.nan]) is None


def test_step_metrics():
    t = np.arange(5.0)
    assert step_metrics(t, [0.0, 1.2, 0.98, 1.0, 1.0], 1.0) == pytest.approx((1, 20, 2, 0))
    assert step_metrics(t, [2.0, -0.2, 0.01, 0.0, 0.0], 0.0) == pytest.approx((0, 10, 2, 0))
    assert step_metrics(t, [0.0, 1.0, 1.0, 1.0, 0.7], 1.0)[2] is None
    assert step_metrics(t, [1.0, 1.0, 1.0, 1.0, 1.0], 1.0)[1:3] == (None, None)


def test_compare_and_export_independent_time_grids(qapp, monkeypatch, tmp_path):
    def run(name, time):
        return dict(
            name=name, timeline=np.array(time), traces=[dict(name="y", y=np.array(time), step=True)]
        )

    sim = SimpleNamespace(run_history=[run("a", [0.0, 0.5, 1.0])])
    view = WaveformInspector(sim)
    view.compare.click()
    sim.run_history.append(run("b", [0.0, 2.0]))
    view.refresh_history()
    assert view.table.rowCount() == 2
    np.testing.assert_array_equal(view.curves[1].xData, [0.0, 2.0])
    view.vline.setValue(2.0)
    assert "n/a" in view.readout.text()
    path = tmp_path / "signals.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    view._export_csv()
    rows = list(csv.reader(path.read_text().splitlines()))
    assert rows[2] == ["0.5", "0.5", "2.0", "2.0"]
    assert rows[3] == ["1.0", "1.0", "", ""]
    view.trace_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert view.table.rowCount() == 1
    sim.run_history.append(run("c", [0.0, 1.0]))
    view.refresh_history()
    assert view.table.rowCount() == 2
    assert view.trace_list.item(0).checkState() == Qt.CheckState.Unchecked
    view.close()
