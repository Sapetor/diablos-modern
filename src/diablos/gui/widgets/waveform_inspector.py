import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QLabel,
    QSlider,
    QFileDialog,
    QMessageBox,
    QCheckBox,
    QDoubleSpinBox,
    QInputDialog,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QAbstractItemView,
)
from PyQt6.QtCore import Qt

# Aliased: this module uses `tr` as a loop variable name for trace dicts
# (e.g. `for idx, tr in enumerate(self.traces)`), which would shadow the
# translation function if imported under its usual name.
from diablos.core.i18n import tr as _tr


def reference_onset(run):
    """For older histories, accept a single clean transition on a named reference."""
    times = np.asarray(run["timeline"], dtype=float)
    onsets = set()
    for trace in run["traces"]:
        if str(trace["name"]).strip().lower() not in (
            "ref",
            "reference",
            "setpoint",
            "referencia",
            "consigna",
        ):
            continue
        y = np.asarray(trace["y"], dtype=float)
        if y.shape != times.shape or len(y) < 2 or not np.isfinite(y).all():
            return None
        edges = np.flatnonzero(abs(np.diff(y)) > 1e-9 * np.ptp(y))
        if len(edges) != 1:
            return None
        onsets.add(times[edges[0] + 1])
    return onsets.pop() if len(onsets) == 1 else None


def step_metrics(time, values, target, onset=None):
    """Observed step metrics from the command onset, using a 2% target band.

    End error is measured at the last sample, without assuming convergence.
    A zero step amplitude has no relative overshoot or settling band.
    """
    t = np.asarray(time, dtype=float)
    y = np.asarray(values, dtype=float)
    n = min(len(t), len(y))
    if (
        n < 2
        or y.ndim != 1
        or not np.all(np.isfinite(y[:n]))
        or not np.all(np.isfinite(t[:n]))
        or np.any(np.diff(t[:n]) < 0)
    ):
        return (None,) * 4
    onset = t[0] if onset is None else float(onset)
    if not np.isfinite(onset) or onset > t[n - 1] or onset < t[0]:
        return (None,) * 4
    start = int(np.searchsorted(t[:n], onset))
    baseline = y[max(0, start - 1)]
    y, t = y[start:n], t[start:n]
    delta = target - baseline
    error = target - y[-1]
    if not delta:
        return y[-1], None, None, error
    relative = (y - target) / delta
    overshoot = max(0.0, relative.max() * 100)
    outside = np.flatnonzero(np.abs(relative) > 0.02 + 1e-12)
    first = outside[-1] + 1 if len(outside) else 0
    settled = t[first] - onset if first < len(y) else None
    return y[-1], overshoot, settled, error


class WaveformInspector(QWidget):
    """
    Waveform inspector with run history overlay.
    - Overlaid traces with independent time bases
    - Toggle runs and individual traces
    - Scrub line shows value at cursor
    - Export selected traces to CSV
    """

    def __init__(self, dsim):
        """
        Args:
            dsim: DSim instance providing run history and persistence settings
        """
        super().__init__()
        self.dsim = dsim
        self.run_history = list(getattr(dsim, "run_history", [])) if dsim else []
        self.active_runs = set(range(len(self.run_history)))
        # Flatten traces with run tag for plotting
        self.timeline = None
        self.traces = []
        self.active_traces = set()
        self._hidden_traces = set()
        self.persist_enabled = bool(getattr(dsim, "run_history_persist_enabled", False))

        self.setWindowTitle(_tr("Waveform Inspector"))
        self.resize(900, 650)

        root = QHBoxLayout()
        self.setLayout(root)

        # Left: run + trace list
        left = QVBoxLayout()
        root.addLayout(left, 0)

        self.run_list = QListWidget()
        self.run_list.itemChanged.connect(self._on_run_changed)
        self.run_list.itemDoubleClicked.connect(self._rename_run)
        self._fill_runs()
        left.addWidget(QLabel(_tr("Runs · double-click to rename")))
        left.addWidget(self.run_list)

        run_controls = QHBoxLayout()
        self.pin_btn = QPushButton(_tr("Pin/Unpin"))
        self.pin_btn.clicked.connect(self._toggle_pin_selected)
        self.persist_chk = QCheckBox(_tr("Persist history"))
        self.persist_chk.setChecked(self.persist_enabled)
        self.persist_chk.toggled.connect(self._toggle_persist)
        run_controls.addWidget(self.pin_btn)
        run_controls.addWidget(self.persist_chk)
        run_controls.addStretch()
        left.addLayout(run_controls)

        self.trace_list = QListWidget()
        self.trace_list.itemChanged.connect(self._on_trace_changed)
        self._populate_trace_list()
        left.addWidget(QLabel(_tr("Traces")))
        left.addWidget(self.trace_list)

        # Right: plot + controls
        right = QVBoxLayout()
        right.setSpacing(4)
        root.addLayout(right, 1)

        from diablos.gui.themes.theme_manager import theme_manager

        self.plot = pg.PlotWidget()
        # Reserve room for the axes and data even in the bottom dock.
        self.plot.setMinimumHeight(140)
        self.plot.setBackground(theme_manager.get_color("canvas_background"))
        ink = theme_manager.get_color("text_primary").name()
        for side in ("bottom", "left"):
            self.plot.getAxis(side).setTextPen(ink)
        self.plot.showGrid(x=True, y=True)
        legend_bg = pg.mkColor(theme_manager.get_color("canvas_background"))
        legend_bg.setAlpha(220)
        self.plot.addLegend(offset=(-8, -6), labelTextColor=ink, brush=legend_bg)
        self.vline = pg.InfiniteLine(
            angle=90, movable=True, pen=pg.mkPen(color="r", style=Qt.PenStyle.DashLine)
        )
        self.plot.addItem(self.vline)
        self.vline.sigPositionChanged.connect(self._update_readout)
        self.curves = []

        right.addWidget(self.plot, 1)

        # Scrub slider
        slider_row = QHBoxLayout()
        slider_row.addWidget(QLabel(_tr("Time (s)")))
        self.scrub = QSlider(Qt.Orientation.Horizontal)
        self.scrub.setMinimum(0)
        self.scrub.setMaximum(
            len(self.timeline) - 1 if self.timeline is not None and len(self.timeline) else 0
        )
        self.scrub.valueChanged.connect(self._on_scrub)
        slider_row.addWidget(self.scrub, 1)
        self.readout = QLabel(_tr("t = -, values = -"))
        self.readout.setWordWrap(True)
        self.readout.setTextFormat(Qt.TextFormat.PlainText)
        self.readout.setMaximumWidth(370)
        self.readout.setMaximumHeight(36)
        slider_row.addWidget(self.readout, 1)
        right.addLayout(slider_row)

        # Buttons
        btns = QHBoxLayout()
        export_btn = QPushButton(_tr("Export CSV"))
        export_btn.clicked.connect(self._export_csv)
        autoscale_btn = QPushButton(_tr("Autoscale"))
        autoscale_btn.clicked.connect(self._autoscale)
        self.compare = QPushButton(_tr("Compare steps"))
        self.compare.setCheckable(True)
        self.target = QDoubleSpinBox()
        self.target.setRange(-1e9, 1e9)
        self.target.setDecimals(5)
        self.target.setValue(1.0)
        self.target.setPrefix(_tr("Target") + "  ")
        self.target.setVisible(False)
        self.compare.toggled.connect(self.target.setVisible)
        self.onset = QDoubleSpinBox()
        self.onset.setDecimals(6)
        self.onset.setRange(-1, 1e9)
        self.onset.setSingleStep(0.1)
        self.onset.setSpecialValueText(_tr("Auto onset"))
        self.onset.setValue(-1)
        self.onset.setPrefix(_tr("Step at (s)") + "  ")
        self.onset.setVisible(False)
        self.compare.toggled.connect(self.onset.setVisible)
        self.onset.valueChanged.connect(self._refresh_metrics)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                _tr("Trace"),
                _tr("Final"),
                _tr("Overshoot (%)"),
                _tr("Settling (s)"),
                _tr("End error"),
                _tr("Step at (s)"),
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setMinimumHeight(96)
        self.table.setMaximumHeight(180)
        self.table.setVisible(False)
        self.table.setToolTip(
            _tr(
                "Uses the Step delay or a recorded reference edge. * marks a first-sample fallback. Settling uses a 2% band."
            )
        )
        self.compare.setToolTip(self.table.toolTip())
        self.compare.toggled.connect(self.table.setVisible)
        self.compare.toggled.connect(self._refresh_metrics)
        self.target.valueChanged.connect(self._refresh_metrics)
        btns.addWidget(self.compare)
        btns.addWidget(self.target)
        btns.addWidget(self.onset)
        btns.addWidget(export_btn)
        btns.addWidget(autoscale_btn)
        btns.addStretch()
        right.addLayout(btns)
        right.addWidget(self.table)

        # Build traces now that widgets exist
        self._rebuild_traces()
        self._refresh_curves()
        self._update_scrub_max()
        self._update_readout()

    def refresh_history(self):
        """Bring an open dock up to date when another simulation completes."""
        history = list(self.dsim.run_history)
        if len(history) == len(self.run_history) and all(
            a is b for a, b in zip(history, self.run_history)
        ):
            return
        hidden = {id(r) for i, r in enumerate(self.run_history) if i not in self.active_runs}
        self._hidden_traces.intersection_update(id(t) for r in history for t in r["traces"])
        self.run_history = history
        self.active_runs = {i for i, r in enumerate(history) if id(r) not in hidden}
        self._fill_runs()
        self._rebuild_traces()
        self._refresh_curves()
        self._update_readout()

    def _fill_runs(self):
        self.run_list.blockSignals(True)
        self.run_list.clear()
        for i, run in enumerate(self.run_history):
            item = QListWidgetItem(self._run_display_name(run))
            item.setCheckState(
                Qt.CheckState.Checked if i in self.active_runs else Qt.CheckState.Unchecked
            )
            self.run_list.addItem(item)
        self.run_list.blockSignals(False)

    def _rename_run(self, item):
        index = self.run_list.row(item)
        run = self.run_history[index]
        name, accepted = QInputDialog.getText(
            self, _tr("Rename run"), _tr("Name"), text=run["name"]
        )
        if not accepted or not name.strip():
            return
        run["name"] = name.strip()
        self.run_list.blockSignals(True)
        item.setText(self._run_display_name(run))
        self.run_list.blockSignals(False)
        for trace in self.traces:
            if trace["run_idx"] == index:
                trace["name"] = f"{run['name']}: {trace['signal']}"
        self._populate_trace_list()
        self._refresh_curves()
        self._update_readout()
        self.dsim.save_run_history()

    def _refresh_metrics(self):
        if not self.compare.isChecked():
            return
        self.table.setRowCount(len(self.active_traces))
        for row, index in enumerate(sorted(self.active_traces)):
            trace = self.traces[index]
            onset = trace["step_time"] if self.onset.value() < 0 else self.onset.value()
            metrics = step_metrics(trace["time"], trace["y"], self.target.value(), onset)
            values = [trace["name"]] + ["—" if v is None else f"{v:.5g}" for v in metrics]
            values.append(
                f"{onset:.6g}"
                if onset is not None
                else (f"{trace['time'][0]:.6g} *" if len(trace["time"]) else "—")
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(row, col, item)

    def _rebuild_traces(self):
        """Preserve trace choices across run toggles and automatic history refreshes."""
        self.traces = []
        self.timeline = None
        # Use the latest ending run for the slider. Curves have independent time grids.
        for run_idx, run in enumerate(self.run_history):
            if run_idx not in self.active_runs:
                continue
            run_name = run["name"]
            if len(run["timeline"]) and (
                self.timeline is None or run["timeline"][-1] > self.timeline[-1]
            ):
                self.timeline = run["timeline"]
            edge = reference_onset(run)
            for tr in run["traces"]:
                trace_copy = {
                    "name": f"{run_name}: {tr['name']}",
                    "signal": tr["name"],
                    "source_id": id(tr),
                    "y": tr["y"],
                    "time": run["timeline"],
                    "step": tr.get("step", False),
                    "run_idx": run_idx,
                    "step_time": tr.get("step_time", edge),
                }
                self.traces.append(trace_copy)

        # rebuild trace list UI
        self.active_traces = {
            i
            for i, trace in enumerate(self.traces)
            if trace["source_id"] not in self._hidden_traces
        }
        self._populate_trace_list()
        self._update_scrub_max()

    def _populate_trace_list(self):
        self.trace_list.blockSignals(True)
        self.trace_list.clear()
        for idx, tr in enumerate(self.traces):
            item = QListWidgetItem(tr["name"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if idx in self.active_traces else Qt.CheckState.Unchecked
            )
            self.trace_list.addItem(item)
        self.trace_list.blockSignals(False)

    def _run_display_name(self, run):
        prefix = "* " if run.get("pinned", False) else ""
        return f"{prefix}{run.get('name', _tr('Run'))}"

    def _update_scrub_max(self):
        if hasattr(self, "scrub"):
            self.scrub.blockSignals(True)
            self.scrub.setMaximum(
                len(self.timeline) - 1 if self.timeline is not None and len(self.timeline) else 0
            )
            self.scrub.setValue(0)
            self.scrub.blockSignals(False)

    def _refresh_curves(self):
        self.plot.clear()
        self.plot.addItem(self.vline)
        self.curves = []
        for idx, tr in enumerate(self.traces):
            if idx not in self.active_traces:
                continue
            step_mode = tr.get("step", False)
            # Align lengths
            y = tr["y"]
            x = tr["time"]
            if x is None or len(x) == 0 or len(y) == 0:
                continue
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]
            colors = ("#2878da", "#da5a32", "#0c9a74", "#9661d8", "#c4498c", "#b38a12")
            pen = pg.mkPen(colors[idx % len(colors)], width=2)
            curve = self.plot.plot(
                x, y, stepMode="right" if step_mode else None, pen=pen, name=tr["name"]
            )
            self.curves.append(curve)
        self._refresh_metrics()

    def _on_trace_changed(self, item):
        idx = self.trace_list.row(item)
        if item.checkState() == Qt.CheckState.Checked:
            self.active_traces.add(idx)
            self._hidden_traces.discard(self.traces[idx]["source_id"])
        else:
            self.active_traces.discard(idx)
            self._hidden_traces.add(self.traces[idx]["source_id"])
        self._refresh_curves()
        self._update_readout()

    def _on_run_changed(self, item):
        idx = self.run_list.row(item)
        if item.checkState() == Qt.CheckState.Checked:
            self.active_runs.add(idx)
        else:
            self.active_runs.discard(idx)
        self._rebuild_traces()
        self._refresh_curves()
        self._update_readout()

    def _toggle_pin_selected(self):
        idx = self.run_list.currentRow()
        if idx < 0 or idx >= len(self.run_history):
            return
        self.run_history[idx]["pinned"] = not self.run_history[idx].get("pinned", False)
        self.run_list.blockSignals(True)
        self.run_list.item(idx).setText(self._run_display_name(self.run_history[idx]))
        self.run_list.blockSignals(False)
        if self.dsim:
            self.dsim.save_run_history()

    def _toggle_persist(self, checked):
        self.persist_enabled = bool(checked)
        if self.dsim and hasattr(self.dsim, "set_run_history_persist"):
            self.dsim.set_run_history_persist(self.persist_enabled)

    def _on_scrub(self, value):
        if self.timeline is None or not len(self.timeline):
            return
        t = self.timeline[min(value, len(self.timeline) - 1)]
        self.vline.setPos(t)

    def _update_readout(self):
        if self.timeline is None or not len(self.timeline):
            self.readout.setText(_tr("t = -, values = -"))
            return
        t = self.vline.value()
        idx = np.searchsorted(self.timeline, t, side="left")
        idx = min(max(idx, 0), len(self.timeline) - 1)
        vals = []
        for i, tr in enumerate(self.traces):
            if i not in self.active_traces:
                continue
            y = tr["y"]
            if len(y) == 0:
                continue
            # Resolve each trace against its own run timeline; the shared
            # self.timeline is the longest run's, so a cursor past a shorter
            # run's data must read "n/a" rather than clamp to its last sample.
            run = (
                self.run_history[tr["run_idx"]]
                if 0 <= tr.get("run_idx", -1) < len(self.run_history)
                else None
            )
            run_timeline = run["timeline"] if run is not None else None
            if run_timeline is not None and len(run_timeline):
                tr_idx = int(np.searchsorted(run_timeline, t, side="right")) - 1
                tr_idx = min(max(tr_idx, 0), len(run_timeline) - 1)
            else:
                tr_idx = idx
            if tr_idx >= len(y) or (
                run_timeline is not None
                and len(run_timeline)
                and not run_timeline[0] <= t <= run_timeline[-1]
            ):
                vals.append(_tr("{name}: n/a", name=tr["name"]))
            else:
                vals.append(f"{tr['name']}: {y[tr_idx]:.4g}")
        values_text = "; ".join(vals) if vals else _tr("no active traces")
        self.readout.setText(_tr("t = {time:.4g}, {values}", time=t, values=values_text))
        self.readout.setToolTip(self.readout.text())
        self.scrub.blockSignals(True)
        self.scrub.setValue(idx)
        self.scrub.blockSignals(False)

    def _autoscale(self):
        self.plot.enableAutoRange()

    def _export_csv(self):
        if self.timeline is None or not len(self.timeline):
            QMessageBox.warning(self, _tr("No Data"), _tr("No data to export."))
            return
        filepath, _ = QFileDialog.getSaveFileName(
            self, _tr("Export CSV"), "waveforms.csv", _tr("CSV Files (*.csv)")
        )
        if not filepath:
            return
        # Build matrix with selected traces
        active = [i for i in range(len(self.traces)) if i in self.active_traces]
        if not active:
            QMessageBox.warning(
                self, _tr("No Selection"), _tr("Select at least one trace to export.")
            )
            return
        # Different sample rates must keep their own timestamps. Pad shorter
        # columns with blanks instead of truncating them or inventing samples.
        import csv
        from itertools import zip_longest

        columns, header = [], []
        selected = [self.traces[i] for i in active]
        shared = all(np.array_equal(t["time"], selected[0]["time"]) for t in selected)
        if shared:
            header.append("time")
            columns.append(selected[0]["time"])
        for trace in selected:
            if not shared:
                header.append("time " + trace["name"])
                columns.append(trace["time"])
            header.append(trace["name"])
            columns.append(trace["y"])
        try:
            with open(filepath, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(zip_longest(*columns, fillvalue=""))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(
                self, _tr("Export Failed"), _tr("Could not export CSV:\n{error}", error=exc)
            )
