"""Results window for the "Linearize & Analyze" feature.

``LinearizationResultWindow`` is a pure *view*: it CONSUMES the shared
linearization result-dict contract (produced by the AnalysisController) and
only renders the arrays already present in it. It performs no linearization or
control-systems computation of its own -- every number it shows or plots comes
straight from the supplied ``result`` dict.

Result-dict contract (see the feature spec)::

    result = {
      "ok": bool, "error": str,
      "n_states": int,
      "state_names": [str], "input_names": [str], "output_names": [str],
      "A": [[float]], "B": [[float]]|[], "C": [[float]]|[], "D": [[float]]|[],
      "poles": [[re,im], ...], "zeros": [[re,im], ...],
      "stability": str|None, "is_bibo_stable": bool|None, "loop_transfer": bool,
      "gain_margin_status": str|None, "phase_margin_status": str|None,
      "is_stable": bool, "time_constants": [float],
      "oscillatory_modes": [{"omega_n","zeta","period"}],
      "gain_margin_db": float|None, "phase_margin_deg": float|None,
      "gain_crossover": float|None, "phase_crossover": float|None,
      "tf_num": [float]|None, "tf_den": [float]|None,
      "bode": {"w":[float], "mag_db":[float], "phase_deg":[float]}|None,
      "step_response": {"t":[float], "y":[float]}|None,
      "impulse_response": {"t":[float], "y":[float]}|None,
      "controllable": bool|None, "observable": bool|None,
      "operating_point": {block_name: value},
      "summary": str,
    }
"""

import os
from functools import partial

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QApplication,
    QMessageBox,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont

from diablos.core.analysis import linearization_export
from diablos.core.i18n import tr, tr_noop
from diablos.gui.transfer_labels import TransferLabel, transfer_terms
from diablos.gui.widgets.plot_teardown import close_plots, delete_on_close
from diablos.gui.themes.theme_manager import theme_manager, TYPE


class LinearizationResultWindow(QWidget):
    """Tabbed window presenting a linearization/analysis result.

    Layout:
      * "Pole-Zero" -- scatter of poles (x) and zeros (o) on the complex plane.
      * "Bode"      -- stacked magnitude (dB) and phase (deg) vs log-frequency,
                       or a friendly hint when no Bode data is available.
      * "Nyquist"   -- complex frequency response when Bode data exists.
      * "Step"      -- step response vs time (when a SISO TF is available).
      * "Impulse"   -- impulse response vs time (when a SISO TF is available).
      * "Summary"   -- read-only text: the human summary plus formatted
                       A/B/C/D matrices, stability margins, and the
                       controllable/observable flags.

    When ``result["ok"]`` is False the tabs are replaced by the error message.
    """

    def __init__(self, result: dict, parent=None):
        super().__init__(parent)
        self.result = result or {}
        delete_on_close(self)  # see closeEvent

        self.setWindowTitle(tr("Linearized System Analysis"))
        self.resize(820, 620)

        layout = QVBoxLayout()
        self.setLayout(layout)

        if not self.result.get("ok", False):
            self._build_error_view(layout)
            return

        overview = QWidget(self)
        overview.setObjectName("analysisOverview")
        overview.setStyleSheet(
            f"#analysisOverview {{ background: {theme_manager.get_color('canvas_background').name()}; border-radius: 6px; }}"
            f"#analysisOverview QLabel {{ color: {theme_manager.get_color('text_primary').name()}; }}"
        )
        overview.setLayout(self._overview())
        layout.addWidget(overview)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.tabs.addTab(self._build_pole_zero_tab(), tr("Pole-Zero"))
        self.tabs.addTab(self._build_bode_tab(), tr("Bode"))
        if (self.result.get("bode") or {}).get("w"):
            self.tabs.addTab(self._nyquist(), tr("Nyquist"))
        self.tabs.addTab(
            self._build_response_tab("step_response", tr("Step Response")),
            tr("Step"),
        )
        self.tabs.addTab(
            self._build_response_tab("impulse_response", tr("Impulse Response")),
            tr("Impulse"),
        )
        self.tabs.addTab(self._build_summary_tab(), tr("Summary"))

        self._build_export_bar(layout)

    # -------------------------------------------------------------- export bar
    def _overview(self):
        r = self.result
        layout = QHBoxLayout()

        def metric(title, value, color="text_primary"):
            column = QVBoxLayout()
            column.setSpacing(4)
            caption = QLabel(title)
            caption.setStyleSheet(f"color: {theme_manager.get_color('text_secondary').name()};")
            column.addWidget(caption)
            label = QLabel(value)
            label.setStyleSheet(
                f"font-size: 16px; font-weight: bold; color: {theme_manager.get_color(color).name()};"
            )
            column.addWidget(label)
            layout.addLayout(column)
            layout.addSpacing(9)

        verdict, color = {
            "asymptotically_stable": (tr("Stable"), "success"),
            "unstable": (tr("Unstable"), "error"),
            "marginal": (tr("Marginal"), "warning"),
        }.get(r.get("stability"), (tr("Inconclusive"), "text_secondary"))
        if r.get("stability"):
            metric(tr("Internal stability"), verdict, color)
        if r.get("is_bibo_stable") is None and r.get("input_names"):
            metric(tr("BIBO stability"), tr("Inconclusive"))
        if r.get("is_bibo_stable") is not None:
            metric(tr("BIBO stability"), tr("Stable") if r["is_bibo_stable"] else tr("Unstable"))
        if r.get("loop_break"):
            metric(tr("Open loop"), r["loop_break"][0])
        if r.get("sample_time"):
            metric("Ts", f"{r['sample_time']:.5g} s")
        metric(tr("States"), str(r.get("n_states", 0)))
        for key, title, suffix in (
            ("gain_margin_db", tr("Gain margin"), " dB"),
            ("phase_margin_deg", tr("Phase margin"), "°"),
        ):
            value = r.get(key)
            if value is not None and np.isfinite(value):
                metric(title, f"{value:.3g}{suffix}")
        layout.addStretch()
        terms = transfer_terms(
            r.get("tf_num"), r.get("tf_den"), "z" if r.get("sample_time") else "s"
        )
        if terms and max(map(len, terms)) < 38:
            fraction = TransferLabel(terms, self)
            fraction.setMinimumWidth(215 if r.get("sample_time") else 135)
            layout.addWidget(fraction)
        return layout

    def _nyquist(self):
        data = self.result["bode"]
        plot = pg.PlotWidget()
        self._style_plot(plot, tr("Nyquist"), tr("Real"), tr("Imaginary"))
        plot.setAspectLocked(True)
        response = 10 ** (np.asarray(data["mag_db"]) / 20) * np.exp(
            1j * np.radians(data["phase_deg"])
        )
        plot.plot(response.real, response.imag, pen=pg.mkPen("#2878da", width=2))
        plot.plot(
            response.real,
            -response.imag,
            pen=pg.mkPen("#2878da", width=1, style=Qt.PenStyle.DashLine),
        )
        if self.result.get("loop_transfer"):
            plot.plot([-1.0], [0.0], symbol="+", symbolPen="#db475b", symbolSize=14)
        return plot

    def _build_export_bar(self, layout):
        """Horizontal export bar (below the tabs, visible on every tab)."""
        bar = QHBoxLayout()

        self.status_label = QLabel("")
        self.status_label.setStyleSheet(
            f"color: {theme_manager.get_color('success').name()}; font-size: {TYPE['caption']}pt;"
        )
        bar.addWidget(self.status_label)
        bar.addStretch(1)

        for label, formatter in (
            (tr_noop("Copy as Python"), linearization_export.to_python_code),
            (tr_noop("Copy as MATLAB"), linearization_export.to_matlab_code),
        ):
            btn = QPushButton(tr(label))
            btn.clicked.connect(partial(self._copy_code, formatter, label.split()[-1]))
            bar.addWidget(btn)

        save_btn = QPushButton(tr("Save Data..."))
        save_btn.clicked.connect(self._save_data)
        bar.addWidget(save_btn)

        layout.addLayout(bar)

    def _flash(self, message):
        """Show brief confirmation text that clears itself after a moment."""
        self.status_label.setText(message)
        # Parented, so it dies with the window instead of firing into a
        # deleted label when the window is closed within the delay.
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self.status_label.clear)
        timer.timeout.connect(timer.deleteLater)
        timer.start(2500)

    def closeEvent(self, event):
        """Tear the plots down before Qt destroys the window (the pole-zero
        axes are InfiniteLines); see ``src/diablos/gui/widgets/plot_teardown.py``."""
        close_plots(self)
        super().closeEvent(event)

    def _copy_code(self, formatter, language):
        QApplication.clipboard().setText(formatter(self.result))
        self._flash(tr("Copied {language} to clipboard", language=language))

    def _save_data(self):
        from diablos.gui.tools.file_dialogs import ask_save_path

        path = ask_save_path(
            self,
            tr("Save Linearized Model"),
            "linearized_model.mat",
            [
                (tr("MAT-file") + " (*.mat)", ".mat"),
                (tr("NumPy archive") + " (*.npz)", ".npz"),
            ],
        )
        if not path:
            return
        try:
            linearization_export.save_data(self.result, path)
        except Exception as exc:  # pragma: no cover - defensive
            QMessageBox.warning(self, tr("Save failed"), str(exc))
            return
        self._flash(tr("Saved {filename}", filename=os.path.basename(path)))

    # ------------------------------------------------------------------ error
    def _build_error_view(self, layout):
        msg = self.result.get("error") or tr("Linearization failed.")
        label = QLabel(str(msg))
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            f"color: {theme_manager.get_color('error').name()}; "
            f"font-size: {TYPE['body_strong']}pt; padding: 24px;"
        )
        layout.addWidget(label)

    # -------------------------------------------------------------- pole-zero
    def _build_pole_zero_tab(self):
        plot = pg.PlotWidget()
        self._style_plot(plot, tr("Pole-Zero Map"), tr("Real"), tr("Imaginary"))
        # Equal aspect so distances on the complex plane are not distorted.
        plot.getViewBox().setAspectLocked(True, ratio=1.0)
        plot.addLegend(
            offset=(10, 10), labelTextColor=theme_manager.get_color("text_primary").name()
        )

        if self.result.get("sample_time"):
            angle = np.linspace(0, 2 * np.pi, 361)
            plot.plot(
                np.cos(angle), np.sin(angle), pen=pg.mkPen("#8793a4", style=Qt.PenStyle.DashLine)
            )
        poles = self._as_xy(self.result.get("poles"))
        zeros = self._as_xy(self.result.get("zeros"))

        # Axes through the origin.
        plot.addItem(
            pg.InfiniteLine(
                angle=0, pen=pg.mkPen(theme_manager.get_color("text_secondary"), width=1)
            )
        )
        plot.addItem(
            pg.InfiniteLine(
                angle=90, pen=pg.mkPen(theme_manager.get_color("text_secondary"), width=1)
            )
        )

        if zeros.size:
            zero_item = pg.ScatterPlotItem(
                x=zeros[:, 0],
                y=zeros[:, 1],
                symbol="o",
                size=12,
                pen=pg.mkPen("#2878da", width=2),
                brush=None,
                name=tr("Zeros"),
            )
            plot.addItem(zero_item)

        if poles.size:
            pole_item = pg.ScatterPlotItem(
                x=poles[:, 0],
                y=poles[:, 1],
                symbol="x",
                size=14,
                pen=pg.mkPen("#dc455b", width=2),
                brush=pg.mkBrush("r"),
                name=tr("Poles"),
            )
            plot.addItem(pole_item)

        if not poles.size and not zeros.size:
            container = QWidget()
            box = QVBoxLayout()
            container.setLayout(box)
            box.addWidget(plot)
            box.addWidget(QLabel(tr("No poles or zeros to display.")))
            return container

        return plot

    # ------------------------------------------------------------------- bode
    def _build_bode_tab(self):
        container = QWidget()
        box = QVBoxLayout()
        container.setLayout(box)

        bode = self.result.get("bode")
        if not bode or not bode.get("w"):
            label = QLabel(tr("Designate input & output blocks to compute a Bode plot."))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            label.setStyleSheet(
                f"color: {theme_manager.get_color('text_disabled').name()}; "
                f"font-size: {TYPE['body_strong']}pt; padding: 24px;"
            )
            box.addWidget(label)
            return container

        w = np.asarray(bode.get("w", []), dtype=float)
        mag_db = np.asarray(bode.get("mag_db", []), dtype=float)
        phase_deg = np.asarray(bode.get("phase_deg", []), dtype=float)

        mag_plot = pg.PlotWidget()
        self._style_plot(
            mag_plot, tr("Magnitude (dB)"), tr("Frequency (rad/s)"), tr("Magnitude (dB)")
        )
        mag_plot.setLogMode(x=True, y=False)
        if w.size and mag_db.size:
            mag_plot.plot(w, mag_db, pen=pg.mkPen("#2878da", width=2))

        phase_plot = pg.PlotWidget()
        self._style_plot(phase_plot, tr("Phase (deg)"), tr("Frequency (rad/s)"), tr("Phase (deg)"))
        phase_plot.setLogMode(x=True, y=False)
        if w.size and phase_deg.size:
            phase_plot.plot(w, phase_deg, pen=pg.mkPen("#dc455b", width=2))

        # Share the x-axis so panning/zooming stays aligned across the pair.
        phase_plot.setXLink(mag_plot)

        for key, plot, color in (
            ("phase_crossover", phase_plot, "#dc455b"),
            ("gain_crossover", mag_plot, "#2878da"),
        ):
            freq = self.result.get(key)
            if freq and freq > 0:
                plot.addLine(x=np.log10(freq), pen=pg.mkPen(color, style=Qt.PenStyle.DashLine))
        box.addWidget(mag_plot)
        box.addWidget(phase_plot)
        return container

    # --------------------------------------------------------- time responses
    def _build_response_tab(self, key, title):
        """Build a time-response tab from result[key] = {"t":[...], "y":[...]}."""
        container = QWidget()
        box = QVBoxLayout()
        container.setLayout(box)

        data = self.result.get(key)
        if not data or not data.get("t"):
            label = QLabel(tr("Designate input & output blocks to compute the time response."))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            label.setStyleSheet(
                f"color: {theme_manager.get_color('text_disabled').name()}; "
                f"font-size: {TYPE['body_strong']}pt; padding: 24px;"
            )
            box.addWidget(label)
            return container

        t = np.asarray(data.get("t", []), dtype=float)
        y = np.asarray(data.get("y", []), dtype=float)

        plot = pg.PlotWidget()
        self._style_plot(plot, title, tr("Time (s)"), tr("Output"))
        if t.size and y.size:
            plot.plot(
                t,
                y,
                pen=pg.mkPen("#2878da", width=2),
                stepMode="right" if self.result.get("sample_time") else None,
            )
        box.addWidget(plot)
        return container

    # ---------------------------------------------------------------- summary
    def _build_summary_tab(self):
        text = QPlainTextEdit()
        text.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        text.setFont(mono)
        text.setPlainText(self._compose_summary_text())
        return text

    def _compose_summary_text(self):
        r = self.result
        lines = []

        summary = r.get("summary")
        if summary:
            lines.append(str(summary))
            lines.append("")

        n_states = r.get("n_states")
        if n_states is not None and not (summary and r.get("stability")):
            lines.append(tr("States: {n}", n=n_states))
        state_names = r.get("state_names") or []
        if state_names:
            lines.append(tr("State names: {names}", names=", ".join(map(str, state_names))))
        input_names = r.get("input_names") or []
        if input_names:
            lines.append(tr("Inputs:  {names}", names=", ".join(map(str, input_names))))
        output_names = r.get("output_names") or []
        if output_names:
            lines.append(tr("Outputs: {names}", names=", ".join(map(str, output_names))))
        lines.append("")

        # State-space matrices.
        for key in ("A", "B", "C", "D"):
            mat = r.get(key)
            block = self._format_matrix(key, mat)
            if block:
                lines.append(block)
                lines.append("")

        # The controller already includes these in its summary. Fall back
        # to individual fields for legacy callers that have no full report.
        if not (summary and r.get("stability")):
            # Stability / poles.
            is_stable = r.get("is_stable")
            if is_stable is not None and not r.get("stability"):
                lines.append(tr("Stable: {value}", value=tr("yes") if is_stable else tr("no")))

            tcs = r.get("time_constants") or []
            if tcs:
                lines.append(
                    tr(
                        "Time constants: {values}",
                        values=", ".join(f"{float(t):.4g}" for t in tcs),
                    )
                )

            modes = r.get("oscillatory_modes") or []
            if modes:
                lines.append(tr("Oscillatory modes:"))
                for m in modes:
                    wn = m.get("omega_n")
                    zeta = m.get("zeta")
                    period = m.get("period")
                    lines.append(
                        "  "
                        + ", ".join(
                            part
                            for part in (
                                f"wn={float(wn):.4g}" if wn is not None else None,
                                f"zeta={float(zeta):.4g}" if zeta is not None else None,
                                f"T={float(period):.4g}" if period is not None else None,
                            )
                            if part is not None
                        )
                    )

            # Stability margins.
            margin_lines = []
            gm = r.get("gain_margin_db")
            if gm is not None:
                gco = r.get("gain_crossover")
                suffix = tr(" @ {v} rad/s", v="{:.4g}".format(gco)) if gco is not None else ""
                margin_lines.append(
                    "  " + tr("Gain margin:  {v} dB{suffix}", v="{:.4g}".format(gm), suffix=suffix)
                )
            pm = r.get("phase_margin_deg")
            if pm is not None:
                pco = r.get("phase_crossover")
                suffix = tr(" @ {v} rad/s", v="{:.4g}".format(pco)) if pco is not None else ""
                margin_lines.append(
                    "  " + tr("Phase margin: {v} deg{suffix}", v="{:.4g}".format(pm), suffix=suffix)
                )
            if margin_lines:
                lines.append("")
                lines.append(tr("Stability margins:"))
                lines.extend(margin_lines)

            # Transfer function.
            num = r.get("tf_num")
            den = r.get("tf_den")
            if num is not None and den is not None:
                lines.append("")
                lines.append(tr("Transfer function:"))
                lines.append("  num: " + self._format_coeffs(num))
                lines.append("  den: " + self._format_coeffs(den))

            # Controllability / observability.
            co_lines = []
            ctrl = r.get("controllable")
            if ctrl is not None:
                co_lines.append(
                    "  " + tr("Controllable: {value}", value=tr("yes") if ctrl else tr("no"))
                )
            obs = r.get("observable")
            if obs is not None:
                co_lines.append(
                    "  " + tr("Observable:   {value}", value=tr("yes") if obs else tr("no"))
                )
            if co_lines:
                lines.append("")
                lines.extend(co_lines)

        # Operating point.
        op = r.get("operating_point") or {}
        if op:
            lines.append("")
            lines.append(tr("Operating point:"))
            for name, val in op.items():
                lines.append(f"  {name} = {self._format_scalar(val)}")

        return "\n".join(lines).rstrip()

    # ----------------------------------------------------------- helpers/util
    @staticmethod
    def _as_xy(points):
        """Coerce a [[re, im], ...] list into an (N, 2) float array."""
        if points is None:
            return np.empty((0, 2), dtype=float)
        arr = np.asarray(points, dtype=float)
        if arr.size == 0:
            return np.empty((0, 2), dtype=float)
        arr = np.atleast_2d(arr)
        if arr.shape[1] < 2:
            # Real-only list -> pad imaginary parts with zeros.
            arr = np.column_stack([arr[:, 0], np.zeros(arr.shape[0])])
        return arr[:, :2]

    @staticmethod
    def _style_plot(plot, title, xlabel, ylabel):
        ink = theme_manager.get_color("text_primary").name()
        plot.setBackground(theme_manager.get_color("canvas_background"))
        plot.showGrid(x=True, y=True, alpha=0.18)
        plot.setTitle(title, color=ink)
        for axis, label in (("bottom", xlabel), ("left", ylabel)):
            plot.setLabel(axis, label, color=ink)
            plot.getAxis(axis).enableAutoSIPrefix(False)
            plot.getAxis(axis).setPen(theme_manager.get_color("text_secondary"))
            plot.getAxis(axis).setTextPen(ink)

    @staticmethod
    def _format_scalar(val):
        try:
            f = float(np.asarray(val).flatten()[0]) if np.ndim(val) else float(val)
            return f"{f:.4g}"
        except (TypeError, ValueError):
            return str(val)

    @staticmethod
    def _format_coeffs(coeffs):
        try:
            flat = np.atleast_1d(np.asarray(coeffs, dtype=float)).flatten()
            return "[" + ", ".join(f"{c:.4g}" for c in flat) + "]"
        except (TypeError, ValueError):
            return str(coeffs)

    @classmethod
    def _format_matrix(cls, name, mat):
        """Render a 2-D matrix as ``name =`` followed by aligned rows.

        Returns an empty string for empty/absent matrices.
        """
        if mat is None:
            return ""
        arr = np.asarray(mat, dtype=float)
        if arr.size == 0:
            return ""
        arr = np.atleast_2d(arr)
        # Format every cell, then pad to a common column width for alignment.
        cells = [[f"{v:.4g}" for v in row] for row in arr]
        width = max((len(c) for row in cells for c in row), default=1)
        body = []
        for row in cells:
            body.append("  [" + "  ".join(c.rjust(width) for c in row) + "]")
        return f"{name} =\n" + "\n".join(body)
