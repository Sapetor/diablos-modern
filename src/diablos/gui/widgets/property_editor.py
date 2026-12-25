"""
Property Editor Widget for DiaBloS

Upgraded with 7 UI improvements:
1. Generic choices support (any param with 'choices' metadata)
2. Per-parameter doc tooltips
3. Block identity header (type, category, ports)
4. Collapsible parameter groups
5. Slider + spinbox for bounded floats
6. Reset-to-default buttons per parameter
7. Inline validation messages
"""

import logging
import ast
import math
import os
import sys
from collections import OrderedDict
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QLabel,
    QLineEdit,
    QComboBox,
    QCheckBox,
    QFrame,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QHBoxLayout,
    QToolButton,
    QWidget,
    QSlider,
    QPushButton,
    QSizePolicy,
    QStyle,
)
from PyQt6.QtCore import pyqtSignal, Qt, QSize
from PyQt6.QtGui import QColor, QFont, QPalette
from diablos.gui.themes.theme_manager import theme_manager
from diablos.gui.transfer_labels import TransferLabel, transfer_terms
from diablos.core.workspace import WorkspaceManager
from diablos.core.i18n import tr, tr_noop

logger = logging.getLogger(__name__)

# Param grouping constants
ADVANCED_PARAM_NAMES = frozenset({"sampling_time", "method", "verify_mode"})
LIMIT_PARAM_NAMES = frozenset(
    {"min", "max", "u_min", "u_max", "limit_output", "rising_slew", "falling_slew"}
)
NO_SLIDER_PARAMS = frozenset({"init_conds", "init_temp", "init_amplitude", "N", "Nx", "Ny"})

# Sink-block scratch state (Scope/Export/FieldScope sample buffers).
# Public-keyed so the simulation engine and plotter can share the convention,
# but never user-editable, so we hide them from the property panel.
_HIDDEN_SCRATCH_KEYS = frozenset({"vector", "vec_dim", "vec_labels"})


def _is_internal_param(key: str) -> bool:
    return key.startswith("_") or key in _HIDDEN_SCRATCH_KEYS


def _block_mask(block):
    """Mask definition of ``block``, or None (never raises into the panel)."""
    try:
        from diablos.core.masks import get_mask

        return get_mask(block)
    except Exception:
        logger.debug("Mask lookup failed for the property panel", exc_info=True)
        return None


def _mask_parameters(mask):
    from diablos.core.masks import mask_parameters

    return mask_parameters(mask)


class CollapsibleSection(QWidget):
    """A collapsible section with toggle arrow and content area."""

    def __init__(self, title, parent=None, expanded=True):
        super().__init__(parent)
        main = QVBoxLayout(self)
        main.setContentsMargins(0, 2, 2, 2)
        main.setSpacing(0)

        self.toggle_btn = QToolButton()
        self.toggle_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_btn.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.toggle_btn.setText(f"  {title}")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(expanded)
        self.toggle_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.toggle_btn.setMinimumHeight(34)
        self.toggle_btn.clicked.connect(self._toggle)
        main.addWidget(self.toggle_btn)

        # Parent to self so content is never a top-level window; calling
        # setVisible() on a parentless QWidget flashes default 640x480 native
        # chrome on Windows 11.
        self.content = QWidget(self)
        self.content_layout = QFormLayout(self.content)
        self.content_layout.setContentsMargins(2, 2, 2, 2)
        self.content_layout.setSpacing(4)
        self.content_layout.setVerticalSpacing(6)
        self.content_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.content_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.content_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        main.addWidget(self.content)
        self.content.setVisible(expanded)

    def _toggle(self, checked):
        self.toggle_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)
        self.content.setVisible(checked)

    def addRow(self, label, widget):
        self.content_layout.addRow(label, widget)

    def update_theme(self, colors):
        self.toggle_btn.setStyleSheet(f"""
            QToolButton {{
                background-color: {colors["surface_variant"]};
                color: {colors["text_primary"]};
                border: none;
                border-radius: 4px;
                font-weight: bold;
                font-size: 12px;
                text-align: left;
                padding: 6px 4px 6px 4px;
            }}
            QToolButton:hover {{
                background-color: {colors["border"]};
            }}
        """)


class SliderSpinBox(QWidget):
    """Composite widget: horizontal slider paired with a QDoubleSpinBox."""

    editingFinished = pyqtSignal()

    def __init__(self, value=0.0, min_val=0.0, max_val=10.0, decimals=4, parent=None):
        super().__init__(parent)
        self._min = min_val
        self._max = max_val
        self._steps = 1000

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self._steps)
        self.slider.setValue(self._float_to_slider(value))
        self.slider.setMinimumWidth(40)
        self.slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.slider, stretch=1)

        self.spinbox = QDoubleSpinBox()
        self.spinbox.setRange(-1e15, 1e15)
        self.spinbox.setDecimals(decimals)
        self.spinbox.setValue(value)
        self.spinbox.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        self.spinbox.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.spinbox.setFixedWidth(78)
        layout.addWidget(self.spinbox, stretch=0)

        self.slider.valueChanged.connect(self._on_slider_moved)
        self.slider.sliderReleased.connect(self._on_slider_released)
        self.spinbox.editingFinished.connect(self._on_spinbox_finished)

    def _float_to_slider(self, val):
        if self._max == self._min:
            return 0
        ratio = max(0.0, min(1.0, (val - self._min) / (self._max - self._min)))
        return int(ratio * self._steps)

    def _slider_to_float(self, pos):
        return self._min + (pos / self._steps) * (self._max - self._min)

    def _on_slider_moved(self, pos):
        val = self._slider_to_float(pos)
        self.spinbox.blockSignals(True)
        self.spinbox.setValue(val)
        self.spinbox.blockSignals(False)

    def _on_slider_released(self):
        self.editingFinished.emit()

    def _on_spinbox_finished(self):
        val = self.spinbox.value()
        clamped = max(self._min, min(self._max, val))
        self.slider.blockSignals(True)
        self.slider.setValue(self._float_to_slider(clamped))
        self.slider.blockSignals(False)
        self.editingFinished.emit()

    def value(self):
        return self.spinbox.value()

    def setValue(self, val):
        self.spinbox.blockSignals(True)
        self.spinbox.setValue(val)
        self.spinbox.blockSignals(False)
        self.slider.blockSignals(True)
        self.slider.setValue(self._float_to_slider(val))
        self.slider.blockSignals(False)

    def setToolTip(self, tip):
        super().setToolTip(tip)
        self.spinbox.setToolTip(tip)

    def toolTip(self):
        return self.spinbox.toolTip()

    def update_theme(self, colors):
        self.spinbox.setStyleSheet(f"""
            QDoubleSpinBox {{
                background-color: {colors["input_bg"]};
                color: {colors["text"]};
                border: 1px solid {colors["border"]};
                border-radius: 4px;
                padding: 2px 4px;
                selection-background-color: {colors["accent"]};
                selection-color: white;
            }}
            QDoubleSpinBox:focus {{
                border: 2px solid {colors["accent"]};
                padding: 1px 3px;
            }}
        """)
        self.slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                background: {colors["border"]};
                height: 4px;
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {colors["accent"]};
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }}
            QSlider::sub-page:horizontal {{
                background: {colors["accent"]};
                border-radius: 2px;
            }}
        """)


class PropertyEditor(QFrame):
    """A widget that dynamically creates a form to edit block properties."""

    property_changed = pyqtSignal(str, str, object)
    pin_to_tuning = pyqtSignal(object, str)  # (block, param_name)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PropertyEditor")
        # The edited diagram's Workspace (set by the layout manager to
        # ``window.dsim.workspace``); None falls back to the process default.
        self.workspace = None
        self.setFrameStyle(QFrame.Shape.StyledPanel)
        self.setAutoFillBackground(True)

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(2, 4, 2, 4)
        self._main_layout.setSpacing(6)
        self._main_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.logger = logging.getLogger(__name__)
        self.block = None
        self._widgets = {}  # key -> (editor, reset_btn, val_label)
        self._pin_btns = {}  # key -> QPushButton (only for params with sliders)
        self._defaults = {}  # key -> default value
        self._sections = []  # CollapsibleSection references
        self._mask = None  # Mask definition of the selected block, if masked
        self._pending_submit = {}  # QLineEdit -> submit callable, flushed on block switch
        # Diagram-inspector context (V1 empty-state): set by main_window.
        self._dsim = None
        self._main_window = None
        self._rebuilding_theme = False
        # TODO(multi-select V3): drop a richer multi-block view here. For now the
        # selection model already routes only the first block via set_block(), so
        # the empty-state view shows the diagram and the block-state view shows
        # the single-block form — no regression vs. previous behavior.

        theme_manager.theme_changed.connect(self._update_theme)
        self._update_theme()

    def set_diagram_context(self, dsim, main_window=None):
        """Wire the inspector to the application so the V1 empty-state view
        can read solver settings, workspace vars, recent runs, validation."""
        self._dsim = dsim
        self._main_window = main_window
        # Re-render the empty state if no block is selected
        if self.block is None:
            self._clear_form()
            self._show_diagram_inspector()

    def _flush_pending_edits(self):
        """Submit any in-progress QLineEdit edits before the form is rebuilt.

        editingFinished commits edits on focus loss, but switching blocks via
        a canvas click can clear and rebuild the form before that signal is
        delivered, so we flush modified line edits here as a safety net.
        Only QLineEdit needs this — QSpinBox/QDoubleSpinBox/QComboBox/
        QCheckBox all commit reliably via their own signals. Flushing
        those here would emit spurious property_changed events for the
        previously-selected block every time the user clicks another
        block, because submit_fn would fire for every visible widget
        regardless of whether the user edited it."""
        for widget, submit_fn in list(self._pending_submit.items()):
            try:
                if isinstance(widget, QLineEdit) and widget.isModified():
                    submit_fn()
            except RuntimeError:
                pass  # Widget already deleted

    # ── Public API ──────────────────────────────────────────────

    def _workspace(self):
        """The edited diagram's workspace (process default when unset)."""
        ws = getattr(self, "workspace", None)
        return ws if ws is not None else WorkspaceManager()

    def set_block(self, block):
        """Set the block to be edited and create the property form."""
        self._flush_pending_edits()
        self.block = block
        self._clear_form()
        if self.block is None:
            if self._dsim is not None:
                self._show_diagram_inspector()
            else:
                self._show_placeholder()
        else:
            self._create_form()
            self._create_connections_section()
        self.updateGeometry()

    # ── Form lifecycle ──────────────────────────────────────────

    def _clear_form(self):
        while self._main_layout.count():
            child = self._main_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
            elif child.layout():
                self._clear_sub_layout(child.layout())
        self._widgets.clear()
        self._pin_btns.clear()
        self._defaults.clear()
        self._sections.clear()
        self._pending_submit.clear()
        self._mask = None

    def _clear_sub_layout(self, layout):
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
            elif child.layout():
                self._clear_sub_layout(child.layout())

    def _show_placeholder(self):
        placeholder = QLabel(tr("Select a block to view its properties."))
        placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder.setWordWrap(True)
        text_color = theme_manager.get_color("text_secondary").name()
        placeholder.setStyleSheet(f"color: {text_color}; padding: 20px;")
        self._main_layout.addWidget(placeholder)

    # ── Diagram inspector (V1 empty-state) ────────────────────────

    def refresh_diagram_inspector(self):
        """Re-render the empty-selection diagram view (after load/new/edit)."""
        if self.block is None and self._dsim is not None:
            self._clear_form()
            self._show_diagram_inspector()

    def _show_diagram_inspector(self):
        """Render the V1 'diagram defaults' view when no block is selected.

        Sections: header, Solver, Workspace, Recent runs, Validation.
        All values are best-effort read from dsim — missing data is hidden,
        not stubbed, so the view is honest about what's available.
        """
        text_primary = theme_manager.get_color("text_primary").name()
        text_secondary = theme_manager.get_color("text_secondary").name()
        text_disabled = theme_manager.get_color("text_disabled").name()
        success = theme_manager.get_color("success").name()
        warning = theme_manager.get_color("warning").name()
        error = theme_manager.get_color("error").name()

        # ── Header
        header = QWidget()
        h_lay = QVBoxLayout(header)
        h_lay.setContentsMargins(8, 6, 8, 8)
        h_lay.setSpacing(2)

        eyebrow = QLabel(tr("DIAGRAM"))
        ef = eyebrow.font()
        ef.setPointSize(8)
        ef.setBold(True)
        eyebrow.setFont(ef)
        self._apply_label_color(eyebrow, text_disabled)
        h_lay.addWidget(eyebrow)

        path_getter = getattr(self._main_window, "_current_diagram_path", None)
        filepath = path_getter() if callable(path_getter) else None
        name = os.path.splitext(os.path.basename(filepath))[0] if filepath else tr("untitled")
        title = QLabel(name)
        tf = title.font()
        tf.setPointSize(13)
        tf.setBold(True)
        title.setFont(tf)
        self._apply_label_color(title, text_primary)
        h_lay.addWidget(title)

        blocks = list(getattr(self._dsim, "blocks_list", []) or [])
        wires = list(getattr(self._dsim, "line_list", []) or [])
        sub = QLabel(
            tr("{n_blocks} blocks · {n_wires} wires", n_blocks=len(blocks), n_wires=len(wires))
        )
        sf = sub.font()
        sf.setPointSize(10)
        sub.setFont(sf)
        self._apply_label_color(sub, text_secondary)
        h_lay.addWidget(sub)

        self._main_layout.addWidget(header)

        # ── Solver section
        sec = CollapsibleSection(tr("Solver"), expanded=True)
        self._sections.append(sec)

        # Reflect the live DSim simulation parameters (set via the run dialog).
        solver_fields = []
        # Method. "auto" is a stored setting rather than a scheme, so say what
        # it will actually run instead of leaving the reader to guess.
        from diablos.core.engine.compiled_runner import AUTO_RESOLVED_METHOD, AUTO_SOLVER_METHOD

        method = getattr(self._dsim, "solver_method", "RK45")
        if str(method).strip().lower() == AUTO_SOLVER_METHOD:
            method = tr("auto ({resolved})", resolved=AUTO_RESOLVED_METHOD)
        solver_fields.append((tr("Method"), method))
        # Step / duration
        sim_dt = getattr(self._dsim, "sim_dt", None)
        sim_time = getattr(self._dsim, "sim_time", None)
        if sim_dt is not None:
            solver_fields.append((tr("Step size"), f"{sim_dt} s"))
        if sim_time is not None:
            solver_fields.append((tr("Duration"), f"{sim_time} s"))
        # Tolerances (relevant to adaptive solvers)
        for attr, label in [("rtol", "rtol"), ("atol", "atol")]:
            if hasattr(self._dsim, attr):
                solver_fields.append((label, str(getattr(self._dsim, attr))))
        # Fast solver
        fast = getattr(self._main_window, "use_fast_solver", False) if self._main_window else False
        solver_fields.append((tr("Fast solver"), tr("✓ on") if fast else tr("off")))
        # Zero-crossing detection (fast solver only)
        zc = getattr(self._dsim, "zero_crossing", True)
        solver_fields.append((tr("Zero crossings"), tr("✓ on") if zc else tr("off")))
        # Last-run rows: why the compiled path was declined (if it was), and
        # the stiffness verdict (see solver_diagnostics.estimate_stiffness).
        # Both are hidden rather than stubbed when there is nothing to say.
        solver_fields.extend(self._last_run_rows())

        for k, v in solver_fields:
            sec.addRow(
                self._mk_kv_label(k, text_secondary), self._mk_kv_value(v, text_primary, mono=True)
            )
        self._main_layout.addWidget(sec)

        # ── Workspace
        wsec = CollapsibleSection(tr("Workspace"), expanded=True)
        self._sections.append(wsec)
        try:
            ws = self._workspace().variables or {}
        except Exception as e:
            self.logger.debug("workspace read failed: %s", e)
            ws = {}
        if not ws:
            empty = QLabel(tr("(no workspace variables)"))
            self._apply_label_color(empty, text_disabled)
            wsec.addRow("", empty)
        else:
            # Show up to 12 — past that, link to the workspace editor
            for k, v in list(ws.items())[:12]:
                wsec.addRow(
                    self._mk_kv_label(k, text_secondary),
                    self._mk_kv_value(str(v), text_primary, mono=True),
                )
            if len(ws) > 12:
                more = QLabel(tr("… +{count} more", count=len(ws) - 12))
                self._apply_label_color(more, text_disabled)
                wsec.addRow("", more)
        self._main_layout.addWidget(wsec)

        # ── Recent runs
        history = []
        plotter = getattr(self._dsim, "scope_plotter", None)
        if plotter is not None:
            history = list(
                getattr(plotter, "run_history", None)
                or getattr(self._dsim, "run_history", None)
                or []
            )
        if history:
            rsec = CollapsibleSection(tr("Recent runs"), expanded=False)
            self._sections.append(rsec)
            for i, run in enumerate(reversed(history[-4:])):
                label = getattr(run, "label", None) or tr("Run {n}", n=len(history) - i)
                rsec.addRow(
                    self._mk_kv_label(str(label), text_secondary),
                    self._mk_kv_value("", text_disabled, mono=True),
                )
            self._main_layout.addWidget(rsec)

        # ── Validation
        try:
            errors = []
            validator = getattr(self._dsim, "diagram_validator", None)
            if validator is not None and hasattr(validator, "validate"):
                errors = list(validator.validate() or [])
        except Exception as e:
            self.logger.debug("validator failed: %s", e)
            errors = []
        if errors:
            vsec = CollapsibleSection(tr("Validation"), expanded=True)
            self._sections.append(vsec)
            for err in errors[:10]:
                sev_raw = getattr(err, "severity", None)
                sev = (sev_raw.value if hasattr(sev_raw, "value") else str(sev_raw or "")).lower()
                color = error if "error" in sev else warning if "warn" in sev else success
                dot = QLabel("●")
                dot.setStyleSheet(f"color: {color};")
                msg = QLabel(getattr(err, "message", str(err)))
                msg.setWordWrap(True)
                msg.setStyleSheet(f"color: {text_primary}; font-size: 10pt;")
                vsec.addRow(dot, msg)
            self._main_layout.addWidget(vsec)
        elif blocks:
            # No issues — show the "all good" confirmation
            vsec = CollapsibleSection(tr("Validation"), expanded=False)
            self._sections.append(vsec)
            ok = QLabel(tr("✓ no issues detected"))
            ok.setStyleSheet(f"color: {success}; padding: 2px;")
            vsec.addRow("", ok)
            self._main_layout.addWidget(vsec)

        self._main_layout.addStretch(1)
        self._update_theme()

    def _last_run_rows(self):
        """``(label, value)`` rows about the most recent run.

        Two things worth knowing that are otherwise only in the log: whether the
        fast solver declined the diagram (and which block did it), and the
        stiffness verdict. Each row is omitted when there is nothing to say —
        no stubs, so the panel stays honest about what it knows.
        """
        engine = getattr(self._dsim, "engine", None)
        rows = []

        reason = getattr(engine, "get_compile_fallback_reason", None)
        if callable(reason):
            try:
                text = reason()
            except Exception as e:  # noqa: BLE001 - an inspector row must not break the panel
                self.logger.debug("compile fallback read failed: %s", e)
                text = None
            if text:
                rows.append((tr("interpreter_because"), str(text)))

        rows.extend(self._stiffness_rows(engine))
        return rows

    def _stiffness_rows(self, engine):
        """``(label, value)`` rows describing the last run's stiffness verdict.

        Empty whenever the heuristic did not apply: the interpreter ran, the
        method was fixed-step or already implicit, or the diagram has no states.
        """
        getter = getattr(engine, "get_solver_diagnostics", None)
        if not callable(getter):
            return []
        try:
            stiffness = (getter() or {}).get("stiffness")
        except Exception as e:  # noqa: BLE001 - an inspector row must not break the panel
            self.logger.debug("solver diagnostics read failed: %s", e)
            return []
        if not stiffness:
            return []

        if stiffness.get("suspected"):
            verdict = tr(
                "suspected — try {method}",
                method=stiffness.get("suggested_method", "LSODA"),
            )
        else:
            verdict = tr("not detected")
        rows = [(tr("stiffness"), verdict)]

        index = stiffness.get("stiffness_index")
        if index is not None:
            # Numbers pre-formatted so the catalog key keeps plain {named}
            # placeholders (see tests/unit/test_locale_catalog_complete.py).
            rows.append(
                (
                    tr("stiffness_detail"),
                    tr(
                        "{steps} steps/sample, rate×dt {index}",
                        steps="{:.1f}".format(stiffness.get("work_ratio", 0.0)),
                        index="{:.3g}".format(index),
                    ),
                )
            )
        return rows

    @staticmethod
    def _apply_label_color(lbl, hex_color):
        """Force a label's text color via three independent mechanisms.

        QSS-only failed in practice: a parent's `PropertyEditor QLabel`
        descendant rule beat the per-label `setStyleSheet("color: ...")` on
        Windows even when the inline rule used the same id selector.
        Belt-and-suspenders: inline stylesheet + palette WindowText/Text +
        WA_StyledBackground so QStyle honors the palette.
        """
        c = QColor(hex_color)
        pal = lbl.palette()
        pal.setColor(QPalette.ColorRole.WindowText, c)
        pal.setColor(QPalette.ColorRole.Text, c)
        lbl.setPalette(pal)
        lbl.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        lbl.setStyleSheet(f"color: {hex_color}; background: transparent;")

    def _mk_kv_label(self, text, color):
        lbl = QLabel(text)
        lbl.setObjectName("KvLabel")
        f = lbl.font()
        # Segoe UI 10pt regular with ClearType renders much thinner than
        # San Francisco at the same size on macOS — same color, less ink,
        # reads as "pale". Bump weight + size on Windows to match the
        # perceived weight Mac users see.
        if sys.platform.startswith("win"):
            f.setPointSize(10)
            f.setWeight(QFont.Weight.Medium)
        else:
            f.setPointSize(10)
        lbl.setFont(f)
        self._apply_label_color(lbl, color)
        return lbl

    def _mk_kv_value(self, text, color, mono=False):
        lbl = QLabel(text)
        lbl.setObjectName("KvValue")
        if mono:
            primary = "Consolas" if sys.platform.startswith("win") else "Menlo"
            f = QFont(primary)
            f.setStyleHint(QFont.StyleHint.Monospace)
            if sys.platform.startswith("win"):
                f.setPointSize(10)
                f.setWeight(QFont.Weight.Medium)
            else:
                f.setPointSize(9)
            f.setFamilies(
                [
                    primary,
                    "Menlo",
                    "Consolas",
                    "JetBrains Mono",
                    "DejaVu Sans Mono",
                    "monospace",
                ]
            )
            lbl.setFont(f)
        elif sys.platform.startswith("win"):
            f = lbl.font()
            f.setWeight(QFont.Weight.Medium)
            lbl.setFont(f)
        self._apply_label_color(lbl, color)
        return lbl

    # ── Connections section (V2 block view) ───────────────────────

    def _create_connections_section(self):
        """Show `in[i] ← src` and `out[i] → dst` rows for the selected block.

        Best-effort: reads from `dsim.line_list`. Skips silently if line schema
        doesn't match what we expect (different DSim build).
        """
        if self.block is None or self._dsim is None:
            return
        try:
            lines = list(getattr(self._dsim, "line_list", []) or [])
            name = getattr(self.block, "name", None)
            if not name:
                return
            inbound = []
            outbound = []
            for line in lines:
                src_name = getattr(line, "srcblock", None) or getattr(
                    getattr(line, "src_block", None), "name", None
                )
                dst_name = getattr(line, "dstblock", None) or getattr(
                    getattr(line, "dst_block", None), "name", None
                )
                src_port = getattr(line, "srcport", getattr(line, "src_port", 0))
                dst_port = getattr(line, "dstport", getattr(line, "dst_port", 0))
                if dst_name == name:
                    inbound.append((dst_port, src_name, src_port))
                if src_name == name:
                    outbound.append((src_port, dst_name, dst_port))
            if not inbound and not outbound:
                return

            sec = CollapsibleSection(tr("Connections"), expanded=False)
            self._sections.append(sec)
            text_secondary = theme_manager.get_color("text_secondary").name()
            text_primary = theme_manager.get_color("text_primary").name()

            for port, peer, peer_port in sorted(inbound):
                sec.addRow(
                    self._mk_kv_label(f"in[{port}]", text_secondary),
                    self._mk_kv_value(f"← {peer}.out[{peer_port}]", text_primary, mono=True),
                )
            for port, peer, peer_port in sorted(outbound):
                sec.addRow(
                    self._mk_kv_label(f"out[{port}]", text_secondary),
                    self._mk_kv_value(f"→ {peer}.in[{peer_port}]", text_primary, mono=True),
                )
            self._main_layout.addWidget(sec)
            self._update_theme()
        except Exception as e:  # do not break the inspector for unknown DSim line shapes
            self.logger.debug("Could not build connections section: %s", e)

    # ── Form creation ───────────────────────────────────────────

    def _create_form(self):
        if not hasattr(self.block, "params"):
            return

        # A masked subsystem presents its mask's parameters (in the order the
        # mask declares them), not the container's raw internals.
        self._mask = _block_mask(self.block)

        self._create_block_header()
        self.transfer_preview = None
        if getattr(self.block, "block_fn", "") in ("TranFn", "DiscreteTranFn"):
            self.transfer_preview = TransferLabel(self._transfer_terms(), self)
            self._main_layout.addWidget(self.transfer_preview)
        self._create_name_field()
        self._create_port_count_field()

        if self._mask is not None:
            keys = [
                spec["name"]
                for spec in _mask_parameters(self._mask)
                if spec["name"] in self.block.params
            ]
        else:
            keys = [k for k in self.block.params.keys() if not _is_internal_param(k)]
            keys += list(self._missing_params())
        groups = self._categorize_params(keys)

        for group_name, group_keys in groups.items():
            if not group_keys:
                continue
            expanded = group_name == "Parameters"
            section = CollapsibleSection(tr(group_name), expanded=expanded)
            self._sections.append(section)
            for key in group_keys:
                self._add_param_row(section, key)
            self._main_layout.addWidget(section)

        self._create_doc_section()
        self._main_layout.addStretch(1)
        self._update_theme()

    def _missing_params(self):
        """Editable parameters the loaded file does not have (``{name: default}``)."""
        getter = getattr(self.block, "params_missing_from_file", None)
        missing = getter() if callable(getter) else {}
        return missing if isinstance(missing, dict) else {}

    def _transfer_terms(self):
        params = self.block.params
        variable = "z" if self.block.block_fn == "DiscreteTranFn" else "s"
        return transfer_terms(params.get("numerator"), params.get("denominator"), variable)

    def _create_block_header(self):
        """Block identity: type name, category badge, port count."""
        header = QWidget()
        h_layout = QVBoxLayout(header)
        h_layout.setContentsMargins(0, 0, 0, 4)
        h_layout.setSpacing(4)

        if self._mask is not None:
            type_name = self._mask.get("name") or tr("Masked Subsystem")
        else:
            type_name = getattr(self.block, "block_fn", None) or getattr(
                self.block, "name", "Block"
            )
        text_color = theme_manager.get_color("text_primary").name()
        if self._mask is None and type_name == "TranFn":
            type_name = tr("Transfer Function")
        elif self._mask is None and type_name == "DiscreteTranFn":
            type_name = tr("Discrete Transfer Function")
        type_label = QLabel(type_name)
        type_label.setWordWrap(True)
        type_label.setStyleSheet(f"color: {text_color}; font-weight: bold; font-size: 14px;")
        h_layout.addWidget(type_label)

        info_row = QHBoxLayout()
        info_row.setSpacing(8)

        category = (self._mask or {}).get("category") or getattr(self.block, "category", None)
        if category:
            # category is a registry/lookup key (an identifier), never translated
            # itself — only the displayed text is passed through tr() here.
            badge = QLabel(tr(category))
            block_color = getattr(self.block, "color", "gray")
            bg_hex = self._color_name_to_hex(block_color, alpha=0.25)
            fg_hex = self._color_name_to_hex(block_color)
            badge.setStyleSheet(f"""
                background-color: {bg_hex};
                color: {fg_hex};
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: bold;
            """)
            info_row.addWidget(badge)

        block_inst = getattr(self.block, "block_instance", None)
        if block_inst:
            n_in = len(getattr(block_inst, "inputs", []))
            n_out = len(getattr(block_inst, "outputs", []))
            sec_color = theme_manager.get_color("text_secondary").name()
            port_label = QLabel(tr("{n_in} in \u2192 {n_out} out", n_in=n_in, n_out=n_out))
            port_label.setStyleSheet(f"color: {sec_color}; font-size: 11px;")
            info_row.addWidget(port_label)

        info_row.addStretch(1)
        h_layout.addLayout(info_row)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        line.setStyleSheet(f"background-color: {theme_manager.get_color('border_primary').name()};")
        h_layout.addWidget(line)

        self._main_layout.addWidget(header)

    def _create_name_field(self):
        text_color = theme_manager.get_color("text_primary").name()
        row = QHBoxLayout()
        row.setSpacing(6)

        name_label = QLabel(tr("Name:"))
        name_label.setStyleSheet(f"color: {text_color}; font-weight: bold; font-size: 12px;")
        row.addWidget(name_label)

        name_edit = QLineEdit(self.block.username)
        self._apply_widget_sizing(name_edit)
        name_edit.setPlaceholderText(tr("Custom display name"))
        name_edit.setToolTip(tr("Set a custom display name (leave empty or '--' to reset)"))
        name_edit.editingFinished.connect(lambda: self._on_name_changed(name_edit))
        row.addWidget(name_edit, stretch=1)

        self._main_layout.addLayout(row)

    def _create_port_count_field(self):
        """Add an Inputs / Outputs spinner for blocks that support variable port counts."""
        io_edit = getattr(self.block, "io_edit", "none")
        if io_edit in ("none", False, None):
            return

        text_color = theme_manager.get_color("text_primary").name()

        if io_edit in ("input", "both"):
            row = QHBoxLayout()
            row.setSpacing(6)
            label = QLabel(tr("Inputs:"))
            label.setStyleSheet(f"color: {text_color}; font-weight: bold; font-size: 12px;")
            row.addWidget(label)

            sb = QSpinBox()
            sb.setRange(1, 20)
            sb.setValue(self.block.in_ports)
            self._apply_widget_sizing(sb)
            sb.editingFinished.connect(lambda: self._on_port_count_changed("_inputs_", sb.value()))
            row.addWidget(sb, stretch=1)
            self._main_layout.addLayout(row)

        if io_edit in ("output", "both"):
            row = QHBoxLayout()
            row.setSpacing(6)
            label = QLabel(tr("Outputs:"))
            label.setStyleSheet(f"color: {text_color}; font-weight: bold; font-size: 12px;")
            row.addWidget(label)

            sb = QSpinBox()
            sb.setRange(1, 20)
            sb.setValue(self.block.out_ports)
            self._apply_widget_sizing(sb)
            sb.editingFinished.connect(lambda: self._on_port_count_changed("_outputs_", sb.value()))
            row.addWidget(sb, stretch=1)
            self._main_layout.addLayout(row)

    def _on_port_count_changed(self, prop_name, new_value):
        """Handle port count changes from the property editor."""
        if self.block is None:
            return
        block_name = getattr(self.block, "name", "Unknown")
        self.property_changed.emit(block_name, prop_name, new_value)
        if getattr(self, "transfer_preview", None) and prop_name in ("numerator", "denominator"):
            self.transfer_preview.set_terms(self._transfer_terms())

    # ── Parameter categorization (#4) ───────────────────────────

    def _categorize_params(self, keys):
        groups = OrderedDict()
        groups[tr_noop("Parameters")] = []
        for key in keys:
            meta = self._get_param_metadata(key)
            group = self._get_param_group(key, meta)
            groups.setdefault(group, []).append(key)
        return OrderedDict((k, v) for k, v in groups.items() if v)

    def _get_param_group(self, key, meta):
        """Return the (English) section title a parameter belongs to.

        The value stays English: it is compared against elsewhere
        (``group == "Advanced"``) and used as a dict key. It is passed through
        ``tr()`` only where the section header is built. ``tr_noop`` keeps the
        literals visible to scripts/extract_strings.py.
        """
        if "group" in meta:
            return meta["group"]
        if key in ADVANCED_PARAM_NAMES or meta.get("advanced", False):
            return tr_noop("Advanced")
        if key in LIMIT_PARAM_NAMES or key.endswith("_min") or key.endswith("_max"):
            return tr_noop("Limits")
        return tr_noop("Parameters")

    # ── Parameter row ───────────────────────────────────────────

    def _add_param_row(self, section, key):
        value = self.block.params[key] if key in self.block.params else self._missing_params()[key]
        meta = self._get_param_metadata(key)
        group = self._get_param_group(key, meta)

        text_color = theme_manager.get_color("text_primary").name()
        friendly = {
            "numerator": tr("Numerator"),
            "denominator": tr("Denominator"),
            "sampling_time": tr("Sample time (s)"),
            "sample_time": tr("Sample time (s)"),
            "delay": tr("Delay (s)"),
            "gain": tr("Gain"),
            "value": tr("Value"),
            "initial_condition": tr("Initial condition"),
        }
        label = QLabel(friendly.get(key, key.replace("_", " ").title()) + ":")
        label.setStyleSheet(f"color: {text_color}; font-weight: bold; font-size: 12px;")

        # Per-param tooltip (#2). `doc` is a runtime string pulled from the
        # block's params spec (blocks/*.py); tr() on it isn't extractable
        # from this file, but scripts/extract_strings.py separately harvests
        # every param "doc" literal directly from blocks/*.py.
        doc = meta.get("doc", "")
        if doc:
            label.setToolTip(tr(doc))

        editor = self._create_editor_for_value(key, value, meta, group)
        if doc and not editor.toolTip():
            editor.setToolTip(tr(doc))

        # Default for reset (#6)
        default = meta.get("default", value)
        self._defaults[key] = default

        reset_btn = QPushButton()
        reset_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload))
        reset_btn.setIconSize(QSize(14, 14))
        reset_btn.setFixedSize(22, 22)
        reset_btn.setToolTip(tr("Reset to default: {default}", default=default))
        reset_btn.setAccessibleName(reset_btn.toolTip())
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(lambda checked, k=key: self._reset_param(k))
        # setVisible() deferred until after addWidget below \u2014 calling it on a
        # parentless QPushButton flashes default native chrome on Windows 11.
        reset_btn_visible = self._value_differs(value, default)

        # Validation label (#7)
        error_color = theme_manager.get_color("error").name()
        val_label = QLabel("")
        val_label.setWordWrap(True)
        val_label.setStyleSheet(f"color: {error_color}; font-size: 11px; padding-left: 2px;")
        val_label.hide()

        pin_btn = None
        if isinstance(editor, SliderSpinBox):
            accent = theme_manager.get_color("accent_primary").name()
            pin_btn = QPushButton("\u25c9  " + tr("Pin to tuning"))
            pin_btn.setFlat(True)
            pin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            pin_btn.setToolTip(tr("Pin this parameter to the Tuning Panel"))
            pin_btn.setStyleSheet(self._pin_button_stylesheet(accent))
            pin_btn.clicked.connect(lambda checked, k=key: self._on_pin_to_tuning(k))
            self._pin_btns[key] = pin_btn

        self._widgets[key] = (editor, reset_btn, val_label)

        container = QWidget()
        c_layout = QVBoxLayout(container)
        c_layout.setContentsMargins(0, 0, 0, 0)
        c_layout.setSpacing(2)
        row = QHBoxLayout()
        row.setSpacing(2)
        row.addWidget(editor, stretch=1)
        row.addWidget(reset_btn, stretch=0)
        c_layout.addLayout(row)
        if pin_btn:
            c_layout.addWidget(pin_btn, alignment=Qt.AlignmentFlag.AlignRight)
        c_layout.addWidget(val_label)

        section.addRow(label, container)
        # Apply reset-button visibility only after the widget has been
        # parented through section.addRow — calling setVisible() on a
        # parentless QPushButton flashes a top-level window on Windows 11.
        reset_btn.setVisible(reset_btn_visible)

    # ── Widget factory ──────────────────────────────────────────

    def _create_editor_for_value(self, key, value, meta, group):
        accepts_array = meta.get("accepts_array", False)
        # Enum parameters declare their allowed values under either 'choices'
        # (newer blocks) or 'options' (most blocks). Accept both so enum params
        # render as a QComboBox instead of silently degrading to a free-text box.
        choices = meta.get("choices") or meta.get("options")

        # Boolean → QCheckBox
        if isinstance(value, bool):
            cx = QCheckBox()
            cx.setChecked(value)
            cx.toggled.connect(lambda state, k=key: self._on_property_changed(k, state))
            return cx

        # Any param with choices → QComboBox (#1)
        if choices:
            cb = QComboBox()
            cb.addItems([str(c) for c in choices])
            cb.setCurrentText(str(value))
            cb.currentTextChanged.connect(lambda text, k=key: self._on_property_changed(k, text))
            self._apply_widget_sizing(cb)
            return cb

        # Integer → QSpinBox
        if isinstance(value, int):
            sb = QSpinBox()
            # QSpinBox is backed by a C++ int, so cap the range at the 32-bit
            # signed limit to avoid overflow.
            qspin_limit = 2147483647
            if "range" in meta:
                lo, hi = meta["range"]
                sb.setRange(int(lo), int(hi))
            else:
                # Auto-expand so a default exceeding the nominal bound isn't
                # silently clamped on display, while keeping a sane minimum.
                bound = min(max(abs(value) * 10, 999999), qspin_limit)
                sb.setRange(-int(bound), int(bound))
            sb.setValue(value)
            submit = lambda: self._on_property_changed(key, sb.value())
            sb.editingFinished.connect(submit)
            self._apply_widget_sizing(sb)
            return sb

        # Float
        if isinstance(value, float):
            if accepts_array:
                le = QLineEdit(str(value))
                self._apply_widget_sizing(le)
                le.setPlaceholderText(tr("e.g. 1.0 or [1, 2, 3]"))
                submit = lambda: self._validate_and_submit_numeric(key, le)
                le.editingFinished.connect(submit)
                self._pending_submit[le] = submit
                return le

            # Slider + spinbox (#5)
            if self._should_show_slider(key, value, meta, group):
                sr = self._get_slider_range(value, meta)
                ssb = SliderSpinBox(value, sr[0], sr[1])
                submit = lambda: self._on_property_changed(key, ssb.value())
                ssb.editingFinished.connect(submit)
                return ssb

            # Standard spinbox
            dsb = QDoubleSpinBox()
            dsb.setRange(-float("inf"), float("inf"))
            dsb.setDecimals(4)
            dsb.setValue(value)
            submit = lambda: self._on_property_changed(key, dsb.value())
            dsb.editingFinished.connect(submit)
            self._apply_widget_sizing(dsb)
            return dsb

        # Lists, strings, other → QLineEdit
        le = QLineEdit(str(value))
        self._apply_widget_sizing(le)
        submit = lambda: self._validate_and_submit_string(key, le, type(value))
        le.editingFinished.connect(submit)
        self._pending_submit[le] = submit
        if isinstance(value, list):
            le.setPlaceholderText(tr("e.g. [1, 2, 3]"))
        return le

    # ── Slider logic (#5) ──────────────────────────────────────

    def _should_show_slider(self, key, value, meta, group):
        if "range" in meta:
            return True
        if meta.get("no_slider", False) or key in NO_SLIDER_PARAMS:
            return False
        if group == "Advanced":
            return False
        # Slider eligibility is a property of the param, not its current value:
        # a tunable float that happens to be 0.0 still gets a slider (the range
        # falls back to a default span in _get_slider_range). Only non-finite
        # values (inf/nan) are excluded since they have no meaningful position.
        if not math.isfinite(value):
            return False
        return True

    def _get_slider_range(self, value, meta):
        if "range" in meta:
            return list(meta["range"])
        span = abs(value) * 10
        if span == 0:
            # value == 0 (or a degenerate magnitude) yields no usable span;
            # fall back to a fixed default so the slider stays interactive.
            return [-1.0, 1.0]
        return [-span, span]

    # ── Documentation section ──────────────────────────────────

    def _create_doc_section(self):
        if self._mask is not None:
            self._create_mask_doc_section()
            return
        if not (hasattr(self.block, "doc") and self.block.doc):
            return
        accent_color = theme_manager.get_color("accent_primary").name()
        sec_color = theme_manager.get_color("text_secondary").name()

        section = CollapsibleSection(tr("Documentation"), expanded=False)
        self._sections.append(section)

        # self.block.doc is a runtime string from the block class (blocks/*.py);
        # tr() on it isn't extractable here, but scripts/extract_strings.py
        # separately harvests the literal doc text from blocks/*.py.
        doc_label = QLabel(tr(str(self.block.doc).strip()))
        doc_label.setWordWrap(True)
        doc_label.setStyleSheet(f"color: {sec_color}; font-style: italic; margin-bottom: 4px;")
        section.content_layout.addRow("", doc_label)

        base_url = "https://github.com/Sapetor/diablos-modern/blob/main/docs/wiki"
        cat_file = f"{getattr(self.block, 'category', 'Home')}.md".replace(" ", "-")
        anchor = getattr(self.block, "block_fn", "Home").lower().replace(" ", "-")
        full_url = f"{base_url}/{cat_file}#{anchor}"
        link_label = QLabel(f'<a href="{full_url}">{tr("View Full Reference")}</a>')
        link_label.setOpenExternalLinks(True)
        link_label.setStyleSheet(f"color: {accent_color};")
        section.content_layout.addRow("", link_label)

        self._main_layout.addWidget(section)

    def _create_mask_doc_section(self):
        """Documentation panel for a masked subsystem: the mask's description."""
        description = (self._mask or {}).get("description", "").strip()
        if not description:
            return
        sec_color = theme_manager.get_color("text_secondary").name()
        section = CollapsibleSection(tr("Documentation"), expanded=True)
        self._sections.append(section)
        doc_label = QLabel(description)
        doc_label.setWordWrap(True)
        doc_label.setStyleSheet(f"color: {sec_color}; font-style: italic; margin-bottom: 4px;")
        section.content_layout.addRow("", doc_label)
        self._main_layout.addWidget(section)

    # ── Metadata helpers ───────────────────────────────────────

    def _get_param_metadata(self, key):
        if self.block is None:
            return {}
        # Mask parameters carry their spec on the mask, not on a block class.
        if self._mask is not None:
            for spec in _mask_parameters(self._mask):
                if spec.get("name") == key:
                    return spec
            return {}
        block_instance = getattr(self.block, "block_instance", None)
        if block_instance is None:
            return {}
        if hasattr(block_instance, "params"):
            block_params = block_instance.params
            if key in block_params and isinstance(block_params[key], dict):
                return block_params[key]
        return {}

    def _apply_widget_sizing(self, widget):
        """Set flexible sizing: widgets expand to fill available space but can shrink."""
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        widget.setMinimumWidth(50)

    def _color_name_to_hex(self, name, alpha=None):
        c = QColor(name)
        if not c.isValid():
            c = QColor("#888888")
        if alpha is not None:
            surface = theme_manager.get_color("surface")
            r = int(c.red() * alpha + surface.red() * (1 - alpha))
            g = int(c.green() * alpha + surface.green() * (1 - alpha))
            b = int(c.blue() * alpha + surface.blue() * (1 - alpha))
            return QColor(r, g, b).name()
        return c.name()

    # ── Validation (#7) ────────────────────────────────────────

    def _validate_and_submit_string(self, key, widget, target_type):
        text = widget.text()
        is_valid = True
        converted_value = None
        error_msg = ""

        try:
            if target_type == list:
                try:
                    val = ast.literal_eval(text)
                    if not isinstance(val, list):
                        raise ValueError("Not a list")
                    converted_value = val
                except (ValueError, SyntaxError):
                    ws = self._workspace()
                    if text in ws.variables and isinstance(ws.variables[text], list):
                        converted_value = text
                    else:
                        raise ValueError(tr("Expected a list, e.g. [1, 2, 3]"))
            elif target_type == int:
                try:
                    converted_value = int(text)
                except ValueError:
                    ws = self._workspace()
                    if text in ws.variables:
                        converted_value = text
                    else:
                        raise ValueError(tr("Expected an integer or workspace variable"))
            elif target_type == float:
                try:
                    converted_value = float(text)
                except ValueError:
                    ws = self._workspace()
                    if text in ws.variables:
                        converted_value = text
                    else:
                        raise ValueError(tr("Expected a number or workspace variable"))
            else:
                converted_value = text
        except (ValueError, SyntaxError) as e:
            is_valid = False
            error_msg = str(e)

        if is_valid:
            self._set_validation_error(key, None)
            self._on_property_changed(key, converted_value)
        else:
            self._set_validation_error(key, error_msg)
            self.logger.warning(f"Invalid input for {key}: {text}")

    def _validate_and_submit_numeric(self, key, widget):
        text = widget.text().strip()
        is_valid = True
        converted_value = None
        error_msg = ""

        try:
            val = ast.literal_eval(text)
            if isinstance(val, (int, float)):
                converted_value = float(val)
            elif isinstance(val, (list, tuple)):
                converted_value = [float(x) for x in val]
            else:
                raise ValueError("Expected a number or list of numbers")
        except (ValueError, SyntaxError, TypeError):
            ws = self._workspace()
            if text in ws.variables:
                converted_value = text
            else:
                is_valid = False
                error_msg = tr("Expected a number, list, or workspace variable")

        if is_valid:
            self._set_validation_error(key, None)
            self._on_property_changed(key, converted_value)
        else:
            self._set_validation_error(key, error_msg)
            self.logger.warning(f"Invalid numeric input for {key}: {text}")

    def _set_validation_error(self, key, message):
        if key not in self._widgets:
            return
        editor, _, val_label = self._widgets[key]
        if message:
            val_label.setText(message)
            val_label.show()
            self._set_widget_error_border(editor, True)
        else:
            val_label.setText("")
            val_label.hide()
            self._set_widget_error_border(editor, False)

    def _set_widget_error_border(self, widget, is_error):
        border_color = (
            theme_manager.get_color("error").name()
            if is_error
            else theme_manager.get_color("border_primary").name()
        )
        bg = theme_manager.get_color("surface_variant").name()
        txt = theme_manager.get_color("text_primary").name()
        target = widget.spinbox if isinstance(widget, SliderSpinBox) else widget
        if isinstance(target, QLineEdit):
            target.setStyleSheet(f"""
                QLineEdit {{
                    background-color: {bg}; color: {txt};
                    border: 2px solid {border_color};
                    border-radius: 4px; padding: 2px 4px;
                }}
            """)

    # ── Pin to tuning ─────────────────────────────────────────

    def _on_pin_to_tuning(self, key):
        """Emit signal to pin this parameter to the tuning panel."""
        if self.block is not None:
            self.pin_to_tuning.emit(self.block, key)

    # ── Property changes ───────────────────────────────────────

    def _on_property_changed(self, prop_name, new_value):
        if self.block is None:
            return
        # Update reset button visibility (#6)
        if prop_name in self._widgets:
            _, reset_btn, _ = self._widgets[prop_name]
            default = self._defaults.get(prop_name)
            reset_btn.setVisible(self._value_differs(new_value, default))

        block_name = getattr(self.block, "name", "Unknown")
        self.logger.info(f"Property changed: {block_name}.{prop_name} = {new_value}")
        self.property_changed.emit(block_name, prop_name, new_value)

    def _on_name_changed(self, widget):
        if self.block is None:
            return
        block_name = getattr(self.block, "name", "Unknown")
        new_name = widget.text().strip()
        if new_name == "--" or new_name == "":
            new_name = block_name
            widget.setText(block_name)
        # The controller applies the name (so it can record the undo entry
        # first); keep the block in sync here only when nobody is listening.
        if not self.receivers(self.property_changed):
            self.block.username = new_name
        self.property_changed.emit(block_name, "_username_", new_name)

    # ── Reset to default (#6) ──────────────────────────────────

    def _reset_param(self, key):
        # Distinguish a missing default from a legitimate None default: a param
        # whose true default is None must still be resettable.
        if key not in self._defaults:
            return
        default = self._defaults[key]
        editor, _, _ = self._widgets[key]
        try:
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(default))
            elif isinstance(editor, QComboBox):
                editor.setCurrentText(str(default))
            elif isinstance(editor, QSpinBox):
                editor.setValue(int(default))
            elif isinstance(editor, SliderSpinBox):
                editor.setValue(float(default))
            elif isinstance(editor, QDoubleSpinBox):
                editor.setValue(float(default))
            elif isinstance(editor, QLineEdit):
                editor.setText(str(default))
        except (TypeError, ValueError):
            # A numeric editor with a non-numeric default (e.g. a workspace
            # variable name) can't be cast; fall back to a textual display
            # for QLineEdit and otherwise leave the editor unchanged.
            if isinstance(editor, QLineEdit):
                editor.setText(str(default))
        self._set_validation_error(key, None)
        self._on_property_changed(key, default)

    def _value_differs(self, value, default):
        if value is None or default is None:
            return value != default
        try:
            if isinstance(value, float) and isinstance(default, float):
                if math.isnan(value) and math.isnan(default):
                    return False
                if math.isinf(value) and math.isinf(default):
                    return (value > 0) != (default > 0)
                return abs(value - default) > 1e-10
            result = value != default
            # numpy arrays return array from !=; coerce to scalar bool
            if hasattr(result, "__len__"):
                return bool(any(result))
            return bool(result)
        except (TypeError, ValueError):
            return str(value) != str(default)

    # ── Theming ────────────────────────────────────────────────

    @staticmethod
    def _pin_button_stylesheet(accent):
        return (
            f"QPushButton {{ color: {accent}; font-size: 10px; "
            f"border: none; padding: 0px; text-align: right; }}"
            f"QPushButton:hover {{ text-decoration: underline; }}"
        )

    def _update_theme(self, _theme_key=None):
        if _theme_key is not None and not self._rebuilding_theme:
            self._rebuilding_theme = True
            try:
                self._clear_form()
                if self.block is not None:
                    self._create_form()
                    self._create_connections_section()
                elif self._dsim is not None:
                    self._show_diagram_inspector()
                else:
                    self._show_placeholder()
            finally:
                self._rebuilding_theme = False
            return

        bg = theme_manager.get_color("surface").name()
        txt = theme_manager.get_color("text_primary").name()
        sec = theme_manager.get_color("text_secondary").name()
        border = theme_manager.get_color("border_primary").name()
        input_bg = theme_manager.get_color("surface_variant").name()
        accent = theme_manager.get_color("accent_primary").name()
        error = theme_manager.get_color("error").name()

        # Apply all input styling via the container stylesheet so it
        # cascades with (rather than replaces) the global QSS.
        # Per-widget setStyleSheet() kills the global :focus/:hover rules.
        self.setStyleSheet(f"""
            PropertyEditor {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 4px;
            }}
            PropertyEditor QCheckBox {{ color: {txt}; spacing: 8px; }}
            /* Default for labels that don't carry an object name: the
               readable foreground for the current theme. Specific overrides
               (KvLabel = dim, KvValue = bright) win via id-selector
               specificity. Bare-QLabel + descendant rule is needed because
               on Windows QPalette WindowText doesn't reliably propagate to
               every QLabel inside a styled container. */
            PropertyEditor QLabel {{ color: {txt}; }}
            PropertyEditor QLabel#KvLabel {{ color: {sec}; }}
            PropertyEditor QLabel#KvValue {{ color: {txt}; }}
            PropertyEditor QLineEdit,
            PropertyEditor QSpinBox,
            PropertyEditor QDoubleSpinBox,
            PropertyEditor QComboBox {{
                background-color: {input_bg};
                color: {txt};
                border: 1px solid {border};
                border-radius: 4px;
                padding: 2px 4px;
                selection-background-color: {accent};
                selection-color: white;
            }}
            PropertyEditor QLineEdit:focus,
            PropertyEditor QSpinBox:focus,
            PropertyEditor QDoubleSpinBox:focus,
            PropertyEditor QComboBox:focus {{
                color: {txt};
                border: 2px solid {accent};
                padding: 1px 3px;
            }}
            PropertyEditor QLineEdit:hover,
            PropertyEditor QSpinBox:hover,
            PropertyEditor QDoubleSpinBox:hover,
            PropertyEditor QComboBox:hover {{
                border-color: {accent};
            }}
        """)

        colors = {
            "surface_variant": input_bg,
            "text_primary": txt,
            "text": txt,
            "border_primary": border,
            "border": border,
            "accent": accent,
            "input_bg": input_bg,
            "error": error,
        }

        for section in self._sections:
            section.update_theme(colors)

        for key, (editor, reset_btn, val_label) in self._widgets.items():
            reset_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: transparent;
                    color: {txt}; border: 1px solid {border};
                    border-radius: 4px; font-size: 14px;
                    padding: 0px;
                    min-width: 0px; min-height: 0px;
                }}
                QPushButton:hover {{
                    background-color: {input_bg};
                    border-color: {accent};
                }}
            """)
            val_label.setStyleSheet(f"color: {error}; font-size: 11px; padding-left: 2px;")
            if isinstance(editor, SliderSpinBox):
                editor.update_theme(colors)

        pin_qss = self._pin_button_stylesheet(accent)
        for pin_btn in self._pin_btns.values():
            pin_btn.setStyleSheet(pin_qss)

    def sizeHint(self):
        if self.block and hasattr(self.block, "params"):
            num_props = len([p for p in self.block.params if not _is_internal_param(p)])
            if num_props > 0:
                row_height = 50
                height = (
                    num_props * row_height
                    + self._main_layout.contentsMargins().top()
                    + self._main_layout.contentsMargins().bottom()
                    + 120
                )
                return QSize(super().sizeHint().width(), height)
        return QSize(super().sizeHint().width(), 100)
