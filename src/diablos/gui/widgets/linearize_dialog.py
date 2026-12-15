"""
Linearize & Analyze - input/output selection dialog.

Presents the user with two multi-select lists built from the current diagram:

  * INPUTS  -- source-like blocks (no input ports, or b_type == source) that can
               act as system inputs (Step, Constant, Sine, Ramp, Chirp, ...).
  * OUTPUTS -- any block that produces a signal (has output ports) that can act
               as a measured system output.

Plus a "Find operating point (trim) first" checkbox. The dialog itself performs
no analysis; it only collects a selection. ``get_selection()`` returns the
chosen block ``name`` identifiers (the internal names, matching what the
Linearizer / AnalysisController expect):

    {"input_blocks": [str], "output_blocks": [str], "find_trim": bool}

Both lists may be left empty -- an empty input/output selection yields an
A-only linearization downstream.
"""

import logging

from PyQt6.QtWidgets import (
    QDialog,
    QComboBox,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QCheckBox,
    QDialogButtonBox,
    QGroupBox,
    QWidget,
)
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QPainter, QTransform, QPen
from diablos.gui.themes.theme_manager import theme_manager

from diablos.core.i18n import tr

logger = logging.getLogger(__name__)

# b_type values used across DiaBloS: 0 = source, 1 = state, 2 = algebraic,
# 3 = sink. Sources are the natural "input" candidates for linearization.
_SOURCE_B_TYPE = 0


class _SignalPicker(QWidget):
    """Fit the actual scene in a non-editing view. The lists own selection."""

    def __init__(self, dialog, canvas):
        super().__init__(dialog)
        self.dialog = dialog
        self.canvas = canvas
        self.mapping = QTransform()
        self.setMinimumHeight(165)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @staticmethod
    def _rect(block):
        return QRectF(block.left, block.top, block.width, block.height)

    def paintEvent(self, event):
        blocks = self.canvas.dsim.blocks_list
        if not blocks:
            return
        bounds = QRectF()
        for block in blocks:
            bounds = bounds.united(self._rect(block))
        for wire in self.canvas.dsim.line_list:
            bounds = bounds.united(wire.path.boundingRect().adjusted(-1, -1, 1, 1))
        bounds = bounds.adjusted(-32, -16, 32, 32)
        scale = min(self.width() / bounds.width(), self.height() / bounds.height(), 2.0)
        self.mapping = (
            QTransform()
            .translate(self.width() / 2, self.height() / 2)
            .scale(scale, scale)
            .translate(-bounds.center().x(), -bounds.center().y())
        )
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), theme_manager.get_color("canvas_background"))
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setTransform(self.mapping)
            renderer = self.canvas.rendering_manager
            with renderer.decorations_suppressed():
                renderer.render_content(painter)
            for listing, color, margin in (
                (self.dialog.input_list, "accent_primary", 6),
                (self.dialog.output_list, "success", 4),
            ):
                selected = self.dialog._selected_names(listing)
                painter.setPen(QPen(theme_manager.get_color(color), 2 / scale))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for block in blocks:
                    if block.name in selected:
                        painter.drawRoundedRect(
                            self._rect(block).adjusted(-margin, -margin, margin, margin), 9, 9
                        )
        finally:
            painter.end()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.mapping.inverted()[0].map(event.position())
        for block in reversed(self.canvas.dsim.blocks_list):
            if self._rect(block).contains(point):
                listing = (
                    self.dialog.input_list
                    if self.dialog._is_input_candidate(block)
                    else self.dialog.output_list
                )
                for i in range(listing.count()):
                    item = listing.item(i)
                    if item.data(Qt.ItemDataRole.UserRole) == block.name:
                        item.setSelected(not item.isSelected())
                        listing.scrollToItem(item)
                        return
                return


class LinearizeDialog(QDialog):
    """Select system inputs/outputs (and trim option) for linearization."""

    def __init__(self, dsim, parent=None):
        """
        Args:
            dsim: DSim instance whose ``blocks_list`` is used to populate the
                  candidate lists.
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.dsim = dsim

        self.setWindowTitle(tr("Linearize & Analyze"))
        self.setMinimumWidth(460)
        self.setModal(True)

        self.input_list = QListWidget()
        self.output_list = QListWidget()
        self.trim_checkbox = QCheckBox(tr("Find operating point (trim) first"))

        self.loop_checkbox = QCheckBox(tr("Treat selected SISO transfer as open-loop L(s)"))
        self.loop_checkbox.setToolTip(
            tr("Use only for an already open loop. This does not disconnect feedback.")
        )
        from diablos.core.analysis.feedback import feedback_candidates
        from diablos.core.engine.compiler_kernels.discrete import is_sampled_block

        self.feedback = QComboBox()
        self.feedback.addItem(tr("Analyze as wired"))
        if not getattr(dsim, "navigation_stack", None):
            for (junction, port), source in feedback_candidates(
                dsim.blocks_list, getattr(dsim, "line_list", []) or []
            ).items():
                self.feedback.addItem(
                    tr("Open feedback for margins") + f" · {source} → {junction} [{port + 1}]",
                    (junction, port),
                )
        self.sampled = QCheckBox(tr("Sampled-data model (one common clock)"))
        self.sampled.setChecked(any(is_sampled_block(b) for b in dsim.blocks_list))
        # The native macOS indicator can disappear against custom dialog backgrounds.
        for option in (self.trim_checkbox, self.loop_checkbox, self.sampled):
            option.setStyleSheet("""
                QCheckBox::indicator { width: 12px; height: 12px; border: 1px solid #8793a4; border-radius: 3px; }
                QCheckBox::indicator:checked { background: #2471da; border: 2px solid #84b0fe; }
                QCheckBox::indicator:disabled { border-color: #a2acbb; }
            """)
        self._setup_ui()
        self._populate()
        self.sampled.toggled.connect(self._sync_selection)
        self.feedback.currentIndexChanged.connect(self._sync_selection)
        for listing in (self.input_list, self.output_list):
            listing.itemSelectionChanged.connect(self._sync_selection)
        self._sync_selection()

    def _sync_selection(self):
        inputs = self.input_list.selectedItems()
        outputs = self.output_list.selectedItems()
        opened = self.feedback.currentData() is not None
        for listing in (self.input_list, self.output_list, self.picker):
            if listing is not None:
                listing.setEnabled(not opened)
        self.loop_checkbox.setText(
            tr("Treat selected SISO transfer as open-loop L(z)")
            if self.sampled.isChecked()
            else tr("Treat selected SISO transfer as open-loop L(s)")
        )
        self.trim_checkbox.setEnabled(not self.sampled.isChecked())
        if not self.trim_checkbox.isEnabled():
            self.trim_checkbox.setChecked(False)
        paired = opened or bool(inputs) == bool(outputs)
        self.button_box.button(QDialogButtonBox.StandardButton.Ok).setEnabled(paired)
        self.loop_checkbox.setEnabled(not opened and len(inputs) == len(outputs) == 1)
        if not self.loop_checkbox.isEnabled():
            self.loop_checkbox.setChecked(False)
        if opened:
            hint = tr("The selected return defines both signals. Diagram wiring stays unchanged.")
        elif not paired:
            hint = tr("Choose both input and output signals, or clear both lists.")
        elif not inputs:
            hint = tr("States only")
        else:
            hint = "  →  ".join(
                ", ".join(item.text() for item in group) for group in (inputs, outputs)
            )
        self.selection_label.setToolTip(hint)
        self.selection_label.setText(
            self.selection_label.fontMetrics().elidedText(
                hint, Qt.TextElideMode.ElideRight, max(400, self.width() - 60)
            )
        )
        if self.picker is not None:
            self.picker.update()

    # ------------------------------------------------------------------ UI ---
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            tr(
                "Choose which source blocks act as system inputs and which blocks "
                "are measured outputs. Leave both empty for an A-only "
                "(eigenvalue/stability) analysis."
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        canvas = getattr(self.parent(), "canvas", None)
        self.picker = None
        if (
            canvas is not None
            and self.dsim.blocks_list
            and not getattr(self.dsim, "navigation_stack", None)
        ):
            self.resize(750, 580)
            intro.setText(
                tr(
                    "Click a source to select an input and a block to select an output. Click again to clear."
                )
            )
            self.picker = _SignalPicker(self, canvas)
            layout.addWidget(self.picker, 3)

        lists_layout = QHBoxLayout()

        # Inputs
        in_group = QGroupBox(tr("Inputs (sources)"))
        in_v = QVBoxLayout(in_group)
        self.input_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        in_v.addWidget(self.input_list)
        lists_layout.addWidget(in_group)

        # Outputs
        out_group = QGroupBox(tr("Outputs (signals)"))
        out_v = QVBoxLayout(out_group)
        self.output_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        out_v.addWidget(self.output_list)
        lists_layout.addWidget(out_group)

        layout.addLayout(lists_layout, 2)
        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        self.selection_label.setTextFormat(Qt.TextFormat.PlainText)
        self.selection_label.setStyleSheet("font-weight: bold; padding: 4px;")
        layout.addWidget(self.selection_label)

        if self.feedback.count() > 1:
            layout.addWidget(self.feedback)
        layout.addWidget(self.sampled)
        layout.addWidget(self.trim_checkbox)
        layout.addWidget(self.loop_checkbox)

        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.button(QDialogButtonBox.StandardButton.Ok).setText(tr("Analyze"))
        self.button_box.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("Cancel"))
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)

    # ------------------------------------------------------------- populate ---
    def _populate(self):
        """Fill the input/output lists from ``dsim.blocks_list``."""
        blocks = list(getattr(self.dsim, "blocks_list", None) or [])

        for block in blocks:
            if self._is_input_candidate(block):
                self.input_list.addItem(self._make_item(block))
            if self._is_output_candidate(block):
                self.output_list.addItem(self._make_item(block))

    @staticmethod
    def _make_item(block):
        """Build a list item: friendly label as text, block.name as data."""
        name = getattr(block, "name", "")
        item = QListWidgetItem(LinearizeDialog._friendly_label(block))
        item.setData(Qt.ItemDataRole.UserRole, name)
        return item

    @staticmethod
    def _friendly_label(block):
        """Human-readable label: 'username (block_fn)' falling back to name."""
        block_fn = getattr(block, "block_fn", "") or ""
        username = getattr(block, "username", "") or ""
        name = getattr(block, "name", "") or ""
        display = username or name or block_fn
        if block_fn and block_fn != display:
            return f"{display} ({block_fn})"
        return display

    @staticmethod
    def _is_input_candidate(block):
        """Source-like: declared b_type source, or no input ports."""
        b_type = getattr(block, "b_type", None)
        if b_type == _SOURCE_B_TYPE:
            return True
        in_ports = getattr(block, "in_ports", None)
        if in_ports is not None:
            try:
                return int(in_ports) == 0
            except (TypeError, ValueError):
                return False
        return False

    @staticmethod
    def _is_output_candidate(block):
        """Anything that emits a signal (has at least one output port)."""
        out_ports = getattr(block, "out_ports", None)
        if out_ports is None:
            return False
        try:
            return int(out_ports) > 0
        except (TypeError, ValueError):
            return False

    # ---------------------------------------------------------------- query ---
    def get_selection(self) -> dict:
        """
        Return the user's selection.

        Returns:
            dict with keys:
                "input_blocks":  [block.name, ...] selected as inputs
                "output_blocks": [block.name, ...] selected as outputs
                "find_trim":     bool, whether to solve for a trim point first
        """
        return {
            "input_blocks": self._selected_names(self.input_list),
            "output_blocks": self._selected_names(self.output_list),
            "find_trim": bool(self.trim_checkbox.isChecked()),
            **({"sampled": True} if self.sampled.isChecked() else {}),
            **({"loop_break": self.feedback.currentData()} if self.feedback.currentData() else {}),
            **({"loop_transfer": True} if self.loop_checkbox.isChecked() else {}),
        }

    @staticmethod
    def _selected_names(list_widget) -> list:
        names = []
        for item in list_widget.selectedItems():
            name = item.data(Qt.ItemDataRole.UserRole)
            if name:
                names.append(name)
        return names
