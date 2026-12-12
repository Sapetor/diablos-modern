"""
Modern Toolbar Widget for DiaBloS — V1 "Tightened" redesign

Drop-in replacement preserving the public API of the original:
  Signals  : new_diagram, open_diagram, save_diagram,
             play_simulation, pause_simulation, stop_simulation, step_simulation,
             plot_results, capture_screen, auto_route_wires,
             zoom_changed (float), theme_toggled,
             command_palette_requested  (NEW — optional, safe to ignore)
  Methods  : set_simulation_state(running: bool, paused: bool = False)
             set_status(msg: str)        — also updates the right-side pill
             get_zoom_factor() -> float
             set_zoom_factor(factor: float)

Visual changes
--------------
* Icons are drawn as QPainterPath shapes (crisp on Retina, identical on Win/macOS/Linux).
* Compact 28×28 icon buttons replace 60×40 emoji+label buttons.
* Transport group (Play/Pause/Stop/Step) is centered, with a monospace
  `t = 0.000 / 10.0 s` readout right next to it.
* A colored status pill sits on the right ("Ready", "Simulating…", "Paused").
* Zoom is a tight rocker (−  100% +) instead of a 70px slider + label.
* ⌘K command-palette button at the far right (emits a signal).
"""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QToolBar,
    QWidget,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QSizePolicy,
    QFrame,
)
import math

from PyQt6.QtCore import Qt, pyqtSignal, QSize, QRectF, QPointF, QTimer
from PyQt6.QtGui import (
    QIcon,
    QIconEngine,
    QPixmap,
    QPainter,
    QColor,
    QPen,
    QPainterPath,
    QPolygonF,
    QAction,
)
from diablos.core.i18n import tr, tr_noop
from diablos.gui.themes.theme_manager import (
    theme_manager,
    font_metrics,
    get_mono_font,
    TYPE,
    pulse_alpha,
    PULSE_INTERVAL_MS,
    PULSE_PHASE_STEP,
)


# -----------------------------------------------------------------------------
# Icon builder — geometric, theme-aware, DPI-safe
# -----------------------------------------------------------------------------


def _make_icon(kind: str, size: int = 18, color: str | None = None) -> QIcon:
    """Build a QIcon from a small geometric path. ``kind`` is one of:
    new, open, save, play, pause, stop, step, settings, plot, capture, route,
    sun, moon, search, plus, minus.
    """
    if color is None:
        color = theme_manager.get_color("text_primary").name()
    return QIcon(_GeometricIconEngine(kind, size, color))


class _GeometricIconEngine(QIconEngine):
    """Paint the icon path at the resolution requested by Qt."""

    def __init__(self, kind, size, color):
        super().__init__()
        self.kind = kind
        self.size = size
        self.color = color

    def clone(self):
        return _GeometricIconEngine(self.kind, self.size, self.color)

    def paint(self, painter, rect, mode, state):
        painter.save()
        try:
            if mode == QIcon.Mode.Disabled:
                painter.setOpacity(painter.opacity() * 0.4)
            painter.translate(rect.x(), rect.y())
            painter.scale(rect.width() / self.size, rect.height() / self.size)
            _paint_icon(painter, self.kind, self.size, self.color)
        finally:
            painter.restore()

    def pixmap(self, size, mode, state):
        # Qt's default scaledPixmap calls this method with the physical size.
        pixmap = QPixmap(size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            self.paint(painter, pixmap.rect(), mode, state)
        finally:
            painter.end()
        return pixmap


def _paint_icon(p, kind, size, color):
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    pen = QPen(QColor(color))
    pen.setWidthF(1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = size
    pad = 3
    rect = QRectF(pad, pad, s - 2 * pad, s - 2 * pad)

    def line(x1, y1, x2, y2):
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    if kind == "new":
        # Document with folded corner
        path = QPainterPath()
        path.moveTo(pad + 1, pad)
        path.lineTo(s - pad - 3, pad)
        path.lineTo(s - pad, pad + 3)
        path.lineTo(s - pad, s - pad)
        path.lineTo(pad + 1, s - pad)
        path.closeSubpath()
        p.drawPath(path)
        line(s - pad - 3, pad, s - pad - 3, pad + 3)
        line(s - pad - 3, pad + 3, s - pad, pad + 3)

    elif kind == "open":
        # Folder
        path = QPainterPath()
        path.moveTo(pad, pad + 3)
        path.lineTo(pad + 4, pad + 3)
        path.lineTo(pad + 5.5, pad + 1.5)
        path.lineTo(s - pad, pad + 1.5)
        path.lineTo(s - pad, s - pad)
        path.lineTo(pad, s - pad)
        path.closeSubpath()
        p.drawPath(path)

    elif kind == "save":
        # Floppy disk-ish
        p.drawRoundedRect(rect, 1.2, 1.2)
        # Top slot
        line(pad + 2, pad, pad + 2, pad + 3)
        line(s - pad - 2, pad, s - pad - 2, pad + 3)
        # Bottom label box
        p.drawRect(QRectF(pad + 1.5, s - pad - 4, s - 2 * pad - 3, 3))

    elif kind == "play":
        # Right-pointing triangle, filled
        tri = QPolygonF(
            [
                QPointF(pad + 1, pad),
                QPointF(s - pad, s / 2),
                QPointF(pad + 1, s - pad),
            ]
        )
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(tri)

    elif kind == "pause":
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        bar_w = (s - 2 * pad - 2) / 2 - 0.5
        p.drawRoundedRect(QRectF(pad, pad, bar_w, s - 2 * pad), 0.6, 0.6)
        p.drawRoundedRect(QRectF(s - pad - bar_w, pad, bar_w, s - 2 * pad), 0.6, 0.6)

    elif kind == "stop":
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(rect, 1.0, 1.0)

    elif kind == "step":
        # ▶ + bar
        tri = QPolygonF(
            [
                QPointF(pad, pad),
                QPointF(s - pad - 3, s / 2),
                QPointF(pad, s - pad),
            ]
        )
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(tri)
        p.drawRoundedRect(QRectF(s - pad - 1.6, pad, 1.6, s - 2 * pad), 0.5, 0.5)

    elif kind == "settings":
        # Gear: a ring plus eight radial teeth.
        p.drawEllipse(QPointF(s / 2, s / 2), 2.0, 2.0)
        for i in range(8):
            a = i * math.pi / 4
            r1, r2 = 3.2, 4.8
            line(
                s / 2 + math.cos(a) * r1,
                s / 2 + math.sin(a) * r1,
                s / 2 + math.cos(a) * r2,
                s / 2 + math.sin(a) * r2,
            )

    elif kind == "plot":
        # Axes + curve
        line(pad, pad, pad, s - pad)
        line(pad, s - pad, s - pad, s - pad)
        path = QPainterPath()
        path.moveTo(pad + 1, s - pad - 1)
        path.quadTo(pad + (s - 2 * pad) * 0.4, pad - 0.5, (s - pad), pad + 1)
        p.drawPath(path)

    elif kind == "capture":
        # Camera
        p.drawRoundedRect(QRectF(pad, pad + 2, s - 2 * pad, s - 2 * pad - 2), 1.5, 1.5)
        # Top hump
        p.drawRoundedRect(QRectF(s / 2 - 1.8, pad, 3.6, 2.2), 0.6, 0.6)
        # Lens
        p.drawEllipse(QPointF(s / 2, s / 2 + 0.8), 2.2, 2.2)

    elif kind == "route":
        # Routing zig-zag
        path = QPainterPath()
        path.moveTo(pad, pad + 2)
        path.lineTo(pad + 4, pad + 2)
        path.lineTo(pad + 4, s / 2)
        path.lineTo(s - pad - 4, s / 2)
        path.lineTo(s - pad - 4, s - pad - 2)
        path.lineTo(s - pad, s - pad - 2)
        p.drawPath(path)
        # Endpoint dots
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(pad, pad + 2), 1.0, 1.0)
        p.drawEllipse(QPointF(s - pad, s - pad - 2), 1.0, 1.0)

    elif kind == "sun":
        p.drawEllipse(QPointF(s / 2, s / 2), 2.2, 2.2)
        for i in range(8):
            a = i * math.pi / 4
            r1, r2 = 3.4, 4.6
            line(
                s / 2 + math.cos(a) * r1,
                s / 2 + math.sin(a) * r1,
                s / 2 + math.cos(a) * r2,
                s / 2 + math.sin(a) * r2,
            )

    elif kind == "moon":
        path = QPainterPath()
        path.moveTo(s - pad - 1, pad + 1)
        path.arcTo(QRectF(pad, pad, s - 2 * pad, s - 2 * pad), 60, 240)
        path.closeSubpath()
        p.setBrush(QColor(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(path)

    elif kind == "search":
        p.drawEllipse(QPointF(s / 2 - 1, s / 2 - 1), s / 3 - 0.5, s / 3 - 0.5)
        line(s / 2 + 1.4, s / 2 + 1.4, s - pad, s - pad)

    elif kind == "plus":
        line(s / 2, pad, s / 2, s - pad)
        line(pad, s / 2, s - pad, s / 2)

    elif kind == "minus":
        line(pad, s / 2, s - pad, s / 2)


# -----------------------------------------------------------------------------
# Small reusable widgets
# -----------------------------------------------------------------------------


#: Width budgets for the status pill, which doubles as the status-message
#: display. Uncapped it grew to fit the message (726px for the stiffness
#: warning), pushing the toolbar's size hint past the window's 1200px minimum
#: width so QToolBar moved the trailing tools into its overflow menu. The
#: toolbar copy has to leave room for those tools; the bottom bar is where a
#: long message belongs, so it gets more.
# Leave room for the transport and trailing tools at the 1200px minimum
# window width, including Windows font metrics and Fusion layout margins.
PILL_CAP_TOOLBAR = 300
PILL_CAP_STATUSBAR = 520


class _StatusPill(QFrame):
    """Colored-dot widget + text ('Ready', 'Simulating…', etc.).

    The dot is a separately-painted child so its color is independent of
    text color — idle goes grey, running goes green, paused amber, error red,
    regardless of QSS text-color rules.
    """

    def __init__(self, parent=None, max_text_width: int = PILL_CAP_TOOLBAR):
        super().__init__(parent)
        self.setObjectName("StatusPill")
        self.setProperty("state", "idle")
        self.setMinimumHeight(22)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        # See PILL_CAP_TOOLBAR. Qt holds the cap; nothing here keeps a copy.
        self.setMaximumWidth(max(80, int(max_text_width)))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 0, 10, 0)
        lay.setSpacing(6)

        self._state = "idle"
        self._custom_label = None
        # Tooltip the container gave us. _refresh_label borrows the slot while
        # the text is elided, then hands it back.
        self._base_tooltip = ""
        self._dot = _StateDot(self)
        self._label = QLabel(self)
        self._label.setObjectName("StatusPillLabel")
        lay.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self._label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._refresh_label()

    def set_state(self, state: str, label: str | None = None):
        if state not in ("idle", "running", "paused", "stopping", "error"):
            state = "idle"
        # Remembered so retranslate_ui() can rebuild the label in the new
        # language. A caller-supplied label is already translated text, so it
        # is replayed verbatim rather than looked up again.
        self._state = state
        self._custom_label = label
        self.setProperty("state", state)
        self._dot.set_state(state)
        self._refresh_label()
        # Force re-polish so the [state=…] selector reapplies on dark/light swap.
        self.style().unpolish(self)
        self.style().polish(self)

    def set_message(self, message: str | None):
        """Show ``message`` on the pill without changing its state.

        The state (and therefore the dot color) belongs to
        ``set_simulation_state()`` and the explicit error path; a status line
        must never infer it.  While a run is active the state word wins, so a
        per-step progress message cannot overwrite "Simulating…".
        """
        if self._state != "idle":
            return
        self._custom_label = message or None
        self._refresh_label()

    def set_base_tooltip(self, text: str):
        """Set the tooltip the pill returns to when its label is not elided."""
        self._base_tooltip = text or ""
        self._refresh_label()

    def _refresh_label(self):
        """Render the current label, elided to the cap, full text in the tooltip."""
        full = (
            self._custom_label
            or {
                "idle": tr("Ready"),
                "running": tr("Simulating…"),
                "paused": tr("Paused"),
                "stopping": tr("Stopping…"),
                "error": tr("Error"),
            }[self._state]
        )
        # Room left for the text: the cap minus the dot, the spacing and the
        # layout margins.
        lay = self.layout()
        margins = lay.contentsMargins()
        reserved = self._dot.width() + lay.spacing() + margins.left() + margins.right()
        available = max(0, self.maximumWidth() - reserved)
        elided = font_metrics(self._label.font()).elidedText(
            full, Qt.TextElideMode.ElideRight, available
        )
        self._label.setText(elided)
        # Layouts that cache size hints (QStatusBar, QToolBar) must re-query
        # them or the pill keeps the width of its previous, shorter text and
        # clips the new label mid-glyph.
        self._label.updateGeometry()
        self.updateGeometry()
        # Borrow the tooltip only while something is actually cut.
        self.setToolTip(full if elided != full else self._base_tooltip)

    def retranslate_ui(self):
        # A caller-supplied label is already translated text; only the built-in
        # state words need re-deriving, which _refresh_label does.
        self._refresh_label()


class _StateDot(QWidget):
    """6px filled circle painted in the state color (green / amber / red / grey).

    While a simulation is *running* the soft glow ring breathes via a small
    self-owned ~30fps timer. The timer is gated strictly to the running state:
    it starts only when ``set_state('running')`` and stops for every other
    state, so an idle/paused toolbar never repaints continuously.
    """

    _COLORS = {
        "idle": ("text_secondary", None),
        "running": ("success", "success"),
        "paused": ("warning", "warning"),
        "stopping": ("warning", "warning"),
        "error": ("error", "error"),
    }

    # Cadence shared with the canvas pulse (theme_manager.PULSE_*) so the two
    # read as one effect; base alpha / depth are local to this 8px dot.
    _PULSE_INTERVAL_MS = PULSE_INTERVAL_MS
    _PULSE_PHASE_STEP = PULSE_PHASE_STEP
    _GLOW_BASE_ALPHA = 70  # resting alpha of the glow ring
    _GLOW_PULSE_DEPTH = 0.45  # fraction of base alpha swung by the sine

    def __init__(self, parent=None):
        super().__init__(parent)
        self._state = "idle"
        self._pulse_phase = 0.0
        self.setFixedSize(QSize(8, 8))
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        theme_manager.theme_changed.connect(self.update)

        self._pulse_timer = QTimer(self)  # parented -> no leak
        self._pulse_timer.setInterval(self._PULSE_INTERVAL_MS)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

    def set_state(self, s: str):
        self._state = s if s in self._COLORS else "idle"
        # Gate the pulse timer strictly to the running state.
        if self._state == "running":
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        elif self._pulse_timer.isActive():
            self._pulse_timer.stop()
            self._pulse_phase = 0.0
        self.update()

    def _on_pulse_tick(self):
        self._pulse_phase = (self._pulse_phase + self._PULSE_PHASE_STEP) % (2 * math.pi)
        self.update()

    def _glow_alpha(self) -> int:
        """Glow-ring alpha for the current phase (flat base when not pulsing)."""
        if not self._pulse_timer.isActive():
            return self._GLOW_BASE_ALPHA
        return pulse_alpha(self._pulse_phase, self._GLOW_BASE_ALPHA, self._GLOW_PULSE_DEPTH)

    def paintEvent(self, _ev):
        col_key, glow_key = self._COLORS[self._state]
        col = theme_manager.get_color(col_key)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Soft glow ring for active states
        if glow_key:
            glow = QColor(col)
            glow.setAlpha(self._glow_alpha())
            p.setBrush(glow)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(0, 0, 8, 8)
            p.setBrush(col)
            p.drawEllipse(1, 1, 6, 6)
        else:
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(1, 1, 6, 6)
        p.end()


ZOOM_ICON = 16
ZOOM_BTN = 24


class _ZoomRocker(QWidget):
    """Compact   −   100%   +   cluster (replaces the wide slider)."""

    zoom_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zoom = 1.0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self.minus_btn = QToolButton()
        self.minus_btn.setObjectName("ZoomRockerBtn")
        self.minus_btn.setIcon(
            _make_icon("minus", ZOOM_ICON, theme_manager.get_color("text_secondary").name())
        )
        self.minus_btn.setIconSize(QSize(ZOOM_ICON, ZOOM_ICON))
        self.minus_btn.setAutoRaise(True)
        self.minus_btn.setFixedSize(QSize(ZOOM_BTN, ZOOM_BTN))
        self.minus_btn.setToolTip(tr("Zoom out"))
        self.minus_btn.clicked.connect(self._on_minus)

        self.label = QLabel("100%")
        self.label.setObjectName("ZoomRockerLabel")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setMinimumWidth(40)

        self.plus_btn = QToolButton()
        self.plus_btn.setObjectName("ZoomRockerBtn")
        self.plus_btn.setIcon(
            _make_icon("plus", ZOOM_ICON, theme_manager.get_color("text_secondary").name())
        )
        self.plus_btn.setIconSize(QSize(ZOOM_ICON, ZOOM_ICON))
        self.plus_btn.setAutoRaise(True)
        self.plus_btn.setFixedSize(QSize(ZOOM_BTN, ZOOM_BTN))
        self.plus_btn.setToolTip(tr("Zoom in"))
        self.plus_btn.clicked.connect(self._on_plus)

        lay.addWidget(self.minus_btn)
        lay.addWidget(self.label)
        lay.addWidget(self.plus_btn)

    def _on_minus(self):
        self.set_zoom(max(0.25, round((self._zoom - 0.1) * 10) / 10))

    def _on_plus(self):
        self.set_zoom(min(2.0, round((self._zoom + 0.1) * 10) / 10))

    def set_zoom(self, factor: float):
        factor = max(0.25, min(2.0, factor))
        if abs(factor - self._zoom) < 1e-6:
            return
        self._zoom = factor
        self.label.setText(f"{int(round(factor * 100))}%")
        self.zoom_changed.emit(factor)

    def zoom(self) -> float:
        return self._zoom

    def refresh_icons(self):
        c = theme_manager.get_color("text_secondary").name()
        self.minus_btn.setIcon(_make_icon("minus", ZOOM_ICON, c))
        self.plus_btn.setIcon(_make_icon("plus", ZOOM_ICON, c))

    def retranslate_ui(self):
        self.minus_btn.setToolTip(tr("Zoom out"))
        self.plus_btn.setToolTip(tr("Zoom in"))


class _TransportGroup(QWidget):
    """Play/Pause/Stop/Step + monospace t-readout, centered."""

    play = pyqtSignal()
    pause = pyqtSignal()
    stop = pyqtSignal()
    step = pyqtSignal()
    settings = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        self.play_btn = self._mk_btn("play", "TransportPlay", tr("Run") + " (F5)")
        self.pause_btn = self._mk_btn("pause", "TransportPause", tr("Pause") + " (F6)")
        self.stop_btn = self._mk_btn("stop", "TransportStop", tr("Stop") + " (F7)")
        self.step_btn = self._mk_btn("step", "TransportStep", tr("Step") + " (F8)")
        # Play runs with the stored settings; this is where they are edited.
        self.settings_btn = self._mk_btn(
            "settings", "TransportSettings", tr("Simulation settings") + " (Ctrl+E)"
        )
        # Last values handed to set_time(), so retranslate_ui() can rebuild the
        # readout in the new language without waiting for the next sim tick.
        self._last_time = (0.0, 10.0)
        self.play_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.settings_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._label_play()
        self.set_method("RK45")

        self.play_btn.clicked.connect(self.play)
        self.pause_btn.clicked.connect(self.pause)
        self.stop_btn.clicked.connect(self.stop)
        self.step_btn.clicked.connect(self.step)
        self.settings_btn.clicked.connect(self.settings)

        self.time_label = QLabel(tr("t = 0.000 / 10.000 s"))
        self.time_label.setObjectName("TransportTimeLabel")
        self.time_label.setFont(get_mono_font(TYPE["body"]))
        self.time_label.setMinimumWidth(140)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        for w in (self.play_btn, self.pause_btn, self.stop_btn, self.step_btn, self.settings_btn):
            lay.addWidget(w)
        sep = QFrame()
        sep.setObjectName("TransportSep")
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFixedWidth(1)
        lay.addSpacing(4)
        lay.addWidget(sep)
        lay.addSpacing(4)
        lay.addWidget(self.time_label)

    def _mk_btn(self, icon_kind: str, obj_name: str, tip: str) -> QToolButton:
        b = QToolButton()
        b.setObjectName(obj_name)
        b.setIcon(_make_icon(icon_kind, 16, "#ffffff" if icon_kind == "play" else None))
        b.setIconSize(QSize(16, 16))
        b.setFixedSize(QSize(28, 26))
        b.setToolTip(tip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        return b

    def _label_play(self):
        label = tr("Run")
        self.play_btn.setText(label)
        self.play_btn.setFixedWidth(
            max(70, self.play_btn.fontMetrics().horizontalAdvance(label) + 42)
        )

    def set_method(self, method):
        label = str(method)
        self.settings_btn.setText(label)
        self.settings_btn.setFixedWidth(
            max(76, self.settings_btn.fontMetrics().horizontalAdvance(label) + 40)
        )

    def refresh_icons(self):
        self.play_btn.setIcon(_make_icon("play", 16, "#ffffff"))
        self.pause_btn.setIcon(_make_icon("pause", 16))
        self.stop_btn.setIcon(_make_icon("stop", 16))
        self.step_btn.setIcon(_make_icon("step", 16))
        self.settings_btn.setIcon(_make_icon("settings", 16))

    def set_state(self, running: bool, paused: bool):
        self.play_btn.setEnabled(not running or paused)
        self.pause_btn.setEnabled(running and not paused)
        self.stop_btn.setEnabled(running)
        self.step_btn.setEnabled(not running or paused)

    def set_stopping(self):
        """Stop was requested and the run has not ended yet: nothing to press."""
        for btn in (self.play_btn, self.pause_btn, self.stop_btn, self.step_btn):
            btn.setEnabled(False)

    def set_time(self, t: float, t_end: float):
        self._last_time = (t, t_end)
        t_str = "{:6.3f}".format(t)
        end_str = "{:.3f}".format(t_end)
        self.time_label.setText(tr("t = {t} / {end} s", t=t_str, end=end_str))

    def retranslate_ui(self):
        self._label_play()
        self.play_btn.setToolTip(tr("Run") + " (F5)")
        self.pause_btn.setToolTip(tr("Pause") + " (F6)")
        self.stop_btn.setToolTip(tr("Stop") + " (F7)")
        self.step_btn.setToolTip(tr("Step") + " (F8)")
        self.settings_btn.setToolTip(tr("Simulation settings") + " (Ctrl+E)")
        t, t_end = self._last_time
        self.set_time(t, t_end)


# -----------------------------------------------------------------------------
# Main toolbar
# -----------------------------------------------------------------------------


class ModernToolBar(QToolBar):
    """Modern styled toolbar — tightened V1 redesign."""

    # File / sim / view actions (kept identical to original)
    new_diagram = pyqtSignal()
    open_diagram = pyqtSignal()
    save_diagram = pyqtSignal()
    play_simulation = pyqtSignal()
    pause_simulation = pyqtSignal()
    stop_simulation = pyqtSignal()
    step_simulation = pyqtSignal()
    simulation_settings_requested = pyqtSignal()
    plot_results = pyqtSignal()
    capture_screen = pyqtSignal()
    auto_route_wires = pyqtSignal()
    zoom_changed = pyqtSignal(float)
    theme_toggled = pyqtSignal()
    # New, optional
    command_palette_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(tr("Main Toolbar"), parent)
        self.setObjectName("ModernToolBar")
        self.setMovable(False)
        self.setFloatable(False)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setIconSize(QSize(18, 18))

        self._build_actions()
        self._build_layout()

        theme_manager.theme_changed.connect(self._update_theme)
        self._update_theme()

    # -- Actions ------------------------------------------------------------

    def _build_actions(self):
        # (action, English label, shortcut, English tooltip) — kept so
        # retranslate_ui() can re-apply the text without rebuilding the
        # actions (which would drop their signal connections).
        self._action_specs = []

        def mk(kind: str, label: str, shortcut: str | None, tip: str, sig):
            a = QAction(_make_icon(kind, 18), tr(label), self)
            # The shortcut is advertised in the tooltip only. The key itself is
            # bound by the matching File-menu action (MenuBuilder); binding it
            # here too would make Qt report "Ambiguous shortcut overload".
            full_tip = tr(tip) + (f"  ({shortcut})" if shortcut else "")
            a.setToolTip(full_tip)
            # Mirror the tooltip into the status bar on hover/focus.
            a.setStatusTip(full_tip)
            a.triggered.connect(sig)
            self._action_specs.append((a, label, shortcut, tip))
            return a

        self.new_action = mk(
            "new", tr_noop("New"), "Ctrl+N", tr_noop("New diagram"), self.new_diagram.emit
        )
        self.open_action = mk(
            "open", tr_noop("Open"), "Ctrl+O", tr_noop("Open diagram"), self.open_diagram.emit
        )
        self.save_action = mk(
            "save", tr_noop("Save"), "Ctrl+S", tr_noop("Save diagram"), self.save_diagram.emit
        )
        self.plot_action = mk(
            "plot",
            tr_noop("Plot"),
            None,
            tr_noop("Show waveform inspector"),
            self.plot_results.emit,
        )
        self.capture_action = mk(
            "capture",
            tr_noop("Capture"),
            None,
            tr_noop("Take screenshot"),
            self.capture_screen.emit,
        )
        self.auto_route_action = mk(
            "route",
            tr_noop("Auto-route"),
            None,
            tr_noop("Auto-route wires"),
            self.auto_route_wires.emit,
        )
        self.theme_action = mk(
            "sun", tr_noop("Theme"), None, tr_noop("Toggle theme"), self._toggle_theme
        )

    # -- Layout -------------------------------------------------------------

    def _build_layout(self):
        # Left group: file actions
        self.addAction(self.new_action)
        self.addAction(self.open_action)
        self.addAction(self.save_action)
        self.addSeparator()

        # Centered cluster needs to push left + right groups apart. The
        # cleanest way in a QToolBar is two stretch spacers around a single
        # widget that hosts the transport group.
        left_stretch = QWidget()
        left_stretch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(left_stretch)

        self.transport = _TransportGroup(self)
        self.transport.play.connect(self.play_simulation)
        self.transport.pause.connect(self.pause_simulation)
        self.transport.stop.connect(self.stop_simulation)
        self.transport.step.connect(self.step_simulation)
        self.transport.settings.connect(self.simulation_settings_requested)
        self.addWidget(self.transport)

        right_stretch = QWidget()
        right_stretch.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.addWidget(right_stretch)

        # Right group: status pill, view actions, zoom, ⌘K, theme
        self.status_pill = _StatusPill(self)
        self.addWidget(self.status_pill)

        self.addSeparator()
        self.addAction(self.plot_action)
        self.addAction(self.capture_action)
        self.addAction(self.auto_route_action)
        self.addSeparator()

        self.zoom_rocker = _ZoomRocker(self)
        self.zoom_rocker.zoom_changed.connect(self.zoom_changed)
        self.addWidget(self.zoom_rocker)
        self.addSeparator()

        self.cmdk_btn = QPushButton(tr("Search…") + "  ⌘K")
        self.cmdk_btn.setObjectName("CommandPaletteBtn")
        self.cmdk_btn.setFlat(True)
        self.cmdk_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cmdk_btn.setToolTip(tr("Search commands and blocks") + "  (Ctrl+K / ⌘K)")
        self.cmdk_btn.clicked.connect(self.command_palette_requested)
        self.addWidget(self.cmdk_btn)

        self.addAction(self.theme_action)

    # -- Theme --------------------------------------------------------------

    def _toggle_theme(self):
        theme_manager.toggle_theme()
        self.theme_toggled.emit()

    def _update_theme(self):
        # Re-render all icons with new theme colors
        self.new_action.setIcon(_make_icon("new", 18))
        self.open_action.setIcon(_make_icon("open", 18))
        self.save_action.setIcon(_make_icon("save", 18))
        self.plot_action.setIcon(_make_icon("plot", 18))
        self.capture_action.setIcon(_make_icon("capture", 18))
        self.auto_route_action.setIcon(_make_icon("route", 18))

        if theme_manager.current_theme.value == "dark":
            self.theme_action.setIcon(_make_icon("sun", 18))
            self.theme_action.setToolTip(tr("Switch to light theme"))
            self.theme_action.setStatusTip(tr("Switch to light theme"))
        else:
            self.theme_action.setIcon(_make_icon("moon", 18))
            self.theme_action.setToolTip(tr("Switch to dark theme"))
            self.theme_action.setStatusTip(tr("Switch to dark theme"))

        self.transport.refresh_icons()
        self.zoom_rocker.refresh_icons()

    # -- Localization -------------------------------------------------------

    def retranslate_ui(self):
        """Re-apply every toolbar string in the active language.

        Called by the main window after the UI language changes. The actions
        themselves are reused (only their text is replaced), so signal
        connections and shortcuts survive.
        """
        self.setWindowTitle(tr("Main Toolbar"))
        for action, label, shortcut, tip in self._action_specs:
            action.setText(tr(label))
            full_tip = tr(tip) + ("  ({})".format(shortcut) if shortcut else "")
            action.setToolTip(full_tip)
            action.setStatusTip(full_tip)
        self.cmdk_btn.setText(tr("Search…") + "  ⌘K")
        self.cmdk_btn.setToolTip(tr("Search commands and blocks") + "  (Ctrl+K / ⌘K)")
        self.transport.retranslate_ui()
        self.zoom_rocker.retranslate_ui()
        self.status_pill.retranslate_ui()
        # Re-applies the theme-dependent Switch to light/dark theme tooltip.
        self._update_theme()

    # -- Public API (preserved) --------------------------------------------

    def set_status(self, message: str):
        """Compatibility shim — sets the pill label, never its state.

        This used to guess the state from the message text, which broke the
        end of every run: "Simulation finished" contains "simulat", so the
        closing status line put the pill back to "Simulating…" just after
        ``set_simulation_state(False, ...)`` had cleared it, and there it
        stayed.  The keywords never worked in a translated UI either.  State
        now comes only from ``set_simulation_state()`` / ``set_error_state()``.
        """
        self.status_pill.set_message(message)

    def set_error_state(self, message: str | None = None):
        """Turn the pill red — the one state a message alone cannot produce."""
        self.status_pill.set_state("error", message or None)

    def set_simulation_state(self, running: bool, paused: bool = False):
        self.transport.set_state(running, paused)
        if running and not paused:
            self.status_pill.set_state("running")
        elif running and paused:
            self.status_pill.set_state("paused")
        else:
            self.status_pill.set_state("idle")

    def set_stopping_state(self):
        """Between Stop and the run actually ending (SimulationController "stopping")."""
        self.transport.set_stopping()
        self.status_pill.set_state("stopping")

    def set_simulation_time(self, t: float, t_end: float = 10.0):
        """NEW — hook this up from your sim tick if you want live t-readout.
        Safe to ignore; defaults to 0/10 until called."""
        self.transport.set_time(t, t_end)

    def get_zoom_factor(self) -> float:
        return self.zoom_rocker.zoom()

    def set_zoom_factor(self, factor: float):
        self.zoom_rocker.set_zoom(factor)
