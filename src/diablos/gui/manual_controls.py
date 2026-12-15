"""Shared canvas geometry for displaying and adjusting manual controls."""

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPen

from diablos.blocks.manual_controls import control_range
from diablos.core.i18n import tr
from diablos.gui.themes.theme_manager import theme_manager

CONTROLS = {"Slider", "Knob", "ManualSwitch"}


def face(block):
    return QRectF(block.left, block.top, block.width, block.height).adjusted(8, 5, -8, -5)


def draw_control(block, painter):
    rect = face(block)
    center = rect.center()
    ink = theme_manager.get_color("block_icon_color")
    accent = theme_manager.get_color("block_selected")
    painter.setPen(QPen(ink, 2, cap=Qt.PenCapStyle.RoundCap))
    painter.setBrush(ink)
    if block.block_fn == "ManualSwitch":
        choose_second = bool(block.params.get("second", False))
        x1, x2 = rect.left() + 4, rect.right() - 4
        if getattr(block, "flipped", False):
            x1, x2 = x2, x1
        end = QPointF(x2, center.y())
        painter.drawEllipse(end, 3.0, 3.0)
        for i, y in enumerate((rect.top() + 5, rect.bottom() - 5)):
            point = QPointF(x1, y)
            painter.drawEllipse(point, 3.0, 3.0)
            if i == choose_second:
                painter.drawLine(point, end)
        return
    try:
        lo, hi, value = control_range(block.params)
    except (TypeError, ValueError):
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "?")
        return
    fraction = (value - lo) / (hi - lo)
    font = painter.font()
    font.setPixelSize(max(8, min(13, int(rect.height() * 0.3))))
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(
        rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, f"{value:.4g}"
    )
    center.setY(center.y() - font.pixelSize() / 2)
    if block.block_fn == "Slider":
        painter.drawLine(QPointF(rect.left(), center.y()), QPointF(rect.right(), center.y()))
        painter.setBrush(accent)
        painter.drawEllipse(QPointF(rect.left() + fraction * rect.width(), center.y()), 5.0, 5.0)
    else:
        radius = max(4.0, min(rect.width(), rect.height() - font.pixelSize()) * 0.42)
        angle = math.radians(135 + 270 * fraction)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QPen(accent, 3, cap=Qt.PenCapStyle.RoundCap))
        painter.drawLine(center, center + QPointF(math.cos(angle), math.sin(angle)) * radius)


class ControlGesture:
    """One undo record per gesture. Real-time execution uses a flattened copy."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.block = None

    def begin(self, event):
        canvas = self.canvas
        if (
            event.button() != Qt.MouseButton.LeftButton
            or event.modifiers()
            or canvas._sim_controller.is_batch_running()
        ):
            return False
        pos = canvas.screen_to_world(event.pos())
        block = canvas._get_clicked_block(pos)
        if getattr(block, "block_fn", None) not in CONTROLS or not face(block).contains(
            QPointF(pos)
        ):
            return False
        self.changed = False
        self.start_y = pos.y()
        if block.block_fn != "ManualSwitch":
            try:
                self.low, self.high, self.initial = control_range(block.params)
            except (ValueError, TypeError):
                return False
        self.block = block
        if block.block_fn == "ManualSwitch":
            self.set_value("second", not block.params.get("second", False))
        else:
            self.move(event)
        return True

    def move(self, event):
        block = self.block
        if block is None:
            return False
        if block.block_fn == "ManualSwitch":
            return True
        pos = self.canvas.screen_to_world(event.pos())
        rect = face(block)
        span = self.high - self.low
        if block.block_fn == "Slider":
            value = self.low + span * (pos.x() - rect.left()) / rect.width()
        else:
            value = self.initial + span * (self.start_y - pos.y()) / 100.0
        self.set_value("value", min(self.high, max(self.low, value)))
        return True

    def set_value(self, key, value):
        canvas, block = self.canvas, self.block
        sim = canvas.dsim
        if canvas._sim_controller.is_batch_running() or block.params.get(key) == value:
            return
        if not self.changed:
            canvas._push_undo(tr("Adjust control"))
            self.changed = True
        block.params[key] = value
        if sim.execution_initialized:
            name = "/".join([*sim.get_current_path()[1:], block.name])
            for active in sim.engine.active_blocks_list:
                if active.name == name:
                    active.params[key] = value
                    if active.exec_params is not None:
                        active.exec_params[key] = value
                    break
        sim.dirty = True
        canvas.update()

    def finish(self, event):
        if self.block is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        self.move(event)
        block, self.block = self.block, None
        if self.changed and block.selected:
            self.canvas.block_selected.emit(block)
        return True
