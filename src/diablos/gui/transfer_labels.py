"""Polynomial typography shared by the diagram, inspector and analysis views."""

from math import isfinite

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from diablos.gui.themes.theme_manager import theme_manager

_SUPER = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def polynomial(coefficients, variable="s"):
    """Format real coefficients in descending powers. Never evaluate expressions."""
    if isinstance(coefficients, (str, bytes, dict)):
        return None
    try:
        values = [float(v) for v in coefficients]
    except (TypeError, ValueError, OverflowError):
        return None
    if not values or not all(isfinite(v) for v in values):
        return None
    terms = []
    for index, value in enumerate(values):
        if not value:
            continue
        degree = len(values) - index - 1
        sign = "−" if value < 0 else ("+" if terms else "")
        factor = "" if degree and abs(value) == 1 else f"{abs(value):.5g}"
        power = variable if degree else ""
        if degree > 1:
            power += str(degree).translate(_SUPER)
        terms.append(sign + factor + power)
    return "".join(terms) or "0"


def transfer_terms(num, den, variable="s"):
    top, bottom = polynomial(num, variable), polynomial(den, variable)
    if not top or not bottom or bottom == "0":
        return None
    return top, bottom


class TransferLabel(QWidget):
    """A selectable fraction with a bounded width for higher-order models."""

    def __init__(self, terms, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(0)
        self.labels = []
        for index in range(2):
            label = QLabel()
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setWordWrap(True)
            label.setStyleSheet("font-size: 15px; font-weight: 500; padding: 3px;")
            layout.addWidget(label)
            if index == 0:
                rule = QFrame()
                rule.setFixedHeight(1)
                rule.setStyleSheet(
                    f"background-color: {theme_manager.get_color('text_secondary').name()}; border: none;"
                )
                layout.addWidget(rule)
            self.labels.append(label)
        self.set_terms(terms)

    def set_terms(self, terms):
        self.setVisible(bool(terms))
        if terms:
            for label, term in zip(self.labels, terms):
                label.setText(
                    term.replace("+", " + ").replace("e + ", "e+").replace("−", " − ").strip()
                )
