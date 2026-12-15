"""Canvas-adjustable sources and two-way signal routing."""

import math

import numpy as np

from diablos.blocks.base_block import BaseBlock
from diablos.core.icon_path import IconPath


def control_range(params):
    low, high = float(params.get("min", 0)), float(params.get("max", 1))
    value = float(params.get("value", 0.5))
    if not all(map(math.isfinite, (low, high, value))) or high <= low:
        raise ValueError("Use finite values with min < max.")
    return low, high, min(high, max(low, value))


class _ControlSource(BaseBlock):
    @property
    def category(self):
        return "Sources"

    @property
    def b_type(self):
        return 0

    @property
    def color(self):
        return "green"

    @property
    def params(self):
        return {
            "min": {"type": "float", "default": 0.0, "doc": "Lower limit."},
            "max": {"type": "float", "default": 1.0, "doc": "Upper limit."},
            "value": {
                "type": "float",
                "default": 0.5,
                "doc": "Scalar output, clipped to the limits.",
            },
        }

    @property
    def inputs(self):
        return []

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    def execute(self, time, inputs, params, **kwargs):
        try:
            return {0: np.atleast_1d(control_range(params)[2])}
        except (ValueError, TypeError) as exc:
            return {"E": True, "error": str(exc)}


class SliderBlock(_ControlSource):
    @property
    def block_name(self):
        return "Slider"

    def draw_icon(self, block_rect):
        path = IconPath()
        path.moveTo(0.1, 0.5)
        path.lineTo(0.9, 0.5)
        path.addEllipse(0.32, 0.37, 0.26, 0.26)
        return path

    @property
    def doc(self):
        return "Drag the slider horizontally to change the output. Use Real Time for live changes. Drag the edge to move the block."


class KnobBlock(_ControlSource):
    @property
    def block_name(self):
        return "Knob"

    def draw_icon(self, block_rect):
        path = IconPath()
        path.addEllipse(0.15, 0.15, 0.7, 0.7)
        path.moveTo(0.5, 0.5)
        path.lineTo(0.75, 0.25)
        return path

    @property
    def doc(self):
        return "Drag the dial up to increase or down to decrease the output. Use Real Time for live changes. Drag the edge to move the block."


class ManualSwitchBlock(BaseBlock):
    @property
    def block_name(self):
        return "ManualSwitch"

    def draw_icon(self, block_rect):
        path = IconPath()
        path.moveTo(0.22, 0.25)
        path.lineTo(0.77, 0.5)
        for x, y in ((0.2, 0.25), (0.2, 0.75), (0.8, 0.5)):
            path.addEllipse(x - 0.05, y - 0.05, 0.1, 0.1)
        return path

    @property
    def category(self):
        return "Routing"

    @property
    def b_type(self):
        return 2

    @property
    def color(self):
        return "orange"

    @property
    def doc(self):
        return "Click the switch to alternate between two inputs. Use Real Time for live changes. Drag the edge to move the block."

    @property
    def params(self):
        return {"second": {"type": "bool", "default": False, "doc": "Select the second input."}}

    @property
    def inputs(self):
        return [{"name": "A", "type": "any"}, {"name": "B", "type": "any"}]

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    def execute(self, time, inputs, params, **kwargs):
        return {0: np.atleast_1d(inputs.get(int(bool(params.get("second", False))), 0.0))}
