"""
Block Renderer Module
Handles the rendering of DBlock objects on the canvas.
Separates the view/drawing logic from the data model.
"""

import logging
from typing import Optional
from PyQt6.QtGui import (
    QColor,
    QPen,
    QPainter,
    QPolygonF,
    QLinearGradient,
    QPainterPath,
    QRadialGradient,
    QTransform,
    QFont,
)
from PyQt6.QtCore import Qt, QRect, QRectF, QPoint, QPointF
from diablos.gui.renderers.sample_time_colors import rate_color
from diablos.gui.themes.theme_manager import (
    theme_manager,
    get_ui_font,
    font_metrics,
    text_width as measure_text,
    TYPE,
)
from diablos.core.engine.block_params import runtime_params
from diablos.core.i18n import tr
from diablos.gui.transfer_labels import transfer_terms
from diablos.core.icon_path import to_qpainterpath
from diablos.core.models.block_shape import resolve_block_shape

from diablos.gui.manual_controls import CONTROLS, draw_control

logger = logging.getLogger(__name__)

# The outline vocabulary (BLOCK_SHAPES) and the rule that picks one live in
# src/diablos/core/models/block_shape.py, which imports no Qt, so the TikZ/Blox exporters
# under lib/ resolve exactly the shape this module paints. `resolve_block_shape'
# is re-exported here because this module is the painter's public surface.

# Corner radius of the rounded-rectangle outline.
_RECT_RADIUS = 12


def block_outline_path(block, shape: str, offset: int = 0, expand: int = 0) -> QPainterPath:
    """Build the outline of ``block`` as a QPainterPath.

    ``offset`` shifts the outline (shadow layers) and ``expand`` grows it
    outward by that many pixels; both default to the exact block outline.
    The triangle and tag shapes mirror when the block is flipped.
    """
    left = block.left + offset - expand
    top = block.top + offset - expand
    width = block.width + 2 * expand
    height = block.height + 2 * expand
    right = left + width
    bottom = top + height
    mid_y = top + height / 2.0
    flipped = bool(getattr(block, "flipped", False))

    path = QPainterPath()
    if shape == "triangle":
        poly = QPolygonF()
        if not flipped:
            poly.append(QPointF(left, top))
            poly.append(QPointF(right, mid_y))
            poly.append(QPointF(left, bottom))
        else:
            poly.append(QPointF(right, top))
            poly.append(QPointF(left, mid_y))
            poly.append(QPointF(right, bottom))
        path.addPolygon(poly)
        path.closeSubpath()
    elif shape == "circle":
        path.addEllipse(QPointF(left + width / 2.0, mid_y), width / 2.0, height / 2.0)
    elif shape == "tag":
        # Pentagon whose point follows the signal flow (right unless flipped).
        tip = min(height / 2.0, width * 0.3)
        poly = QPolygonF()
        if not flipped:
            poly.append(QPointF(left, top))
            poly.append(QPointF(right - tip, top))
            poly.append(QPointF(right, mid_y))
            poly.append(QPointF(right - tip, bottom))
            poly.append(QPointF(left, bottom))
        else:
            poly.append(QPointF(right, top))
            poly.append(QPointF(left + tip, top))
            poly.append(QPointF(left, mid_y))
            poly.append(QPointF(left + tip, bottom))
            poly.append(QPointF(right, bottom))
        path.addPolygon(poly)
        path.closeSubpath()
    else:
        radius = _RECT_RADIUS + expand
        path.addRoundedRect(QRectF(left, top, width, height), radius, radius)
    return path


_CATEGORY_KEY_MAP = (
    ("source", "block_source"),
    ("math", "block_process"),
    ("control", "block_control"),
    ("sink", "block_sink"),
    ("routing", "block_routing"),
    ("analysis", "block_analysis"),
    ("pde", "block_pde"),
    ("optim", "block_optimization"),
)


def _block_mask(block):
    """Return the block's mask definition, or None (never raises into a paint)."""
    try:
        from diablos.core.masks import get_mask

        return get_mask(block)
    except Exception:  # pragma: no cover - defensive: painting must not fail
        logger.debug("Mask lookup failed while painting", exc_info=True)
        return None


def _category_token(block) -> str:
    """Return a lowercased category string from a block, or '' if absent."""
    cat = getattr(block, "category", None)
    if cat is None:
        return ""
    return cat.lower() if isinstance(cat, str) else str(cat).lower()


# Memoizes the (category-token, suffix) -> color-key substring scan. The
# mapping is purely theme-independent (it resolves a category string to a
# theme_manager color *key*, not a QColor), so it never needs invalidation on
# theme/palette change and can be cached for the process lifetime. This keeps
# the linear scan over _CATEGORY_KEY_MAP off the per-frame paint path; the
# category set is tiny and bounded, so the cache cannot grow unbounded.
_CATEGORY_KEY_CACHE: dict = {}


def _category_color_key(block, suffix: str = "") -> str:
    """Resolve the theme-manager color key for a block's category.

    suffix='' returns the fill key (e.g. 'block_source'); '_border' returns
    the border key. Falls back to 'block_other...' for unknown categories.
    """
    cat = _category_token(block)
    cache_key = (cat, suffix)
    cached = _CATEGORY_KEY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    for token, key in _CATEGORY_KEY_MAP:
        if token in cat:
            result = key + suffix
            break
    else:
        result = "block_other" + suffix
    _CATEGORY_KEY_CACHE[cache_key] = result
    return result


# Soft-elevation shadow recipe. Each tuple is (offset, expand, alpha_scale) for
# one stacked layer drawn behind the block, from the broadest/faintest layer
# down to the tightest/strongest. Progressively larger offset+expand with
# decreasing alpha fakes a blurred drop shadow using only plain QPainter fills
# (no per-pixel blur), reading as modern soft elevation rather than a hard 1990s
# offset rectangle. alpha_scale is a fraction of the theme base alpha so
# light/dark themes keep their intended shadow strength.
_SOFT_SHADOW_LAYERS = (
    # (offset, expand, alpha_scale)
    (5, 4, 0.25),
    (4, 2, 0.45),
    (3, 0, 0.70),
    (2, -1, 1.00),
)


# ---------------------------------------------------------------------------
# Paint-object caches
# ---------------------------------------------------------------------------
# Painting a block used to allocate, per block and per FRAME (60 FPS): five
# QPainterPaths (body + four shadow layers), a QLinearGradient, several QPens,
# a QRadialGradient per port and a fresh QFontMetrics per label -- plus a
# re-run of the block's draw_icon() and a rebuilt QTransform.
#
# Every one of those objects is a pure function of values that only change when
# the user actually edits the diagram (block geometry, flip state, shape,
# theme colors), so they are memoized here. Caches are keyed BY VALUE, never by
# block identity, so two blocks with identical geometry share one entry and a
# deleted block simply stops being looked up -- no per-block invalidation hook
# and no reference kept to a removed DBlock.
#
# Eviction: dragging a block mints a new geometry key every frame, so each
# cache is capped and flushed wholesale on overflow (one frame of rebuilds,
# amortized to nothing). Cached objects are treated as READ-ONLY by the
# renderer; QPainter copies the pen/brush/gradient it is given, so handing out
# a shared instance is safe.
_CACHE_MAX = 2048

_OUTLINE_CACHE: dict = {}
_ICON_SOURCE_CACHE: dict = {}
_ICON_TRANSFORM_CACHE: dict = {}
_PORT_GRADIENT_CACHE: dict = {}
_BODY_GRADIENT_CACHE: dict = {}
_PEN_CACHE: dict = {}
_SHADOW_LAYER_COLOR_CACHE: dict = {}

_NAME_FONT_CACHE: dict = {}

_ALL_RENDER_CACHES = (
    _OUTLINE_CACHE,
    _ICON_SOURCE_CACHE,
    _ICON_TRANSFORM_CACHE,
    _PORT_GRADIENT_CACHE,
    _BODY_GRADIENT_CACHE,
    _PEN_CACHE,
    _SHADOW_LAYER_COLOR_CACHE,
    _NAME_FONT_CACHE,
)

# Constant highlight dab drawn on top of every port (was rebuilt per port).
_PORT_HIGHLIGHT_COLOR = QColor(255, 255, 255, 50)

# Shared empty path handed back when a block has no icon. Never mutated:
# callers copy it (QPainterPath is copy-on-write) before drawing into it.
_EMPTY_PATH = QPainterPath()


def clear_render_caches() -> None:
    """Drop every memoized paint object.

    Only needed by tests that want a cold cache; normal operation never has to
    invalidate, because every key already encodes the values it derives from.
    """
    for cache in _ALL_RENDER_CACHES:
        cache.clear()


def _cache_put(cache: dict, key, value):
    """Store ``value`` under ``key``, flushing the cache if it has grown large."""
    if len(cache) >= _CACHE_MAX:
        cache.clear()
    cache[key] = value
    return value


def _geometry_key(block) -> tuple:
    """The (position, size, flip) tuple every cached paint object varies over."""
    return (
        block.left,
        block.top,
        block.width,
        block.height,
        bool(getattr(block, "flipped", False)),
    )


def cached_outline_path(block, shape: str, offset: int = 0, expand: int = 0) -> QPainterPath:
    """Memoized :func:`block_outline_path`.

    The returned path is shared; callers must only read from it (QPainter's
    drawPath/fillPath never mutate their argument).
    """
    key = (shape, offset, expand) + _geometry_key(block)
    path = _OUTLINE_CACHE.get(key)
    if path is None:
        path = _cache_put(
            _OUTLINE_CACHE, key, block_outline_path(block, shape, offset=offset, expand=expand)
        )
    return path


def _cached_pen(color: QColor, width, style=Qt.PenStyle.SolidLine) -> QPen:
    """Memoized QPen. Shared instance -- read-only for callers."""
    key = (color.rgba(), width, style)
    pen = _PEN_CACHE.get(key)
    if pen is None:
        pen = _cache_put(_PEN_CACHE, key, QPen(color, width, style))
    return pen


def _cached_body_gradient(block, base_color: QColor) -> QLinearGradient:
    """Memoized top-to-bottom body gradient for a block.

    Subtle lighten (+12 RGB) keeps the top close to base so icons over the top
    of the block don't wash out against a too-bright gradient.
    """
    key = (block.left, block.top, block.height, base_color.rgba())
    gradient = _BODY_GRADIENT_CACHE.get(key)
    if gradient is None:
        lighter_color = QColor(base_color)
        lighter_color.setRed(min(255, base_color.red() + 12))
        lighter_color.setGreen(min(255, base_color.green() + 12))
        lighter_color.setBlue(min(255, base_color.blue() + 12))
        gradient = QLinearGradient(block.left, block.top, block.left, block.top + block.height)
        gradient.setColorAt(0, lighter_color)
        gradient.setColorAt(1, base_color)
        _cache_put(_BODY_GRADIENT_CACHE, key, gradient)
    return gradient


def _cached_port_gradient(base_color: QColor, radius) -> QRadialGradient:
    """Memoized port disc gradient, positioned by the caller.

    Only the centre moves from port to port, so the (color, radius) shading is
    built once and re-centred; QPainter copies the gradient when it is turned
    into a brush, so mutating the cached instance between draws is safe.
    """
    key = (base_color.rgba(), radius)
    gradient = _PORT_GRADIENT_CACHE.get(key)
    if gradient is None:
        gradient = QRadialGradient(0.0, 0.0, radius)
        gradient.setColorAt(0.0, base_color.lighter(130))
        gradient.setColorAt(0.7, base_color)
        gradient.setColorAt(1.0, base_color.darker(110))
        _cache_put(_PORT_GRADIENT_CACHE, key, gradient)
    return gradient


def _cached_shadow_layers(base_shadow: QColor) -> tuple:
    """Memoized per-layer shadow colors for the soft-elevation recipe."""
    key = base_shadow.rgba()
    layers = _SHADOW_LAYER_COLOR_CACHE.get(key)
    if layers is None:
        base_alpha = base_shadow.alpha()
        built = []
        for offset, expand, alpha_scale in _SOFT_SHADOW_LAYERS:
            layer_color = QColor(base_shadow)
            layer_color.setAlpha(int(base_alpha * alpha_scale))
            built.append((offset, expand, layer_color))
        layers = _cache_put(_SHADOW_LAYER_COLOR_CACHE, key, tuple(built))
    return layers


_PORT_LABEL_FONT = None


def _port_label_font() -> QFont:
    """The (constant) port-label font, built once."""
    global _PORT_LABEL_FONT
    if _PORT_LABEL_FONT is None:
        font = get_ui_font(TYPE["caption"])
        font.setBold(False)
        _PORT_LABEL_FONT = font
    return _PORT_LABEL_FONT


#: Longest block-name label, as a multiple of the block width (with a floor so
#: narrow blocks still get a readable label). Longer names are elided with "…".
NAME_LABEL_MAX_WIDTH_FACTOR = 3
NAME_LABEL_MIN_MAX_WIDTH = 160


#: block_fns whose icon is centred text (a conservative width is reserved for it
#: when deciding whether the port labels fit on the block face).
_TEXT_ICON_FNS = frozenset({"PID", "Scope"})


def block_label_layout(block):
    """Return ``(rect, text)`` for the name label drawn under ``block``.

    The label is centred horizontally on the block and sized to its text (the
    old rect was exactly one block wide, so Qt clipped any longer name on both
    sides). Names wider than the cap are elided with an ellipsis. Exposed so
    repaint / export code can reuse the exact geometry the painter uses.
    """
    font = block_name_font(block)
    metrics = font_metrics(font)
    full = block.username or ""
    max_width = max(NAME_LABEL_MIN_MAX_WIDTH, NAME_LABEL_MAX_WIDTH_FACTOR * block.width)
    text = metrics.elidedText(full, Qt.TextElideMode.ElideRight, max_width)
    width = max(block.width, measure_text(metrics, text) + 4)
    left = block.left + (block.width - width) // 2
    return QRect(left, block.top + block.height + 2, width, 28), text


def block_name_font(block) -> QFont:
    """The (memoized) font for a block's name label, from ``block.font_size``.

    The font is GUI state, so the renderer owns it; the block only carries
    its point size. (DBlock used to hold a QFont, which made the engine
    depend on Qt.)
    """
    size = getattr(block, "font_size", 11)
    cached = _NAME_FONT_CACHE.get(size)
    if cached is None:
        cached = QFont()
        cached.setPointSize(size)
        cached.setWeight(QFont.Weight.Normal)
        _cache_put(_NAME_FONT_CACHE, size, cached)
    return cached


def _cached_icon_transform(block) -> QTransform:
    """Memoized unit-square -> block-interior transform for icon paths."""
    key = _geometry_key(block)
    transform = _ICON_TRANSFORM_CACHE.get(key)
    if transform is None:
        margin = block.width * 0.2
        transform = QTransform()
        if block.flipped:
            transform.translate(block.left + block.width - margin, block.top + margin)
            transform.scale(-(block.width - 2 * margin), block.height - 2 * margin)
        else:
            transform.translate(block.left + margin, block.top + margin)
            transform.scale(block.width - 2 * margin, block.height - 2 * margin)
        _cache_put(_ICON_TRANSFORM_CACHE, key, transform)
    return transform


def _nested_squares_path() -> QPainterPath:
    """Unit-square icon for a plain Subsystem: two nested rectangles."""
    path = QPainterPath()
    for lo, hi in ((0.2, 0.8), (0.3, 0.7)):
        path.moveTo(lo, lo)
        path.lineTo(hi, lo)
        path.lineTo(hi, hi)
        path.lineTo(lo, hi)
        path.lineTo(lo, lo)
    return path


_SUBSYSTEM_ICON_PATH = _nested_squares_path()

# Painter-drawn text icons. ``BaseBlock.draw_icon`` returns a QPainterPath,
# which cannot lay out text, so blocks whose glyph *is* text return None from
# draw_icon and are painted from these tables instead
# (tests/unit/test_block_icons.py pins that set as LEGACY_TEXT_ICONS).
#
# block_fn -> ((numerator, denominator), _draw_text_icon kwargs)
_FRACTION_TEXT_ICONS = {
    "TranFn": (("B(s)", "A(s)"), {"italic": True}),
    "DiscreteTranFn": (("B(z)", "A(z)"), {"italic": True}),
    "Deriv": (("dy", "dt"), {"italic": True}),
    "Integrator": (("1", "s"), {"italic": True, "size_delta": 4}),
}

# block_fn -> (text, _draw_centered_text kwargs)
_CENTERED_TEXT_ICONS = {
    "MathFunction": ("f(u)", {"italic": True, "size_delta": 4}),
    "StateSpace": ("x' = Ax+Bu\ny = Cx+Du", {"size_delta": -1}),
    # Inport/Outport are intrinsic subsystem ports with no block class.
    "Inport": ("In", {"bold": True, "size_delta": 2}),
    "Outport": ("Out", {"bold": True, "size_delta": 2}),
}


class BlockRenderer:
    """
    Stateless renderer for DBlock objects.
    """

    # Soft-elevation shadow recipe, exposed on the class so it is easy to
    # assert on in tests (see _draw_soft_shadow for the per-layer semantics).
    _SOFT_SHADOW_LAYERS = _SOFT_SHADOW_LAYERS

    def __init__(self):
        # Tracks block_fns whose draw_icon has already raised, so the failure
        # is logged once at warning level rather than every paint frame.
        self._draw_icon_warned = set()

    def draw_block(
        self,
        block,
        painter: Optional[QPainter],
        draw_name: bool = True,
        draw_ports: bool = True,
        hovered_port=None,
    ) -> None:
        """
        Draw a block on the canvas with modern styling, shadows, and depth.

        Args:
            block: The DBlock instance to draw
            painter: QPainter instance for rendering
            draw_name: Whether to draw the block name/label
            draw_ports: Whether to draw the input/output port connectors
            hovered_port: Optional (port_idx, is_output) tuple identifying a
                port on *this* block that is currently hovered, so it can be
                drawn larger/brighter. None when nothing on this block is hovered.
        """
        if painter is None:
            return

        # Wrap the whole body so font/pen/brush/transform mutations (including
        # those applied by the icon helpers) cannot leak to the next block or
        # back to the caller, even if an exception is raised mid-paint.
        painter.save()
        try:
            self._draw_block_body(block, painter, draw_name, draw_ports, hovered_port)
        finally:
            painter.restore()

    def _draw_block_body(
        self, block, painter: QPainter, draw_name: bool, draw_ports: bool, hovered_port=None
    ) -> None:
        """Body of draw_block; runs inside a painter.save()/restore() guard."""
        # Resolved once and threaded through: the shadow, the body outline and
        # any hover/export pass must all agree on the same outline, and this
        # used to be recomputed for each of them.
        shape = resolve_block_shape(block)

        # Draw a soft multi-layer shadow for depth. The shadow follows the block
        # outline (triangle for Gain, rounded rect otherwise) and is built from
        # several stacked fills with growing offset/spread and fading alpha.
        self._draw_soft_shadow(block, painter, shape)

        # Resolve colors from the *current* theme every paint. The block's
        # cached b_color is set at startup; when the user toggles dark/light
        # later, that cache goes stale and produces light fills on a dark
        # canvas (or vice versa). Going through theme_manager keeps fill
        # and border in sync with the active theme.
        if hasattr(block, "category") and block.category:
            border_color = theme_manager.get_color(_category_color_key(block, "_border"))
            base_color = theme_manager.get_color(_category_color_key(block, ""))
        else:
            border_color = theme_manager.get_color("border_primary")
            base_color = block.b_color

        if block.selected:
            border_color = theme_manager.get_color("block_selected")

        # Draw main block shape with gradient fill (memoized per geometry+color).
        painter.setBrush(_cached_body_gradient(block, base_color))
        painter.setPen(_cached_pen(border_color, 3 if block.selected else 2.5))

        painter.drawPath(cached_outline_path(block, shape))

        # Draw block-specific icon
        painter.setPen(_cached_pen(theme_manager.get_color("block_icon_color"), 2))

        # Palette icons are static. Canvas controls display their live values.
        if block.block_fn in CONTROLS:
            painter.save()
            try:
                draw_control(block, painter)
            finally:
                painter.restore()
        else:
            path = self._icon_source_path(block)
            if not path.isEmpty():
                painter.drawPath(_cached_icon_transform(block).map(path))
            self._draw_icon_text(block, painter)

        # Draw ports
        if draw_ports:
            self.draw_ports(block, painter, hovered_port)
            self.draw_port_labels(block, painter)

        if draw_name:
            text_color = theme_manager.get_color("text_primary")
            painter.setPen(text_color)
            # Never mutate the model's QFont; this renderer is stateless and
            # The label font comes from block.font_size. The normal-weight font is
            # memoized rather than rebuilt for every block on every frame.
            painter.setFont(block_name_font(block))
            text_rect, label = block_label_layout(block)
            painter.drawText(
                text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, label
            )

        # Enhanced selection visualization
        if block.selected:
            selection_color = theme_manager.get_color("block_selected")
            painter.setPen(QPen(selection_color, 3, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            padding = 4
            selection_rect = QRect(
                block.left - padding,
                block.top - padding,
                block.width + 2 * padding,
                block.height + 2 * padding,
            )
            painter.drawRoundedRect(selection_rect, 14, 14)

        # Draw sample rate indicator for discrete blocks
        self._draw_sample_rate_indicator(block, painter)

    def _icon_source_path(self, block) -> QPainterPath:
        """Return the block's ``draw_icon`` path, memoized per (class, rect).

        ``BaseBlock.draw_icon`` implementations are pure functions of the rect
        they are handed -- none of the 89 in ``blocks/`` reads instance state --
        so the resulting path only changes when the block is moved or resized.
        Returns an empty path when the block has no instance or draw_icon
        failed. Callers must treat the result as read-only.
        """
        instance = block.block_instance
        if not instance or not hasattr(instance, "draw_icon"):
            # Subsystem is intrinsic (no block class); a masked one draws its
            # mask identity in _draw_icon_text instead of the nested squares.
            if block.block_fn == "Subsystem" and _block_mask(block) is None:
                return _SUBSYSTEM_ICON_PATH
            return _EMPTY_PATH

        # Built-in icons are pure functions of the rect (tested), so they are
        # memoized per (class, geometry). A user block's draw_icon may read
        # instance state, so it is called every time instead.
        cacheable = type(instance).__module__.startswith("diablos.blocks.")
        key = (type(instance),) + _geometry_key(block)
        cached = _ICON_SOURCE_CACHE.get(key) if cacheable else None
        if cached is not None:
            return cached

        path = _EMPTY_PATH
        try:
            custom_path = instance.draw_icon(block.rect)
            if custom_path is not None:
                # Built-in blocks return a toolkit-neutral IconPath; an older
                # user block may still return a QPainterPath (passed through).
                path = to_qpainterpath(custom_path)
        except Exception as e:
            # Log once per block type at warning; subsequent identical
            # failures drop to debug to avoid per-frame log spam. The block
            # is still painted (outline, ports, label), so this is non-fatal.
            if block.block_fn not in self._draw_icon_warned:
                self._draw_icon_warned.add(block.block_fn)
                logger.warning(f"draw_icon failed for {block.block_fn}: {e}")
            else:
                logger.debug(f"draw_icon failed for {block.block_fn}: {e}")
            # Don't memoize a failure: a transient error would otherwise be
            # frozen in for the lifetime of that geometry.
            return path

        return _cache_put(_ICON_SOURCE_CACHE, key, path) if cacheable else path

    def _draw_soft_shadow(self, block, painter: QPainter, shape: Optional[str] = None) -> None:
        """Draw a soft, multi-layer drop shadow behind the block.

        Stacks the _SOFT_SHADOW_LAYERS recipe (growing offset/spread, fading
        alpha) into a few plain fills so the result reads as soft elevation
        without any per-pixel blur. The shadow tracks the block outline
        (triangle, circle, tag or rounded rectangle -- see
        ``resolve_block_shape``). The base color/alpha come from the active
        theme's 'block_shadow' token so light/dark themes stay consistent.

        ``shape`` may be passed in by a caller that already resolved it (the
        block body does), avoiding a second ``resolve_block_shape`` per frame.
        """
        if shape is None:
            shape = resolve_block_shape(block)

        painter.setPen(Qt.PenStyle.NoPen)
        for offset, expand, layer_color in _cached_shadow_layers(
            theme_manager.get_color("block_shadow")
        ):
            painter.setBrush(layer_color)
            painter.drawPath(cached_outline_path(block, shape, offset=offset, expand=expand))

    def draw_ports(self, block, painter: Optional[QPainter], hovered_port=None) -> None:
        """Draw input and output ports with modern styling.

        Args:
            block: The DBlock instance whose ports are drawn.
            painter: QPainter instance for rendering.
            hovered_port: Optional (port_idx, is_output) tuple identifying a
                port on *this* block to emphasize (drawn larger/brighter with
                the 'port_hover' color). None when no port on this block is
                hovered.
        """
        if painter is None:
            return

        port_input_color = theme_manager.get_color("port_input")
        port_output_color = theme_manager.get_color("port_output")
        port_draw_radius = block.port_radius - 1

        # Resolve which (index, is_output) on this block is hovered, if any.
        hover_idx, hover_is_output = self._resolve_hovered_port(hovered_port)

        # Input ports
        for i, port_in_location in enumerate(block.in_coords):
            is_hovered = hover_idx == i and hover_is_output is False
            self._draw_port(
                painter, port_in_location, port_input_color, port_draw_radius, is_hovered
            )

        # Output ports
        for i, port_out_location in enumerate(block.out_coords):
            is_hovered = hover_idx == i and hover_is_output is True
            self._draw_port(
                painter, port_out_location, port_output_color, port_draw_radius, is_hovered
            )

    @staticmethod
    def _resolve_hovered_port(hovered_port):
        """Normalize a hovered_port spec to (port_idx, is_output).

        Accepts the (port_idx, is_output) tuple passed down per block (or None)
        and returns (None, None) when nothing on this block is hovered, so the
        port loops can compare cheaply without re-validating the shape.
        """
        if not hovered_port:
            return None, None
        try:
            port_idx, is_output = hovered_port
        except (TypeError, ValueError):
            return None, None
        return port_idx, bool(is_output)

    def _draw_port(
        self,
        painter: QPainter,
        location,
        port_color: QColor,
        port_draw_radius: int,
        is_hovered: bool,
    ) -> None:
        """Draw a single port disc, emphasized when hovered.

        A hovered port is drawn slightly larger and brighter using the
        'port_hover' color so the user can see which connector they are about
        to grab; unhovered ports keep the standard input/output gradient.
        """
        # A hovered port grows by ~40% and recolors to the brighter hover token.
        if is_hovered:
            base_color = theme_manager.get_color("port_hover")
            radius = int(port_draw_radius * 1.4)
        else:
            base_color = port_color
            radius = port_draw_radius

        gradient = _cached_port_gradient(base_color, radius)
        gradient.setCenter(location.x(), location.y())
        gradient.setFocalPoint(location.x(), location.y())

        painter.setBrush(gradient)
        painter.setPen(_cached_pen(base_color.darker(140), 2.0))
        painter.drawEllipse(location, radius, radius)

        # Highlight
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_PORT_HIGHLIGHT_COLOR)
        highlight_offset = int(radius * 0.3)
        highlight_size = int(radius * 0.4)
        painter.drawEllipse(
            location.x() - highlight_offset,
            location.y() - highlight_offset,
            highlight_size,
            highlight_size,
        )

    def draw_port_labels(
        self, block, painter: Optional[QPainter], show_labels: bool = True
    ) -> None:
        """
        Draw labels next to input and output ports for blocks with multiple ports.

        Args:
            block: The DBlock instance
            painter: QPainter instance for rendering
            show_labels: Whether to show port labels (can be toggled in settings)
        """
        if painter is None or not show_labels:
            return

        # Only show labels for blocks with multiple ports on either side
        if block.in_ports <= 1 and block.out_ports <= 1:
            return

        # Skip blocks where port meaning is obvious from the icon
        skip_blocks = {"Sum", "SgProd", "Product", "Mux", "Demux"}
        if block.block_fn in skip_blocks:
            return

        # Get port names from block
        input_names, output_names = block.get_port_names()

        # Setup font for labels (canonical UI stack instead of fixed Arial).
        # The font is a constant and its metrics are memoized, so neither is
        # rebuilt per block per frame.
        label_font = _port_label_font()
        painter.setFont(label_font)
        metrics = font_metrics(label_font)

        def get_text_width(text):
            return measure_text(metrics, text)

        # Labels are painted over the block face, where the centred icon text
        # ("PID", B(s)/A(s) ...) lives. Show them only when the widest input
        # label, the widest output label and the icon text all fit side by
        # side; otherwise keep the face clean. Selection used to force them on,
        # which stacked "setpoint"/"measurement" over the PID's own icon and
        # its sp/pv marks; hovering a port names it in a tooltip instead.
        clearance = 2 * (block.port_radius + 4) + 4 * 2
        icon_text_width = 36 if getattr(block, "block_fn", "") in _TEXT_ICON_FNS else 0
        widest_in = max((get_text_width(n) for n in input_names), default=0)
        widest_out = max((get_text_width(n) for n in output_names), default=0)
        if widest_in + widest_out + icon_text_width + clearance > block.width:
            return

        # Label colors
        text_color = theme_manager.get_color("text_primary")
        bg_color = theme_manager.get_color("background_secondary")
        bg_color.setAlpha(200)

        port_radius = block.port_radius
        label_offset = port_radius + 4  # Offset from port edge

        # Draw input port labels (on left side, text inside block)
        for i, port_coord in enumerate(block.in_coords):
            if i < len(input_names):
                label = input_names[i]
                # Position label to the right of the port (inside block)
                text_width = get_text_width(label)
                text_height = metrics.height()

                x = port_coord.x() + label_offset
                y = port_coord.y() + text_height // 4

                # Draw background for readability
                bg_rect = QRect(
                    int(x - 2), int(y - text_height + 2), int(text_width + 4), int(text_height)
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bg_color)
                painter.drawRoundedRect(bg_rect, 2, 2)

                # Draw text
                painter.setPen(text_color)
                painter.drawText(int(x), int(y), label)

        # Draw output port labels (on right side, text inside block)
        for i, port_coord in enumerate(block.out_coords):
            if i < len(output_names):
                label = output_names[i]
                # Position label to the left of the port (inside block)
                text_width = get_text_width(label)
                text_height = metrics.height()

                x = port_coord.x() - label_offset - text_width
                y = port_coord.y() + text_height // 4

                # Draw background for readability
                bg_rect = QRect(
                    int(x - 2), int(y - text_height + 2), int(text_width + 4), int(text_height)
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(bg_color)
                painter.drawRoundedRect(bg_rect, 2, 2)

                # Draw text
                painter.setPen(text_color)
                painter.drawText(int(x), int(y), label)

    @staticmethod
    def _resize_handle_size():
        """Resolve the resize-handle square size (config-driven, fallback 8px)."""
        try:
            from diablos.core.block_sizes import RESIZE_HANDLE_SIZE

            return RESIZE_HANDLE_SIZE
        except ImportError:
            return 8

    def _resize_handle_rects(self, block):
        """Map handle name -> (x, y) top-left for the 8 resize handles.

        Single source of truth shared by draw_resize_handles (rendering) and
        get_resize_handle_at (hit-testing) so the two can never disagree.
        """
        half = self._resize_handle_size() // 2
        return {
            "top_left": (block.left - half, block.top - half),
            "top_right": (block.left + block.width - half, block.top - half),
            "bottom_left": (block.left - half, block.top + block.height - half),
            "bottom_right": (block.left + block.width - half, block.top + block.height - half),
            "top": (block.left + block.width // 2 - half, block.top - half),
            "bottom": (block.left + block.width // 2 - half, block.top + block.height - half),
            "left": (block.left - half, block.top + block.height // 2 - half),
            "right": (block.left + block.width - half, block.top + block.height // 2 - half),
        }

    def draw_resize_handles(self, block, painter):
        """Draw resize handles on the corners and edges of selected blocks."""
        if not block.selected:
            return

        handle_size = self._resize_handle_size()
        handle_color = theme_manager.get_color("accent_primary")
        border_color = theme_manager.get_color("border_primary")

        painter.save()
        painter.setPen(QPen(border_color, 1))
        painter.setBrush(handle_color)

        for _, (x, y) in self._resize_handle_rects(block).items():
            painter.drawRect(int(x), int(y), int(handle_size), int(handle_size))

        painter.restore()

    def get_resize_handle_at(self, block, pos: QPoint):
        """
        Check if a position is over a resize handle.

        Args:
            block: The block to check handles for
            pos: QPoint position to check

        Returns:
            Handle name if over a handle, None otherwise
        """
        if not block.selected:
            return None

        handle_size = self._resize_handle_size()

        # Check if position is within any handle (same geometry as the draw path)
        for handle_name, (x, y) in self._resize_handle_rects(block).items():
            if x <= pos.x() <= x + handle_size and y <= pos.y() <= y + handle_size:
                return handle_name

        return None

    def _draw_icon_text(self, block, painter):
        """Paint the text part of a block's icon, if it has one.

        Runs after the block's draw_icon() path has been stroked. Static text
        comes from _FRACTION_TEXT_ICONS / _CENTERED_TEXT_ICONS; glyphs that
        read block state (Sum signs, the Gain value, a Display's value, a
        Goto tag ...) go through _DYNAMIC_TEXT_ICONS.
        """
        # A placeholder for an unavailable block type says so, in red, so it
        # cannot be mistaken for a working block (src/diablos/core/simulation/missing_block).
        missing_type = getattr(block, "missing_block_type", None)
        if missing_type:
            self._draw_centered_text(
                block, painter, tr("missing:") + "\n" + missing_type, bold=True, color="#d32f2f"
            )
            return

        # A masked subsystem draws its own identity (icon glyph, else the mask
        # display name) instead of the generic nested-squares glyph.
        mask = _block_mask(block)
        if mask is not None:
            text = mask.get("icon") or mask.get("name") or ""
            if text:
                self._draw_centered_text(block, painter, text, bold=True, size_delta=1)
            return

        fn = block.block_fn
        if fn in ("TranFn", "DiscreteTranFn"):
            terms = transfer_terms(
                self._param_value(block, "numerator", None),
                self._param_value(block, "denominator", None),
                "z" if fn == "DiscreteTranFn" else "s",
            )
            if terms and self._draw_transfer(block, painter, terms):
                return
        fraction = _FRACTION_TEXT_ICONS.get(fn)
        if fraction is not None:
            lines, kwargs = fraction
            self._draw_text_icon(block, painter, list(lines), **kwargs)
            return
        centered = _CENTERED_TEXT_ICONS.get(fn)
        if centered is not None:
            text, kwargs = centered
            self._draw_centered_text(block, painter, text, **kwargs)
            return
        dynamic = self._DYNAMIC_TEXT_ICONS.get(fn)
        if dynamic is not None:
            dynamic(self, block, painter)

    def _draw_tag_text(self, block, painter):
        self._draw_centered_text(block, painter, self._tag_text(block), bold=True, size_delta=2)

    def _draw_display_value(self, block, painter):
        display_val = str(runtime_params(block).get("_display_value_", "---"))
        # Dynamic character limit based on block width (approx 8 pixels per char)
        max_chars = max(10, int(getattr(block, "width", 80) / 8))
        if len(display_val) > max_chars:
            display_val = display_val[: max_chars - 1] + "\u2026"
        self._draw_centered_text(block, painter, display_val, bold=True, size_delta=2)

    def _draw_pid_text(self, block, painter):
        self._draw_centered_text(block, painter, "PID", bold=True, size_delta=3)
        self._draw_corner_labels(block, painter, "sp", "pv")

    # block_fn -> unbound (renderer, block, painter) callable
    _DYNAMIC_TEXT_ICONS = {
        "Sum": lambda r, b, p: r._draw_port_glyphs(b, p, r._sum_signs(b)),
        "Product": lambda r, b, p: r._draw_port_glyphs(b, p, r._product_ops(b)),
        "Gain": lambda r, b, p: r._draw_gain_value(b, p),
        "MatrixGain": lambda r, b, p: r._draw_gain_value(b, p),
        "Goto": _draw_tag_text,
        "From": _draw_tag_text,
        "Display": _draw_display_value,
        "PID": _draw_pid_text,
        "RateLimiter": lambda r, b, p: r._draw_corner_label(b, p, "du/dt"),
    }

    # --- Shape-specific decorations (Gain value, Sum signs, tags) ---

    @staticmethod
    def _param_value(block, name, default):
        """Read a block parameter, unwrapping a raw spec dict if present."""
        params = getattr(block, "params", None) or {}
        value = params.get(name, default)
        if isinstance(value, dict):
            value = value.get("default", default)
        return value

    @classmethod
    def _sum_signs(cls, block):
        signs = str(cls._param_value(block, "sign", "++"))
        return [c if c in "+-" else "+" for c in signs]

    @classmethod
    def _product_ops(cls, block):
        ops = str(cls._param_value(block, "ops", "**"))
        return ["\u00f7" if c == "/" else "\u00d7" for c in ops]

    @classmethod
    def _tag_text(cls, block):
        tag = str(cls._param_value(block, "tag", "A")).strip() or "A"
        return f"[{tag}]"

    @staticmethod
    def gain_label(value, digits: int = 4) -> str:
        """Short text for a gain value: a number, or K / [K] for vectors / matrices.

        Scalars are printed with up to ``digits`` significant digits and fall
        back to ``K`` when they would not fit inside the triangle.
        """
        import numpy as np

        raw = value
        if isinstance(raw, dict):
            raw = raw.get("default", 1.0)
        try:
            if isinstance(raw, str):
                from diablos.core.safe_eval import safe_literal

                text = raw.strip()
                if not text:
                    return "K"
                raw = safe_literal(text)
            arr = np.array(raw, dtype=float)
        except Exception:
            return "K"
        if arr.size == 1:
            v = float(arr.reshape(-1)[0])
            if not np.isfinite(v):
                return "K"
            text = f"{v:.{max(1, digits)}g}"
            return text if len(text) <= 7 else "K"
        if arr.ndim >= 2:
            return "[K]"
        return "K"

    def _draw_gain_value(self, block, painter):
        """Draw the gain value inside the triangle, biased toward its wide side."""
        value = self._param_value(block, "gain", 1.0)
        font = painter.font()
        orig_size = font.pointSize()
        orig_bold = font.bold()
        font.setBold(True)
        base_size = max(8, min(13, int(block.height * 0.26)))
        max_width = block.width * 0.55
        # Try progressively shorter renderings (fewer significant digits) and
        # slightly smaller fonts until the text fits the wide half of the
        # triangle; the generic K is the last resort.
        text = "K"
        size = base_size
        for candidate in (
            self.gain_label(value, 4),
            self.gain_label(value, 3),
            self.gain_label(value, 2),
            "K",
        ):
            fitted = False
            for size in range(base_size, max(7, base_size - 4) - 1, -1):
                font.setPointSize(size)
                # Up to 20 metrics probes per Gain block per frame; memoized
                # per (family, size, style) so only the first frame pays.
                if measure_text(font_metrics(font), candidate) <= max_width:
                    fitted = True
                    break
            if fitted or candidate == "K":
                text = candidate
                break
        if text == "K":
            size = base_size
        font.setPointSize(size)
        painter.setFont(font)
        painter.setPen(theme_manager.get_color("block_icon_color"))
        # The triangle is widest at its flat (input) side, so centre the text
        # at 40% of the width from that side.
        if not getattr(block, "flipped", False):
            rect = QRect(
                block.left + int(block.width * 0.1), block.top, int(block.width * 0.6), block.height
            )
        else:
            rect = QRect(
                block.left + int(block.width * 0.3), block.top, int(block.width * 0.6), block.height
            )
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        font.setPointSize(orig_size)
        font.setBold(orig_bold)
        painter.setFont(font)

    def _draw_port_glyphs(self, block, painter, glyphs):
        """Draw one glyph just inside each input port (Sum signs, Product ops)."""
        coords = getattr(block, "in_coords", None) or []
        if not coords or not glyphs:
            return
        font = painter.font()
        orig_size = font.pointSize()
        orig_bold = font.bold()
        font.setPointSize(max(9, min(14, int(block.height * 0.28))))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(theme_manager.get_color("block_icon_color"))
        inset = 13
        box = 18
        for glyph, pos in zip(glyphs, coords):
            cx = pos.x() + (inset if not getattr(block, "flipped", False) else -inset)
            rect = QRect(int(cx - box / 2), int(pos.y() - box / 2), box, box)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, glyph)
        font.setPointSize(orig_size)
        font.setBold(orig_bold)
        painter.setFont(font)

    # --- Helper methods for common icon patterns ---

    @staticmethod
    def _draw_transfer(block, painter, terms):
        """Use the actual polynomial when it fits, otherwise keep the symbolic icon."""
        font = painter.font()
        font.setWeight(QFont.Weight.Medium)
        for pixels in range(min(block.height // 3, 16), 9, -1):
            font.setPixelSize(pixels)
            metrics = font_metrics(font)
            if (
                metrics.height() * 2 + 2 > block.height
                or max(metrics.horizontalAdvance(t) for t in terms) > block.width - 8
            ):
                continue
            painter.save()
            painter.setFont(font)
            painter.setPen(theme_manager.get_color("block_icon_color"))
            half = block.height // 2
            for i, term in enumerate(terms):
                rect = QRect(block.left, block.top + i * half, block.width, half)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, term)
            y = block.top + half
            painter.drawLine(block.left + 9, y, block.left + block.width - 9, y)
            painter.restore()
            return True
        return False

    def _draw_text_icon(self, block, painter, lines, italic=False, size_delta=2):
        font = painter.font()
        orig = font.pointSize()
        font.setPointSize(orig + size_delta)
        font.setItalic(italic)
        painter.setFont(font)
        painter.setPen(theme_manager.get_color("block_icon_color"))

        rect_top = QRect(block.left, block.top, block.width, block.height // 2)
        painter.drawText(rect_top, Qt.AlignmentFlag.AlignCenter, lines[0])

        line_y = block.top + block.height // 2
        painter.drawLine(block.left + 10, line_y, block.left + block.width - 10, line_y)

        rect_bot = QRect(block.left, block.top + block.height // 2, block.width, block.height // 2)
        painter.drawText(rect_bot, Qt.AlignmentFlag.AlignCenter, lines[1])

        font.setItalic(False)
        font.setPointSize(orig)
        painter.setFont(font)

    def _draw_centered_text(
        self, block, painter, text, bold=False, italic=False, size_delta=0, color=None
    ):
        font = painter.font()
        orig = font.pointSize()
        font.setPointSize(orig + size_delta)
        font.setBold(bold)
        font.setItalic(italic)
        painter.setFont(font)
        painter.setPen(QColor(color) if color else theme_manager.get_color("block_icon_color"))
        rect = QRect(block.left, block.top, block.width, block.height)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        font.setBold(False)
        font.setItalic(False)
        font.setPointSize(orig)
        painter.setFont(font)

    def _draw_corner_label(self, block, painter, text):
        font = painter.font()
        orig = font.pointSize()
        font.setPointSize(orig - 1)
        painter.setFont(font)
        painter.setPen(theme_manager.get_color("block_icon_color"))
        painter.drawText(
            QRect(
                block.left + int(block.width * 0.4),
                block.top + int(block.height * 0.4),
                int(block.width * 0.6),
                int(block.height * 0.6),
            ),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )
        font.setPointSize(orig)
        painter.setFont(font)

    def _draw_corner_labels(self, block, painter, tl, bl):
        font = painter.font()
        orig = font.pointSize()
        orig_bold = font.bold()
        orig_italic = font.italic()
        font.setPointSize(orig - 1)
        # Normalize bold/italic so this helper does not inherit state left on
        # the painter font by a prior icon helper.
        font.setBold(False)
        font.setItalic(False)
        painter.setFont(font)
        painter.drawText(
            QRect(block.left + 4, block.top + 2, block.width // 2, block.height // 2),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            tl,
        )
        painter.drawText(
            QRect(
                block.left + 4, block.top + block.height // 2, block.width // 2, block.height // 2
            ),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
            bl,
        )
        font.setPointSize(orig)
        font.setBold(orig_bold)
        font.setItalic(orig_italic)
        painter.setFont(font)

    def _draw_sample_rate_indicator(self, block, painter: Optional[QPainter]) -> None:
        """
        Draw a small colored indicator for discrete blocks showing their sample rate.

        Indicator colors:
        - No indicator: Continuous block (sample_time < 0 or not set)
        - Gray dot: Inherited sample time (sample_time = 0)
        - Colored dot: Fixed discrete rate (sample_time > 0)
          - Red = fast (small sample time)
          - Blue = slow (large sample time)
          - Gradient between based on log scale

        Args:
            block: The DBlock instance
            painter: QPainter instance for rendering
        """
        if painter is None:
            return

        # Get sample time from block params
        sample_time = block.params.get(
            "sampling_time",
            block.params.get("sample_time", block.params.get("output_sample_time", -1.0)),
        )

        try:
            sample_time = float(sample_time)
        except (ValueError, TypeError):
            sample_time = -1.0

        # No indicator for continuous blocks
        if sample_time < 0:
            return

        # Indicator properties
        indicator_radius = 5
        indicator_x = block.left + block.width - indicator_radius - 3
        indicator_y = block.top + indicator_radius + 3

        indicator_color = rate_color(sample_time)

        # Draw the indicator dot
        painter.save()
        painter.setPen(QPen(QColor(50, 50, 50), 1))
        painter.setBrush(indicator_color)
        painter.drawEllipse(
            QPoint(int(indicator_x), int(indicator_y)), indicator_radius, indicator_radius
        )
        painter.restore()
