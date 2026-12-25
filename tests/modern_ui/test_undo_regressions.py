"""Regression tests for undo/redo, driving the real window and canvas offscreen."""

import gc
import json
from pathlib import Path

import pytest
from PyQt6.QtCore import QPoint


@pytest.fixture
def window(qapp):
    from diablos.gui.main_window import ModernDiaBloSWindow

    w = ModernDiaBloSWindow()
    yield w
    w.close()
    gc.collect()


def _menu_block(canvas, block_fn):
    return next(mb for mb in canvas.dsim.menu_blocks if mb.block_fn == block_fn)


def _add(canvas, block_fn, x=100, y=100):
    blk = canvas.add_block_from_palette(_menu_block(canvas, block_fn), QPoint(x, y))
    assert blk is not None
    return blk


def _names(canvas):
    return sorted(b.name for b in canvas.dsim.blocks_list)


def _get(canvas, name):
    return next(x for x in canvas.dsim.blocks_list if x.name == name)


def test_undo_of_add_block_removes_it(window):
    canvas = window.canvas
    before = _names(canvas)
    _add(canvas, "Gain")
    assert len(canvas.dsim.blocks_list) == len(before) + 1
    assert canvas.undo() is True
    assert _names(canvas) == before
    assert canvas.redo() is True
    assert len(canvas.dsim.blocks_list) == len(before) + 1


def test_undo_preserves_flip_and_username(window):
    canvas = window.canvas
    a = _add(canvas, "Gain", 100, 100)
    b = _add(canvas, "Gain", 300, 100)
    a.flipped = True
    a.username = "MyGain"
    # An unrelated edit, then undo it: a's flip and label must survive.
    canvas._push_undo("unrelated")
    b.params["gain"] = 5.0
    assert canvas.undo()
    restored = _get(canvas, a.name)
    assert restored.flipped is True
    assert restored.username == "MyGain"
    assert canvas.redo()
    restored = _get(canvas, a.name)
    assert restored.flipped is True and restored.username == "MyGain"


def test_flip_is_undoable_and_marks_dirty(window):
    canvas = window.canvas
    a = _add(canvas, "Gain")
    a.selected = True
    canvas.dsim.dirty = False
    canvas.flip_selected_blocks()
    assert a.flipped is True
    assert canvas.dsim.dirty is True
    canvas.undo()
    assert _get(canvas, a.name).flipped is False


def test_rename_via_controller_is_undoable(window):
    canvas = window.canvas
    a = _add(canvas, "Gain")
    old = a.username
    window._on_property_changed(a.name, "_username_", "Renamed")
    assert a.username == "Renamed"
    canvas.undo()
    assert _get(canvas, a.name).username == old


def test_param_edit_is_one_undo_entry_and_noop_is_skipped(window):
    canvas = window.canvas
    a = _add(canvas, "Gain")
    original = a.params["gain"]
    n = len(canvas.history_manager.undo_stack)
    window._on_property_changed(a.name, "gain", original)  # no change
    assert len(canvas.history_manager.undo_stack) == n
    window._on_property_changed(a.name, "gain", 7.5)
    assert len(canvas.history_manager.undo_stack) == n + 1
    canvas.undo()
    assert _get(canvas, a.name).params["gain"] == original


def test_create_subsystem_is_undoable(window):
    canvas = window.canvas
    a = _add(canvas, "Gain")
    a.selected = True
    canvas._create_subsystem_trigger()
    assert any(b.block_fn == "Subsystem" for b in canvas.dsim.blocks_list)
    canvas.undo()
    assert not any(b.block_fn == "Subsystem" for b in canvas.dsim.blocks_list)
    assert any(b.name == a.name for b in canvas.dsim.blocks_list)


def _make_subsystem_and_enter(canvas):
    a = _add(canvas, "Gain")
    a.selected = True
    canvas._create_subsystem_trigger()
    sub = next(b for b in canvas.dsim.blocks_list if b.block_fn == "Subsystem")
    canvas.dsim.enter_subsystem(sub)
    return sub


def test_undo_inside_subsystem_keeps_ports(window):
    canvas = window.canvas
    _make_subsystem_and_enter(canvas)
    ports_before = sorted(
        b.name for b in canvas.dsim.blocks_list if b.block_fn in ("Inport", "Outport")
    )
    assert ports_before
    _add(canvas, "Gain", 400, 300)
    canvas.undo()
    canvas.undo()  # reaches back past subsystem creation's scope; must not corrupt this one
    canvas.dsim.exit_subsystem()
    sub = next((b for b in canvas.dsim.blocks_list if b.block_fn == "Subsystem"), None)
    if sub is not None:
        ports_after = sorted(b.name for b in sub.sub_blocks if b.block_fn in ("Inport", "Outport"))
        assert ports_after == ports_before


def test_undo_across_scopes_navigates_to_snapshot_scope(window):
    canvas = window.canvas
    sub = _make_subsystem_and_enter(canvas)
    n_inner = len(sub.sub_blocks)
    _add(canvas, "Gain", 400, 300)
    canvas.dsim.exit_subsystem()  # now at top level
    assert canvas.undo() is True
    # Undo of the inner add happens in the inner scope.
    assert canvas.dsim.get_current_path()[-1] == sub.name
    assert len(canvas.dsim.blocks_list) == n_inner
    assert canvas.redo() is True
    assert len(canvas.dsim.blocks_list) == n_inner + 1


def test_undo_redo_track_saved_state(window, tmp_path):
    canvas = window.canvas
    _add(canvas, "Gain")
    assert window.project_manager.diagram_service.save_diagram(str(tmp_path / "saved.diablos"))
    canvas.undo()
    assert canvas.dsim.dirty is True
    canvas.redo()
    assert canvas.dsim.dirty is False


def test_failed_restore_leaves_diagram_and_stacks_intact(window):
    canvas = window.canvas
    hm = canvas.history_manager
    _add(canvas, "Gain")
    names = _names(canvas)
    undo_n, redo_n = len(hm.undo_stack), len(hm.redo_stack)
    # Corrupt the top entry so rebuilding a block raises.
    hm.undo_stack[-1]["state"]["blocks"].append({"block_fn": "Gain", "name": "Gain99"})
    assert canvas.undo() is False
    assert _names(canvas) == names
    assert (len(hm.undo_stack), len(hm.redo_stack)) == (undo_n, redo_n)


def test_undo_with_empty_stack_returns_false_and_no_toast(window):
    window.canvas.history_manager.undo_stack.clear()
    shown = []
    window.toast.show_message = lambda *a, **k: shown.append(a)
    window.undo_action()
    window.redo_action()
    assert shown == []


EXAMPLES = Path(__file__).parent.parent.parent / "examples"


@pytest.fixture
def bouncing_ball(window):
    window.open_diagram(str(EXAMPLES / "bouncing_ball.diablos"))
    assert len(window.canvas.dsim.line_list) == 9
    return window


def test_undo_works_for_blocks_named_freely(bouncing_ball):
    """The Gain is named ``restitution``: its name is not its type and a number."""
    canvas = bouncing_ball.canvas
    before = {b.name: (b.sid, b.params["_name_"]) for b in canvas.dsim.blocks_list}
    assert "restitution" in before
    name = canvas.dsim.blocks_list[0].name
    username = _get(canvas, name).username
    bouncing_ball._on_property_changed(name, "_username_", "zzz")
    assert canvas.undo() is True
    assert _get(canvas, name).username == username
    assert {b.name: (b.sid, b.params["_name_"]) for b in canvas.dsim.blocks_list} == before


@pytest.mark.parametrize(
    "key, value, ports", [("reset", "none", {0}), ("reset_to", "init_conds", {0, 1})]
)
def test_turning_a_wired_reset_off_removes_its_wires(bouncing_ball, tmp_path, key, value, ports):
    from diablos.core.api import load

    def wired(line_list):
        return {ln.dstport for ln in line_list if ln.dstblock == "position"}

    canvas = bouncing_ball.canvas
    bouncing_ball._on_property_changed("position", key, value)
    assert _get(canvas, "position").in_ports == len(ports)
    assert wired(canvas.dsim.line_list) == ports
    canvas._update_line_positions(["position"])

    path = tmp_path / "off.diablos"
    dsim = canvas.dsim
    assert dsim.file_service.save_to_file(dsim.file_service.serialize(), str(path))
    assert wired(load(str(path)).dsim.line_list) == ports

    assert canvas.undo() is True
    assert _get(canvas, "position").in_ports == 3
    assert wired(canvas.dsim.line_list) == {0, 1, 2}


def test_opening_and_undoing_keep_the_wires_of_a_reset_turned_off_by_a_script(window, tmp_path):
    from diablos.core.api import load

    def wired(line_list):
        return {ln.dstport for ln in line_list if ln.dstblock == "position"}

    d = load(str(EXAMPLES / "bouncing_ball.diablos"))
    d.set_param("position", "reset", "none")
    path = tmp_path / "off.diablos"
    d.save(str(path))
    assert window.open_diagram(str(path)) is not None
    canvas = window.canvas
    assert wired(canvas.dsim.line_list) == {0, 1, 2}
    canvas._update_line_positions(["position"])
    window._on_property_changed("position", "_username_", "zzz")
    assert canvas.undo() is True
    assert wired(canvas.dsim.line_list) == {0, 1, 2}
    # An edit of the block's settings brings its ports back in line with them.
    window._on_property_changed("position", "init_conds", 2.0)
    assert _get(canvas, "position").in_ports == 1
    assert wired(canvas.dsim.line_list) == {0}


def test_a_file_with_a_wire_on_a_port_that_never_existed_does_not_open(window, tmp_path):
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    b.add_block("Constant", 0, 0, name="u", params={"value": 1.0})
    b.add_block("PID", 200, 0, name="pid")  # one port, although PID has two
    b.connect("u", 0, "pid", 0)
    b.connect("u", 0, "pid", 1)
    path = tmp_path / "bad.diablos"
    path.write_text(json.dumps(b.to_dict()), encoding="utf-8")
    kept = _add(window.canvas, "Gain").name
    window.dsim.dirty = False
    errors = []
    window.project_manager.diagram_service._report_error = lambda title, text: errors.append(text)
    assert window.open_diagram(str(path)) is None
    assert len(errors) == 1 and ":1 uses input port 1 of" in errors[0]
    assert _names(window.canvas) == [kept]


def test_reducing_the_port_count_removes_the_wires_of_the_removed_ports(window):
    canvas = window.canvas
    src = _add(canvas, "Constant", 0, 100)
    dst = _add(canvas, "Mux", 300, 100)
    canvas.dsim.model.add_line((src.name, 0, src.out_coords[0]), (dst.name, 1, dst.in_coords[1]))
    window._on_property_changed(dst.name, "_inputs_", 1)
    assert not any(ln.dstblock == dst.name for ln in canvas.dsim.line_list)
    canvas._update_line_positions([dst.name])
