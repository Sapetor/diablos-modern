"""
FileService - File I/O operations for DiaBloS.
Handles saving and loading diagram files.
"""

import json
import os
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from diablos.core.qt_types import QRect

from diablos.core.atomic_io import atomic_write_json  # noqa: F401 - re-exported

logger = logging.getLogger(__name__)

# Choosing a file is a UI concern: the GUI sets FileService.choose_save_path /
# choose_open_path (diablos.gui.services.file_dialogs). Without them -- a
# headless engine -- save()/load() need an explicit path.


class FileService:
    """
    Service for saving and loading simulation diagrams.
    Handles JSON serialization/deserialization of blocks, lines, and metadata.

    Attributes:
        model: SimulationModel instance containing diagram data
        filename: Current filename for save/load operations
        SCREEN_WIDTH: Default window width for saved diagrams
        SCREEN_HEIGHT: Default window height for saved diagrams
    """

    def __init__(self, model: Any) -> None:
        """
        Initialize file service.

        Args:
            model: SimulationModel instance containing blocks and lines
        """
        self.model = model
        # File choosers, set by the GUI: ``choose_save_path(suggested_name)``
        # and ``choose_open_path()`` return a path, or "" when cancelled.
        self.choose_save_path: Optional[Callable[[str], str]] = None
        self.choose_open_path: Optional[Callable[[], str]] = None
        # Default new saves to the canonical .diablos extension. Older files
        # used .dat; load still accepts those for backward compatibility.
        self.filename: str = "data.diablos"
        self.SCREEN_WIDTH: int = 1280
        self.SCREEN_HEIGHT: int = 770
        #: Last write failure, as ``(path, exception)``, or ``None`` after a
        #: successful write. The GUI reads this to put a failed autosave in the
        #: status bar instead of leaving it in the log only.
        self.last_write_error: Optional[Any] = None
        # Optional document lifecycle observer supplied by DSim.
        self.on_saved = None
        self._saving_autosave = False
        #: Optional ``() -> (blocks, lines)`` returning the *root* diagram.
        #: While the user is navigated into a subsystem the model's lists are
        #: that subsystem's internals; DSim installs its ``get_root_context``
        #: here so every save serializes the whole document.
        self.root_context: Optional[Callable[[], Tuple[List[Any], List[Any]]]] = None

    def serialize(
        self,
        modern_ui_data: Optional[Dict[str, Any]] = None,
        sim_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Serialize the whole diagram into a dictionary (the root scope, see
        ``root_context``, even while a subsystem is open).

        Args:
            modern_ui_data: Additional UI state data
            sim_params: Simulation parameters

        Returns:
            Dictionary containing the diagram data.
        """
        # Prepare simulation data
        sim_params = sim_params or {}
        init_dict = {
            "wind_width": self.SCREEN_WIDTH,
            "wind_height": self.SCREEN_HEIGHT,
            "fps": 60,
            "sim_time": sim_params.get("sim_time", 1.0),
            "sim_dt": sim_params.get("sim_dt", 0.01),
            "sim_trange": sim_params.get("plot_trange", 100),
            "solver_method": sim_params.get("solver_method", "RK45"),
            "rtol": sim_params.get("rtol", 1e-9),
            "atol": sim_params.get("atol", 1e-12),
            "zero_crossing": bool(sim_params.get("zero_crossing", True)),
        }

        if self.root_context is not None:
            root_blocks, root_lines = self.root_context()
        else:
            root_blocks, root_lines = self.model.blocks_list, self.model.line_list

        # Serialize blocks (recurses into Subsystems via _serialize_block)
        blocks_dict = [self._serialize_block(block) for block in root_blocks]

        # Serialize lines, skipping virtual (hidden) Goto/From connections —
        # those are recreated at execution time by link_goto_from and must
        # NOT be persisted, or reopened files accumulate stale ghost lines.
        lines_dict = [
            self._serialize_line(line) for line in root_lines if not getattr(line, "hidden", False)
        ]

        # Assemble final data structure
        main_dict = {
            "sim_data": init_dict,
            "blocks_data": blocks_dict,
            "lines_data": lines_dict,
            "version": "2.0",
        }

        if modern_ui_data:
            main_dict["modern_ui_data"] = modern_ui_data

        return main_dict

    def _serialize_block(self, block: Any) -> Dict[str, Any]:
        """
        Serialize a single block to a dict. Recurses into Subsystems
        so their internal blocks, lines, ports, and ports_map are preserved.
        """
        block_dict = {
            "block_fn": block.block_fn,
            "sid": block.sid,
            "name": block.name,
            "username": block.username,
            "coords_left": block.left,
            "coords_top": block.top,
            "coords_width": block.width,
            "coords_height": block.height,
            "coords_height_base": block.height_base,
            "in_ports": block.in_ports,
            "out_ports": block.out_ports,
            "dragging": block.dragging,
            "selected": block.selected,
            "b_color": block.b_color.name(),
            "b_type": block.b_type,
            "io_edit": block.io_edit,
            "fn_name": block.fn_name,
            "params": block.saving_params(),
            "external": block.external,
            "flipped": block.flipped,
        }

        # Subsystem-specific: persist nested structure so reload can rebuild it.
        # Without this, reopened diagrams would have empty subsystems and the
        # flattener would silently produce no primitives from them.
        if block.block_fn == "Subsystem" or hasattr(block, "sub_blocks"):
            block_dict["sub_blocks"] = [
                self._serialize_block(child) for child in getattr(block, "sub_blocks", [])
            ]
            block_dict["sub_lines"] = [
                self._serialize_line(child_line)
                for child_line in getattr(block, "sub_lines", [])
                if not getattr(child_line, "hidden", False)
            ]
            block_dict["ports"] = getattr(block, "ports", {}) or {}
            # JSON only allows string keys; ports_map uses int port indices,
            # so coerce here and convert back on load.
            ports_map = getattr(block, "ports_map", {}) or {}
            block_dict["ports_map"] = {
                kind: {str(idx): name for idx, name in mapping.items()}
                for kind, mapping in ports_map.items()
            }

        return block_dict

    def _serialize_line(self, line: Any) -> Dict[str, Any]:
        """Serialize a single connection line to a dict."""
        return {
            "name": line.name,
            "sid": line.sid,
            "srcblock": line.srcblock,
            "srcport": line.srcport,
            "dstblock": line.dstblock,
            "dstport": line.dstport,
            "points": [(p.x(), p.y()) for p in line.points],
            "cptr": getattr(line, "cptr", 0),
            "selected": line.selected,
            # Persist routing state so manual / auto-routed waypoints survive
            # reload. Without these, DLine.__init__ runs the default router and
            # discards the saved bends.
            "modified": getattr(line, "modified", False),
            "routing_mode": getattr(line, "routing_mode", "bezier"),
            "auto_routed": getattr(line, "auto_routed", False),
        }

    def save_to_file(self, data: Dict[str, Any], filename: str) -> bool:
        """
        Write serialized data to a file.

        Args:
            data: Diagram data dict
            filename: Path to save
        """
        try:
            # Ensure the directory exists
            dirname = os.path.dirname(filename)
            if dirname:
                os.makedirs(dirname, exist_ok=True)

            atomic_write_json(filename, data)

            self.filename = os.path.basename(filename)
            self.model.dirty = False
            self.last_write_error = None
            if not self._saving_autosave and self.on_saved is not None:
                self.on_saved()
            logger.info(f"SAVED AS {filename}")
            return True
        except Exception as e:
            self.last_write_error = (filename, e)
            logger.error(f"Error saving file {filename}: {e}")
            return False

    def save(
        self,
        autosave: bool = False,
        modern_ui_data: Optional[Dict[str, Any]] = None,
        sim_params: Optional[Dict[str, Any]] = None,
        filepath: Optional[str] = None,
    ) -> int:
        """
        Legacy save method. Wraps serialize and save_to_file.
        """
        if not autosave:
            if filepath:
                file = filepath
            else:
                # .diablos is the canonical/default filter; .dat kept for back-compat.
                if self.choose_save_path is None:
                    logger.warning("save() needs a filepath: no file chooser (headless)")
                    return 1
                file = self.choose_save_path(self.filename)

            if not file:
                return 1
            # Default new saves to .diablos but accept an explicit .dat the user
            # typed (backward compatibility) rather than forcing a double extension.
            if not file.lower().endswith((".diablos", ".dat")):
                file += ".diablos"
        else:
            # Autosave into the *writable* saves/ folder. This used to be the
            # relative literal "saves/…" with a frozen-only redirect bolted on;
            # any launch with a read-only CWD (a macOS .app starts at cwd "/")
            # died with [Errno 30] Read-only file system: 'saves'. user_saves_path
            # resolves to <project root>/saves in dev and the per-user data dir
            # when frozen, and creates it, so the write always has somewhere to go.
            from diablos.core.app_paths import user_saves_path

            if filepath:
                file = filepath
            elif "_AUTOSAVE" not in self.filename:
                # Strip the extension robustly: filename[:-4] assumed a 3-char
                # extension (.dat) and mangled longer ones like .diablos.
                # Preserve the original extension (.diablos canonical, .dat legacy)
                # so the autosave matches the source file's format.
                stem, ext = os.path.splitext(self.filename)
                if ext.lower() not in (".diablos", ".dat"):
                    ext = ".diablos"
                file = user_saves_path(f"{stem}_AUTOSAVE{ext}")
            else:
                file = user_saves_path(self.filename)

        # Use new methods
        data = self.serialize(modern_ui_data, sim_params)
        # Keep the two-argument write hook compatible with existing overrides.
        # Suppress saved-state notification only for this autosave operation.
        previous_autosave = self._saving_autosave
        self._saving_autosave = autosave
        try:
            success = self.save_to_file(data, file)
        finally:
            self._saving_autosave = previous_autosave

        return 0 if success else 1

    def load(self, filepath: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Load diagram from a JSON file.

        Args:
            filepath: Path to file to load. If None, shows file dialog

        Returns:
            Dictionary containing:
                - sim_data: Simulation parameters (sim_time, sim_dt, etc.)
                - blocks_data: List of serialized block dictionaries
                - lines_data: List of serialized connection dictionaries
                - version: File format version string
                - modern_ui_data: Optional UI state data
            Returns None if user cancelled or error occurred
        """
        if filepath is None:
            # Show .diablos files (the format every example uses) by default,
            # while still accepting legacy .dat/.json files for back-compat.
            if self.choose_open_path is None:
                logger.warning("load() needs a filepath: no file chooser (headless)")
                return None
            filepath = self.choose_open_path()

            if not filepath:
                return None

        try:
            with open(filepath, "r", encoding="utf-8") as fp:
                data = json.load(fp)

            if not self._is_valid_diagram_data(data):
                logger.error(
                    f"File {filepath} is not a valid DiaBloS diagram "
                    f"(unexpected top-level structure)"
                )
                return None

            self.filename = os.path.basename(filepath)
            logger.info(f"LOADED FROM {filepath}")
            return data

        except Exception as e:
            logger.error(f"Error loading file {filepath}: {e}")
            return None

    @staticmethod
    def _is_valid_diagram_data(data: Any) -> bool:
        """
        Lightweight structural check for loaded diagram data.

        Guards against malformed/hostile files producing crashes deep inside
        reconstruction. We only assert the top-level shape here; individual
        bad blocks/lines are skipped per-record during apply_loaded_data.
        """
        if not isinstance(data, dict):
            return False
        # blocks_data / lines_data are optional (empty diagram), but when
        # present they must be lists so the reconstruction loops are safe.
        for key in ("blocks_data", "lines_data"):
            if key in data and not isinstance(data[key], list):
                return False
        sim_data = data.get("sim_data")
        if sim_data is not None and not isinstance(sim_data, dict):
            return False
        return True

    def apply_loaded_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply loaded data to the model, reconstructing the diagram.

        The new diagram is built off to the side first and only swapped into
        the model once every step has succeeded, so a file that fails to load
        leaves the diagram the user already had untouched.

        Args:
            data: Dictionary containing sim_data, blocks_data, lines_data from loaded file

        Returns:
            Dictionary with extracted simulation parameters:
                - sim_time: Total simulation duration
                - sim_dt: Simulation time step
                - plot_trange: Plot time range for scope displays

        Raises:
            ValueError: ``data`` does not have the shape of a diagram.
        """
        sim_params, blocks, lines = self.build_loaded_data(data)
        self.commit_loaded_data(blocks, lines)
        return sim_params

    def build_loaded_data(self, data: Any) -> Tuple[Dict[str, Any], List[Any], List[Any]]:
        """Reconstruct ``(sim_params, blocks, lines)`` without touching the model.

        Raises ``ValueError`` when ``data`` fails the structural check; any
        other exception escapes as-is. Either way the model is unchanged.
        """
        if not self._is_valid_diagram_data(data):
            raise ValueError("not a valid DiaBloS diagram (unexpected top-level structure)")

        # ``or {}``/``or []``: a key that is present but null means "absent".
        sim_data = data.get("sim_data") or {}
        sim_params = {
            "sim_time": sim_data.get("sim_time", 1.0),
            "sim_dt": sim_data.get("sim_dt", 0.01),
            "plot_trange": sim_data.get("sim_trange", 100),
            "solver_method": sim_data.get("solver_method", "RK45"),
            "rtol": sim_data.get("rtol", 1e-9),
            "atol": sim_data.get("atol", 1e-12),
            # Files written before zero-crossing detection existed have no such
            # key; they get the default (on), matching a fresh diagram.
            "zero_crossing": bool(sim_data.get("zero_crossing", True)),
        }

        # Recreate top-level blocks (recurses into Subsystems via _construct_block).
        # Each block is constructed defensively: a single malformed record
        # (e.g. missing required keys) is skipped and logged rather than
        # aborting the whole load.
        blocks: List[Any] = []
        for block_data in data.get("blocks_data") or []:
            try:
                block = self._construct_block(block_data)
            except Exception as e:
                logger.warning(f"Skipping malformed block during load: {e}")
                continue
            if block is not None:
                blocks.append(block)

        # Build username→name and name→name maps for flexible line references
        block_name_map = self._build_name_map(blocks)

        # Recreate top-level lines (defensively, as with blocks)
        lines: List[Any] = []
        for line_data in data.get("lines_data") or []:
            try:
                line = self._construct_line(line_data, block_name_map)
            except Exception as e:
                logger.warning(f"Skipping malformed line during load: {e}")
                continue
            if line is not None:
                lines.append(line)

        # Legacy migration: pre-fix diagrams persisted virtual Goto/From
        # lines as ordinary visible lines.  Detect them by their unique
        # signature (dstblock is a From block, which has no real input
        # ports) and mark them hidden so link_goto_from cleans them up
        # on the next execution_init.  Without this, reopened files
        # accumulate ghost lines visible on the canvas.
        from_block_names = {b.name for b in blocks if getattr(b, "block_fn", "") == "From"}
        if from_block_names:
            for line in lines:
                if line.dstblock in from_block_names and not getattr(line, "hidden", False):
                    line.hidden = True

        self._keep_wired_ports(blocks, lines)
        self._check_line_ports(blocks, lines)
        return sim_params, blocks, lines

    @staticmethod
    def _keep_wired_ports(blocks: List[Any], lines: List[Any]) -> None:
        """Give blocks back the input ports that a setting removed but wires still use.

        ``Diagram.set_param(name, "reset", "none")`` leaves the block's ports and
        wires in place, and the diagram runs: the block ignores the extra inputs.
        Rebuilding the block from the file takes the ports away, so a saved copy
        of that diagram would neither open nor run. Only ports the file counts
        in the block's ``in_ports`` come back.
        """
        for block in blocks:
            saved = getattr(block, "saved_in_ports", 0)
            if saved <= block.in_ports:
                continue
            used = [ln.dstport for ln in lines if ln.dstblock == block.name and ln.dstport < saved]
            count = max(used, default=-1) + 1
            if count > block.in_ports and block.keep_input_ports(count):
                logger.warning(
                    f"{block.name} has wires on input ports that its settings do not use; "
                    "they are kept and have no effect"
                )

    @staticmethod
    def _check_line_ports(blocks: List[Any], lines: List[Any]) -> None:
        """Raise ``ValueError`` naming a visible wire on a port its block does not have.

        Running without the wire would give the result of a different diagram.
        """
        by_name = {b.name: b for b in blocks}
        for line in lines:
            if getattr(line, "hidden", False):
                continue
            wire = f"{line.srcblock}:{line.srcport} -> {line.dstblock}:{line.dstport}"
            for name, port, kind in (
                (line.srcblock, line.srcport, "output"),
                (line.dstblock, line.dstport, "input"),
            ):
                block = by_name.get(name)
                if block is None:
                    continue
                count = len(block.out_coords if kind == "output" else block.in_coords)
                if port >= count:
                    raise ValueError(
                        f"the wire {wire} uses {kind} port {port} of {name}, "
                        f"but this {block.block_fn} has {count} {kind} port(s) (numbered from 0)"
                    )

    def commit_loaded_data(self, blocks: List[Any], lines: List[Any]) -> None:
        """Replace the model's diagram with ``blocks``/``lines`` built by
        :meth:`build_loaded_data`."""
        # In place: DSim and the canvas alias these lists.
        self.model.blocks_list[:] = blocks
        self.model.line_list[:] = lines
        self.model.update_lines()
        self.model.dirty = False

    def resolve_missing_blocks(self, blocks: List[Any]) -> int:
        """Replace placeholders whose type is now registered, in place.

        A diagram opened before its block types were available holds
        :class:`~diablos.core.simulation.missing_block.MissingBlock` placeholders; once
        the types are registered (e.g. the project's blocks folder was trusted
        and reloaded) each one is rebuilt from its current record. Walks into
        subsystems. Returns the number of blocks rebuilt.
        """
        known = {mb.block_fn for mb in self.model.menu_blocks}
        rebuilt = 0
        for index, block in enumerate(blocks):
            if getattr(block, "missing_block_type", None):
                if block.block_fn not in known:
                    continue
                replacement = self._construct_block(self._serialize_block(block))
                if replacement is not None and not getattr(replacement, "missing_block_type", None):
                    blocks[index] = replacement
                    rebuilt += 1
            elif getattr(block, "sub_blocks", None):
                rebuilt += self.resolve_missing_blocks(block.sub_blocks)
        return rebuilt

    @staticmethod
    def _build_name_map(blocks: list) -> Dict[str, str]:
        """Build {block.name: block.name, block.username: block.name} for line resolution."""
        name_map: Dict[str, str] = {}
        for block in blocks:
            name_map[block.name] = block.name
            if block.username:
                name_map[block.username] = block.name
        return name_map

    def _construct_block(self, block_data: Dict[str, Any]) -> Optional[Any]:
        """
        Reconstruct a single block from its serialized dict. Subsystem, Inport,
        and Outport are special — they inherit from DBlock (not BaseBlock) and
        therefore are not registered in menu_blocks, so they must be
        instantiated directly. For Subsystems, sub_blocks, sub_lines, ports,
        and ports_map are rebuilt recursively so the reloaded diagram matches
        what was saved.
        """
        from diablos.core.simulation.block import DBlock

        block_fn = block_data["block_fn"]
        block_rect = QRect(
            block_data["coords_left"],
            block_data["coords_top"],
            block_data["coords_width"],
            block_data["coords_height"],
        )
        params = block_data.get("params", {})

        menu_block = None
        if block_fn not in ("Subsystem", "Inport", "Outport"):
            menu_block = next(
                (mb for mb in self.model.menu_blocks if mb.block_fn == block_fn), None
            )

        if block_fn == "Subsystem":
            block = self._construct_subsystem(block_data, block_rect, params)
        elif block_fn in ("Inport", "Outport"):
            block = self._construct_port_block(block_fn, block_data, block_rect, params)
        elif menu_block is None:
            # Keep the record as a placeholder: dropping it lost the block and
            # its connections, and the next save deleted them for good.
            from diablos.core.simulation.missing_block import MissingBlock

            logger.warning(
                f"Block type {block_fn} is not available; keeping "
                f"{block_data.get('name') or block_fn} as a placeholder"
            )
            block = MissingBlock(
                block_data,
                block_rect,
                color=self.model._get_category_color("Other"),
                colors=self.model.colors,
            )
        else:
            category = getattr(menu_block, "category", "Other")
            block_color = self.model._get_category_color(category)

            if menu_block.block_class:
                try:
                    block_instance = menu_block.block_class()
                    b_type = getattr(block_instance, "b_type", block_data.get("b_type", 2))
                except Exception as e:
                    logger.warning(f"Failed to instantiate block_class for {block_fn}: {e}")
                    b_type = block_data.get("b_type", 2)
            else:
                b_type = block_data.get("b_type", 2)

            block = DBlock(
                block_fn,
                block_data["sid"],
                block_rect,
                block_color,
                block_data["in_ports"],
                block_data["out_ports"],
                b_type,
                menu_block.io_edit,
                menu_block.fn_name,
                params,
                block_data.get("external", False),
                username=block_data.get("username", ""),
                block_class=menu_block.block_class,
                colors=self.model.colors,
                category=category,
            )
            # The constructor derives the ports from the settings.
            block.saved_in_ports = block_data["in_ports"]

        # Restore the exact saved name. Subsystem boundary blocks (Inport/Outport)
        # are renamed by subsystem_manager based on port index rather than sid,
        # so re-deriving from block_fn+sid would produce the wrong key for
        # internal lines. Older save files without a "name" field keep the
        # constructor-generated default.
        saved_name = block_data.get("name")
        if saved_name:
            block.name = saved_name
            if block.params is not None:
                block.params["_name_"] = saved_name

        # height_base first: the flipped setter re-lays the ports and reads it.
        block.height_base = block_data.get("coords_height_base", block.height)
        block.flipped = block_data.get("flipped", False)

        # b_color is re-derived from the current palette via category, not
        # restored from the file — old files have stale palette hex baked in.

        return block

    def _construct_subsystem(self, block_data, block_rect, params):
        """Build a real Subsystem instance and recursively restore its contents."""
        from diablos.blocks.subsystem import Subsystem

        sid = block_data["sid"]
        username = block_data.get("username", "") or f"Subsystem{sid}"
        # Re-derive color from the live theme rather than the file's stale hex —
        # otherwise example diagrams saved under a different palette/theme render
        # with mismatched colors.
        subsystem_color = self.model._get_category_color("Routing")
        block = Subsystem(
            block_name=username,
            sid=sid,
            coords=block_rect,
            color=subsystem_color,
        )
        block.username = username
        if params:
            block.params.update(params)
            # Subsystem() is constructed with an empty params dict, so
            # init_params_list (which gates saving_params) starts empty and
            # would drop everything restored here -- the mask definition, its
            # parameter values and any library back-reference -- on the next
            # save. Recompute it with the same rule DBlock uses.
            block.init_params_list = [
                key for key in params if not (key.startswith("_") and key.endswith("_"))
            ]
        block.params["_name_"] = block.name
        block.external = block_data.get("external", False)

        # Restore external port layout and the index→port-name map.
        block.ports = block_data.get("ports", {}) or {}
        ports_map_raw = block_data.get("ports_map", {}) or {}
        block.ports_map = {
            kind: {int(idx): name for idx, name in mapping.items()}
            for kind, mapping in ports_map_raw.items()
        }

        # Recursively rebuild internal blocks and lines. As with the top-level
        # loops, skip and log a malformed child rather than aborting the load.
        for child_data in block_data.get("sub_blocks", []) or []:
            try:
                child = self._construct_block(child_data)
            except Exception as e:
                logger.warning(f"Skipping malformed sub-block during load: {e}")
                continue
            if child is not None:
                block.sub_blocks.append(child)

        sub_name_map = self._build_name_map(block.sub_blocks)
        for child_line_data in block_data.get("sub_lines", []) or []:
            try:
                child_line = self._construct_line(child_line_data, sub_name_map)
            except Exception as e:
                logger.warning(f"Skipping malformed sub-line during load: {e}")
                continue
            if child_line is not None:
                block.sub_lines.append(child_line)

        self._keep_wired_ports(block.sub_blocks, block.sub_lines)

        # Recompute external port positions now that ports dict is populated.
        try:
            block.update_Block()
        except Exception as e:
            logger.error(
                f"Subsystem update_Block failed after load "
                f"(name={getattr(block, 'name', '?')}, sid={sid}): {e}. "
                f"Reloaded subsystem may have stale/empty port geometry."
            )
        return block

    def _construct_port_block(self, block_fn, block_data, block_rect, params):
        """Build an Inport or Outport block (subsystem boundary markers)."""
        if block_fn == "Inport":
            from diablos.blocks.inport import Inport

            cls = Inport
        else:
            from diablos.blocks.outport import Outport

            cls = Outport

        sid = block_data["sid"]
        username = block_data.get("username", "") or f"{block_fn[:2]}{sid}"
        # Re-derive color from the live theme — example files have stale palette
        # hex baked in (Inport→Sources, Outport→Sinks).
        port_category = "Sources" if block_fn == "Inport" else "Sinks"
        port_color = self.model._get_category_color(port_category)
        block = cls(
            block_name=username,
            sid=sid,
            coords=block_rect,
            color=port_color,
        )
        if params:
            block.params.update(params)
        block.external = block_data.get("external", False)
        return block

    def _construct_line(
        self, line_data: Dict[str, Any], block_name_map: Dict[str, str]
    ) -> Optional[Any]:
        """Reconstruct a single connection line from its serialized dict."""
        from diablos.core.simulation.connection import DLine
        from diablos.core.qt_types import QPoint

        points = [tuple(p) if isinstance(p, list) else p for p in line_data["points"]]

        srcblock = block_name_map.get(line_data["srcblock"], line_data["srcblock"])
        dstblock = block_name_map.get(line_data["dstblock"], line_data["dstblock"])

        line = DLine(
            line_data["sid"],
            srcblock,
            line_data["srcport"],
            dstblock,
            line_data["dstport"],
            points,
        )

        # Replay saved routing. DLine.__init__ ran the default router which
        # discarded any intermediate waypoints — replay them here so manual
        # bends and auto-routed paths survive save/reload.
        saved_mode = line_data.get("routing_mode")
        if saved_mode:
            line.routing_mode = saved_mode
        line.auto_routed = bool(line_data.get("auto_routed", False))
        if line_data.get("modified") and len(points) > 1:
            line.modified = True
            saved_qpoints = [
                QPoint(int(p.x()), int(p.y())) if hasattr(p, "x") else QPoint(int(p[0]), int(p[1]))
                for p in points
            ]
            line.path, line.points, line.segments = line.create_trajectory(
                saved_qpoints[0], saved_qpoints[-1], [], points=saved_qpoints
            )

        return line
