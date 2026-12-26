"""
Modern Main Window for DiaBloS
Features modern layout, theming, and enhanced user interface.
"""

import os
import logging
import time
from typing import Any
from PyQt6.QtWidgets import QMainWindow, QWidget, QMessageBox, QFileDialog
from diablos.core.workspace import WorkspaceManager
from PyQt6.QtCore import Qt, QTimer, QEvent, QSettings
from diablos.gui.settings import SETTINGS_ORG, SETTINGS_APP
from diablos.core.i18n import tr

# Import existing DSim functionality
from diablos.core.lib import DSim
from diablos.core.diagram_validator import check_simulation_state
from diablos.gui.perf_helper import PerformanceHelper

# Import modern UI components
from diablos.gui.themes.theme_manager import theme_manager
from diablos.gui.widgets.toast_notification import ToastNotification
from diablos.gui.widgets.command_palette import CommandPalette
from diablos.gui.widgets.variable_editor import VariableEditor
from diablos.gui.widgets.workspace_editor import WorkspaceEditor
from diablos.gui.widgets.minimap_widget import MinimapWidget
from diablos.gui.widgets.waveform_inspector import WaveformInspector
from diablos.gui.widgets.tuning_panel import TuningPanel
from diablos.gui.controllers.tuning_controller import TuningController
from diablos.gui.controllers.simulation_controller import batch_simulation_active

# Logging is configured by the application entry point (diablos_modern.py via
# diablos.core.logging_config). Modules only acquire a logger at import time.
logger = logging.getLogger(__name__)

# One-time first-run welcome shown via the (non-blocking) toast on first launch.
# Extracted to module scope so it can be asserted on in tests without spinning
# up the full window. It is also the translation catalog key: the toast wraps it
# in ``tr()`` at show time so the language chosen at startup applies.
FIRST_RUN_WELCOME_MESSAGE = (
    "Welcome to DiaBloS! Drag a block from the palette to start, "
    "open File ▸ Examples for sample diagrams, or press F1 for shortcuts."
)

# Wall-clock budget (seconds) spent advancing an interpreted run per UI tick.
# The timer fires at 1/FPS; stepping only *once* per tick made a 10 s run at
# dt = 1 ms take ~167 s of wall clock. Keep it well under the frame interval so
# the window still repaints and stays responsive.
SIM_STEP_BUDGET_S = 0.010


class ModernDiaBloSWindow(QMainWindow):
    """Modern DiaBloS main window with enhanced UI."""

    def __init__(self, screen_geometry=None):
        super().__init__()
        logger.info("Starting Modern DiaBloS Application")

        # Store screen geometry for responsive sizing
        self.screen_geometry = screen_geometry

        # Default routing mode for new connections
        self.default_routing_mode = "bezier"
        self.use_fast_solver = True  # Enabled by default

        # Core DSim functionality
        # The GUI's single diagram is built on the process-level default
        # workspace, so legacy/user-block code calling WorkspaceManager()
        # keeps seeing the window's variables. Variables survive New/Open
        # (they belong to the window session, as before).
        from diablos.gui.themes.theme_manager import category_color

        self.dsim = DSim(workspace=WorkspaceManager(), category_color=category_color)
        # The engine has no plot windows of its own; give this DSim the GUI's.
        from diablos.gui.plotting.scope_plotter import ScopePlotter

        self.dsim.scope_plotter = ScopePlotter(self.dsim)
        self._attach_engine_ui(self.dsim)

        # Performance monitoring
        self.perf_helper = PerformanceHelper()

        # Core Managers (Must be before state init)
        self._init_core_managers()

        # Initialize state management (keeping from improved version)
        self._init_state_management()

        # Builders
        from diablos.gui.builders.menu_builder import MenuBuilder

        self.menu_builder = MenuBuilder(self)

        # Setup modern UI
        self._setup_window()
        self._setup_menubar()
        self._setup_toolbar()
        self._sync_transport()
        self._on_simulation_state_changed("idle")
        self._setup_layout()
        # Rebuild now that the canvas exists: canvas-scoped shortcuts (copy,
        # paste, flip, align, ...) attach to it.
        self._setup_menubar()
        self._setup_statusbar()
        self.layout_manager.fit_canvas_to_screen()

        # Connect property editor signals
        self.property_editor.property_changed.connect(self._on_property_changed)
        self.property_editor.pin_to_tuning.connect(self._add_to_tuning)
        # Wire the inspector to dsim so its empty-state view can render the
        # diagram inspector (V1) rather than a blank placeholder.
        if hasattr(self.property_editor, "set_diagram_context"):
            self.property_editor.set_diagram_context(self.dsim, self)

        # Initialize Variable Editor (Dockable)
        from PyQt6.QtWidgets import QDockWidget

        Area = Qt.DockWidgetArea
        self.variable_editor = VariableEditor(self)
        self.variable_editor_dock = QDockWidget(tr("Variable Editor"), self)
        self.variable_editor_dock.setWidget(self.variable_editor)
        self.variable_editor_dock.setAllowedAreas(
            Area.BottomDockWidgetArea | Area.RightDockWidgetArea
        )
        self.addDockWidget(Area.BottomDockWidgetArea, self.variable_editor_dock)
        self.variable_editor_dock.hide()  # Hidden by default

        # Connect variable editor signals
        self.variable_editor.variables_updated.connect(self._on_variables_updated)

        # Initialize Workspace Editor (Dockable)
        self.workspace_editor = WorkspaceEditor(self)
        self.workspace_editor_dock = QDockWidget(tr("Workspace Variables"), self)
        self.workspace_editor_dock.setWidget(self.workspace_editor)
        self.workspace_editor_dock.setAllowedAreas(
            Area.RightDockWidgetArea | Area.BottomDockWidgetArea
        )
        self.addDockWidget(Area.RightDockWidgetArea, self.workspace_editor_dock)
        self.workspace_editor_dock.hide()

        # Initialize Minimap (Dockable)
        self.minimap = MinimapWidget(self.canvas, self)
        self.minimap_dock = QDockWidget(tr("Minimap"), self)
        self.minimap_dock.setWidget(self.minimap)
        self.minimap_dock.setAllowedAreas(Area.RightDockWidgetArea | Area.LeftDockWidgetArea)
        self.addDockWidget(Area.RightDockWidgetArea, self.minimap_dock)
        self.minimap_dock.hide()  # Hidden by default

        # Create tuning panel and controller
        self.tuning_panel = TuningPanel()
        self.tuning_panel.hide()  # Hidden until first parameter is pinned
        # Insert into canvas area layout (after error panel)
        canvas_layout = self.canvas_area.layout()
        canvas_layout.addWidget(self.tuning_panel, 0)

        self.tuning_controller = TuningController(self.dsim, self.dsim.scope_plotter, parent=self)
        self.tuning_controller.set_status_callback(lambda msg: self.status_message.setText(msg))
        self.tuning_panel.param_changed.connect(self.tuning_controller.on_param_changed)
        self.tuning_panel.panel_cleared.connect(self.tuning_controller.deactivate)

        # Create toast notification (after canvas is created)
        self.toast = ToastNotification(self.canvas)

        # Welcome / empty-state overlay (shown only while the diagram is empty)
        from diablos.gui.widgets.welcome_overlay import WelcomeOverlay

        self.welcome_overlay = WelcomeOverlay(self.canvas, self)
        self.canvas.welcome_overlay = self.welcome_overlay

        # Create command palette
        self.command_palette = CommandPalette(self)
        self.command_palette.command_selected.connect(self._on_command_executed)
        self._setup_command_palette()

        # Ctrl+K / Cmd+K is bound by the Edit > Command Palette action
        # (application-wide), so it is reachable everywhere.

        # Initialize DSim components

        # Setup update timer
        self.update_timer = QTimer(self)
        self.update_timer.timeout.connect(self.safe_update)
        self.update_timer.start(int(1000 / self.dsim.FPS))

        # Setup auto-save timer (every 2 minutes)
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self._auto_save)
        self.autosave_timer.start(2 * 60 * 1000)  # 2 minutes in milliseconds
        from diablos.core.app_paths import user_data_path

        self.autosave_path = user_data_path("config/.autosave.diablos")

        # Check for auto-save file on startup
        self._startup_timers = []
        self._run_after_startup(500, self._check_autosave_recovery)

        # Show the one-time first-run welcome (after the window is shown so the
        # toast positions against the real canvas rect). Deferred + non-blocking;
        # it no-ops on every subsequent launch via QSettings.
        self._run_after_startup(800, self._maybe_show_first_run_welcome)

        # Schedule initial splitter sizing after window is shown
        # This ensures we use actual window dimensions, not screen dimensions
        QTimer.singleShot(0, self._initialize_splitter_sizes)

        logger.info("Modern DiaBloS Window initialized successfully")

    def _run_after_startup(self, delay_ms, callback):
        """Call ``callback`` once after ``delay_ms``, unless the window is closed first."""
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(callback)
        timer.start(delay_ms)
        self._startup_timers.append(timer)

    def _init_core_managers(self):
        """Instantiate the core manager/controller objects.

        Extracted from __init__ to keep the constructor at a readable altitude;
        ordering is preserved (these must exist before _init_state_management).
        """
        from diablos.gui.managers.project_manager import ProjectManager

        self.project_manager = ProjectManager(self)

        from diablos.gui.managers.recent_files_manager import RecentFilesManager

        self.recent_files_manager = RecentFilesManager(self)

        from diablos.gui.managers.appearance_manager import AppearanceManager

        self.appearance_manager = AppearanceManager(self)

        from diablos.gui.managers.status_bar_manager import StatusBarManager

        self.status_bar_manager = StatusBarManager(self)

        from diablos.gui.managers.property_controller import PropertyController

        self.property_controller = PropertyController(self)

        from diablos.gui.managers.command_palette_manager import CommandPaletteManager

        self.command_palette_manager = CommandPaletteManager(self)

        from diablos.gui.managers.layout_manager import LayoutManager

        self.layout_manager = LayoutManager(self)

        from diablos.gui.managers.window_setup_manager import WindowSetupManager

        self.window_setup_manager = WindowSetupManager(self)

        from diablos.gui.managers.view_actions_manager import ViewActionsManager

        self.view_actions_manager = ViewActionsManager(self)

        from diablos.gui.managers.simulation_actions_manager import SimulationActionsManager

        self.simulation_actions_manager = SimulationActionsManager(self)

        from diablos.gui.controllers.experiment_controller import ExperimentController

        self.experiment_controller = ExperimentController(self)

        from diablos.gui.managers.mask_library_manager import MaskLibraryManager

        self.mask_library_manager = MaskLibraryManager(self)

    def _init_state_management(self):
        """Expose the project manager's diagram service on the window."""
        self.diagram_service = self.project_manager.diagram_service

    # Window/menubar/toolbar facades -> WindowSetupManager (see managers/window_setup_manager.py)
    def _setup_window(self):
        """Setup main window properties with screen-aware sizing."""
        self.window_setup_manager.setup_window()

    def _setup_menubar(self):
        """Setup modern menu bar."""
        self.window_setup_manager.setup_menubar()

    # -- Localization -------------------------------------------------------

    def set_language(self, code: str):
        """Switch the UI language and persist the choice.

        ``code`` is a catalog code (``"es"``) or ``"system"`` to follow the host
        locale. The chrome retranslates immediately; windows that are already
        open keep the language they were built with until reopened.
        """
        from diablos.core.i18n import set_language
        from diablos.gui.language_settings import store_language_setting

        store_language_setting(code)
        resolved = set_language(code)
        self.retranslate_ui()
        self._notify(
            tr("Language changed"),
            "\U0001f310 " + tr("Language changed. Open windows keep the previous language."),
        )
        logger.info("UI language switched to %r (requested %r)", resolved, code)

    def retranslate_ui(self):
        """Re-apply every string owned by the main window in the new language.

        Menus are rebuilt wholesale (``MenuBuilder.setup_menubar`` clears the
        bar first), while the toolbar, palette and status bar reuse their
        widgets and only replace text -- so signal connections and the current
        simulation state survive a language switch.
        """
        from diablos.gui import __version__
        from diablos.gui.managers.window_setup_manager import WINDOW_TITLE

        self.setWindowTitle(tr(WINDOW_TITLE, version=__version__))
        self._setup_menubar()

        for widget, method in (
            (getattr(self, "toolbar", None), "retranslate_ui"),
            (getattr(self, "block_palette", None), "retranslate_ui"),
            (getattr(self, "status_bar_manager", None), "retranslate_ui"),
        ):
            if widget is not None and hasattr(widget, method):
                try:
                    getattr(widget, method)()
                except Exception:
                    logger.exception("Retranslating %s failed", type(widget).__name__)

        for title, dock in (
            (tr("Variable Editor"), getattr(self, "variable_editor_dock", None)),
            (tr("Workspace Variables"), getattr(self, "workspace_editor_dock", None)),
            (tr("Minimap"), getattr(self, "minimap_dock", None)),
            (tr("Waveforms"), getattr(self, "waveform_inspector_dock", None)),
        ):
            if dock is not None:
                dock.setWindowTitle(title)

        if hasattr(self, "palette_panel_title"):
            self.palette_panel_title.setText(tr("Block Palette"))
        if hasattr(self, "properties_panel_title"):
            self.properties_panel_title.setText(tr("Properties"))

        # Re-render the inspector so param labels/tooltips pick up the new
        # language: set_block() rebuilds the form from the current selection.
        if hasattr(self, "property_editor"):
            try:
                self.property_editor.set_block(self.property_editor.block)
            except Exception:
                logger.debug("Property editor refresh after language change failed", exc_info=True)

        if hasattr(self, "canvas"):
            self.canvas.update()

    def create_subsystem(self):
        """Create subsystem from selection (delegate to canvas)."""
        if hasattr(self, "canvas") and hasattr(self.canvas, "_create_subsystem_trigger"):
            self.canvas._create_subsystem_trigger()

    # Mask / user-library facades -> MaskLibraryManager
    def edit_block_mask(self, block=None):
        """Edit the mask of the selected (or given) Subsystem."""
        return self.mask_library_manager.edit_mask(block)

    def look_under_mask(self, block=None):
        """Navigate into the selected (or given) Subsystem."""
        return self.mask_library_manager.look_under_mask(block)

    def save_as_library_block(self, block=None, path=None):
        """Save the selected (or given) Subsystem as a reusable library block."""
        return self.mask_library_manager.save_as_library_block(block, path)

    def reload_from_library(self, block=None):
        """Re-sync a library instance's contents from its source file."""
        return self.mask_library_manager.reload_from_library(block)

    def refresh_block_library(self):
        """Re-scan the user library folders and rebuild the palette."""
        return self.mask_library_manager.refresh_library()

    # User block facades -> src/diablos/core/user_blocks.py (see docs/BLOCK_API.md)
    def _current_diagram_path(self):
        """Path of the open diagram, for the project-local ``blocks/`` folder."""
        service = getattr(self, "diagram_service", None)
        return getattr(service, "current_file", None) or getattr(
            self.dsim, "current_filepath", None
        )

    def reload_user_blocks(self, quiet=False, diagram_path=None, ask_trust=True):
        """Re-read user block modules from disk and rebuild the palette.

        Modules are re-imported, so editing a block file and triggering this
        action is enough to see the change -- no restart. ``quiet`` skips the
        status-bar message, for the implicit reload around opening a diagram
        (whose own "Diagram opened" message should stand).

        ``diagram_path`` registers the blocks for a diagram that is *about to*
        be opened (its project ``blocks/`` and ``library/`` folders) instead of
        the open one; the open diagram is then left alone, since it is about
        to be replaced. Otherwise placeholders in the open diagram whose type
        is now available are turned back into real blocks. ``ask_trust=False``
        skips the trust question (the folder's earlier answer stands).
        """
        from diablos.core.user_blocks import user_block_search_paths

        model = getattr(self.dsim, "model", None)
        if model is None or not hasattr(model, "reload_blocks"):
            logger.warning("This window's model does not support reloading user blocks")
            return 0
        for_open_diagram = diagram_path is None
        if for_open_diagram:
            diagram_path = self._current_diagram_path()
        if ask_trust:
            self._confirm_project_blocks_trust(diagram_path)
        try:
            count = model.reload_blocks(diagram_path)
        except Exception as exc:
            logger.exception("Reloading user blocks failed")
            QMessageBox.warning(
                self,
                tr("User blocks"),
                tr("Could not reload user blocks: {error}", error=exc),
            )
            return 0
        self.dsim.menu_blocks = model.menu_blocks
        palette = getattr(self, "block_palette", None) or getattr(self, "palette_widget", None)
        if palette is not None and hasattr(palette, "refresh_blocks"):
            palette.refresh_blocks()
        if for_open_diagram and hasattr(self.dsim, "resolve_missing_blocks"):
            if self.dsim.resolve_missing_blocks():
                canvas = getattr(self, "canvas", None)
                if canvas is not None:
                    canvas.update()
        logger.info(
            "Reloaded user blocks: %d registered from %s",
            count,
            user_block_search_paths(diagram_path),
        )
        if not quiet:
            self._notify(tr("Reloaded user blocks: {count} available", count=count))
        return count

    def _confirm_project_blocks_trust(self, diagram_path=None):
        """Ask before importing an untrusted project-local ``blocks/`` folder.

        Importing a block module runs its code, and the folder may have come
        with a downloaded diagram, so it is only scanned once the user has
        trusted it (see ``diablos.core.user_blocks``). Declining opens the diagram
        with its project blocks as placeholders (kept on save, but the diagram
        cannot run); the question comes back on the next reload.
        ``diagram_path`` defaults to the open diagram.
        Returns True if the folder was trusted just now.
        """
        from diablos.core.user_blocks import (
            project_blocks_dir,
            trust_project_blocks,
            untrusted_project_block_files,
        )

        if diagram_path is None:
            diagram_path = self._current_diagram_path()
        files = untrusted_project_block_files(diagram_path)
        if not files:
            return False
        folder = project_blocks_dir(diagram_path)

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Trust project blocks?"))
        box.setText(
            tr(
                "This diagram's folder contains Python block modules. Loading "
                "them runs their code on this computer with your permissions."
            )
        )
        box.setInformativeText(
            tr(
                "Only load them if you trust where this project came from.\n\n"
                "Folder: {folder}\nModules: {modules}",
                folder=folder,
                modules=", ".join(os.path.basename(f) for f in files),
            )
        )
        trust_button = box.addButton(tr("Trust and Load"), QMessageBox.ButtonRole.AcceptRole)
        skip_button = box.addButton(
            tr("Open Without Project Blocks"), QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(skip_button)
        box.exec()
        if box.clickedButton() is not trust_button:
            logger.info("Project blocks in %s left unloaded (not trusted)", folder)
            return False
        try:
            trust_project_blocks(folder)
        except OSError as exc:
            logger.warning("Could not record %s as trusted: %s", folder, exc)
            return False
        return True

    def open_user_blocks_folder(self):
        """Open the per-user blocks folder in the system file manager."""
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices

        from diablos.core.user_blocks import user_blocks_dir

        try:
            folder = user_blocks_dir(create=True)
            opened = QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
        except Exception as exc:
            logger.warning("Could not open the user blocks folder: %s", exc)
            opened = False
            folder = ""
        if not opened:
            QMessageBox.information(
                self,
                tr("User blocks folder"),
                tr("Put your block modules in:\n{path}", path=folder),
            )
        return folder

    def _warn_about_missing_block_types(self):
        """Tell the user when the open diagram holds blocks of unavailable types.

        ``FileService`` keeps such a block as a placeholder (see
        ``src/diablos/core/simulation/missing_block.py``), so the check reads the live
        diagram: it reports exactly what could not be reconstructed, after the
        project's own blocks were registered. Returns the missing type names.
        """
        from diablos.core.simulation.missing_block import missing_block_types
        from diablos.core.user_blocks import missing_blocks_message

        if hasattr(self.dsim, "get_root_context"):
            root_blocks = self.dsim.get_root_context()[0]
        else:
            root_blocks = getattr(self.dsim, "blocks_list", [])
        missing = missing_block_types(root_blocks)
        if not missing:
            return []
        path = self._current_diagram_path()
        logger.warning("Diagram %s uses unavailable block types: %s", path, missing)
        QMessageBox.warning(
            self,
            tr("Missing block types"),
            missing_blocks_message(missing, path),
        )
        return missing

    def toggle_minimap(self):
        """Toggle visibility of the minimap dock."""
        self.view_actions_manager.toggle_minimap()

    def _attach_engine_ui(self, dsim):
        """Give the engine its GUI hooks: the settings dialog, the file
        choosers and the application preference it reads (the engine itself
        has no Qt)."""
        from diablos.gui import sim_prefs
        from diablos.gui.widgets.simulation_dialogs import ask_simulation_settings

        def settings_dialog(dsim_, parent=None, accept_label=None):
            return ask_simulation_settings(dsim_, parent or self, accept_label)

        dsim.settings_dialog = settings_dialog
        from diablos.gui.services.file_dialogs import prompt_open_path, prompt_save_path

        dsim.file_service.choose_save_path = prompt_save_path
        dsim.file_service.choose_open_path = prompt_open_path
        dsim.ask_before_run = sim_prefs.ask_before_run()
        dsim.on_ask_before_run_changed = sim_prefs.set_ask_before_run

    def _set_scaling(self, factor):
        """Store the UI scale for the next launch (see src/diablos/gui/ui_scale.py)."""
        from diablos.gui.ui_scale import store_ui_scale

        if not store_ui_scale(factor):
            # Don't claim a restart will apply something that was never stored.
            self.status_message.setText(tr("Could not save the UI scaling setting"))
            return

        QMessageBox.information(
            self,
            tr("UI Scaling"),
            tr(
                "The UI scaling factor has been changed. "
                "Please restart the application for the changes to take effect."
            ),
        )

    def show_preferences(self):
        """Open File > Preferences (appearance, language, editing, simulation)."""
        from diablos.gui.widgets.preferences_dialog import PreferencesDialog

        dialog = PreferencesDialog(self)
        self._preferences_dialog = dialog
        dialog.exec()

    def _set_default_routing_mode(self, mode):
        """Set the default routing mode for new connections."""
        if mode in ["bezier", "orthogonal"]:
            self.default_routing_mode = mode

            # Pass the setting to the canvas
            if hasattr(self, "canvas"):
                self.canvas.connection_manager.connection_state.default_routing_mode = mode

            logger.info(f"Default connection routing mode set to: {mode}")

    def _setup_toolbar(self):
        """Setup modern toolbar."""
        self.window_setup_manager.setup_toolbar()

    # Layout/panel facades -> LayoutManager (see managers/layout_manager.py)
    def _setup_layout(self):
        """Setup modern layout with splitters."""
        self.layout_manager.setup_layout()

    def _initialize_splitter_sizes(self):
        """Initialize splitter sizes based on actual window dimensions."""
        self.layout_manager.initialize_splitter_sizes()

    def _create_left_panel(self) -> QWidget:
        """Create modern left panel for block palette."""
        return self.layout_manager.create_left_panel()

    def _create_canvas_area(self) -> QWidget:
        """Create modern canvas area with responsive sizing and error panel."""
        return self.layout_manager.create_canvas_area()

    def _create_property_panel(self) -> QWidget:
        """Create modern property panel on right side with size constraints."""
        return self.layout_manager.create_property_panel()

    def eventFilter(self, obj, event):
        """Forward focus to child input widgets inside the property scroll area.
        A QScrollArea viewport absorbs clicks without focusing children."""
        if obj is self._prop_scroll_viewport and event.type() == QEvent.Type.MouseButtonPress:
            child = obj.childAt(event.pos())
            # Walk up to find the first focusable widget
            while child and child.focusPolicy() == Qt.FocusPolicy.NoFocus:
                child = child.parentWidget()
            if child and child is not obj:
                child.setFocus(Qt.FocusReason.MouseFocusReason)
        return super().eventFilter(obj, event)

    # Status-bar facades -> StatusBarManager (see managers/status_bar_manager.py)
    def _setup_statusbar(self):
        """Build the compact pill-style status bar."""
        self.status_bar_manager.setup()

    def _refresh_status_counts(self):
        """Update the counts pill from current dsim state."""
        self.status_bar_manager.refresh_counts()

    def _refresh_file_status(self):
        """Update filename + unsaved indicator in the status bar."""
        self.status_bar_manager.refresh_file_status()

    def paintEvent(self, event):
        """Paint event - delegated to canvas widget."""
        pass

    # Toolbar action handlers (delegation to project_manager)
    def open_diagram(self, filename=None):
        """Open ``filename``, or ask for a diagram when None.

        The path is settled first so the project's own ``blocks/`` folder can
        be trusted and registered *before* the file is rebuilt; otherwise its
        block types would be unknown while loading.
        """
        if not filename:
            service = getattr(self, "diagram_service", None) or getattr(
                self.project_manager, "diagram_service", None
            )
            filename = service.choose_open_file() if service is not None else ""
            if not filename:
                return None
        return self._open_diagram_path(filename, self.project_manager.open_diagram)

    def open_example(self, filename):
        return self._open_diagram_path(filename, self.project_manager.open_example)

    def _open_diagram_path(self, path, load):
        """Register ``path``'s project blocks, ``load(path)``, then report gaps.

        Unsaved edits are settled first (save / discard / cancel), before the
        project's block folder is trusted or registered, so a cancelled open
        changes neither the diagram nor its extension context.
        """
        if not self._settle_unsaved_changes():
            return None
        if getattr(self, "_presentation_view", None):
            self.set_presentation_mode(False)
        self.reload_user_blocks(quiet=True, diagram_path=path)
        result = load(path)
        if result is None:
            # Not opened: rebuild the palette for the diagram still open.
            self.reload_user_blocks(quiet=True, ask_trust=False)
            return None
        self._sync_transport()
        self._warn_about_missing_block_types()
        return result

    def save_diagram(self):
        self.project_manager.save_diagram()

    def export_tikz(self):
        """Open the TikZ export dialog."""
        from PyQt6.QtWidgets import QMessageBox

        if not self.dsim.blocks_list:
            QMessageBox.information(self, tr("Export TikZ"), tr("No blocks to export."))
            return
        from diablos.gui.widgets.tikz_export_dialog import TikZExportDialog

        TikZExportDialog(self.dsim.blocks_list, self.dsim.line_list, parent=self).exec()

    def _default_export_dir(self) -> str:
        """Directory an export/screenshot Save dialog should start in.

        The CWD is the natural choice in dev, but a packaged app launched from
        Finder starts at ``/``: suggesting ``/diagram.png`` sends the user
        straight into ``[Errno 30] Read-only file system``. Fall back to the
        writable ``saves/`` folder whenever the CWD cannot be written.
        """
        from diablos.core.app_paths import writable_dir_or_saves

        return writable_dir_or_saves(os.getcwd())

    def export_python_script(self):
        """Export the diagram as a self-contained numpy/scipy simulation script."""
        from PyQt6.QtWidgets import QMessageBox

        from diablos.core.export.python_codegen import CodegenError, PythonCodeGenerator
        from diablos.gui.tools.file_dialogs import ask_save_path

        if not self.dsim.blocks_list:
            QMessageBox.information(self, tr("Export Python Script"), tr("No blocks to export."))
            return

        diagram_name = os.path.basename(getattr(self.dsim, "filename", "") or "model.diablos")
        default_path = os.path.join(
            self._default_export_dir(), os.path.splitext(diagram_name)[0] + ".py"
        )
        path = ask_save_path(
            self,
            tr("Export as Python Script"),
            default_path,
            [(tr("Python Script") + " (*.py)", ".py")],
        )
        if not path:
            return

        try:
            generator = PythonCodeGenerator.from_dsim(self.dsim, diagram_name=diagram_name)
            source = generator.generate()
        except CodegenError as exc:
            # Unsupported blocks / algebraic loops: say which, don't write a
            # half-working script.
            QMessageBox.warning(self, tr("Export Python Script"), str(exc))
            self.status_message.setText(tr("Python export failed"))
            return
        except Exception as exc:  # noqa: BLE001 - surface any generator failure
            logger.warning("Python script export failed", exc_info=True)
            QMessageBox.critical(
                self,
                tr("Export Python Script"),
                tr("Could not generate the script:\n{error}", error=exc),
            )
            self.status_message.setText(tr("Python export failed"))
            return

        try:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(source)
        except OSError as exc:
            logger.warning("Could not write %s: %s", path, exc)
            QMessageBox.critical(
                self,
                tr("Export Python Script"),
                tr("Could not write the file:\n{error}", error=exc),
            )
            self.status_message.setText(tr("Python export failed"))
            return

        name = os.path.basename(path)
        self._notify(
            tr("Exported Python script: {name}", name=name),
            "\U0001f40d " + tr("Exported {name}", name=name),
        )
        if generator.warnings:
            QMessageBox.warning(
                self,
                tr("Export Python Script"),
                tr("The script was written, with warnings:")
                + "\n\n"
                + "\n\n".join(generator.warnings),
            )

    def _notify(self, status, toast=None):
        """Set the status-bar message and (optionally) show a toast."""
        self.status_message.setText(status)
        if toast and hasattr(self, "toast"):
            self.toast.show_message(toast)

    def export_image(self):
        """Export the diagram as a PNG or SVG image (content only, no chrome)."""
        from diablos.gui.tools.diagram_image_exporter import export_diagram_to_file
        from diablos.gui.tools.file_dialogs import ask_save_path

        if not self.dsim.blocks_list and not self.dsim.line_list:
            self.status_message.setText(tr("Nothing to export"))
            return

        path = ask_save_path(
            self,
            tr("Export as Image"),
            os.path.join(self._default_export_dir(), "diagram.png"),
            [(tr("PNG Image") + " (*.png)", ".png"), (tr("SVG Image") + " (*.svg)", ".svg")],
        )
        if not path:
            return

        if export_diagram_to_file(self.canvas, path):
            name = os.path.basename(path)
            self._notify(
                tr("Exported image: {name}", name=name),
                "\U0001f5bc️ " + tr("Exported {name}", name=name),
            )
        else:
            logger.warning("Failed to export diagram image to %s", path)
            self.status_message.setText(tr("Image export failed"))

    def copy_diagram_image(self):
        """Copy the diagram to the clipboard as an image (content only)."""
        from diablos.gui.tools.diagram_image_exporter import copy_diagram_to_clipboard

        if copy_diagram_to_clipboard(self.canvas):
            self._notify(tr("Diagram copied to clipboard"), "\U0001f5bc️ " + tr("Copied diagram"))
        else:
            self.status_message.setText(tr("Nothing to copy"))

    # Analysis/experiment facades -> ExperimentController (see controllers/experiment_controller.py)
    def linearize_and_analyze(self):
        """Linearize the diagram at an operating point and show analysis."""
        self.experiment_controller.linearize_and_analyze()

    def find_operating_point(self):
        """Solve for an equilibrium (trim point) and show the result."""
        self.experiment_controller.find_operating_point()

    def run_monte_carlo(self):
        """Run a Monte-Carlo ensemble of the current diagram and show statistics."""
        self.experiment_controller.run_monte_carlo()

    def transfer_function_between_blocks(self):
        """Show the closed-loop transfer function between two selected blocks."""
        self.experiment_controller.transfer_function_between_blocks()

    def run_parameter_sweep(self):
        """Sweep one/two block parameters across a grid and show the results."""
        self.experiment_controller.run_parameter_sweep()

    # Simulation facades -> SimulationActionsManager (see managers/simulation_actions_manager.py)
    def pause_simulation(self):
        """Pause simulation."""
        self.simulation_actions_manager.pause()

    def step_simulation(self):
        """Execute a single timestep of the simulation."""
        self.simulation_actions_manager.step()

    def show_plots(self):
        """Show plots."""
        if not hasattr(self.dsim, "run_history"):
            return
        history = getattr(self.dsim, "run_history", [])
        if not history:
            QMessageBox.information(
                self, tr("Waveform Inspector"), tr("No scope data available yet.")
            )
            return

        if not hasattr(self, "waveform_inspector_dock"):
            from PyQt6.QtWidgets import QDockWidget

            self.waveform_inspector = WaveformInspector(self.dsim)
            self.waveform_inspector_dock = QDockWidget(tr("Waveforms"), self)
            self.waveform_inspector_dock.setWidget(self.waveform_inspector)
            self.waveform_inspector_dock.setAllowedAreas(
                Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
            )
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.waveform_inspector_dock)

            if hasattr(self, "variable_editor_dock"):
                self.tabifyDockWidget(self.variable_editor_dock, self.waveform_inspector_dock)
        else:
            self.waveform_inspector.refresh_history()
        self.waveform_inspector_dock.show()
        self.waveform_inspector_dock.raise_()

    def capture_screen(self):
        """Save a PNG screenshot of the application window.

        Grabs the on-screen region covering this window's frame, so native
        window chrome and any floating result windows (Bode/Nyquist/scope)
        overlapping it are included -- matching the project's hero screenshot.
        Falls back to a chrome-less widget grab if the screen capture is
        unavailable (e.g. some headless/offscreen platforms).
        """
        from PyQt6.QtWidgets import QApplication

        default_path = os.path.join(self._default_export_dir(), "screenshot.png")
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Save Screenshot"), default_path, tr("PNG Image") + " (*.png)"
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"

        pixmap = None
        try:
            handle = self.windowHandle()
            screen = handle.screen() if handle is not None else QApplication.primaryScreen()
            if screen is not None:
                geo = self.frameGeometry()
                # Windows and X11 interpret desktop capture offsets from this screen.
                if QApplication.platformName() in {"windows", "xcb"}:
                    geo.translate(-screen.geometry().topLeft())
                pixmap = screen.grabWindow(0, geo.x(), geo.y(), geo.width(), geo.height())
                if pixmap.isNull():
                    pixmap = None
        except Exception:
            logger.debug("Screen-region capture failed; falling back to widget grab", exc_info=True)

        if pixmap is None:
            pixmap = self.grab()  # chrome-less, but works on every platform

        if pixmap.save(path, "PNG"):
            name = os.path.basename(path)
            if hasattr(self, "status_message"):
                self.status_message.setText(tr("Screenshot saved: {name}", name=name))
            if hasattr(self, "toast"):
                self.toast.show_message("\U0001f4f8 " + tr("Saved {name}", name=name))
        else:
            logger.warning("Failed to save screenshot to %s", path)
            if hasattr(self, "toast"):
                self.toast.show_message(tr("Screenshot save failed"))

    # View-action facades -> ViewActionsManager (see managers/view_actions_manager.py)
    def set_zoom(self, factor: float):
        """Set zoom factor."""
        self.view_actions_manager.set_zoom(factor)

    # Appearance facades -> AppearanceManager (see managers/appearance_manager.py)
    def toggle_theme(self):
        """Toggle theme and persist the choice."""
        self.appearance_manager.toggle_theme()

    def _set_palette(self, palette_key: str):
        """Switch the active block-color palette and persist the choice."""
        self.appearance_manager.set_palette(palette_key)

    def _toggle_solid_fills(self, checked: bool):
        """Toggle solid block fills and persist the choice."""
        self.appearance_manager.toggle_solid_fills(checked)

    def _save_user_preferences(self):
        """Persist all UI preferences (theme, palette, solid_fills) to user_preferences.json."""
        self.appearance_manager.save_preferences()

    def on_theme_changed(self):
        """Handle theme changes."""
        self.appearance_manager.on_theme_changed()

    def _update_statusbar_colors(self):
        """Apply theme to the status bar shell. Individual pills own their own styles."""
        self.appearance_manager.update_statusbar_colors()

    def _update_menubar_colors(self):
        """Update menubar colors for proper contrast."""
        self.appearance_manager.update_menubar_colors()

    # Menu action handlers (simplified for Phase 1)
    def undo_action(self):
        """Undo last action."""
        if hasattr(self, "canvas"):
            if self.canvas.undo():
                self.status_message.setText(tr("Undo"))
                self.toast.show_message("⟲ " + tr("Undo"))

    def redo_action(self):
        """Redo last undone action."""
        if hasattr(self, "canvas"):
            if self.canvas.redo():
                self.status_message.setText(tr("Redo"))
                self.toast.show_message("⟳ " + tr("Redo"))

    def select_all(self):
        """Select all blocks in the diagram."""
        if hasattr(self, "canvas"):
            # Deselect all lines first
            for line in self.canvas.dsim.line_list:
                line.selected = False

            # Select all blocks
            selected_count = 0
            for block in self.canvas.dsim.blocks_list:
                block.selected = True
                selected_count += 1

            # Update canvas to show selection
            self.canvas.update()

            if selected_count > 0:
                self.status_message.setText(tr("Selected {count} block(s)", count=selected_count))
            else:
                self.status_message.setText(tr("No blocks to select"))

    def zoom_in(self):
        self.view_actions_manager.zoom_in()

    def zoom_out(self):
        self.view_actions_manager.zoom_out()

    def toggle_grid(self):
        """Toggle grid visibility."""
        self.view_actions_manager.toggle_grid()

    # Command-palette facades -> CommandPaletteManager (see managers/command_palette_manager.py)
    def show_command_palette(self):
        """Show the command palette for quick access."""
        self.command_palette_manager.show()

    def _setup_command_palette(self):
        """Build the command palette index — blocks, sim, view, files, help."""
        self.command_palette_manager.setup()

    def _add_block_from_palette_menu(self, menu_block):
        """Add a block to the canvas from command palette."""
        self.command_palette_manager.add_block_from_palette_menu(menu_block)

    def _on_command_executed(self, command_type: str, data: dict):
        """Handle command palette command execution."""
        self.command_palette_manager.on_command_executed(command_type, data)

    def set_presentation_mode(self, enabled):
        """Maximize the diagram for a projector without changing the saved layout."""
        previous = getattr(self, "_presentation_view", None)
        if enabled == (previous is not None):
            return
        if enabled:
            self._presentation_view = (
                self.canvas.zoom_factor,
                self.canvas.pan_offset,
                self.main_splitter.sizes(),
                self.center_splitter.sizes(),
                self.left_panel.isHidden(),
                self.property_panel.isHidden(),
            )
            self.left_panel.hide()
            self.property_panel.hide()
            self.toast.show_message(tr("Press F11 to restore the panels"))
        else:
            self._presentation_view = None
            zoom, pan, main_sizes, center_sizes, left_hidden, right_hidden = previous
            self.left_panel.setHidden(left_hidden)
            self.property_panel.setHidden(right_hidden)
            self.main_splitter.setSizes(main_sizes)
            self.center_splitter.setSizes(center_sizes)
            self.set_zoom(zoom)
            self.toolbar.set_zoom_factor(zoom)
            self.canvas.zoom_pan_manager.state.pan_offset = pan
            self.canvas.update()
        self.presentation_action.setChecked(enabled)
        if enabled:
            QTimer.singleShot(0, self._fit_presentation)

    def _fit_presentation(self):
        if getattr(self, "_presentation_view", None) and self.dsim.blocks_list:
            self.fit_to_window()
            self.toolbar.set_zoom_factor(self.canvas.zoom_factor)

    def fit_to_window(self):
        """Fit all blocks to window by auto-zooming and panning."""
        self.view_actions_manager.fit_to_window()

    def toggle_variable_editor(self):
        """Toggle Variable Editor visibility."""
        if self.variable_editor_dock.isVisible():
            self.variable_editor_dock.hide()
            self.variable_editor_action.setChecked(False)
            self.toast.show_message(tr("Variable Editor hidden"))
        else:
            self.variable_editor_dock.show()
            self.variable_editor_action.setChecked(True)
            self.toast.show_message(tr("Variable Editor shown"))

    def toggle_workspace_editor(self):
        """Toggle Workspace Editor visibility."""
        if hasattr(self, "workspace_editor_dock"):
            if self.workspace_editor_dock.isVisible():
                self.workspace_editor_dock.hide()
                if hasattr(self, "workspace_editor_action"):
                    self.workspace_editor_action.setChecked(False)
                self.toast.show_message(tr("Workspace Variables hidden"))
            else:
                self.workspace_editor_dock.show()
                if hasattr(self, "workspace_editor_action"):
                    self.workspace_editor_action.setChecked(True)
                self.toast.show_message(tr("Workspace Variables shown"))

    def _on_variables_updated(self):
        """Handle variable updates from the Variable Editor."""
        try:
            var_count = len(self.dsim.workspace.variables)

            # Refresh the Workspace Editor (table view)
            if hasattr(self, "workspace_editor"):
                self.workspace_editor.refresh_variables()

            # Refresh the Property Editor's diagram-inspector Workspace section
            # (only re-renders when no block is selected — block-state view is unaffected)
            if hasattr(self, "property_editor") and self.property_editor.block is None:
                self.property_editor.set_block(None)

            self.toast.show_message(
                "✓ " + tr("Workspace updated ({count} variables)", count=var_count),
                duration=2000,
            )
            self.status_message.setText(
                tr("Workspace updated with {count} variable(s)", count=var_count)
            )
            logger.info(f"Workspace updated from Variable Editor: {var_count} variables")
        except Exception as e:
            logger.error(f"Error handling variable update: {str(e)}")
            self.toast.show_message(
                tr("Error updating workspace: {error}", error=str(e)),
                duration=3000,
                is_error=True,
            )

    def _prompt_unsaved_changes(self, closing: bool = True) -> str:
        """Ask what to do about unsaved changes: 'save', 'discard' or 'cancel'.

        Split out from :meth:`closeEvent` so the decision can be stubbed in
        tests (the suite neutralizes ``QMessageBox.exec_``, so the real dialog
        never returns a meaningful button there). ``closing`` picks the wording:
        the same question guards New and Open.
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Unsaved Changes"))
        box.setText(tr("This diagram has unsaved changes."))
        box.setInformativeText(
            tr("Save them before closing?") if closing else tr("Save them first?")
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Save:
            return "save"
        if answer == QMessageBox.StandardButton.Discard:
            return "discard"
        # Anything else (Cancel, Esc, closing the dialog) keeps the window open.
        return "cancel"

    def _settle_unsaved_changes(self, closing: bool = False) -> bool:
        """True when the current diagram may be replaced or closed.

        A clean diagram passes. A dirty one asks save / discard / cancel:
        Cancel, a cancelled Save dialog or a failed save keep it (graph, dirty
        flag, file name and undo history untouched) and return False.
        """
        if not getattr(self.dsim, "dirty", False):
            return True
        choice = self._prompt_unsaved_changes(closing=closing)
        if choice == "cancel":
            logger.info("Kept the diagram: unsaved changes, user cancelled.")
            return False
        if choice == "save":
            self.save_diagram()
            if getattr(self.dsim, "dirty", False):
                logger.info("Kept the diagram: save did not complete.")
                return False
        return True

    def closeEvent(self, event):
        """Handle application shutdown.

        Closing used to accept unconditionally *and* delete the autosave, so a
        diagram with unsaved edits was lost without a word. Now the user is
        asked first, and the autosave is only removed once the work is either
        saved or explicitly discarded.
        """
        logger.info("Modern DiaBloS closing...")

        if not self._settle_unsaved_changes(closing=True):
            # Cancelled, or the save did not complete: the work is still
            # unsaved, so don't close (and don't delete the autosave).
            event.ignore()
            return

        for timer in self._startup_timers:
            timer.stop()
        self.stop_simulation()
        if hasattr(self, "canvas"):
            # Stop only requests a batch run to end; join it before teardown.
            self.canvas.shutdown_simulation()
        self._cancel_experiment_workers()  # join MC/sweep threads before teardown
        self.experiment_controller.close_result_windows()  # plots torn down, not GC'd
        self._cleanup_autosave()  # Clean up auto-save file on normal exit
        self.perf_helper.log_stats()
        event.accept()
        logger.info("Modern DiaBloS closed successfully")

    def _cancel_experiment_workers(self):
        """Cancel/join running Monte-Carlo / parameter-sweep workers on shutdown.

        Delegates to ExperimentController; the worker references live on this
        window (``_mc_worker`` / ``_sweep_worker``) so the teardown contract is
        unchanged.
        """
        self.experiment_controller.cancel_workers()

    # Phase 2 Signal Handlers
    def _on_block_selected(self, block):
        """Handle block selection from canvas."""
        try:
            if block is None:
                self.status_message.setText("")
                self.property_editor.set_block(None)
                return
            block_name = getattr(block, "username", "") or getattr(block, "fn_name", "Unknown")
            logger.info(f"Block selected: {block_name}")
            self.status_message.setText(tr("Selected: {name}", name=block_name))

            # Update property panel with block properties
            self.property_editor.set_block(block)

        except Exception as e:
            logger.error(f"Error handling block selection: {str(e)}")

    def _on_connection_created(self, source_block, target_block):
        """Handle connection creation between blocks."""
        try:
            source_name = getattr(source_block, "fn_name", "Unknown")
            target_name = getattr(target_block, "fn_name", "Unknown")
            logger.info(f"Connection created: {source_name} -> {target_name}")
            self.status_message.setText(
                tr("Connected {source} to {target}", source=source_name, target=target_name)
            )

        except Exception as e:
            logger.error(f"Error handling connection creation: {str(e)}")

    def _on_simulation_status_changed(self, status):
        """Show a simulation status line. Text only -- the state arrives separately."""
        try:
            self.status_message.setText(status)
            logger.info(f"Simulation status: {status}")
        except Exception as e:
            logger.error(f"Error handling simulation status change: {str(e)}")

    def _on_simulation_state_changed(self, state, message=""):
        """Put every state-bearing widget into ``state``.

        The single place the transport buttons and the two status pills take
        their state from, fed by ``SimulationController.state_changed`` and by
        the window-side transitions (interactive run ended, single-step). No
        message text is ever inspected to decide the state.
        """
        if state == "stopping":
            self.toolbar.set_stopping_state()
        else:
            running = state in ("running", "paused")
            self.toolbar.set_simulation_state(running, state == "paused")
            if running:
                self.toolbar.transport.set_method(self.dsim.solver_method)
        if state == "error":
            self.toolbar.set_error_state(message or None)
        pill = getattr(self, "status_pill", None)  # built after the toolbar
        if pill is not None:
            pill.set_state(state, message or None)

    def _on_batch_finished(self, ok):
        """A batch run ended on the worker thread.

        Arm live tuning with the params of the run that just ended. The tick's
        running -> not-running transition also does this, but it cannot see a
        batch run that finished between two ticks.
        """
        if ok:
            if hasattr(self, "waveform_inspector"):
                self.waveform_inspector.refresh_history()
            self.tuning_controller.store_sim_params(self.dsim.sim_time, self.dsim.sim_dt)

    def show_error(self, message):
        """Show an error message to the user."""
        logger.error(message)
        if hasattr(self, "toast"):
            self.toast.show_message(message, duration=5000, is_error=True)
        else:
            QMessageBox.critical(self, tr("Error"), message)

    # Property/param facades -> PropertyController (see managers/property_controller.py)
    def _convert_param_value(self, new_value, target_type):
        """Convert a parameter value to the target type, handling variables."""
        return self.property_controller.convert_param_value(new_value, target_type)

    def _on_property_changed(self, block_name: str, prop_name: str, new_value: Any) -> None:
        """Handle property changes from the property editor."""
        self.property_controller.on_property_changed(block_name, prop_name, new_value)

    def _add_to_tuning(self, block, param_name):
        """Add a block parameter to the tuning panel."""
        self.property_controller.add_to_tuning(block, param_name)

    def toggle_tuning_panel(self):
        """Toggle the tuning panel visibility."""
        if self.tuning_panel.isVisible():
            self.tuning_panel.hide()
        else:
            self.tuning_panel.show()

    def _on_error_clicked(self, error):
        """Error-panel click: select the offending block and centre on it."""
        try:
            if not self.simulation_actions_manager.jump_to_error(error):
                logger.warning("No block associated with this error")
        except Exception as e:
            logger.error(f"Error navigating to error location: {str(e)}")

    def _on_simulation_errors(self, message, block_name=""):
        """A run failed: error panel + highlight + toast (see SimulationActionsManager)."""
        self.simulation_actions_manager.on_run_errors(message, block_name)

    def _canvas_wants_repaint(self) -> bool:
        """True when the canvas has live state (hover glow, wire drag, run).

        Falls back to True if the canvas does not expose the animation gate, so
        an unexpected canvas type still repaints as before.
        """
        gate = getattr(self.canvas, "_animation_should_run", None)
        if not callable(gate):
            return True
        try:
            return bool(gate())
        except Exception as e:  # noqa: BLE001 - never let the gate break the tick
            logger.debug(f"Animation gate raised, repainting anyway: {e}")
            return True

    def _advance_simulation(self, budget_s: float = SIM_STEP_BUDGET_S) -> int:
        """Advance the interpreted run by as many steps as fit in ``budget_s``.

        One step per UI tick made long runs crawl (see SIM_STEP_BUDGET_S). At
        least one step is always taken, so this is never slower than before.

        When the run is paced ("Run in real-time", the interactive path's own
        flag), stepping also stops as soon as simulated time has caught up with
        the wall clock since ``execution_init`` -- the pacing the option
        promises but never actually implemented.
        """
        dsim = self.canvas.dsim
        loop = getattr(dsim, "execution_loop", None)
        if not callable(loop):
            return 0

        started = getattr(dsim, "execution_time_start", None)
        paced = bool(getattr(dsim, "real_time", False)) and started is not None
        deadline = time.perf_counter() + max(0.0, budget_s)

        steps = 0
        while True:
            loop()
            steps += 1
            if not getattr(dsim, "execution_initialized", False):
                break
            if getattr(dsim, "execution_pause", False):
                break
            if time.perf_counter() >= deadline:
                break
            if paced and getattr(dsim, "time_step", 0.0) >= (time.time() - started):
                break
        return steps

    # Update safe_update to use the new canvas
    def safe_update(self):
        """Safe update with error handling and performance monitoring."""
        try:
            self.perf_helper.start_timer("ui_update")

            if hasattr(self, "canvas"):
                was_running = self.canvas.is_simulation_running()
                # A batch run on a worker thread owns the step loop and is
                # mutating the same DSim; stepping it from here too would race.
                batch_busy = batch_simulation_active()

                if was_running and not batch_busy:
                    is_safe, errors = check_simulation_state(self.canvas.dsim)
                    if not is_safe:
                        logger.error(f"Simulation state unsafe: {errors}")
                        self.canvas.stop_simulation()
                        return

                    self.perf_helper.start_timer("simulation_step")
                    self._advance_simulation()
                    step_duration = self.perf_helper.end_timer("simulation_step")

                    if step_duration and step_duration > 0.1:
                        logger.warning(f"Slow simulation step: {step_duration:.4f}s")

                # Idle diagrams do not need a full-widget repaint 60x a second:
                # interaction code (drag, selection, hover, zoom) already calls
                # canvas.update() itself. Repaint only while something is
                # actually moving.
                if was_running or self._canvas_wants_repaint():
                    self.canvas.update()

                # Refresh minimap if visible
                if hasattr(self, "minimap_dock") and self.minimap_dock.isVisible():
                    self.minimap.refresh()

                if was_running and hasattr(self.toolbar, "set_simulation_time"):
                    t_now = getattr(self.dsim, "time_step", 0.0)
                    t_end = getattr(self.dsim, "sim_time", 10.0) or 10.0
                    self.toolbar.set_simulation_time(t_now, t_end)

                is_running = self.canvas.is_simulation_running()

                # A batch worker's end (finished, stopped or failed) is
                # announced by the controller when the worker has returned; the
                # tick must not race it with its own "finished".
                if batch_busy:
                    pass
                elif was_running and not is_running and getattr(self.dsim, "error_msg", ""):
                    # A block stopped the interactive run with an error.
                    self.canvas._sim_controller._report_error(
                        tr("Simulation failed: {error}", error=self.dsim.error_msg),
                        raw=self.dsim.error_msg,
                        block=getattr(self.dsim, "error_block", ""),
                    )
                elif was_running and not is_running:
                    self._on_simulation_state_changed("idle")
                    self.status_message.setText(tr("Simulation finished"))
                    if hasattr(self, "waveform_inspector"):
                        self.waveform_inspector.refresh_history()
                    # Arm tuning controller with sim params from completed run
                    self.tuning_controller.store_sim_params(self.dsim.sim_time, self.dsim.sim_dt)

            self.perf_helper.end_timer("ui_update")

        except Exception as e:
            logger.error(f"Error in safe_update: {str(e)}")
            if hasattr(self, "canvas"):
                self.canvas.stop_simulation()

    # Override toolbar actions to use canvas methods
    def new_diagram(self):
        """Start a new, untitled diagram once unsaved edits are settled.

        Goes through the full document reset (``DiagramService.new_diagram``),
        which also forgets the previous file name, so the next Save asks where
        to write instead of overwriting the old file with the empty diagram.
        """
        if not self._settle_unsaved_changes():
            return
        if getattr(self, "_presentation_view", None):
            self.set_presentation_mode(False)
        self.project_manager.new_diagram()
        self._sync_transport()
        if hasattr(self, "canvas"):
            self.canvas.clear_validation()
            self.canvas.update()

    def start_simulation(self) -> None:
        """Start simulation with validation.

        Auto-saves first: the user manual promises a snapshot "immediately
        before every simulation run", and the 2-minute timer alone did not
        deliver that.
        """
        self._auto_save()
        self.simulation_actions_manager.start()

    def stop_simulation(self):
        """Stop simulation."""
        self.simulation_actions_manager.stop()

    def _sync_transport(self):
        """Show the active document's duration and integrator before the first run."""
        self.toolbar.set_simulation_time(0.0, self.dsim.sim_time)
        self.toolbar.transport.set_method(self.dsim.solver_method)

    def open_simulation_settings(self):
        """Open the Simulation-settings dialog (Simulation > Simulation Settings...)."""
        accepted = self.simulation_actions_manager.open_settings()
        if accepted:
            self.toolbar.transport.set_method(self.dsim.solver_method)
            self.property_editor.refresh_diagram_inspector()
        return accepted

    def toggle_fast_solver(self, checked):
        """Toggle fast solver mode."""
        self.simulation_actions_manager.toggle_fast_solver(checked)

    # Recent Files Management
    # Recent-files facades -> RecentFilesManager (see managers/recent_files_manager.py)
    def _load_recent_files(self):
        """Load recent files list from config."""
        return self.recent_files_manager.load()

    def _save_recent_files(self, recent_files):
        """Save recent files list to config."""
        self.recent_files_manager.save(recent_files)

    def _add_recent_file(self, filepath):
        """Add a file to the recent files list."""
        self.recent_files_manager.add(filepath)

    def _update_recent_files_menu(self):
        """Update the recent files menu."""
        self.recent_files_manager.update_menu()

    def _open_recent_file(self, filepath):
        """Open a file from the recent files list."""
        self.recent_files_manager.open(filepath)

    def _clear_recent_files(self):
        """Clear the recent files list."""
        self.recent_files_manager.clear()

    # Auto-Save and Recovery
    def _auto_save(self):
        """Auto-save the current diagram to a temporary file."""
        try:
            # Only auto-save if there are blocks or connections
            if not self.canvas.dsim.blocks_list and not self.canvas.dsim.line_list:
                return

            # self.autosave_path comes from user_data_path(), which already
            # creates its parent directory; no relative makedirs needed (it
            # would fail against a read-only cwd in frozen builds).

            # An autosave must not clear the unsaved-changes flag: FileService
            # clears model.dirty on every successful write, and the GUI's
            # "unsaved changes" state (status bar, close prompt) reads it.
            was_dirty = getattr(self.dsim, "dirty", False)

            # Save using file_service for proper JSON format
            if hasattr(self.dsim, "file_service"):
                rc = self.dsim.file_service.save(
                    autosave=True,
                    modern_ui_data={
                        "theme": theme_manager.current_theme.value,
                        "zoom_factor": self.canvas.zoom_factor
                        if hasattr(self.canvas, "zoom_factor")
                        else 1.0,
                    },
                    filepath=self.autosave_path,
                )
            else:
                # Fallback: use dsim.save
                rc = self.dsim.save(autosave=True, filepath=self.autosave_path)

            self.dsim.dirty = was_dirty
            if rc != 0:
                # A failed autosave used to be a log line only, so a packaged
                # build writing to a read-only location looked healthy while
                # crash recovery was quietly dead. Say so in the status bar --
                # non-modal, because an autosave must never interrupt editing.
                self._report_autosave_failure()
                return
            logger.debug("Auto-save completed")

        except Exception as e:
            logger.error(f"Error during auto-save: {str(e)}")
            self._report_autosave_failure()

    def _report_autosave_failure(self):
        """Put a failed autosave in the status bar (never a modal dialog)."""
        detail = getattr(getattr(self.dsim, "file_service", None), "last_write_error", None)
        if detail:
            logger.error("Auto-save could not write %s: %s", detail[0], detail[1])
        try:
            self.status_message.setText(tr("Auto-save failed — could not write the recovery file"))
        except (AttributeError, RuntimeError):
            logger.debug("No status bar available to report the autosave failure", exc_info=True)

    def _check_autosave_recovery(self):
        self.project_manager.check_autosave_recovery()

    def _cleanup_autosave(self):
        self.project_manager.cleanup_autosave()

    # First-run welcome
    def _maybe_show_first_run_welcome(self):
        """Show a one-time, non-blocking welcome toast on the very first launch.

        Gated strictly on the ``ui/first_run_done`` QSettings flag: the welcome
        is shown once (pointing at the palette, File > Examples, and F1), then the
        flag is set so it never shows again. Non-modal by construction (it goes
        through ``self.toast`` and never calls ``exec_()``), and wrapped in
        try/except so a missing/failed toast can never break startup.
        """
        try:
            # Shared org/app constants from diablos.core.app_paths keep this in the same
            # store as the rest of the app's UI preferences. Constructed via the
            # module-level ``QSettings`` symbol so tests can redirect it.
            settings = QSettings(SETTINGS_ORG, SETTINGS_APP)
            if settings.value("ui/first_run_done", False, type=bool):
                return
            # Set the flag first so a later toast failure still marks first run
            # done (idempotent: we only ever want this to fire once).
            settings.setValue("ui/first_run_done", True)
            if hasattr(self, "toast"):
                self.toast.show_message(tr(FIRST_RUN_WELCOME_MESSAGE), duration=8000)
        except Exception as e:
            logger.error(f"Error showing first-run welcome: {str(e)}")

    def load_workspace(self):
        """Load variables from a workspace file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            tr("Load Workspace"),
            "",
            tr("Text Files") + " (*.txt);;" + tr("All Files") + " (*)",
        )
        if filepath:
            try:
                self.dsim.workspace.load_from_file(filepath)
                self._on_variables_updated()
                self.toast.show_message(
                    tr("Workspace loaded from {name}", name=os.path.basename(filepath)),
                    duration=3000,
                )
            except Exception as e:
                self.toast.show_message(
                    tr("Failed to load workspace: {error}", error=str(e)),
                    duration=5000,
                    is_error=True,
                )
                logger.error(f"Failed to load workspace: {str(e)}")
