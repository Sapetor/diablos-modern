import json
import logging
import os
import re
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from diablos.core.i18n import tr
from diablos.core.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)


def _create_styled_file_dialog(parent, title, directory, filters, save=False):
    """Create a styled QFileDialog that works well on all platforms."""
    dialog = QFileDialog(parent, title, directory)

    # Use Qt dialog instead of native (fixes macOS click issues)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)

    # Apply name filters explicitly. Passing the filter via the constructor
    # is unreliable when DontUseNativeDialog is toggled afterward — on some
    # some macOS builds the first filter group is dropped or not selected,
    # which makes saved diagrams (*.diablos) look invisible in the dialog.
    name_filters = [f.strip() for f in filters.split(";;") if f.strip()]
    if name_filters:
        dialog.setNameFilters(name_filters)
        dialog.selectNameFilter(name_filters[0])

    if save:
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setFileMode(QFileDialog.FileMode.AnyFile)
        # Default-suffix the first wildcard in the first filter so users
        # who type "myfile" still get the right extension.
        first = name_filters[0] if name_filters else ""
        m = re.search(r"\*\.([A-Za-z0-9]+)", first)
        if m:
            dialog.setDefaultSuffix(m.group(1))
    else:
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptOpen)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)

    # Make dialog larger for better usability
    dialog.resize(900, 600)

    # Theme-aware styling — replaces hardcoded light-mode colors so the
    # dialog reads correctly in dark mode too.
    from diablos.gui.themes.theme_manager import theme_manager

    qss = """
        QFileDialog {
            background-color: @background_secondary;
            color: @text_primary;
        }
        QFileDialog QLabel {
            color: @text_primary;
            background: transparent;
            padding: 2px;
        }
        QFileDialog QListView, QFileDialog QTreeView {
            background-color: @surface;
            color: @text_primary;
            border: 1px solid @border_primary;
            border-radius: 4px;
            padding: 4px;
            alternate-background-color: @surface_variant;
        }
        QFileDialog QListView::item, QFileDialog QTreeView::item {
            padding: 4px;
            border-radius: 2px;
            color: @text_primary;
        }
        QFileDialog QListView::item:hover, QFileDialog QTreeView::item:hover {
            background-color: @background_tertiary;
        }
        QFileDialog QListView::item:selected, QFileDialog QTreeView::item:selected {
            background-color: @accent_primary;
            color: white;
        }
        QFileDialog QLineEdit {
            padding: 6px;
            border: 1px solid @border_primary;
            border-radius: 4px;
            background-color: @surface;
            color: @text_primary;
            selection-background-color: @accent_primary;
            selection-color: white;
        }
        QFileDialog QLineEdit:focus { border-color: @border_focus; }
        QFileDialog QComboBox {
            padding: 6px;
            border: 1px solid @border_primary;
            border-radius: 4px;
            background-color: @surface;
            color: @text_primary;
            min-width: 200px;
        }
        QFileDialog QComboBox:hover  { border-color: @border_hover; }
        QFileDialog QComboBox::drop-down { border: none; width: 20px; }
        QFileDialog QComboBox::down-arrow {
            image: none;
            border-left: 3.5px solid transparent;
            border-right: 3.5px solid transparent;
            border-top: 5px solid @text_secondary;
            margin-right: 8px;
        }
        QFileDialog QComboBox QAbstractItemView {
            background-color: @surface;
            color: @text_primary;
            border: 1px solid @border_primary;
            selection-background-color: @accent_primary;
            selection-color: white;
        }
        QFileDialog QPushButton {
            padding: 8px 16px;
            border: 1px solid @border_primary;
            border-radius: 4px;
            background-color: @surface;
            color: @text_primary;
            min-width: 80px;
        }
        QFileDialog QPushButton:hover {
            background-color: @background_tertiary;
            border-color: @border_hover;
        }
        QFileDialog QPushButton:pressed {
            background-color: @accent_pressed;
            color: white;
        }
        QFileDialog QPushButton:default {
            background-color: @accent_primary;
            color: white;
            border-color: @accent_secondary;
        }
        QFileDialog QPushButton:default:hover { background-color: @accent_hover; }
        QFileDialog QToolButton {
            padding: 4px;
            border: 1px solid transparent;
            border-radius: 4px;
            color: @text_primary;
        }
        QFileDialog QToolButton:hover {
            background-color: @background_tertiary;
            border-color: @border_hover;
        }
        QFileDialog QSplitter::handle { background-color: @border_primary; }
        QFileDialog QHeaderView::section {
            background-color: @surface_variant;
            color: @text_primary;
            padding: 6px;
            border: none;
            border-bottom: 1px solid @border_primary;
        }
    """
    for var, color in sorted(
        theme_manager.get_qss_variables().items(), key=lambda x: len(x[0]), reverse=True
    ):
        qss = qss.replace(var, color)
    dialog.setStyleSheet(qss)

    return dialog


class DiagramService:
    """
    Service responsible for loading and saving diagram state.
    Decouples file I/O from the Main Window UI.
    """

    def __init__(self, main_window):
        """
        Initialize with reference to main window to access dsim and UI elements.

        Args:
            main_window: Reference to ModernDiaBloSWindow
        """
        self.main_window = main_window
        self.dsim = main_window.dsim

        # Browsing starts in 'examples' (bundled when frozen, project-local in
        # dev). Note this directory is *read-only* in a packaged build, which is
        # fine for Open and wrong for Save -- save_directory() below downgrades
        # to the writable saves/ folder rather than handing the user a path
        # under the app bundle. The fallback also no longer mkdirs a path built
        # from os.getcwd(): a .app launched from Finder has cwd "/", so that
        # tried to create "/saves" and raised [Errno 30] Read-only file system.
        from diablos.core.app_paths import resource_path, user_saves_dir

        self.last_directory = resource_path("examples")
        if not os.path.isdir(self.last_directory):
            self.last_directory = user_saves_dir(create=True)

        self.current_file = None

    def save_directory(self) -> str:
        """Directory a *Save* dialog should start in: always writable.

        ``last_directory`` follows wherever the user last browsed, which may be
        the read-only bundled ``examples/`` folder; starting a Save there
        produces a suggested path the user cannot write.
        """
        from diablos.core.app_paths import writable_dir_or_saves

        return writable_dir_or_saves(self.last_directory)

    def _report_error(self, title, message):
        """Surface an error to the user without hard-coupling to the GUI.

        Always logs the error. Only pops a modal QMessageBox when a real
        widget parent is available, so the service can still be driven
        headlessly (tests/CLI/autosave) where ``main_window`` may be a
        non-widget stub or absent.
        """
        try:
            from PyQt6.QtWidgets import QWidget

            if isinstance(self.main_window, QWidget):
                QMessageBox.critical(self.main_window, title, message)
        except Exception:
            # Never let error reporting itself raise (e.g. no QApplication).
            logger.debug("Suppressed error dialog for headless context", exc_info=True)

    def save_diagram(self, filename=None):
        """
        Save the current diagram to a file.

        Args:
            filename (str, optional): Path to save to. If None, asks user.

        Returns:
            bool: True if successful, False otherwise.
        """
        if not filename:
            # Use styled Qt dialog (fixes macOS native dialog click issues)
            dialog = _create_styled_file_dialog(
                self.main_window,
                tr("Save Diagram"),
                self.save_directory(),
                tr("DiaBloS Files (*.diablos);;All Files (*)"),
                save=True,
            )
            try:
                if dialog.exec() == QFileDialog.DialogCode.Accepted:
                    files = dialog.selectedFiles()
                    filename = files[0] if files else ""
                else:
                    filename = ""
            finally:
                # Dispose the dialog promptly so repeated save cycles don't
                # accumulate styled child widgets under the parent window.
                dialog.deleteLater()

        if not filename:
            return False

        self.last_directory = os.path.dirname(filename)

        try:
            # Gather state from engine
            diagram_data = self.dsim.serialize()

            # Add UI-specific state
            ui_state = {
                "theme": "dark",  # simple default or fetch from theme manager
                "zoom_factor": self.main_window.canvas.zoom_factor,
                # Store splitter sizes to restore layout
                "main_splitter_sizes": self.main_window.main_splitter.sizes(),
                "center_splitter_sizes": self.main_window.center_splitter.sizes()
                if hasattr(self.main_window, "center_splitter")
                else [],
            }
            # A lecture view is temporary, even when the user saves during it.
            previous = getattr(self.main_window, "_presentation_view", None)
            if isinstance(previous, tuple):
                ui_state.update(
                    zoom_factor=previous[0],
                    main_splitter_sizes=previous[2],
                    center_splitter_sizes=previous[3],
                )
            diagram_data["ui_state"] = ui_state

            atomic_write_json(filename, diagram_data)

            logger.info(f"Diagram saved to {filename}")
            self.current_file = filename
            self.dsim.mark_saved()
            return True

        except Exception as e:
            logger.error(f"Failed to save diagram: {e}")
            self._report_error(
                tr("Save Error"), tr("Could not save diagram:\n{error}", error=str(e))
            )
            return False

    def choose_open_file(self):
        """Ask for a diagram to open; return its path, or "" if cancelled.

        Separate from :meth:`load_diagram` so a caller can act on the path
        before the file is read -- the window registers the project's own
        ``blocks/`` folder first, so its block types exist when the diagram is
        rebuilt.
        """
        logger.info("Opening file dialog...")
        # Use styled Qt dialog (fixes macOS native dialog click issues)
        dialog = _create_styled_file_dialog(
            self.main_window,
            tr("Open Diagram"),
            self.last_directory,
            tr("DiaBloS Files (*.diablos *.dbs *.json *.dat);;All Files (*)"),
            save=False,
        )
        try:
            if dialog.exec() == QFileDialog.DialogCode.Accepted:
                files = dialog.selectedFiles()
                filename = files[0] if files else ""
            else:
                filename = ""
        finally:
            # Dispose the dialog promptly so repeated load cycles don't
            # accumulate styled child widgets under the parent window.
            dialog.deleteLater()
        logger.info(f"File dialog returned: {filename}")
        return filename

    def load_diagram(self, filename=None):
        """
        Load a diagram from a file.

        Args:
            filename (str, optional): Path to load from. If None, asks user.

        Returns:
            dict: Loaded data if successful, None otherwise.
        """
        logger.info(
            f"load_diagram called, filename={filename}, last_directory={self.last_directory}"
        )
        if not filename:
            filename = self.choose_open_file()

        if not filename:
            return None

        self.last_directory = os.path.dirname(filename)

        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Clear current diagram
            # self.dsim.new_diagram() # Engine should handle this?
            # For now, let's assume dsim.load() handles clearing or we need manual clear

            self.dsim.deserialize(data)

            # Restore UI state if present
            ui_state = data.get("ui_state", {})
            if "zoom_factor" in ui_state:
                self.main_window.set_zoom(ui_state["zoom_factor"])

            if "main_splitter_sizes" in ui_state:
                self.main_window.main_splitter.setSizes(ui_state["main_splitter_sizes"])

            logger.info(f"Diagram loaded from {filename}")
            self.current_file = filename
            return data

        except Exception as e:
            logger.error(f"Failed to load diagram: {e}")
            self._report_error(
                tr("Load Error"), tr("Could not load diagram:\n{error}", error=str(e))
            )
            return None

    def new_diagram(self):
        """Reset the diagram to a clean state."""
        # Confirm with user if unsaved changes? (Future feature)
        self.dsim.new_diagram()
        self.current_file = None
        logger.info("New diagram created")
