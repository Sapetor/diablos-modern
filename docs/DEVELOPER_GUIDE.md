# DiaBloS Modern - Developer Guide

## Table of Contents

1. [Getting Started](#getting-started)
2. [Development Setup](#development-setup)
3. [Project Structure](#project-structure)
4. [Adding New Blocks](#adding-new-blocks)
5. [Working with the MVC Architecture](#working-with-the-mvc-architecture)
6. [Masks and the Library File Format](#masks-and-the-library-file-format)
7. [Testing](#testing)
8. [Code Style](#code-style)
9. [Localization](#localization)
9. [Common Tasks](#common-tasks)
10. [Debugging](#debugging)
11. [Contributing](#contributing)

## Getting Started

### Prerequisites

- Python 3.9 or higher
- pip package manager
- Git
- A GUI environment (X11 on Linux, native on Windows/Mac)

### Clone and Install

```bash
# Clone the repository
git clone https://github.com/Sapetor/diablos-modern.git
cd diablos-modern

# Install runtime dependencies
pip install numpy matplotlib tqdm pyqtgraph PyQt6 scipy Pillow

# Install development dependencies
pip install -r requirements-dev.txt
```

### Verify Installation

```bash
# Run the application
python diablos_modern.py

# Run tests
pytest

# Run tests with coverage
pytest --cov=lib --cov=modern_ui --cov-report=html
```

## Development Setup

### Recommended IDE Setup

**VS Code** with extensions:
- Python (Microsoft)
- Pylance (type checking)
- Python Test Explorer
- Python Docstring Generator

**PyCharm** (Community or Professional)
- Built-in Python support
- Excellent refactoring tools
- Integrated debugger

### Code Quality Tools

```bash
# Install development tools
pip install -r requirements-dev.txt

# Lint (ruff replaces black + pylint in this project)
ruff check .

# Auto-fix lint issues and format
ruff check --fix .
ruff format .

# Type checking
mypy lib/ modern_ui/
```

## Project Structure

```
diablos-modern/
├── blocks/                  # Block implementations
│   ├── base_block.py       # Base class for all blocks
│   ├── integrator.py       # Integrator block
│   ├── step.py             # Step input block
│   └── ...                 # 69 block types
│
├── lib/                     # Core library
│   ├── models/             # Model layer (data)
│   │   └── simulation_model.py
│   ├── engine/             # Engine layer (business logic)
│   │   └── simulation_engine.py
│   ├── services/           # Services (file I/O, etc.)
│   │   └── file_service.py
│   ├── simulation/         # Domain entities
│   │   ├── block.py        # DBlock class
│   │   ├── connection.py   # DLine class
│   │   └── menu_block.py   # MenuBlocks class
│   ├── lib.py              # Main DSim controller
│   ├── dialogs.py          # UI dialogs
│   └── diagram_validator.py # DiagramValidator report + pre-flight checks
│
├── modern_ui/              # User interface
│   ├── main_window.py      # Main window
│   ├── widgets/            # UI widgets
│   │   ├── modern_canvas.py
│   │   ├── modern_palette.py
│   │   ├── property_editor.py
│   │   └── modern_toolbar.py
│   └── themes/             # Theme management
│
├── tests/                  # Test suite
│   ├── unit/              # Unit tests
│   ├── integration/       # Integration tests
│   ├── conftest.py        # Pytest fixtures
│   └── README.md          # Testing guide
│
├── docs/                   # Documentation
│   ├── ARCHITECTURE.md    # Architecture guide
│   └── DEVELOPER_GUIDE.md # This file
│
├── examples/              # Example diagrams
├── saves/                 # Saved diagrams
├── diablos_modern.py     # Application entry point
├── pytest.ini            # Pytest configuration
└── requirements-dev.txt  # Development dependencies
```

## Adding New Blocks

Blocks implement their execution logic directly in the `execute()` method.

> **Note (2026-01):** The legacy `lib/functions.py` has been deleted.
> All blocks now implement their logic in `execute()` directly.

> **The complete contract is [`BLOCK_API.md`](BLOCK_API.md)** — required
> members, the params spec, the `execute()` contract and the state-in-params
> rule, every optional hook, the compiled-path kernel registry, and the
> versioning policy. This section is the in-repo workflow; read the API
> document for the rules themselves.
>
> To add a block **without touching the repository**, drop a module into the
> user blocks folder (`<user data dir>/blocks/`, any folder listed in
> `DIABLOS_BLOCKS_PATH`, or a `blocks/` folder next to your diagram) and use
> *Edit ▸ Reload User Blocks*. Start from
> [`examples/custom_block_template.py`](examples/custom_block_template.py)
> (stateless + stateful) or
> [`examples/custom_kernel_template.py`](examples/custom_kernel_template.py)
> (compiled-path kernel) or
> [`examples/custom_state_kernel_template.py`](examples/custom_state_kernel_template.py)
> (compiled-path kernel with ODE states). The loader is `src/diablos/core/user_blocks.py`.

### Step 1: Create Block Class

Create a new file in `blocks/` directory:

```python
# blocks/my_custom_block.py
from diablos.blocks.base_block import BaseBlock


class MyCustomBlock(BaseBlock):
    """
    My custom block that does something interesting.
    """

    @property
    def block_name(self):
        """Display name for the block."""
        return "MyCustom"

    @property
    def category(self):
        """Category for block palette organization."""
        return "Custom"  # or "Math", "Control", "Sources", etc.

    @property
    def color(self):
        """Block color in diagram."""
        return "purple"  # or QColor(128, 0, 255)

    @property
    def inputs(self):
        """Define input ports."""
        return [{"name": "input1", "type": "float"}, {"name": "input2", "type": "float"}]

    @property
    def outputs(self):
        """Define output ports."""
        return [{"name": "output", "type": "float"}]

    @property
    def params(self):
        """Define block parameters with defaults."""
        return {
            "gain": {"default": 1.0, "type": "float"},
            "offset": {"default": 0.0, "type": "float"},
            "mode": {"default": "normal", "type": "string"},
        }

    @property
    def doc(self):
        """Documentation shown in help/tooltips."""
        return "Multiplies inputs by gain and adds offset."

    def execute(self, time, inputs, params, **kwargs):
        """
        Execute the block logic directly.
        """
        # Inline execution logic - see modern blocks for examples
        gain = params.get("gain", 1.0)
        offset = params.get("offset", 0.0)
        input1 = inputs.get(0, 0.0)
        input2 = inputs.get(1, 0.0)
        result = (input1 + input2) * gain + offset
        # Outputs are a dict keyed by integer port index (NOT a string key).
        # For multiple outputs: return {0: out0, 1: out1}.
        # On error, return {'E': True, 'error': 'message'}.
        return {0: result}
```

### Step 2: Test Your Block

Blocks are automatically discovered and loaded. Just restart the application:

```bash
python diablos_modern.py
```

Your block should appear in the Block Palette under the category you specified!

### Routing (Goto / From)

- `Goto`: sink with `tag` (and optional `signal_name`). It consumes a wire and does not render an output port.
- `From`: source with the same `tag`/`signal_name`. It exposes one output port.
- At simulation init, the model creates a hidden virtual line from the Goto’s upstream source to each matching From (same tag). Hidden lines are not drawn or hit-tested.
- The virtual line label is set to `signal_name` (defaults to `tag`), which can later be used for workspace binding/export.

### Step 3: Validate the contract

```python
from diablos.blocks.base_block import validate_block_class
from diablos.blocks.my_custom_block import MyCustomBlock

validate_block_class(MyCustomBlock)   # raises BlockContractError with details
```

`tests/unit/test_block_api.py` runs this over every registered block, so a new
block with a malformed params spec, a port dict missing `name`, or an
`execute()` without `**kwargs` fails CI instead of failing mid-simulation.

### Step 4: Write Tests

```python
# tests/unit/test_my_custom_block.py
import pytest
from diablos.blocks.my_custom_block import MyCustomBlock


@pytest.mark.unit
class TestMyCustomBlock:
    def test_block_has_correct_name(self):
        block = MyCustomBlock()
        assert block.block_name == "MyCustom"

    def test_execute_with_valid_inputs(self):
        block = MyCustomBlock()
        inputs = {0: 5.0, 1: 3.0}
        params = {"gain": 2.0, "offset": 1.0}

        result = block.execute(0.0, inputs, params)

        assert result[0] == 17.0  # (5+3)*2+1
```

## Working with the MVC Architecture

### Model Layer (Data Management)

Use `SimulationModel` for all diagram data operations:

```python
from diablos.core.models.simulation_model import SimulationModel

model = SimulationModel()

# Add a block
from PyQt6.QtCore import QPoint

menu_block = model.menu_blocks[0]  # Get a block template
new_block = model.add_block(menu_block, QPoint(100, 100))

# Find a block
block = model.get_block_by_name("step0")

# Add a connection
src_data = (block1.name, 0, block1.out_coords[0])
dst_data = (block2.name, 0, block2.in_coords[0])
line = model.add_line(src_data, dst_data)

# Check if port is available
available = model.is_port_available(dst_data)

# Get statistics
stats = model.get_diagram_stats()
print(f"Blocks: {stats['blocks']}, Lines: {stats['lines']}")
```

### Engine Layer (Business Logic)

Use `SimulationEngine` for simulation operations:

```python
from diablos.core.engine.simulation_engine import SimulationEngine

engine = SimulationEngine(model)

# Validate diagram
is_valid = engine.check_diagram_integrity()

# Get block connections
inputs, outputs = engine.get_neighbors("block_name")

# Update simulation parameters
engine.update_sim_params(sim_time=10.0, sim_dt=0.01)

# Get execution status
status = engine.get_execution_status()
```

### Services Layer (File I/O)

Use `FileService` for persistence:

```python
from diablos.core.services.file_service import FileService

file_service = FileService(model)

# Save diagram
sim_params = {"sim_time": 10.0, "sim_dt": 0.01, "plot_trange": 100}
result = file_service.save(autosave=False, sim_params=sim_params)

# Load diagram
data = file_service.load(filepath="saves/my_diagram.dat")
if data:
    sim_params = file_service.apply_loaded_data(data)
```

### Controller Layer (Coordination)

`DSim` coordinates between layers:

```python
from diablos.core.lib import DSim

dsim = DSim()

# DSim delegates to model
dsim.add_block(menu_block, pos)  # → model.add_block()

# DSim delegates to engine
dsim.check_diagram_integrity()  # → engine.check_diagram_integrity()

# DSim delegates to file_service
dsim.save()  # → file_service.save()
```

## Masks and the Library File Format

### Where a mask is stored

`src/diablos/core/masks.py` keeps a mask inside the Subsystem block's own `params` dict, so
it round-trips through `FileService` with no extra serialization:

| Key | Holds |
| --- | --- |
| `params["_mask"]` | the mask *definition* (name, description, icon, shape, category, ordered parameter specs) |
| `params["<param name>"]` | the instance *value* of one mask parameter -- an ordinary params entry |
| `params["_library_ref"]` | where a library instance came from (`id`, `file`, `format_version`, `name`) |

Storing values as ordinary params entries is what makes the property editor,
`PropertyController`, undo/redo and the clipboard work on them with no special
cases. The `_`-prefixed keys are hidden from the generic parameter loop.

> **Gotcha:** `DBlock.init_params_list` is frozen at construction time and gates
> `saving_params()`. Anything written to `params` later -- the mask, its values,
> a library ref -- must be registered there or it is silently dropped on the next
> save. Use `masks.set_mask()` / `masks.refresh_saveable_params()` /
> `library.attach_library_ref()` rather than assigning into `params` directly;
> `FileService._construct_subsystem` and the clipboard paste path rebuild the
> list for the same reason.

### Where resolution happens

Mask expressions are resolved into the **exec-time** copies only:

* `Flattener._collect_recursive` (`src/diablos/core/engine/flattener.py`) opens a new scope
  via `masks.child_scope_for()` when it descends into a masked subsystem, and
  applies `masks.resolve_params_in_scope()` to each clone it emits. Nested
  masks resolve outer-to-inner; an *unmasked* subsystem passes the enclosing
  scope straight through.
* `DSim._resolve_block_params` (`src/diablos/core/lib.py`) applies the same scope when it
  builds `exec_params`, so `SimulationEngine.set_block_type` sees resolved
  transfer-function coefficients rather than raw variable names.

Neither path writes to the stored `params`, which is why `gain = "K"` survives
a save/load and every re-run. `resolve_params_in_scope` returns its input dict
unchanged when the scope is empty, so mask-free diagrams follow a strictly
identical path -- pinned by `tests/regression/test_mask_resolution.py`.

Everything downstream of flattening (the compiled solver, the interpreter, the
Python code generator, the headless analysis runners) therefore needs no mask
awareness of its own.

### Library file format

One masked subsystem per file. The file is ordinary `.diablos` JSON -- it opens
as a diagram -- plus a top-level `library_block` section:

```json
{
  "version": "2.0",
  "sim_data":    { "...": "solver defaults" },
  "blocks_data": [ { "block_fn": "Subsystem", "...": "..." } ],
  "lines_data":  [],
  "library_block": {
      "format_version": 1,
      "id":          "vehicle",
      "name":        "Vehicle",
      "category":    "User Library",
      "description": "Force in, speed out.",
      "mask":        { "name": "Vehicle", "parameters": [ { "name": "m", "type": "float", "default": 1500.0 } ] },
      "block": {
          "block_fn":   "Subsystem",
          "sub_blocks": [ "... the inner blocks ..." ],
          "sub_lines":  [ "... their connections ..." ],
          "ports":      {},
          "ports_map":  {}
      }
  }
}
```

`id` is the file stem and the stable key used for de-duplication and for the
`_library_ref` back-reference. `library_block.block` is the serialized
Subsystem; its `sub_blocks` / `sub_lines` are the inner blocks and connections.

### Discovery order

`library.library_search_paths(diagram_path)` returns the folders to scan,
highest priority first; the first folder providing a given `id` wins:

1. every entry of the `DIABLOS_LIBRARY_PATH` environment variable
   (`os.pathsep`-separated);
2. `library/` next to the open diagram (project-local);
3. the per-user library folder, `<user data dir>/library` -- resolved through
   `lib/app_paths.get_user_data_dir()`, so it is the platform data directory in
   a frozen build and the project root in development. Created on demand.

`SimulationModel.load_library_blocks()` runs the scan and registers each hit as
a `MenuBlocks` entry carrying a `library_def`; `SimulationModel.add_block()`
routes those to `instantiate_library_block()`, which drops a **copy** of the
contents into the diagram. Diagrams stay self-contained -- deleting or renaming
a library file cannot break one -- and "Reload from library"
(`MaskLibraryManager.reload_from_library`) re-syncs an instance's contents while
preserving its own mask parameter values.

## Testing

### Running Tests

```bash
# All tests, one process per core (as CI runs them). With many cores the
# processes can exhaust the memory; use a smaller number then, such as -n 8.
pytest -n auto --dist worksteal

# All tests in one process
pytest

# Verbose output
pytest -v

# Specific test file
pytest tests/unit/test_simulation_model.py

# Specific test
pytest tests/unit/test_simulation_model.py::TestAddBlock::test_add_block_creates_block_instance

# With coverage
pytest --cov=lib --cov=modern_ui --cov-report=html

# Only unit tests
pytest -m unit

# Only integration tests
pytest -m integration

# Only regression tests
pytest -m regression
```

### Test Categories

| Category | Location | Purpose |
|----------|----------|---------|
| Unit | `tests/unit/` | Individual block and component tests |
| Integration | `tests/integration/` | End-to-end simulation tests |
| Regression | `tests/regression/` | Prevent breaking existing functionality |
| Profiling | `tests/profiling/` | Performance analysis scripts |

Standalone verification / debug / benchmark harnesses are **not** tests and live
in `scripts/` (`scripts/verify_*.py`, `scripts/debug_*.py`,
`scripts/benchmark_fast_solver.py`). They are plain scripts -- run them directly
(`python scripts/verify_fast_solver.py`), not through pytest.

### Regression Tests

The regression test suite (`tests/regression/test_regression_suite.py`) verifies:
- Numerical accuracy of key blocks (integrators, TFs, state-space)
- Previously fixed bugs don't regress
- Critical block behaviors remain correct

Run regression tests before merging any changes:
```bash
pytest tests/regression/ -v
```

`tests/regression/test_random_diagrams.py` builds random diagrams (sampled
blocks, delays, relays, loops, vectors) and compares the interpreter, the fast
solver and the exported script. CI runs a few fixed seeds. After a change to a
solver or the exporter, search further with more of them:
```bash
DIABLOS_RANDOM_DIAGRAMS=100 pytest tests/regression/test_random_diagrams.py -n auto --dist worksteal
```
A failure prints the seed and the diagram.

### Profiling

Profile simulation performance using:
```bash
python tests/profiling/profile_simulation.py
```

This measures execution time for:
- Block-level control system simulations
- PDE heat equation simulations
- Optimization primitive workflows

### Writing Tests

Use fixtures from `conftest.py`:

```python
import pytest


@pytest.mark.unit
@pytest.mark.qt
def test_something(simulation_model, simulation_engine):
    """Test description."""
    # Arrange
    block = simulation_model.add_block(...)

    # Act
    result = simulation_engine.check_diagram_integrity()

    # Assert
    assert result == expected
```

See [tests/README.md](https://github.com/Sapetor/diablos-modern/blob/main/tests/README.md) for comprehensive testing guide.

## Code Style

### Python Style Guide

Follow **PEP 8** with these conventions:

```python
# Class names: PascalCase
class SimulationModel:
    pass


# Function names: snake_case
def add_block(self, block, position):
    pass


# Constants: UPPER_CASE
MAX_BLOCKS = 1000


# Private methods: _leading_underscore
def _internal_helper(self):
    pass
```

### Type Hints

Always use type hints for new code:

```python
from typing import List, Dict, Optional, Tuple


def add_block(self, block: MenuBlocks, m_pos: QPoint) -> DBlock:
    """Add a block to the diagram."""
    pass


def get_neighbors(self, block_name: str) -> Tuple[List[Dict], List[Dict]]:
    """Get block's input and output connections."""
    pass
```

### Docstrings

Use Google-style docstrings:

```python
def my_function(param1: int, param2: str) -> bool:
    """
    Brief description of what the function does.

    Longer description if needed, explaining the purpose
    and any important details.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ValueError: When param1 is negative

    Example:
        >>> my_function(42, "hello")
        True
    """
    pass
```

### Imports

Organize imports in this order:

```python
# Standard library
import os
import sys
import logging

# Third-party
import numpy as np
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtWidgets import QApplication

# Local application
from diablos.core.models.simulation_model import SimulationModel
from diablos.core.simulation.block import DBlock
```

## Localization

The UI is translated through a small home-grown catalog system (`src/diablos/core/i18n.py`),
not Qt's `.ts`/`.qm` toolchain — catalogs are plain JSON, need no build step and
are unit-testable.

### How it works

- Every user-visible string is wrapped in `tr()` and **keyed by its English
  source text**, so a missing or untranslated entry falls back to the English
  that is already in the code.
- Catalogs live in `locales/<code>.json`: a flat UTF-8 JSON mapping of
  English → translation, plus a `_meta` block that names the language.
- The active language is resolved as **explicit user setting → system locale
  (`QLocale`) → `en`**. The setting is stored in `QSettings` under
  `ui/language` (written by **View ▸ Language**) and defaults to
  `ui.language: "system"` in `config/default_config.json`.
- `locales/` is registered through `lib/app_paths.locales_path()` and listed in
  `diablos.spec` `datas`, so catalogs ship in frozen builds.

### Wrapping a string

```python
from diablos.core.i18n import tr

self.setWindowTitle(tr("Monte Carlo"))
self.statusBar().showMessage(tr("Loaded {name}", name=filename))
```

Rules:

- **Never** wrap identifiers: dict keys, `objectName`s, `QSettings` keys, theme
  names, signal names, block `block_name`s, parameter keys, `.diablos`
  file-format strings. Log messages and developer-facing exceptions stay
  English too.
- **Never** put an f-string inside `tr()` — the catalog key must be a stable
  literal. Use named placeholders: `tr("Loaded {name}", name=x)`.
- Keep keyboard-shortcut suffixes out of the translated text:
  `tr("&New") + "\tCtrl+N"`.
- Block **categories** and parameter **doc** strings are translated at *display*
  time (`tr(self.category_name)`, `tr(meta["doc"])`). The stored values stay
  English because they are registry keys and are persisted in `.diablos` files.
  The extractor harvests them straight from `blocks/*.py`, so no literal
  `tr("Sources")` call is needed anywhere.

### Adding a language

1. Copy the metadata block into a new catalog, e.g. `locales/fr.json`:

   ```json
   {
     "_meta": {"code": "fr", "name": "Français", "english_name": "French"}
   }
   ```

2. Fill it with every translatable key:

   ```bash
   python scripts/extract_strings.py --update
   ```

   This scans the repo for literal `tr("...")` arguments plus block category
   names and param `doc` strings, adds any missing key with an empty value,
   keeps each file sorted (with `_meta` first) and **never deletes** an existing
   translation. Keys that no longer exist in the source are reported as
   *stale* rather than removed. `--fill-english` seeds new entries with the
   English text instead of an empty string; `--list` prints every extracted key.

3. Translate the empty values. Keep every `{named}` placeholder exactly as it
   appears in the key — a test enforces this.

4. Verify:

   ```bash
   python scripts/extract_strings.py          # exits 1 while keys are missing
   pytest tests/unit/test_i18n.py tests/unit/test_locale_catalog_complete.py -q
   ```

   `tests/unit/test_locale_catalog_complete.py` runs the extractor over every
   `locales/*.json`, so an untranslated new string fails CI instead of silently
   shipping as English.

5. The language appears in **View ▸ Language** automatically — the menu is built
   from `locales/*.json` and labelled with each catalog's `_meta.name`.

### Live retranslation

`ModernDiaBloSWindow.retranslate_ui()` rebuilds the menu bar, toolbar, palette,
dock titles and status bar in the new language; `diablos.core.i18n.add_language_listener`
lets other components hook the same event. Widgets built inside already-open
dialogs and result windows keep the language they were created with — reopening
them picks up the new one.

## Common Tasks

### Adding a Menu Action

1. Edit `src/diablos/gui/main_window.py`:

```python
def _create_menu_bar(self):
    # ... existing code ...

    # Add new menu item
    my_action = QAction("My Action", self)
    my_action.triggered.connect(self._on_my_action)
    my_action.setShortcut("Ctrl+M")
    file_menu.addAction(my_action)


def _on_my_action(self):
    """Handle my action."""
    # Implementation
    pass
```

### Adding a Toolbar Button

```python
def _create_toolbar(self):
    # ... existing code ...

    my_button = QAction(QIcon("icons/my_icon.svg"), "My Button", self)
    my_button.triggered.connect(self._on_my_button_clicked)
    toolbar.addAction(my_button)
```

### Adding a Keyboard Shortcut

```python
def keyPressEvent(self, event):
    """Handle keyboard events."""
    if event.key() == Qt.Key_Delete:
        self.remove_selected_items()
    elif event.modifiers() == Qt.ControlModifier and event.key() == Qt.Key_S:
        self.save_diagram()
    else:
        super().keyPressEvent(event)
```

### Adding a Theme Color

```python
# src/diablos/gui/themes/theme_manager.py

THEMES = {
    "light": {
        # ... existing colors ...
        "my_new_color": "#FF5733",
    },
    "dark": {
        # ... existing colors ...
        "my_new_color": "#C70039",
    },
}

# Use in code:
from diablos.gui.themes.theme_manager import theme_manager

color = theme_manager.get_color("my_new_color")
```

## Debugging

### Enable Debug Logging

```python
# In diablos_modern.py
import logging

logging.basicConfig(level=logging.DEBUG)

# Or for specific modules
logger = logging.getLogger("diablos.core.models.simulation_model")
logger.setLevel(logging.DEBUG)
```

### Use Python Debugger

```python
import pdb


def my_function():
    # Set breakpoint
    pdb.set_trace()

    # Code execution will pause here
    # Use commands: n (next), s (step), c (continue), p var (print)
```

### VS Code Debugging

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: DiaBloS",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/diablos_modern.py",
            "console": "integratedTerminal"
        }
    ]
}
```

### Common Issues

**Qt platform plugin errors on WSL:**
```bash
export QT_QPA_PLATFORM=xcb
python diablos_modern.py
```

**Import errors:**
```bash
# Make sure you're in project root
cd /path/to/diablos-modern
python diablos_modern.py
```

**Block not appearing:**
- Check the block file is in `blocks/` and the class inherits `BaseBlock`
- Run `python tools/sync_block_registry.py` (needed for frozen/packaged builds)
- Restart application to reload blocks
- Check console for error messages

## Contributing

### Workflow

1. **Fork the repository**

2. **Create a feature branch**
   ```bash
   git checkout -b feature/my-new-feature
   ```

3. **Make your changes**
   - Write code
   - Add tests
   - Update documentation

4. **Run tests**
   ```bash
   pytest
   ruff check .
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "feat: Add my new feature"
   ```

   Use conventional commits:
   - `feat:` - New feature
   - `fix:` - Bug fix
   - `docs:` - Documentation
   - `test:` - Tests
   - `refactor:` - Code refactoring
   - `style:` - Formatting
   - `chore:` - Maintenance

6. **Push and create PR**
   ```bash
   git push origin feature/my-new-feature
   ```

### Code Review Checklist

- [ ] Code follows PEP 8 style guide
- [ ] All functions have type hints
- [ ] All functions have docstrings
- [ ] Tests are included
- [ ] Tests pass
- [ ] Documentation is updated
- [ ] No commented-out code
- [ ] No debugging print statements

### Getting Help

- **Issues**: [GitHub Issues](https://github.com/Sapetor/diablos-modern/issues)
- **Documentation**: See [docs/](../docs/)
- **Architecture**: See [ARCHITECTURE.md](ARCHITECTURE.md)

## Additional Resources

- **PyQt6 Tutorial**: [https://www.pythonguis.com/pyqt6-tutorial/](https://www.pythonguis.com/pyqt6-tutorial/)
- **NumPy Documentation**: [https://numpy.org/doc/](https://numpy.org/doc/)
- **pytest Documentation**: [https://docs.pytest.org/](https://docs.pytest.org/)
- **Type Hints**: [https://docs.python.org/3/library/typing.html](https://docs.python.org/3/library/typing.html)














