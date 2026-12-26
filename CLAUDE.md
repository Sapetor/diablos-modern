# DiaBloS Modern

Block diagram simulation tool (Simulink-style) built with Python/PyQt6. Entry point: `python diablos_modern.py` from a checkout (a thin shim around `diablos.main:entry`); installed, the `diablos` command or `python -m diablos`.

## Architecture

All code is one package, `diablos`, under `src/` (since 2026-11; before that it was top-level `lib/`, `blocks/`, `modern_ui/` packages -- `diablos.compat` maps those old names for user blocks and old scripts). `pip install diablos-modern` installs the engine (numpy + scipy only); the `gui` extra adds PyQt6, pyqtgraph, matplotlib, tqdm, Pillow.

```
src/diablos/
  api.py            Public scripting API (from diablos.api import load); re-exports diablos.core.api
  main.py           Process entry point: entry() dispatches run/export-python/diff/self-test, else the GUI
  compat.py         Old lib/blocks/modern_ui names -> diablos.* (user-block loader hook; opt-in for scripts)
  core/             Engine, no PyQt6/pyqtgraph/diablos.gui (engine/, simulation/, analysis/, plotting/,
                    services/, export/, managers/, models/); Qt value types via core/qt_types.py, paths via
                    core/app_paths.py; guarded by tests/unit/test_core_gui_boundary.py
  blocks/           Block implementations: mostly flat .py files (one block class each); subdirs pde/,
                    optimization/, optimization_primitives/; no Qt (icons are core/icon_path.IconPath)
  gui/              PyQt6 GUI: main_window.py; widgets/ [modern_canvas.py], controllers/, managers/ [undo/redo,
                    clipboard, connections, selection], renderers/, builders/, interactions/, tools/, themes/, styles/
diablos_modern.py   Checkout launcher and PyInstaller entry script (adds src/ to sys.path)
setup.py            Copies the root data folders into the wheel as diablos/resources/ (rest is pyproject.toml)
config/             Defaults: default_config.json, logging.json (data; mapped into the wheel)
locales/            UI translation catalogs (`<code>.json`, English keys -> translations)
examples/           Example diagrams (mostly .diablos; some legacy .json/.py pairs + sample data)
docs/               ARCHITECTURE.md, DEVELOPER_GUIDE.md, USER_MANUAL.md, FAST_SOLVER.md, building.md
scripts/            Maintenance scripts (resave_examples.py, fix_diagram_overlaps.py, audit_wiki_docs.py)
tests/              Unit, integration, regression, and GUI (tests/modern_ui/) tests; conftest puts src/ on the path
tools/              Build scripts (build.sh, sync_block_registry.py)
tasks/              TODO list (todo.md) and lessons learned (lessons.md)
```

The engine reaches GUI pieces only through hooks the main window attaches to its `DSim` (`gui/main_window.py::_attach_engine_ui`): `scope_plotter` (plot windows; `None` headless, run history comes from `core/plotting/scope_traces.py`), `settings_dialog`, `category_color` (constructor arg), `file_service.choose_save_path`/`choose_open_path`, and the `ask_before_run` preference. A bare `DSim` never prompts.

`diablos.core.app_paths.resource_path()` resolves data to the repository root in a checkout (incl. `pip install -e .`), to `diablos/resources/` in an installed wheel, and to `sys._MEIPASS` in a PyInstaller bundle.

### Simulation Data Flow

1. **Canvas** -- user builds diagram (blocks + connections)
2. **Save/Load** -- `.diablos` JSON format via `FileService` (`src/diablos/core/services/file_service.py`)
3. **Flattening** -- `Flattener` (`src/diablos/core/engine/flattener.py`) expands nested subsystems into flat block list
4. **Init** -- `SimulationEngine.initialize_execution()` resolves hierarchy, detects algebraic loops
5. **Compilation** (fast path) -- `SystemCompiler.compile_system()` converts diagram to ODE for `scipy.integrate.solve_ivp`
6. **Execution** -- time-step loop calling `block.execute()` in hierarchy order, propagating outputs
7. **Plotting** -- `ScopePlotter` renders results in Scope/FieldScope windows

### Compiled Solver Execution Order

Blocks execute in three groups: **sources -> middle (algebraic) -> D=0 state blocks**. State blocks (TranFn/StateSpace, Integrator, PID, RateLimiter, PDE) are classified by their feedthrough term D. Strictly-proper state blocks (D=0: strictly-proper TFs, Integrator, RateLimiter, PDE) run last so their derivative computations use correct inputs; feedthrough state blocks (D!=0, which always includes PID) execute with the algebraic middle group instead. See `system_compiler.py` (`_is_d0_state_block`, `STATE_FNS`, `_execution_groups`) and `tasks/lessons.md` for the full rationale.

### Analysis & Experiment Subsystem (`src/diablos/core/analysis/`)

Headless re-simulation and control-analysis tools that re-run a diagram without the GUI and aggregate results. The two runners share `src/diablos/core/analysis/resim.py` (`harvest_scope_signals`, `OUTCOME_METRICS`) and snapshot/restore the original block params, so they never mutate the user's diagram:

- `monte_carlo.py` (`MonteCarloRunner`) -- N-run seeded ensembles; each block exposing a `seed` param (e.g. `packet_loss.py`, `random_source.py`, `network_channel.py`, `noise.py`) gets a sub-seed from `derive_seed(master_seed, run_index, block_name)`, so the whole experiment is reproducible from one master seed. Driven off the GUI thread by `src/diablos/gui/widgets/monte_carlo_worker.py`.
- `parameter_sweep.py` (`ParameterSweepRunner`) -- deterministic 1-D/2-D sweeps over block params (response family / heatmap).
- Both runners reduce each run as it finishes (`streaming.py`: Welford mean/std, min/max, per-run metrics; traces only with `keep_traces`, and never for 2-D sweeps) and execute through `parallel.py::run_indexed` -- `workers=1` in-process, `workers>1` a spawn `ProcessPoolExecutor` whose workers rebuild the diagram once from `serialize()` and receive per-run seeds/param values computed in the parent. Records are folded in run-index order, so results are bit-identical for any worker count.
- `trace_dir=` (runners and `Diagram.monte_carlo`/`sweep`; not in the GUI) sends kept traces to `<trace_dir>/traces.npy` through `trace_store.py::TraceStore`; `experiment_storage.py::ExperimentStorage` wraps both run loops and commits the `.part` file only when every run was folded. Results carry a `DiskTraces`, which opens the file per read: a held `np.memmap` would stop Windows from deleting it. Values must stay byte-identical to the in-memory path.
- `checkpoint_dir=`/`checkpoint_every=` (same callers) make an experiment resumable: `checkpoint.py` writes the accumulator's `state()` and next run index to `checkpoint.npz` (JSON + float64 arrays, never pickle) with a per-component SHA-256 fingerprint; a mismatch or damage raises `CheckpointError`, never a silent restart. A new accumulator field must be added to `state`/`restore`, and a new setting that changes results to `experiment_fingerprint` (cosmetic serialized fields go to its exclusion lists). Files a block reads are hashed only if their parameter is called `data_file`. Resumed results must stay byte-identical to uninterrupted ones.
- `linearizer.py` (`Linearizer`) -- numeric Jacobian linearization (finite differences over the compiled ODE) yielding A/B/C/D; `control_system_analyzer.py` + `analyzers/` (`BodeAnalyzer`, `NyquistAnalyzer`, `RootLocusAnalyzer`, `LQRAnalyzer`) drive Bode/Nyquist/root-locus/LQR. Pole-zero data and step/impulse responses are produced separately by `analysis_controller.py` (from the linearized transfer function).

GUI side: `src/diablos/gui/controllers/analysis_controller.py` (linearize / trim via `find_trim` / step-impulse) and `tuning_controller.py`, with result windows in `src/diablos/gui/widgets/` (`linearization_result_window.py`, `operating_point_window.py`, `ensemble_result_window.py`, `sweep_result_window.py`).

## Block Contract

All blocks inherit from `BaseBlock` (`src/diablos/blocks/base_block.py`). The four required members are abstract `@property` methods (not plain class attributes):

```python
class ScaleBlock(BaseBlock):               # class convention: <BlockName>Block (src/diablos/blocks/abs_block.py -> AbsBlock)
    @property
    def block_name(self):                  # User-facing name
        return "Scale"

    @property
    def category(self):                    # OPTIONAL (defaults to "Other"); drives port-requirement defaults
        return "Math"

    @property
    def params(self):                      # spec dict: name -> {type, default, doc}
        return {"gain": {"type": "float", "default": 1.0, "doc": "Scale factor"}}

    @property
    def inputs(self):                      # list of port dicts (PortDefinition = Dict[str, str], a type alias)
        return [{"name": "in", "type": "any"}]

    @property
    def outputs(self):
        return [{"name": "out", "type": "any"}]

    def execute(self, time, inputs, params, **kwargs) -> dict:
        # inputs: {port_idx: value}, params: flattened {name: value} (params['gain'] is 1.0 here)
        # Return {port_idx: output_value} or {'E': True, 'error': 'msg'}
        return {0: np.atleast_1d(inputs.get(0, 0)) * params['gain']}
```

Note: `PortDefinition` (in `base_block.py`) is a type alias for `Dict[str, str]` used only in annotations -- ports are plain `{"name": ..., "type": ...}` dicts, never `PortDefinition(...)`. The `params` **property** returns a nested spec dict, while the `params` passed to `execute()` is the flattened `{name: value}` map.

Optional overrides: `category` (port-requirement defaults: Sources make inputs optional, Sinks/Other make outputs optional -- via `requires_inputs`/`requires_outputs` in `base_block.py`), `requires_inputs`/`requires_outputs` (override directly when `category` isn't enough), `optional_inputs`, `optional_outputs`, `shape` (outline: `rect`/`triangle`/`circle`/`tag`, see `resolve_block_shape` in `block_renderer.py`), `draw_icon()`, `symbolic_execute()`, and for user blocks with a compiled kernel `continuous_states(params)` (initial ODE state vector; its length is the state count) with `direct_feedthrough` (`False` when outputs depend on those states only). The compiler ignores the last two on built-ins, whose states come from `STATE_ALLOCATORS` in `system_compiler.py`.

**Critical rule**: All block state that persists across time steps must be stored in `params` (e.g., `params['_t_old_']`), never on `self`. The engine's `reset_memblocks()` (`src/diablos/core/engine/simulation_engine.py:713`) sets `_init_start_ = True` in each block's `params` and `exec_params` and clears stale `exec_params` accumulators (`_prev`, `mem`, `output`); it never touches instance attributes, so state stored on `self` survives resets invisibly and leaks between runs.

## Localization

The UI is translated through `src/diablos/core/i18n.py`: `tr("text", **fmt)` looks the
**English source string** up in `locales/<code>.json` and falls back to it, so an
untranslated string still renders. Resolution order is `explicit user setting
(QSettings "ui/language", written by View > Language) > system locale (QLocale) >
"en"`, with `ui.language: "system"` as the packaged default in
`config/default_config.json`.

- Never wrap identifiers -- dict keys, `objectName`s, settings keys, theme names,
  `block_name`s, parameter keys, `.diablos` format strings. Log messages and
  developer-facing exceptions stay English.
- Never put an f-string inside `tr()`: use `tr("Loaded {name}", name=x)` so the
  catalog key stays a stable literal. Shortcut suffixes go outside the key:
  `tr("&New") + "\tCtrl+N"`.
- Block `category` names and param `doc` strings are translated at *display*
  time (`tr(category)`, `tr(doc)`) because the stored values are registry keys
  and are persisted in saved diagrams.
- `python scripts/extract_strings.py [--update]` syncs catalogs;
  `tests/unit/test_locale_catalog_complete.py` fails CI on an untranslated new
  string. See "Localization" in `docs/DEVELOPER_GUIDE.md`.

## Adding New Blocks

1. Create `.py` file in `src/diablos/blocks/` (or a subdirectory with `__init__.py`)
2. Inherit from `BaseBlock`, implement the required `@property` members and `execute()`. Class name convention is `<BlockName>Block` (block "Abs" in `src/diablos/blocks/abs_block.py` -> class `AbsBlock`).
3. Run `python tools/sync_block_registry.py` to update `_BLOCK_MODULES` in `src/diablos/core/block_loader.py`

The build script (`tools/build.sh`) runs the sync automatically. In dev mode, blocks are also discovered dynamically.

## Testing

```bash
pytest tests/ -n auto --dist worksteal  # Entire suite, one process per core (as CI runs it); -n 8 if memory runs out
pytest tests/ -v                    # Entire suite in one process (testpaths=tests in pytest.ini)
pytest tests/unit/ -v               # Unit tests only
pytest tests/integration/ -v        # Integration tests only
pytest tests/regression/ -v         # Regression tests only
pytest tests/modern_ui/ -v          # PyQt GUI tests
```

In addition to those subdirs (and `tests/profiling/`), ~15 `test_*.py` files live directly under `tests/`; `pytest tests/` (or bare `pytest`, via `testpaths = tests`) runs the whole suite. Markers are a fixed set declared in `pytest.ini` (`unit`, `integration`, `regression`, `slow`, `qt`, `file_io`) enforced via `--strict-markers` -- add new ones there before use.

**Headless / WSL / CI**: tests construct real PyQt6 widgets. `tests/conftest.py` forces `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg` at import time (before any `QApplication` is built), so the suite is headless by default no matter how it's launched -- set `DIABLOS_SHOW_WINDOWS=1` to opt back into visible windows for debugging. This in-process default matters on WSL: the `.venv-win` interpreter is a **Windows** exe, and WSL only forwards env vars listed in `WSLENV` into Win32 processes, so a shell-level `QT_QPA_PLATFORM=offscreen` prefix is silently dropped (Qt then uses the on-screen `windows` plugin and `.show()` calls pop real windows). A session-scoped autouse fixture (`_no_modal_dialogs`) also neutralizes `QDialog`/`QMessageBox` so modal dialogs never block. On Windows/WSL the repo ships a prebuilt interpreter at `.venv-win/Scripts/python.exe` -- use it to run the suite. It has PyQt6 plus the dev requirements (pytest, ruff); if it is ever missing them, reinstall with `.venv-win/Scripts/python.exe -m pip install -r requirements.txt -r requirements-dev.txt`. CI is Linux-only, so a handful of tests fail only on this Windows venv (listed in `tasks/todo.md`) -- compare against a run without your change before blaming it.

**CI**: `.github/workflows/ci.yml` runs the suite on a Python **3.10 + 3.12** matrix (ubuntu-latest) per push/PR. 3.10 is the baseline (`requires-python = ">=3.10"` in `pyproject.toml`), so avoid 3.11+-only syntax -- code that passes locally on a newer Python can still break the 3.10 leg. A separate `lint` job runs `ruff check .`.

**Linting**: `ruff check .` (config in `pyproject.toml`, targets py310) is the lint gate -- run it before pushing. Ruff is the project's linter/formatter (replaces black/pylint, in `requirements-dev.txt`); the rule set keeps pyflakes + error checks and silences high-volume stylistic E7xx (see `pyproject.toml`). **`ruff format --check .` is also a CI gate** (since the repo was fully formatted in 2026-07) -- run both `ruff check .` and `ruff format --check .` before pushing, or the lint job fails on formatting alone. CI pins `ruff==0.16.8` (also pinned in `requirements-dev.txt`) because formatter output shifts between releases; match that version locally. On WSL, `ruff` is not on the PATH -- invoke it through the Windows venv as `.venv-win/Scripts/python.exe -m ruff`.

### Test Pattern

```python
@pytest.mark.unit
class TestScaleBlock:
    def test_basic_output(self):
        from diablos.blocks.scale import ScaleBlock
        block = ScaleBlock()
        params = {'gain': 2.0, '_init_start_': True}
        result = block.execute(time=0.5, inputs={0: np.array([3.0])}, params=params, dtime=0.01)
        assert np.isclose(result[0][0], 6.0)
```

Instantiate block, call `execute()` with `time`, `inputs` dict (keyed by port index), `params`, and optional `dtime`. Use `np.isclose()` for floating-point assertions. The `_init_start_: True` flag triggers first-call initialization.

## Build & Packaging

See [`docs/building.md`](docs/building.md) for PyInstaller packaging (macOS, Windows, Linux).

Quick reference (macOS arm64, the recommended release env): `source ~/.venvs/diablos-arm64/bin/activate && ./tools/build.sh`. For Windows/Linux create a generic `.venv` (`python -m venv .venv`); see `docs/building.md` for full per-platform steps.

Key files: `diablos.spec` (PyInstaller config), `src/diablos/core/app_paths.py` (frozen vs dev path resolution), `src/diablos/core/block_loader.py` (`_BLOCK_MODULES` static registry for frozen mode).

## Known Issues

- `src/diablos/blocks/external.py` is a stub -- returns error dict (not implemented)

## Key Dependencies

- **Runtime**: PyQt6 (>= 6.7; see the comment in `requirements.txt`), numpy, scipy, matplotlib (>= 3.5), pyqtgraph (>= 0.13), Pillow, tqdm
- **GIF export**: Pillow >= 8.0.0
- **MP4 export**: ffmpeg (external, `brew install ffmpeg`)
