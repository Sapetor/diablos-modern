# Changelog

All notable changes to DiaBloS will be documented in this file.

## [Unreleased]

Rerun fast-solver simulations with a TransportDelay whose input jumps, and any
simulation with a sampled Integrator set to RK4. Export scripts of such diagrams
again. Also rerun interpreter simulations of loops through a transport delay and
a sampled block.

### Added
- VariableTransportDelay, FirstOrderHold and RateTransition (modes ZOH, Sample and Filter) run on the fast solver. FirstOrderHold and these RateTransition modes also export to Python.
- Diagrams with transport delays can be linearized, so Bode plots, margins and trim work. Each delay becomes a Padé approximation, of order 4 unless a script sets `pade_order`.

### Changed
- `diablos.api.load` and the command line apply the solver settings saved in the diagram. A script that loaded a stiff diagram used the default method instead; `van_der_pol_stiff` took about three minutes and now takes half a second.
- Runs with many Scope blocks are faster on the fast solver (0.29 s instead of 0.42 s for three Scopes with 20 000 points).
- A TransportDelay outputs its first input exactly at `t = delay` on both solvers. Before, it could still give the initial value at that instant, depending on rounding.
- A sampled Integrator set to RK4 advances by one sample time per sample. It used to need four samples, on both solvers and in exported scripts.
- A sampled block that feeds itself without a delay, such as a ZeroOrderHold round a Gain, gives its new sample to every other block at once on the interpreter, as the fast solver does.
- A user block with states and `direct_feedthrough = False` breaks a loop with a sampled controller. Such a loop used to be refused.

### Fixed
- Jumps that pass through a TransportDelay arrive at their exact time on the fast solver and in exported scripts: Step edges, sampled signals, short pulses and the start of another delay. A jump that arrived at a sample instant could be sampled one period late, and two delays in series distorted it. The export no longer warns about these cases.
- Signals that rest exactly on a limit of a Saturation, a corner of a Deadband or the zero of an Abs no longer switch the fast solver to a fixed step, which reduced the accuracy of the rest of the run.
- A loop through a clocked NetworkChannel and a ZeroOrderHold no longer runs one sample late on the interpreter.
- A Scope or Export block keeps all channels and all samples of a vector signal that starts as a scalar, such as the initial value of a TransportDelay.
- A vector signal through two TransportDelay blocks runs on the fast solver and in exported scripts.
- Exported scripts of sampled diagrams no longer stop when the run ends between two output points, or when a vector enters an Integrator with a scalar initial condition.
- A FieldProbe or another field block with a workspace variable in its parameters no longer forces the run onto the interpreter.
- A Step on a grid point no longer starts one step late on the interpreter, whose clock accumulated rounding errors.
- A sampled block in a loop through a TransportDelay or a VariableTransportDelay gives its new sample to every other block at once on the interpreter.
- A TransportDelay of exactly one time step outputs its first input on time on the interpreter.
- Sum, Product and Mux accept numbers and vectors in any order. A number followed by a vector used to stop the run.
- A Demux behind a delayed vector signal no longer fails until the delay has elapsed.
- RateTransition in Filter mode no longer stops when its input changes between a number and a one-element vector.
- The fast solver no longer reports events of blocks behind a filter at rest shortly before a Step or a pulse edge.
- The fast solver logs a warning when a Hysteresis block feeds its own input in a way that leaves it no consistent state.

## [1.3.0] - 2026-12-26

Upgrade if you export Python scripts or LaTeX figures from diagrams that
someone else made, or if you run Step blocks of type `down`, `pulse` or
`constant` on the fast solver. Rerun those simulations, and export those
scripts and figures again.

### Security
- An exported Python script no longer runs code hidden in a block name, Scope label, title or file name of the diagram. Such text used to enter the script unescaped, in 1.2.0 too. Export again any script made from a diagram you did not create.
- The LaTeX exports no longer pass on TeX commands hidden in the signs of a Sum block (blox) or behind a comment sign in a math label (TikZ and blox). Export again any figure made from a diagram you did not create.

### Added
- Resume an interrupted Monte Carlo ensemble or parameter sweep from the Python API with `checkpoint_dir`. The result is bit-identical to an uninterrupted run, and a checkpoint of a different diagram, seed or setting is rejected. See [Resuming an interrupted study](docs/user-guide/python-api.md#resuming-an-interrupted-study).
- Keep the traces of large Monte Carlo ensembles and 1-D sweeps on disk with `trace_dir` in the Python API. Percentiles stay exact and all results match the in-memory ones. See [Traces on disk](docs/user-guide/python-api.md#traces-on-disk).
- Open a negative feedback return at a Sum or PID for gain and phase margins. The saved diagram keeps its original wiring.
- Linearize single-rate digital controllers and continuous plants together. Inspect discrete poles, frequency responses and sample-by-sample responses, and retain the sample period in exported models.
- Adjust Slider, Knob and Manual Switch blocks on the canvas during real-time runs. Try [Live controls](examples/live_controls.diablos).
- Export diagrams with a constant TransportDelay, or a sampled Integrator set to RK4, as standalone Python scripts. The scripts reproduce the fast solver's result. Digital loops with no continuous plant export when a block in the loop delays its input. Loops of sampled blocks without any delay are still refused, and the message names the blocks. A single one that feeds itself exports with a warning, because the fast solver reads that feedback one sample late. The export also warns about two transport-delay cases that the fast solver itself gets wrong: a jump delayed exactly onto a sample instant, and a jump of a Step or a sampled block that passes through two delays. File > Export > Export as Python Script shows these warnings after writing the file.
- User blocks that integrate an ODE can run on the fast solver and be linearized. Declare the initial states with `continuous_states()` and write the derivatives in the block's `@kernel`. Start from the [state kernel template](docs/examples/custom_state_kernel_template.py).
- Reset an Integrator on a rising or falling edge, to its initial condition or to an input signal. The fast solver resets at the located instant. Try [Bouncing ball](examples/bouncing_ball.diablos).

### Changed
- Measure settling relative to detected step times, with a visible fallback and manual override.
- A diagram file with a wire on a port that its block does not have is refused with a message that names the wire and the port.

### Fixed
- Step blocks of type `down`, `pulse` and `constant` now give their own signal on the fast solver and in exported Python scripts. All three used to give the output of an `up` step, with no warning. Rerun any fast-solver simulation that used them. Export refuses `pulse`.
- Fix parallel Monte Carlo ensembles whose callable sampler returns the same array each time: every run now gets the value drawn for it.
- Diagrams with an inherited-rate discrete block inside a Subsystem now run on the fast solver, as the same diagram does without the Subsystem. A fallback message names a nested block by its path, such as `Subsystem4/discretetranfn2`.
- Digital feedback loops with no continuous block in them now give the values of their difference equations on the fast solver. The loop used to carry one extra sample of delay. Sampled blocks that feed each other without any delay run on the interpreter, and the fallback message names them.
- Diagrams that split a sampled vector signal with a Demux no longer fail on the fast solver.
- A run that fails on the fast solver and then completes on the interpreter is no longer reported as failed. The status bar and the property panel show why the fast solver failed, and the traces keep their first sample.
- Digital loops through a NetworkChannel with a positive minimum delay give the values of their difference equations on the fast solver. The loop used to carry one extra sample of delay.
- A Hysteresis block now switches on the fast solver when its input jumps over a threshold: behind a state reset, a sampled block, a Step or another Hysteresis block. It used to keep its mode, with no warning. With a fixed-step solver in a sampled diagram, a Scope on the relay now shows the switches between sample instants.
- A Scope on a Hysteresis block keeps showing its switches after an operating-point search or a linearization.
- A second run of a diagram with a RateLimiter behind a Hysteresis block starts from the same value as the first.

## [1.2.0] - 2026-12-14

For sampled feedback models, upgrade from v1.1.0 and rerun any simulation
where a digital controller follows a zero-order hold. The controller now
uses the current sample, removing an unintended one-period delay. The [timing regression test](tests/regression/test_sampled_loop_delay.py)
compares the closed-loop response with exact discrete propagation.

### Interface
- The toolbar shows the loaded diagram's duration and solver. F11 fits the diagram for presentation and restores the previous view on exit.
- Short transfer functions appear on blocks. New wires route around intervening blocks when a direct curve would cross them.
- Pick signals on the diagram, inspect stability above the plots and view the sampled Nyquist response. Linearization and trim leave the live simulation idle.
- Rename runs and compare step responses in the Waveform Inspector. Plots and CSV export now preserve each trace's timestamps across different sample rates.

### Fixed
- Linearization distinguishes internal and selected I/O stability. Defective imaginary-axis poles are unstable, and state-only analysis also works through `DSim.linearize()`.
- Linearize & Analyze reports margins only for an explicitly selected SISO loop transfer. Multiple crossovers, wrapped phase, missing crossings and discrete frequency units are handled consistently.
- Monte Carlo and parameter sweeps reject unknown targets and invalid numerical ranges before running. A two-dimensional sweep requires two distinct parameters.
- The interpreter holds a clocked source's initial output until the first scheduled update. This prevents early or missed draws when the simulation step is shorter than the sample period.

### Simulation and analysis
- The hybrid solver advances continuous dynamics between scheduled updates, including digital controllers, sampled stochastic blocks and positive constant transport delays.
- Set a positive `sample_time` on Noise or RandomSource to draw once per tick. PacketLoss and NetworkChannel can also inherit an input clock. The Monte Carlo gallery example samples its sensor and link at 20 Hz.
- Scripts can install the NumPy/SciPy engine separately from the optional GUI and run diagrams through `diablos.api`.

### Added
- **User blocks can run on the fast solver.** A user block whose module registers an algebraic `@kernel` under its canonical name is now compiled instead of sending the whole diagram to the interpreter. A user module can no longer replace a built-in kernel or event builder by registering under its name.

## [1.1.0] - 2026-09-10

### Added
- **Drag-to-connect**: press an output port, drag, release on an input port. Click-click still works, a wire can be started from a free input port, and the preview snaps to the hovered port and turns green/red for accepted/rejected targets.
- **Wire editing**: right-click a wire for **Auto-route wire** and **Reset routing**; double-click a bend handle to remove it; dragging a straight or curved wire creates a proper three-segment bend; bends snap to the grid.
- **Block shapes**: blocks declare an outline via `BaseBlock.shape`. MatrixGain is now a triangle like Gain and both show their gain value inside; Sum and Product are circles (up to three inputs) with a `+`/`-` or `×`/`÷` glyph at each input port; Goto/From are pointed tags showing `[tag]`.

- **`run --verify`** on the headless CLI prints the same post-run verification report the GUI logs (Display values, StateVariable convergence, Scope first→last samples judged by each Scope's `verify_mode`) and exits with code 3 when a check fails, so example diagrams can be checked in CI.

### Changed
- **Migrated the GUI from PyQt5 to PyQt6** (6.7+). The Python baseline stays
  3.9, so the dependency is pinned `<6.11` on 3.9 only (6.11 dropped 3.9
  wheels); matplotlib now needs 3.5+ (`QtAgg`), pyqtgraph 0.13+, and
  `PyQt5-stubs` is gone. The PyInstaller spec excludes other Qt bindings, and
  the CI, release and Read the Docs jobs install Qt6's system libraries.
  Behaviour differences the suite surfaced were fixed in code: `QPainterPath`
  takes `QPointF` only, `QFont.StyleStrategy` is no longer an int (its `int()`
  was crashing the palette drag pixmap), wheel/gesture/drop events lost
  `pos()`, `QApplication.desktop()` and `QRegExp` are gone, and `QMenu.exec()`
  blocks under the offscreen platform.
- Block moves no longer convert bezier wires into Manhattan routes. Bezier wires stay curved; only orthogonal, auto-routed wires are re-routed, and hand-bent wires keep their bends (end segments stay axis-aligned). **Auto-route** switches the routed wires to orthogonal mode so the routing menu reflects what is drawn.
- Orthogonal wires have small rounded corners; the router keeps clear of block name labels.
- Arrowheads sit in front of the port disc instead of under it, wire labels sit at the true midpoint of the drawn path, and crossing wires show an over/under gap.

### Removed
- The `examples/example_usage.py` demo script and the `lib/improvements.py` helper module it showcased. The checks the GUI still runs before a simulation (duplicate input ports, algebraic loops, block integrity) now live in `lib/diagram_validator.py`; the frame timer moved to `modern_ui/perf_helper.py`.

### Fixed
- Palette glyphs for MatrixGain, Export and Demux now show their own icons; a first-match lookup had let shorter keys (`gain`, `exp`, `mux`) shadow them.
- Copy/paste of a Subsystem keeps the connections to and from it; the pasted Subsystem now gets its ports and geometry before wires are recreated.
- A paste that fails part-way no longer leaves half of the blocks on the canvas or a dangling undo entry; the diagram, selection and history are restored and the error is shown as before.
- A block whose `execute()` raises on the interpreted solver path is now reported as that block's error (`Block '<name>' failed: ...`) instead of crashing the run with `argument of type 'bool' is not iterable` (`SimulationEngine.execute_block` returns an error dict).
- The post-run verification report showed `---` for every Display block (it read the value from the wrong parameter dict); it now shows the displayed value.
- Clicking or hovering a curved wire tested the straight chord between its ports, so clicks on the curve often missed (and clicks on empty space along the chord selected it).
- A freshly created wire was never routed with block knowledge, so feedback and obstacle-avoiding routes only appeared after a block was moved; changing a wire's routing mode from the menu had the same problem.
- Undo of a block move or resize needed two Ctrl+Z presses (the undo entry was pushed after the move). Wire bends and hand-made routes now survive undo/redo.
- **Zero-crossing detection** on the compiled fast solver (Simulation settings ->
  *Detect zero crossings*, on by default, saved in the `.diablos` file; also
  `--no-zero-crossing` on the headless `run` command). Discontinuous blocks --
  Switch, Saturation, Deadband, Hysteresis, Abs, MathFunction `sign`/`abs`, the
  Step and Ramp edges, square/sawtooth WaveGenerator, PRBS -- now hand the
  solver their switching surfaces, so it stops exactly at each crossing and
  restarts from there instead of smearing the switch across an adaptive step.
  Switching instants land on their true time and stop moving with the step size.
- **Hysteresis runs on the fast solver** again (whenever zero-crossing detection
  is on): its latch is frozen inside each integration segment and flipped only at
  the located switching instant. With detection off it still falls back to the
  interpreter.
- A per-block `zero_crossing` parameter (`auto` / `off`) on each of those blocks,
  to drop one block's crossings without turning detection off for the diagram.
- A chattering guard: a relay that switches infinitely often (sliding mode) no
  longer stalls the run. DiaBloS logs a warning naming the block and finishes
  with a fixed step.

- Block icons were painted twice: the renderer stroked each block's own
  `draw_icon` path and then appended a second, older copy of the same shape from
  a hard-coded switch. Fourteen blocks were double-stroked (heavier lines), and
  FFT, RootLocus and XYGraph showed two different sketches on top of each other.
  Each block now owns its icon; RateLimiter's icon is stroked at the same pen
  width as every other block instead of a hairline.

## [1.0.0] - 2026-09-03

First tagged release. Everything below landed after the 2026-01-29 development
log at the end of this file. Prebuilt apps (macOS arm64 DMG, Windows x64 zip)
are published on the GitHub Releases page.

### Added

**Analysis & experiments**
- **Linearize & Analyze** (Analysis menu): numeric linearization of the compiled ODE (A/B/C/D by finite differences), with pole-zero map, Bode plot, gain/phase margins and a summary of stability, time constants, oscillatory modes, controllability and observability.
- **Step / Impulse response** tabs in the linearization window whenever a SISO transfer function is available.
- **Find Operating Point (Trim)** (Analysis menu): solves `f(0, y) = 0` on the compiled right-hand side and shows the equilibrium state.
- **Linearized-model export**: Copy as Python (numpy + python-control), Copy as MATLAB, and Save Data as `.mat` / `.npz`.
- **Monte Carlo ensembles** (Analysis menu): threaded, cancellable, seeded runs with mean/percentile bands and per-run outcome histograms. Every block exposing a `seed` derives its sub-seed from one master seed, so an ensemble is reproducible from a single number.
- **Parameter sweeps, 1-D and 2-D** (Analysis menu): response-family and metric-vs-parameter views for 1-D, an outcome-metric heatmap for 2-D.
- **Stochastic blocks** for ensembles: PacketLoss (Gilbert-Elliott bursty loss), NetworkChannel, RandomSource.
- **Live parameter tuning**: pin a parameter from the property editor, drag a slider in the Parameter Tuning Panel (`Ctrl+Shift+T`), and watch scope plots redraw from a debounced headless re-simulation.

**Export & automation**
- **Export as Python Script** (File > Export, and the `export-python` CLI subcommand): writes the diagram as a self-contained numpy + scipy script that mirrors the compiled solver, with its own `--time` / `--dt` / `--out` / `--no-plot` CLI. Unsupported blocks, discrete sample times and algebraic loops are reported instead of producing broken code.
- **Headless CLI**: `python diablos_modern.py run diagram.diablos -o out.csv [--time --dt --solver interpreter]` simulates without the GUI and exports Scope traces to CSV or NPZ.
- **Export as TikZ** (File > Export): publication-ready TikZ with live preview, standalone/snippet modes and clipboard copy.
- **Export as Image** (File > Export): chrome-free PNG (3x) or SVG of the diagram content, plus **Copy Diagram as Image** in the Edit menu.
- **Publication figure export** from scope windows: serif matplotlib figures to PDF, PNG (300 dpi) or SVG.
- **Previous-run overlay** in scope windows: the previous run's traces drawn dimmed and dashed behind the live ones.

**Blocks**
- PDE family (1D/2D heat, wave, advection; diffusion-reaction) with FieldScope / FieldScope2D visualisation and GIF/MP4 animation export, plus a symbolic computation layer.
- Optimization primitives (ObjectiveFunction, NumericalGradient, VectorPerturb, StateVariable, VectorGain, VectorSum, LinearSystemSolver, RootFinder, ResidualNorm, Momentum, Adam) for building optimization algorithms as diagrams.
- **Function** block: a sandboxed Python expression of the inputs `u[i]` / `u1..` and time `t`, with a variable number of input ports.
- Logic blocks: RelationalOperator, CompareToConstant, LogicalOperator.
- **FromFile** data-import source (CSV / NPZ / MAT / TXT time-series with linear/zoh/nearest interpolation and hold/loop end behaviour) and **LookupTable1D / LookupTable2D**.
- LQR block and analyzer; MatrixGain; Impulse and Chirp sources; AgentScope multi-agent trajectory view.
- Multi-rate simulation support with RateTransition and FirstOrderHold.
- `draw_icon()` glyphs for 25 previously icon-less blocks; every registered block now defines its own icon, apart from a documented set whose glyph is painter-drawn text (`1/s`, `B(s)/A(s)`, `PID`, ...).

**Simulation**
- **Solver selection** in the Simulation Configuration dialog: RK45, RK23, DOP853, Radau, BDF, LSODA plus fixed-step RK4 and Euler, with rtol/atol fields. The choice is saved in the `.diablos` file.
- Fast-solver coverage extended to WaveGenerator, Noise, MathFunction, Selector, Hysteresis, Demux and the logic blocks, and to recursive **subsystem flattening**.
- Compiled-system cache and solver diagnostics reported in the status bar after a run.
- PDE Phase 1: **periodic** boundary conditions on the heat and wave families, **Robin BCs in 2D** with per-edge coefficients, **time-varying Robin `h`** through optional input ports, and new initial-condition presets (`linear`, `step`, `random`, `checkerboard`, `radial`), all single-sourced so the interpreter and compiled paths agree.

**UI**
- Keyboard-shortcuts reference dialog (**F1**), generated from the same table the command palette uses.
- Command palette keyboard navigation, plus palette Favorites and Recently-used sections.
- Smart alignment guides while dragging blocks; auto-route wires via a grid A* router; block rename.
- Block-palette colour schemes (Solarized, Tailwind, Catppuccin Frappé), a Solid Block Fills toggle, and persisted theme/palette preferences.
- Live overlay of output value chips on the canvas during a run.
- Discoverability pass: empty-canvas hint, Help menu, tooltips, parameter units, first-run guidance.

**Packaging & CI**
- PyInstaller packaging with a macOS DMG installer (arm64 and x86_64) and Windows/Ubuntu build instructions.
- Release workflow: pushing a `v*` tag builds and publishes a macOS arm64 DMG and a Windows x64 zip as a GitHub release. The app version is single-sourced from `pyproject.toml` and shown in the window title.
- GitHub Actions CI on a Python 3.9 + 3.12 matrix, headless, with coverage, a `ruff check` gate and a `ruff format --check` gate.
- New example diagrams: SIS epidemics, Kuramoto synchronisation, distributed subgradient.

### Changed
- The compiled fast solver is the default and the numerically accurate path; the interpreter is the fixed-step full-coverage fallback. The two-engine contract is documented in `docs/ARCHITECTURE.md`.
- All 13 `eval()` call sites replaced by `lib/safe_eval.py`, an allowlist AST interpreter; the External block's exec path is disabled and `.npz` loading no longer allows pickle.
- Design-token theming (spacing, radius, type scale, elevation, canonical fonts) applied across the UI, with the theme system moved into `lib/theming` so `lib/` no longer imports `modern_ui/`.
- `ruff` adopted as the linter and formatter (replacing black/pylint); the whole repository reformatted.
- numpy / scipy / PyQt5 upper bounds pinned for reproducible installs.
- `.diablos` is the default file dialog format and extension.
- Simulink/MATLAB references removed from the codebase and UI text.

### Fixed
- Compiled solver: closed-loop feedthrough (`D != 0`) bug; state blocks now run after algebraic blocks; `t_eval` floating-point overshoot; feedback loops previously ignored; `SgProd` name mismatch; vector-signal safety in the Product, MathFunction, Exponential, Deadband, Switch, PID and Hysteresis kernels; workspace variables resolved in algebraic executors.
- Interpreter: sampled-block timing, simulation horizon and RK45 stepping; RateLimiter slewing at twice the configured rate; state blocks integrating at a fixed 0.01 s regardless of `sim_dt`; Selector comma-list indices; 2D PDE blocks never actually integrating.
- Discrete / sampled-data: z-domain blocks default to an inherited sample rate; feedthrough memory blocks deliver their fresh output within the same step; discrete transfer functions no longer output zero when `sampling_time > 0`.
- WaveEquation1D energy divergence between solve and replay; advection numerical diffusion (second-order upwind); the PDE CFL warning now re-arms on each run.
- Subsystems: children lost on save/reload, port sync from internal Inport/Outport blocks, port scaling on resize, naming collisions, and crashes when simulating copied subsystems.
- Copy/paste: lost connections, `QPainterPath` pickling errors, and block category preserved through copy/paste, undo/redo and duplicate.
- Algebraic-loop detection: false positives after undo/redo, memory blocks inside subsystems, and stateful-block classification.
- Canvas: runaway-zoom crash, source block left selected after a Ctrl+Click chained connect, stray rectangle selection, duplicate block creation, and alignment guides suppressed by grid snapping.
- Platform: invisible text cursor on macOS arm64 (Fusion style), multi-monitor popup placement, Windows 11 title-bar flash, Windows dark-mode contrast.
- Scope and Export buffers went from O(n^2) to amortized O(1) per step; experiment worker threads are cancelled and joined on close.
- Goto/From virtual lines are persisted to disk; Demux honours user-added outputs and scalar inputs; PRBS no longer outputs a constant zero; the Noise block no longer hangs the solver; startup crash from auto-route wire ordering.
- Accidentally committed SSH keys removed from the repository.

---

## Pre-1.0 development log - 2026-01-29

### New UI/UX Features

#### Alignment Tools
Align and distribute multiple selected blocks for cleaner diagrams:
- **Align Left/Right/Center (Horizontal)**: Align blocks horizontally
- **Align Top/Bottom/Center (Vertical)**: Align blocks vertically
- **Distribute Horizontally/Vertically**: Space blocks evenly (requires 3+ blocks)

Access via:
- Right-click context menu → Align submenu (when 2+ blocks selected)
- Keyboard shortcuts: `Ctrl+Shift+L` (Left), `Ctrl+Shift+R` (Right), `Ctrl+Shift+H` (Center H), `Ctrl+Shift+T` (Top), `Ctrl+Shift+B` (Bottom)

#### Single-Step Simulation
Debug simulations one timestep at a time:
- Press **F8** to step through simulation
- Works from stopped state (initializes at t=0) or paused state
- Each step advances exactly one `dt` and pauses automatically
- Useful for debugging and understanding block behavior

#### Minimap Widget
Overview navigation for large diagrams:
- Toggle via **View → Minimap** or `Ctrl+Shift+M`
- Shows scaled overview of entire diagram
- Current viewport highlighted as rectangle
- Click on minimap to pan main canvas to that location
- Dockable on left or right side

### Bug Fixes
- **Block Resize Port Alignment**: Fixed a visual glitch when resizing blocks with multiple input/output ports. The `rect` property was not being updated after minimum height enforcement in `update_Block()`, causing inconsistencies between block dimensions and port positions.
- **Subsystem Resize Port Scaling**: Fixed an issue where subsystem ports would not scale when resizing. Port positions were stored as absolute pixel values at creation time and never recalculated. Ports now scale proportionally with block dimensions.
- **Subsystem Naming Collision**: Fixed a bug where creating multiple subsystems would give them all the same name ("subsystem1"). The uniqueness check was comparing capitalized names ("Subsystem1") against lowercase block names ("subsystem1").
- **Subsystem Loop Detection**: Improved algebraic loop detection to look inside subsystems. A subsystem containing a memory block (Integrator, etc.) now correctly breaks algebraic loops, allowing valid feedback connections.

### Improvements
- **Resize Limit Feedback**: The cursor now changes to a "forbidden" indicator when trying to resize a block below its minimum size, providing visual feedback about resize constraints.
- **Smoother Port Positioning**: Disabled port grid snapping by default for smoother resize behavior. Blocks can opt-in via `block_instance.use_port_grid_snap = True`.
- **Code Cleanup**: Removed unused `port_spacing` calculation in `DBlock.update_Block()`.
- **Test Coverage**: Added 11 unit tests for block resize behavior (`tests/unit/test_block_resize.py`).

### New Features
- **Fast Solver Block Expansion**: Added 5 new blocks to the Fast Solver (Compiled Mode):
  - `WaveGenerator`: Multi-waveform source (Sine, Square, Triangle, Sawtooth)
  - `Noise`: Gaussian random noise generator
  - `MathFunction`: Standard math functions (sin, cos, exp, log, sqrt, etc.)
  - `Selector`: Vector element extraction
  - `Hysteresis`: Relay with upper/lower thresholds
- **MIMO Subsystem Support**: Subsystems now automatically synchronize their external ports based on internal `Inport` and `Outport` blocks. This allows for subsystems with arbitrarily many inputs and outputs.
- **Fast Solver Subsystem Support**: The Fast Solver (Compiled Mode) now recursively compiles and flattens Subsystems, allowing complex hierarchical models to run with compiled performance (10-100x speedup).
- **Subsystem Port Sync Fix**: Fixed a bug where adding input/output ports inside a subsystem would not correctly update the simulation parameters on the outside block, leading to simulation failures.
- **Subsystem Copy Fix**: Fixed a crash when simulating copied subsystems by correctly restoring the internal structure (`sub_blocks`, `sub_lines`) and maintaining the `Subsystem` class identity during paste.
- **Copy-Paste Connections Fix**: Fixed an issue where connections were lost after pasting by ensuring lines are registered before trajectory calculation.
- **Serialization Fix**: Resolved `QPainterPath` pickling errors during copy operations by implementing custom deepcopy logic for connections.
- **Variable Viewer Sync**: Fixed an issue where the Workspace Viewer table would not automatically refresh after running a script in the Variable Editor.
- **Property Editor Variables**: Updated the Property Editor to accept workspace variable names (e.g., "K", "A") in numeric fields without validation errors.
- **UI Shortcuts**: Unified shortcuts for Variable Editor (`Ctrl+Shift+V`) and Workspace Viewer (`Ctrl+Shift+W`).




### Major Refactoring
This release includes significant architectural improvements to reduce code complexity.

#### DSim Reduction: 2,200 → 1,584 lines (28% reduction)

**State Unification (Option 1)**
- Added 8 properties for DSim/SimulationEngine state sharing:
  - `timeline`, `time_step`, `global_computed_list`
  - `execution_initialized`, `execution_stop`, `error_msg`
  - `execution_time_start`, `memory_blocks`
- DSim and engine now share the same state via live properties

**Legacy Code Removal (Option 2)**
- Removed all 4 `execution_function` fallback patterns from DSim
- All blocks now use `block.block_instance.execute()` directly
- Removed unused `functions` import and `execution_function` assignment from DSim
- Note: `functions.py` is still used by some block classes (integrator, statespace, etc.)

**SignalPlot Extraction (Option 3)**
- Extracted SignalPlot class (~320 lines) to `lib/plotting/signal_plot.py`
- Created `lib/plotting/__init__.py`

### Previous Changes
- **Polymorphic rendering**: All 31 blocks have `draw_icon()` methods
- **File I/O delegation**: `save()` and `open()` delegate to FileService
- **Safe delegations**: `check_diagram_integrity`, `get_neighbors`, `get_outputs`

### Bug Fixes
- Fixed algebraic loop detection for memory blocks
- Fixed integrator SOLVE_IVP `y0 must be 1-dimensional` error
- Fixed KeyError in scope/export with `.get('_init_start_', True)`
- Fixed rectangle selection appearing after creating a block via double-click on canvas. The fix ensures proper event handling and state reset when focus returns from the command palette.
- Fixed Fast Solver replay loop missing handlers for `WaveGenerator`, `Noise`, `MathFunction`, `Selector`, `Hysteresis`, `Mux`, and `Demux` blocks, which caused empty Scope plots.

### Technical Improvements
- All 42 blocks have `execute()` methods in dedicated class files
- Test suite: 54 tests passing
