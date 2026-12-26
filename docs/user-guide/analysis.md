# Analysis & Experiments

Beyond running a diagram once, DiaBloS can *interrogate* it: linearize the closed
loop, read its poles, estimate open-loop margins, or run a seeded stochastic
ensemble. Everything on this page re-simulates the diagram headlessly and
restores the original block parameters afterwards, so none of it changes the
diagram you are looking at.

Four tools live on the **Analysis** menu. Four more are right-click actions on
[Analysis marker blocks](../wiki/Analysis.md). Live tuning is a dock panel.

| What you want | Where it is |
|---|---|
| Poles, zeros, Bode and optional open-loop margins | **Analysis ▸ Linearize & Analyze…** |
| An equilibrium to linearize about | **Analysis ▸ Find Operating Point (Trim)…** |
| A response family or metric heatmap over parameters | **Analysis ▸ Parameter Sweep…** |
| A stochastic ensemble with percentile bands | **Analysis ▸ Monte Carlo…** |
| Bode / Nyquist / root locus of one transfer function | Right-click a marker block |
| An LQR gain | Right-click an `LQR` block |
| Drag a gain and watch the plot move | **View ▸ Parameter Tuning Panel** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>T</kbd>) |

---

## Linearization

**Analysis ▸ Linearize & Analyze…**

For continuous models DiaBloS takes finite differences of the compiled ODE
at the operating point. This includes nonlinear blocks such as saturations,
deadbands, lookup tables and `Function` expressions. Trim is continuous only.

For a digital controller, **Sampled-data model (one common clock)** computes
the Jacobian of one complete period. It samples the current error, updates the
controller, holds its output and integrates the plant to the next tick.
Outputs correspond to the current tick. Exogenous inputs stay constant
over the interval. The pole map includes the unit circle and the Bode sweep
ends at the Nyquist frequency in rad/s. Exported models retain the period.

This mode supports ZeroOrderHold, RateTransition (modes ZOH and Sample),
discrete transfer functions and state-space blocks, and rate-configured TranFn, StateSpace and PID blocks. Use one common
clock. Transport delays, random blocks, sampled direct-feedthrough cycles and
other sampled kernels are unsupported. A sampled PID uses its recurring update,
so the special startup tick can differ from the linear model.

Try `c01_tank_feedback`. Click **ref** in the preview to select the input,
then **tank** to select the output. Leave the open-loop option off. This
measures the closed-loop response from the reference to the liquid level.
Click again to deselect a block, or use the lists below the diagram. Clear
both lists to study the internal states alone.

![Selecting the reference and tank output in the diagram](../images/linearize-picker.png)

The setup dialog provides these options.

- **Inputs (sources)** — which source blocks count as inputs `u`
- **Outputs (signals)** — which signals count as outputs `y`
- **Find operating point (trim) first** — solve for the equilibrium and
  linearize there instead of at the current state
- **Open feedback for margins** — select a scalar return to a negative Sum
  input or the measurement input of a PID. The analyzer identifies paths
  that close a loop, opens only the chosen branch at its operating value
  and includes the sensor in the return ratio. Other loops stay closed.
  Stability, poles and responses now refer to the opened model. Choose
  **Analyze as wired** for the original diagram.
- **Treat selected SISO transfer as open-loop L(s)** — enable gain and phase
  margins only when the chosen input and output already describe the loop
  transfer for negative feedback. This option leaves the wiring intact.

**Linearized System Analysis** keeps the stability verdicts and state count
above the plots. For a SISO model, check the transfer function here before
interpreting a response. The available tabs depend on the selected signals.

| Tab | Contents |
|---|---|
| **Pole-Zero** | Pole-zero map in the complex plane |
| **Bode** | Magnitude (dB) and phase (deg) against frequency (rad/s) |
| **Nyquist** | Complex response sampled on the Bode frequency grid. The −1 marker appears for an explicit open-loop transfer. |
| **Step** | Step response, when a SISO transfer function is available |
| **Impulse** | Impulse response, same condition |
| **Summary** | The text report — see below |

The **Summary** tab lists the operating point, states, inputs, outputs,
time constants, oscillatory modes, controllability and observability. It
reports two kinds of stability for the continuous linearization.

- **Internal stability** concerns the unforced state. A single integrator
  is marginally stable. A double integrator is unstable because an initial
  velocity can make position grow without bound. Repeated imaginary-axis
  poles are allowed for marginal stability only when they are semisimple.
- **BIBO stability** concerns the selected input and output with zero
  initial state. A single integrator fails this test. An unstable state
  can also be hidden from a particular input or output. Numerically
  ambiguous cases can give an inconclusive result.

Try `discrete_pi_zoh.diablos`. Open the plant return to the error Sum.
With a 0.1 s period the phase margin is about 37.1° at 1.27 rad/s and the
gain margin is about 21 dB. The open loop has an integrator at `z = 1`.
Choose **Analyze as wired** and verify that all three closed-loop poles
are inside the unit circle.

For example, select the open loop `L(s) = 10/(s+1)²` and enable margins.
The phase margin is about 36.87° at 3 rad/s. With unity feedback connected,
the reference-to-output response is `T(s) = 10/(s²+2s+11)`. Leave the
option off when plotting that response.

Margins are estimates from the frequency sweep. With multiple isolated
crossovers, the summary shows the signed margin closest to zero in dB or
degrees. A missing crossover in the sampled band gives no numerical margin.
A continuous interval of crossings is reported as non-isolated.

### Getting the model out

Three buttons at the bottom of the window:

- **Copy as Python** — an `A`/`B`/`C`/`D` snippet using numpy and
  `python-control`
- **Copy as MATLAB** — the same as MATLAB source
- **Save Data…** — writes a MAT-file (`.mat`) or a NumPy archive (`.npz`)

## Operating point (trim)

**Analysis ▸ Find Operating Point (Trim)…**

Solves `f(0, y) = 0` on the compiled right-hand side to find an equilibrium
state. The **Operating Point (Trim)** window lists each state and its value, and
**Copy (Python dict)** puts them on the clipboard.

Use it before linearizing a plant that does not sit at the origin — an inverted
pendulum, a tank at a non-zero level, a vehicle at cruise.

## Bode, Nyquist and root locus of one block

The four [Analysis marker blocks](../wiki/Analysis.md) — `BodeMag`, `BodePhase`,
`Nyquist` and `RootLocus` — analyse a *single* `TranFn` or `StateSpace` block
rather than the whole diagram. Drop one on the canvas, wire its input to the
block you want, right-click it, and choose the generate action:

| Block | Right-click action | Window title |
|---|---|---|
| `BodeMag` | Generate Bode magnitude plot | `Bode Magnitude Plot: <name>` |
| `BodePhase` | Generate Bode phase plot | `Bode Phase Plot: <name>` |
| `Nyquist` | Generate Nyquist plot | `Nyquist Plot: <name>` |
| `RootLocus` | Generate root-locus plot | `Root Locus: <name>` |

The Bode and Nyquist block annotations assume the connected transfer is the
open loop. Discrete plots use rad/s up to the Nyquist frequency `π/dt`.
No simulation run is needed. For the frequency response of a *closed loop with
nonlinearities in it*, use **Linearize & Analyze…** instead.

## LQR design

Drop an `LQR` block, wire its `plant` input to a `StateSpace` block (so `A` and
`B` are read automatically), set the cost matrices `Q` and `R`, then right-click
▸ **Compute LQR gain**.

The **LQR Result** window solves the continuous algebraic Riccati equation and
reports the optimal gain `K` for `u = -Kx`, the closed-loop eigenvalues of
`A - BK`, and the cost matrix `P`. Every matrix field also accepts a workspace
variable name from the [Variable Editor](../VARIABLE_EDITOR_GUIDE.md), so you
can build `Q` and `R` in a script and reference them by name.

`examples/c05_lqr_vs_open_loop.diablos` and `examples/c06_lqr_state_feedback.diablos`
are worked examples.

### Transport delays

A transport delay has no exact model with a finite number of states. The
continuous linearization replaces each `TransportDelay` and
`VariableTransportDelay` with a Padé approximation of order 4, and the summary
lists the delays it replaced. A variable delay is taken at its value at the
operating point.

The approximation is good up to the frequency at which the delay alone turns the
phase by about 180 degrees (`w * delay = 3.14`): there it is 0.04 dB and 0.1
degrees off. At twice that frequency the error is 2 dB and 18 degrees. Phase and
gain margins of a loop with a delay usually lie below it. From a script, raise
the order for higher frequencies: `diagram.linearize(pade_order=8)`. The highest
order is 10.

---

## Monte Carlo ensembles

**Analysis ▸ Monte Carlo…**

Runs the diagram N times with different random draws and aggregates the results.
The setup dialog (**Monte-Carlo Ensemble**) takes:

- **Number of runs**
- **Master seed**
- **Simulation time**
- **Step size (dt)**
- **Parallel workers** — how many separate processes run the simulations
  (default: up to 4, one fewer than your CPU count). Results are identical for
  any value. Each extra process takes about a second to start, so use 1 for
  small, quick ensembles.
- **Keep all run traces (exact percentile bands)** — on by default. Turn it off
  for very large ensembles: memory then no longer grows with runs × samples,
  mean, std, min/max and the histograms stay exact, the band becomes
  mean ± std (percentiles have no exact streaming form), and only a sample of
  about 30 runs is drawn.

### Reproducibility from one number

Every block that exposes a `seed` parameter — `Noise`, `RandomSource`,
`PacketLoss`, `NetworkChannel` — gets a sub-seed derived deterministically from
`(master seed, run index, block name)`. Two consequences:

- Re-running with the same master seed reproduces the ensemble exactly, run for
  run.
- Each block and each run still gets a statistically independent stream.

To reproduce the experiment, save the diagram, software version, solver
settings, run count and master seed. In `monte_carlo_robustness.diablos`,
the sensor and the packet-loss channel both update at 20 Hz. The controller
receives a fresh measurement on a successful transmission and the last
successful measurement on a drop. Changing the hybrid solver's output grid
leaves the random draw schedule unchanged.

### Reading the results

The **Monte Carlo Ensemble** window reports `n_ok / n_runs successful runs`, and
offers two views per signal:

- **Time Series** — every run drawn faintly with the mean in bold and percentile
  bands around it.
- **Histogram** — the distribution of a single per-run *outcome metric*.

The outcome metrics are `final`, `mean`, `max`, `min`, `peak-to-peak` and `rms`,
each reducing one run's trace to one number. They are shared with the parameter
sweep, so a sweep heatmap and an ensemble histogram mean exactly the same thing
by "rms".

The run happens on a worker thread and is cancellable from the **Monte Carlo**
progress dialog.

## Parameter sweeps

**Analysis ▸ Parameter Sweep…**

Deterministic sweeps over one or two block parameters. The **Parameter Sweep**
dialog offers:

- **Sweep type** — `1-D (one parameter)` or `2-D (two parameters)`
- For each axis (**Parameter X**, **Parameter Y**): **Block**, **Parameter**,
  **Min**, **Max**, **Points**
- **Simulation time** and **Step size (dt)**
- **Parallel workers** — as for Monte Carlo

Only numeric scalar parameters can be swept; if no block exposes one, the dialog
says so.

Results, in a window also titled **Parameter Sweep**:

- **1-D** offers two views. **Response family** overlays every run's trace, so
  you see the shape change as the parameter moves. **Metric vs parameter** plots
  one outcome metric against the swept value — the usual way to find where
  overshoot or settling time turns over.
- **2-D** draws a heatmap of one outcome metric over the two parameters. Each
  grid point is reduced to its metrics as soon as it finishes, so a 2-D sweep
  never holds the traces of the whole grid.

A 1-D sweep of a controller gain against `max` overshoot, or a 2-D sweep of
`Kp` × `Ki` against `rms` error, is the fast way to see a design trade-off
without deriving it.

## Live tuning

**View ▸ Parameter Tuning Panel** (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>T</kbd>)

Pin a parameter to the panel by right-clicking its block and choosing **Tune
live** (or a specific parameter from the **Add to Tuning** submenu). Each pinned
parameter becomes a slider; dragging it triggers a debounced headless
re-simulation and redraws the scope plots.

Right-click a slider for **Set Range…**, **Reset to _value_** and **Remove**.

You need one completed run first — the panel says
`Run simulation first (F5) before tuning` otherwise.

---

## How the experiment runners work

All of this is in `src/diablos/core/analysis/`:

| Module | Role |
|---|---|
| `resim.py` | Shared headless re-simulation: `harvest_scope_signals`, `OUTCOME_METRICS` |
| `monte_carlo.py` | `MonteCarloRunner`, `derive_seed` |
| `parameter_sweep.py` | `ParameterSweepRunner` |
| `streaming.py` | Per-run reduction and streaming accumulators (Welford mean/std, min/max, metrics) |
| `trace_store.py`, `experiment_storage.py` | Kept traces in a file instead of memory (`trace_dir`, [Python API](python-api.md#traces-on-disk) only), exact percentiles computed in chunks |
| `checkpoint.py` | Progress file of an interrupted experiment and the fingerprint it is tied to (`checkpoint_dir`, [Python API](python-api.md#resuming-an-interrupted-study) only) |
| `parallel.py` | In-process loop or spawn process pool (`workers`), results released in run order |
| `linearizer.py` | Numeric Jacobian linearization producing A/B/C/D |
| `control_system_analyzer.py`, `analyzers/` | Bode, Nyquist, root locus, LQR |

The two experiment runners snapshot the original block parameters and restore
them afterwards, and they run off the GUI thread, so a long ensemble never
freezes the window or leaves the diagram modified. With `workers > 1` each
worker process rebuilds the diagram once from its serialized form and runs only
the per-run seeds and parameter values the parent computed, and results are
folded in run-index order, so the experiment is bit-identical whatever the
worker count.

See the [Developer Guide](../DEVELOPER_GUIDE.md) and
[Architecture](../ARCHITECTURE.md) for the internals.
