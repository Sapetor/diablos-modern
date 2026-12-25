# Python API

`diablos.api` runs diagrams from plain Python, with no window. Load a `.diablos`
file or build a diagram in code, change parameters, simulate, and get every
Scope signal back as a numpy array, together with the solver's diagnostics.
The Monte Carlo, parameter sweep, trim and linearization tools from the
**Analysis** menu are available on the same object.

Install the engine with `pip install "git+https://github.com/Sapetor/diablos-modern.git@v1.2.0"`
(numpy and scipy only; the `gui` extra, `"diablos-modern[gui] @ git+..."`, adds the
application). From a source checkout, `pip install -e .` makes `diablos`
importable everywhere.

Scripts written before November 2026 imported `lib.api`; change that to
`diablos.api`, or call `diablos.compat.install_legacy_imports()` before the old
import while you migrate.

## Load and run

```python
from diablos.api import load

sim = load("examples/first_order_step_response.diablos")
sim.blocks                         # ['step0', 'tranfn1', 'scope2']
sim.params("tranfn1")              # {'numerator': [1.0], 'denominator': [2.0, 1.0], ...}

res = sim.run()                    # the diagram's own duration, step and solver
res.time                           # 1-D array, 0 .. 10 s in 0.01 s steps
res.names                          # ['reference', 'output']
res["output"]                      # 1-D array aligned with res.time
res.engine                         # 'compiled'
res.diagnostics["method_used"]     # 'RK45'
res.save("out.csv")                # or .npz; same columns as the CLI
```

`run(t, dt)` overrides the duration and output step. Signal names are the
Scope's `labels` (default `<scope>-<j>`), the same column names
`diablos_modern.py run` writes.

## Change parameters

```python
sim.set_param("tranfn1", "denominator", [4.0, 1.0])   # every later run
sim.get_param("tranfn1", "denominator")                # [4.0, 1.0]

# One run only; the diagram is restored afterwards.
res = sim.run(params={("tranfn1", "numerator"): [2.0]})

sim.save("tuned.diablos")
```

A block inside a Subsystem is addressed as `"<Subsystem>/<block>"`; `sim.blocks`
lists every name. A value can also be an expression string, resolved at run time
exactly as in the parameter dialog.

Workspace variables are per diagram:

```python
sim.set_param("gain1", "gain", "K")
sim.set_variable("K", 2.0)
sim.variables                    # {"K": 2.0}
```

## Build a diagram in code

```python
from diablos.api import from_builder
from diablos.core.diagram_builder import DiagramBuilder

b = DiagramBuilder(sim_time=2.0, sim_dt=0.01)
u = b.add_block("Step", 0, 0, name="u", params={"value": 1.0, "delay": 0.0})
k = b.add_block("Gain", 100, 0, name="k", params={"gain": 3.0})
x = b.add_block("Integrator", 200, 0, name="x")
y = b.add_block("Scope", 300, 0, name="y", params={"labels": "x"})
b.connect(u, 0, k, 0)
b.connect(k, 0, x, 0)
b.connect(x, 0, y, 0)

sim = from_builder(b)
sim.run()["x"][-1]                 # 6.0
```

Blocks keep the names given to `add_block`, and any parameter you leave out
takes the block's default.

## Solver choice

| Argument | Default | Meaning |
|---|---|---|
| `solver` | `"compiled"` | `"compiled"` (scipy `solve_ivp`) or `"interpreter"` (fixed step) |
| `method` | saved setting | `"RK45"`, `"Radau"`, `"LSODA"`, ..., or `"auto"`, `"Euler"`, `"RK4"` |
| `rtol`, `atol` | saved setting | compiled-solver tolerances |
| `zero_crossing` | saved setting | locate switching instants exactly |

A diagram with a block the compiled path does not cover runs on the
interpreter. The result says so: `res.engine == "interpreter"` and
`res.fallback_reason` names the block. `res.diagnostics` is filled only by a
compiled run (method, backend, `nfev`, events located, a stiffness hint and
wall times). [Solver Semantics](../SOLVER_SEMANTICS.md) explains how the two
engines differ.

## Analysis

```python
ens = sim.monte_carlo(50, seed=1)                  # seeded ensemble
ens["signals"]["x"]["mean"], ens["signals"]["x"]["p95"]

sw = sim.sweep([{"block": "k", "param": "gain", "values": [1, 2, 4]}])
sw["signals"]["x"]["metrics"]["final"]             # one value per gain

trim = sim.find_operating_point(input_overrides={"u": 0.0})   # dx/dt = 0 with u held at 0
lin = sim.linearize(inputs=["u"], outputs=["x"],
                    operating_point=trim["operating_point"])
lin["A"], lin["B"], lin["C"], lin["D"]             # [[0.]], [[3.]], [[1.]], [[0.]]
```

The linearization reports `stability` as `asymptotically_stable`, `marginal`,
`unstable` or `inconclusive`. The boolean `is_stable` means asymptotic
stability. With selected inputs and outputs, `is_bibo_stable` tests the
reachable, observable dynamics. It is `None` for an inconclusive test or
without an I/O selection. With multiple input channels, use the state-space
matrices directly. The single-input `transfer_function` field is then `None`.

### Sampled models and loop margins

```python
from diablos.api import load

pi = load("examples/discrete_pi_zoh.diablos")
closed = pi.linearize(inputs=["step0"], outputs=["tranfn4"], sampled=True)
opened = pi.linearize(sampled=True, loop_break=True)
print(closed["sample_time"], closed["eigenvalues"])
print(opened["loop_break"], opened["transfer_function"])
```

`sampled=True` returns the one-period state transition and output matrices.
Stability uses the unit circle. For multiple candidate returns, specify a
junction and its zero-based input index, for example `loop_break=("sum1", 1)`.
The probe replaces the input/output selection for this call. The returned
transfer function includes the feedback sensor and uses the negative-feedback
convention `1 + L`. See [Linearization](analysis.md#linearization) for limits.

Monte Carlo and sweep targets must name existing blocks and parameters.
Use qualified names such as `Subsystem1/k` inside subsystems. Invalid
targets, nonfinite or reversed uniform bounds, nonfinite sweep values and
two axes targeting the same parameter raise `ValueError` before the first run.

Monte Carlo gives every block with a `seed` parameter its own per-run seed, so
the same `seed` reproduces the ensemble; `samplers={("k", "gain"): (1.0, 3.0)}`
also draws a parameter per run. Both runners restore the diagram's parameters
when they finish. For large studies, `workers=4` runs in four processes (results
are identical to `workers=1`) and `keep_traces=False` keeps only the streamed
statistics -- mean, std, min/max and per-run metrics, without the percentile
bands, which need every trace. In a script, put the code that uses `workers`
under `if __name__ == "__main__":`. Each worker process imports the script again,
and without that guard the call fails with `BrokenProcessPool`. The result dictionaries are the ones the Analysis windows show;
[Analysis & Experiments](analysis.md) describes them.

### Traces on disk

To keep every trace and the exact percentile bands of a study that does not fit
in memory, pass `trace_dir` to `monte_carlo` or to a 1-D `sweep`:

```python
import numpy as np

ens = sim.monte_carlo(2000, seed=1, trace_dir="study1")
runs = ens["signals"]["x"]["runs"]                 # reads study1/traces.npy on demand
runs[0], runs[:, 100]                              # one run, one instant (ndarrays)
ens["signals"]["x"]["p95"]                         # same values as without trace_dir

data = np.load("study1/traces.npy", mmap_mode="r") # shape (runs, signals, samples)
data[:, 0]                                         # signals are in the order of traces.json
```

- Each run is written to the folder as it finishes, and the percentiles are
  computed from the file in pieces of at most 16 MiB. All results, for any
  `workers`, are bit-identical to those of the default in-memory mode.
- `runs` (`traces` for a sweep) can be indexed like a 2-D array. For arithmetic
  take a slice first, or `np.asarray(runs)`, which loads the whole matrix. It
  reads the file each time, so it stops working when the file is deleted.
- `traces.json` lists the `signals`, the `timeline` and `row_index`, the run
  index of each row (failed Monte Carlo runs have no row; failed sweep points
  have a row of NaN).
- `traces.npy` exists only for a complete experiment. While it runs, the file is
  `traces.npy.part`, which `np.load` rejects. A cancelled run keeps that file,
  because its partial result reads from it. A run that raises an exception
  deletes it.
- A folder that already holds one of these files raises `FileExistsError` before
  the first run. Use one folder per experiment. Nothing is written outside it.
- With `keep_traces=K`, only the sampled runs are written and the percentiles
  stay `None`. `trace_dir` with `keep_traces=False` or with a 2-D sweep, which
  keeps no traces, raises `ValueError`.
- On Windows, a file opened with `mmap_mode="r"` cannot be deleted until that
  array is released. `runs` keeps no file open.

### Resuming an interrupted study

With `checkpoint_dir`, `monte_carlo` and `sweep` (1-D and 2-D) save their
progress, and repeating the same call continues where the last one stopped:

```python
# study.py: after a crash, Ctrl+C or a reboot, run the same script again
from diablos.api import load

if __name__ == "__main__":                         # required with workers > 1
    sim = load("examples/monte_carlo_robustness.diablos")
    ens = sim.monte_carlo(2000, seed=1, workers=4,
                          checkpoint_dir="study1", checkpoint_every=20)
    print(ens["n_ok"], "runs succeeded")
```

- The result is bit-identical to that of an uninterrupted run. The checkpoint
  is written every `checkpoint_every` completed runs (default 10), and once
  more on a cancel or an exception. A killed process loses only the runs after
  the last checkpoint.
- `checkpoint.npz` holds statistics and per-run metrics, not traces. Kept traces
  go to `trace_dir`, which may be the same folder. Without `trace_dir` they are
  kept in the checkpoint folder until the end and then returned as arrays, so
  they must fit in memory. With a checkpoint, an exception does not delete them.
- When the study completes, the checkpoint is deleted. Repeating the call after
  that starts a new study. With `trace_dir` it raises `FileExistsError` instead,
  because the folder holds the finished traces.
- The checkpoint is tied to the diagram (block parameters and wiring), workspace
  variables, contents of the files named by `data_file` parameters (FromFile,
  SystemIdentification, DataFit), source files of user blocks, seed, number of
  runs, sampled or swept values, `t`, `dt`, solver settings, `keep_traces`, use
  of `trace_dir`, the DiaBloS, numpy, scipy and Python versions, and the
  platform. If any of them differs, `diablos.api.CheckpointError` names it and no run starts. Moving or
  recolouring blocks does not matter, and `workers` and `checkpoint_every` may
  change between calls.
- A damaged checkpoint, or a missing or foreign trace file, also raises
  `CheckpointError` instead of starting again. This includes repeating the call
  with a different `trace_dir`: pass the folder of the interrupted call. To start
  again, delete the files or choose another folder.
- All sampler values are drawn before the first run. A callable sampler must
  return the same values for the same `rng`, otherwise the checkpoint is
  rejected.
- Blocks that read a network or hardware, and in a sweep blocks with `seed=0`,
  give other values on each run, so such a study is not reproducible with or
  without a checkpoint. Changes to modules that a user block imports, to files
  that it reads through a parameter not called `data_file`, or to the DiaBloS
  source in a development checkout, are not detected.
- Use one folder per study and one process at a time; the folder is not locked.
  The Monte Carlo and sweep dialogs do not offer this option.

## Errors

| Raised | When |
|---|---|
| `FileNotFoundError` | `load` of a missing file |
| `diablos.api.SimulationError` | the diagram will not load, or a run fails (the message says why) |
| `KeyError` | an unknown block, parameter or signal name |
| `FileExistsError` | `trace_dir` already holds the traces of an experiment |
| `diablos.api.CheckpointError` | the checkpoint in `checkpoint_dir` is damaged or belongs to a different experiment (a `ValueError`) |
| `ValueError` | bad arguments, or `linearize` on a diagram that does not compile or has no states in the selected mode |

## Notes

- The API needs no Qt application and runs without PyQt6 installed (numpy and
  scipy are enough). No window ever opens, so it works over SSH and in CI, and
  it leaves your own Qt and matplotlib setup alone. If a third-party block
  builds Qt objects in its constructor, set `DIABLOS_HEADLESS_QAPP=1` to give
  it an offscreen Qt application.
- Workspace variables belong to the diagram. `sim.set_variable("K", 2.0)` sets
  one, `sim.variables` lists them and `sim.workspace` is the underlying store
  (it can also `load_from_file`). Each `load` or `from_builder` starts with an
  empty workspace, and two diagrams in one process never see each other's
  variables.
- `sim.dsim` exposes the underlying simulator for anything not covered here. It
  is not part of the stable API.
