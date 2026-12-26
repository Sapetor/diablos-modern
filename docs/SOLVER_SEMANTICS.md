# Solver Semantics

What DiaBloS actually computes when you press Play: how a block's time behaviour
is decided, in what order blocks run, which of the two engines executes them,
and what each solver setting changes. Every statement below is annotated with
the file that implements it.

This is the semantics reference. [`FAST_SOLVER.md`](FAST_SOLVER.md) is the
compiled path's own document (block coverage, the zero-crossing machinery,
performance); [`ARCHITECTURE.md`](ARCHITECTURE.md) has the component map.

---

## 1. The two engines

Every run goes through exactly one of two engines. The choice is automatic:

```
DSim.execution_batch()                                      src/diablos/core/lib.py
  ├─ use_fast_solver (View menu, default True)  and
  │  engine.check_compilability(active_blocks_list) == True    (the flattened blocks)
  │     → compiled path      src/diablos/core/engine/compiled_runner.py
  └─ otherwise
        → interpreter path   src/diablos/core/lib.py::_interpreter_step
```

|                       | Compiled path | Interpreter path |
| --- | --- | --- |
| Model form | one ODE `dy/dt = f(t, y)` for the whole diagram | per-block `execute()` calls, one pass per step |
| Integration | `scipy.integrate.solve_ivp`, adaptive, error-controlled | fixed step of `sim_dt` (or the block's own `Ts`) |
| Block coverage | the `@kernel` registry only (`src/diablos/core/engine/compiler_kernels/`) | every block |
| Discrete rates | supported sampled blocks update at each clock tick (section 3) | per block on the fixed grid |
| Zero-crossing events | yes (`src/diablos/core/engine/zero_crossing.py`) | no |
| Stochastic blocks | requires a positive resolved period | also supports per-step draws |
| Reproducibility | set nonzero seeds or use a Monte Carlo master seed | same rule, keep the fixed step unchanged |

The compiled path is the numerically authoritative one — it is what
`tests/regression/test_analytic_solutions.py` checks against closed-form
answers. The interpreter exists so that *any* diagram runs. They are **not**
expected to agree sample-for-sample; `tests/regression/test_equiv_*.py` pins
where they do and characterises where they do not.

Which one ran is reported as `DSim.last_solver_type` (`"Fast (Compiled)"` /
`"Standard (Interpreter)"`), shown in the status bar at the end of a run.

---

## 2. Continuous, discrete, hybrid

DiaBloS has no separate "continuous" and "discrete" block libraries. A block's
time behaviour is the combination of three independent properties.

### 2.1 Does it hold state across steps?

A block is a **memory block** when its output at time *t* depends only on *past*
inputs, never on the input arriving this step. The classification is
`src/diablos/core/engine/memory_blocks.py::is_memory_block`:

* unconditional, by function name — `OUTPUT_ONLY_SAFE_BLOCK_FNS`: `Integrator`,
  `StateVariable`, `TransportDelay`, `Delay`, `Adam`, `Momentum`,
  `FirstOrderHold`, `ZeroOrderHold`, `RateLimiter`, `RateTransition`, `Deriv`,
  `Hysteresis`, `PID`, `PRBS`;
* conditional, on resolved parameters — a `TranFn`/`DiscreteTranFn` is a memory
  block iff `deg(den) > deg(num)` (`is_strictly_proper_tf`), a
  `StateSpace`/`DiscreteStateSpace` iff `D == 0` (`is_zero_D_statespace`);
* plus, in the engine, any block whose class sets `requires_inputs = False`
  (sources), because those are always safe to run with no inputs
  (`SimulationEngine.identify_memory_blocks`).

The distinction matters twice: memory blocks are the ones the engine may run
with `output_only=True` before any source has driven them, and edges *into* a
memory block are removed when looking for algebraic loops, because the loop is
broken in time.

Feedthrough is tracked separately as `DBlock.b_type`. `set_block_type()`
(`src/diablos/core/engine/simulation_engine.py`) sets it for the parameterised cases:
`b_type = 1` for a strictly proper `TranFn`/`DiscreteTranFn` or a `D == 0`
`DiscreteStateSpace`, `b_type = 2` when there is direct feedthrough. The
interpreter uses `b_type == 3` to mean "sink, do not propagate", and
`b_type == 0` (together with a zero *required* input count) to mean "source".

> `b_type` is a legacy per-block field with several producers and is **not** a
> reliable taxonomy on its own — `src/diablos/core/diagram_builder.py`, for instance, gives
> `Gain` a `b_type` of 2. Only the three uses above are load-bearing.

### 2.2 Does it run every step, or on a rate of its own?

`DBlock.resolve_sample_time()` (`src/diablos/core/simulation/block.py`) reads
`params['sampling_time']`, falling back to `params['sample_time']`:

| Declared value | Meaning |
| --- | --- |
| `-1` (default, or the key absent) | **continuous** — executes every solver step |
| `0` | **inherited** — takes the fastest discrete rate among its inputs |
| `> 0` | **discrete** — executes every `Ts` seconds and holds its output between |

Blocks with a `sampling_time` or `sample_time` parameter: `derivative`,
`discrete_statespace`, `discrete_transfer_function`, `first_order_hold`,
`integrator`, `network_channel`, `noise`, `packet_loss`, `pid`, `random_source`,
`rate_transition`, `statespace`, `statespace_base`, `transfer_function`,
`zero_order_hold` (see `blocks/`). A block declaring
`requires_sample_time = True` (`DiscreteTransferFunction`,
`DiscreteStateSpace`) is a pure recursion in the sample index and is
meaningless without a rate.

### 2.3 Does it switch?

A block whose output has a kink or a jump — `Saturation`, `Deadband`, `Switch`,
`Hysteresis`, `Abs`, `MathFunction(sign|abs)`, `Step`, `Ramp`,
`WaveGenerator`, `PRBS` — is *hybrid* in the compiled path: it contributes
zero-crossing event functions so the switching instant is located exactly
(section 7). In the interpreter it is just a function evaluated on the grid.

A hybrid diagram can combine supported discrete clocks and switching events.
Section 6.2 lists the cases that require the interpreter.

---

## 3. Sample times and multirate

Rates are resolved once per run, in `SimulationEngine.propagate_sample_times()`
(`src/diablos/core/engine/simulation_engine.py`), after memory-block identification and
before any block executes:

1. **Declare** — every block's `effective_sample_time` is set from
   `resolve_sample_time()`, and its schedule state is cleared
   (`reset_sample_time_state`).
2. **Inherit** — blocks declaring `0` repeatedly take the *smallest positive*
   `effective_sample_time` among their input sources, until nothing changes
   (bounded by the block count). A block with no discrete input resolves to
   `-1`, i.e. continuous.
3. **Mark wires** — `line.discrete_signal` is set for every wire leaving a block
   with a positive rate. This is presentation/analysis metadata; it does not
   gate execution.
4. **Warn** — a block with `requires_sample_time = True` that resolved to
   continuous gets a `logger.warning`: it will advance one sample per solver
   step, so its physical response would silently change with `sim_dt`.
5. **Stamp the step** — each block's `exec_params['dtime']` is set to
   `DBlock.execution_step(sim_dt)`, which is `Ts` for a discrete-rate block and
   `sim_dt` otherwise. This is the step `Integrator` / `TranFn` / `StateSpace` /
   `PID` integrate or discretise with, so a block gated to `Ts` advances `Ts`
   per execution rather than `sim_dt`.

During the run (`src/diablos/core/lib.py::_interpreter_step`):

* `DBlock.should_execute(t)` is `True` for a continuous block always, and for a
  discrete block once `t >= _next_execution_time - 1e-9`.
* On a step where it does not fire, the engine propagates
  `DBlock.get_held_output(port)` to its consumers instead of executing it —
  this is the zero-order hold between sample instants.
* On a step where it does fire, `SimulationEngine.stamp_held_outputs()` records
  the outputs to hold and `DBlock.schedule_next_execution(t)` computes the next
  instant on the absolute grid (`(floor(t/Ts + 0.5) + 1) * Ts`), so the schedule
  cannot drift.
* A block declaring `output_is_post_update = True` returns the *advanced* state
  from `execute()`; for those the value held is the pre-update output captured
  by the `output_only` pass, or the staircase would lead the true sampled
  response by a whole period.

**Clocked random signals.** For `Noise`, `RandomSource`, `PacketLoss` and
`NetworkChannel`, a positive resolved period schedules the first update at
zero and subsequent updates at multiples of that period. A channel can inherit
a clock from its input. The hybrid solver reads held values during integration
and replay. Solver stages and rejected steps consume no random numbers.
A channel checks its delivery queue at its own ticks, so a packet due between
ticks first appears at the next tick. A zero seed selects fresh randomness
for each run. For repeatable runs, use a nonzero seed or a seeded ensemble.
The noise is a sequence of held samples with the specified standard deviation,
not a continuous-time Wiener process.

**Sampled blocks on the compiled path (hybrid backend).** `ZeroOrderHold`,
`DiscreteTranFn` and `DiscreteStateSpace` compile when their rate is resolved
(declared, or inherited by `propagate_sample_times`), and so do `TranFn`,
`StateSpace`, `PID`, `Integrator` and `Derivative` given a rate
(`discrete.RATED_FNS`, `discrete.is_sampled_block`): those then get no ODE
state, because the interpreter runs them only at their instants, discretized
over `dtime = Ts`, and holds their output in between. Inside the ODE
right-hand side each is a source that reads its held output from a per-compile
holder (`src/diablos/core/engine/compiler_kernels/discrete.py`). The sample instants are
known in advance -- the union of `k * Ts` over all rates, merged and snapped
onto the output grid (`compiled_runner.sample_schedule`) -- so they are
*breakpoints* of the segmented solve, not located events:
`zero_crossing.solve_with_events` ends a segment exactly at each instant, runs
the updates, and restarts at the same `t` with the same `y`. At an instant the
due strictly proper blocks (D = 0, `Integrator`, and `NetworkChannel` with a
positive minimum delay) first latch their outputs, which depend on their states
alone, so a digital loop closed through a discrete plant reads `y[k]` and not the `y[k-1]` held before the instant. Then the due
blocks update in dataflow order (`system_compiler._sample_update_order`: a
block after every sampled block that feeds it through direct-feedthrough
blocks), with the diagram re-evaluated before each one, so a DiscreteTF behind
a ZOH latches the fresh sample (the interpreter's rule in section 4.2). Each of
these evaluations, and one after the last update, also settles the relays
(`zero_crossing.settle_latches`): a sampled signal can jump over a threshold,
and a jump has no crossing to locate. A relay is settled from the mode it had
before the instant, so a mix of fresh and held samples between two updates
cannot switch it. The update calls the block's own `execute()` on a run-local copy of its params, so
the samples equal the interpreter's; the holder's params carry the same
`dtime = Ts` the interpreter stamps (step 5 above), and an
`output_is_post_update` block (`Integrator`) holds its `output_only` value
taken before the advance, as `stamp_held_outputs` does. A sampled `Integrator`
takes one step per sample. Its input is held over the sample, so the four
stages of `RK4` are equal and the block uses the Euler step.

Under a fixed-step solver (`Euler`/`RK4` in Simulation settings) the same
holders run on the output grid plus every sample instant
(`zero_crossing.solve_fixed_step_with_breakpoints`): an instant between grid
points ends a shortened step exactly there, and the next step resumes from it.

Inheritance crosses Subsystem boundaries in both directions, at any nesting
depth, because `propagate_sample_times` runs on the flattened diagram. The
resolved rates are written to the flattened copies; the blocks inside the
user's Subsystem keep `effective_sample_time = -1`
(`tests/regression/test_subsystem_inherited_rates.py`).

What still sends the diagram to the interpreter: a sampled block whose rate
stays unresolved; two or more sampled blocks that feed each other through
direct-feedthrough blocks only (`system_compiler.sampled_cycle`), because no
block of such a loop can update first and the compiled result would depend on
the order in which the blocks are listed; and a `RateTransition` in `Average`
or `Linear` mode, whose output depends on the solver steps between two samples.

`FirstOrderHold` and `RateTransition` run every solver step with
`sampling_time = -1` and sample on their own parameter (`input_sample_time`,
`output_sample_time`). That parameter is their rate on the compiled path. FOH
holds its last sample and slope and outputs the ramp between instants. With a
`sampling_time` of their own on top of it, or a period that is not positive,
they stay on the interpreter.

---

## 4. Execution order

### 4.1 Initialization (both paths)

`SimulationEngine.initialize_execution()` flattens subsystems
(`src/diablos/core/engine/flattener.py`), checks connectivity, resolves parameters, then runs
three loops:

* **Loop 1 — sources and memory outputs** (`_init_execute_sources`). A block is
  a *source* when its number of **required** input ports (total minus
  `optional_inputs`) is zero and `b_type == 0`; it executes and is pinned to
  `hierarchy = 0`. Memory blocks are executed with `output_only=True` so
  `y[0] = h(x[0])` is available to their consumers, and pinned to hierarchy 0
  as well. Outputs are propagated. A memory block with direct feedthrough
  (`b_type == 2`: PID, ZeroOrderHold, Hysteresis, FirstOrderHold,
  RateTransition, RateLimiter, ...) that needs inputs is the exception
  (`_defers_t0_output`): its `y[0]` depends on `u[0]`, which this pass does not
  know yet, so it is left for Loop 2.
* **Loop 2 — hierarchy fixpoint** (`_init_resolve_hierarchy`). Repeatedly
  execute every block whose required inputs have all arrived, assigning
  ascending `hierarchy` numbers, until every block is computed. A deferred
  feedthrough memory block runs here for real once its inputs are ready (and
  keeps hierarchy 0). If a pass computes nothing new, deferred blocks still
  waiting are in a loop of feedthrough blocks only: they are released with
  their Loop 1 `output_only` value, which breaks the loop
  (`_release_t0_deferred`). Then the remaining blocks are examined
  (section 4.4).
* **Loop 3 — advance memory state** (`_init_advance_memory_state`). Memory
  blocks are executed again, this time for real, using the inputs Loop 2
  produced. Without it the first simulation step would re-read `x[0]` and emit a
  duplicate sample. A deferred block that Loop 2 already ran is skipped, or it
  would advance twice at t = 0.

`hierarchy` is what the interpreter steps through; the compiled path uses it
only as an input ordering that it then re-sorts (4.3).

### 4.2 Interpreter step order

Each `_interpreter_step` call:

1. Advance the clock and record a timeline sample (`_advance_clock`; see 5.1
   for the RK4 case).
2. **Memory pass** (`_publish_memory_outputs`) — every memory block runs
   `output_only=True` and propagates,
   so consumers see last step's state. A discrete block that is not due
   propagates its held output instead.
3. **Hierarchy passes** (`_run_hierarchy_passes` / `_execute_ready_block`) —
   for `hier` in `0 .. max_hier`, execute every
   uncomputed block at that level whose required inputs have arrived, repeating
   within the level until no progress is made, and repeating the whole sweep
   until no progress is made anywhere. (The inner repeat handles two blocks at
   the same level ordered producer-after-consumer in the list; the outer repeat
   handles memory blocks pinned to hierarchy 0 whose state-update inputs are
   produced at a higher level.)
4. A memory block **with** feedthrough (`b_type == 2`: `ZeroOrderHold`,
   `RateLimiter`, `PID`) re-propagates the value it just computed with
   `count=False`, overwriting the stale `output_only` value in its consumers'
   queues without re-counting the delivery. Strictly proper memory blocks
   (`b_type == 1`) are left alone — their earlier value was the correct one.
   A consumer of such a feedthrough memory block is **held back** until the
   producer has executed this step. Without the hold, a consumer could run on
   the stale value before the refresh: a `DiscreteTranFn` behind a ZOH whose
   input is produced later in the step latched the old sample and acted one
   full period late (fixed 2026-10-10,
   `tests/regression/test_sampled_loop_delay.py`). When holding stalls every
   block, the loop is algebraic through the producer. The hold is then dropped
   for the blocks that lead back to the producer, which read its previous
   value; other consumers still wait. A `ZeroOrderHold` in
   `z = r - k z` therefore gives `z[k] = r[k] - k z[k-1]`, as on the compiled
   path, and execution init applies the same rule at `t = 0`
   (`tests/regression/test_sampled_loops_both_solvers.py`).
   Two kinds of block publish an output from their state although their
   `execute()` has no output-only mode: a clocked `NetworkChannel` whose packets
   all take a positive time, and a user block with states and
   `direct_feedthrough = False` in a loop with a sampled block. The engine reads
   that output from a trial `execute()` on a copy of the block's parameters
   (`SimulationEngine._state_output`).
5. **Algebraic loops** (section 4.4) run as units: their members are skipped
   by the per-block passes, and each loop is solved once all its members have
   their inputs from outside the loop.

The consequence is the interpreter's characteristic **one-sample feedback delay
through strictly-proper memory blocks**, which the compiled path does not have.

### 4.3 Compiled execution order

`SystemCompiler.compile_system()` re-sorts the blocks into three groups
(`src/diablos/core/engine/system_compiler.py`, and `tasks/lessons.md` for the two bugs that
produced this design):

1. **Sources** — `Step`, `Sine`, `Constant`, `From`, `Ramp`, `Noise`,
   `WaveGenerator`, `PRBS`, `Impulse`.
2. **Middle** — algebraic blocks **and** state blocks with `D != 0`, in
   topological order. A `D != 0` block's output is `C x + D u`, which depends on
   this instant's input, so it cannot be pre-populated; it must run where its
   input is available. `PID` is always in this group.
3. **`D = 0` state blocks** — strictly proper transfer functions, `StateSpace`
   with `D = 0`, `Integrator`, `RateLimiter`, PDE blocks, and user blocks that
   declare `continuous_states()` and `direct_feedthrough = False`. Their outputs are
   *pre-populated* as `C x` (exact, since `D u = 0`) before the sequence runs,
   which is what closes feedback loops; they execute last so their derivative
   `dx = A x + B u` sees the already-computed algebraic inputs. A user block's
   output is computed by its own kernel, called once up front for the output and
   again in this group for the derivatives; if the two calls give different
   outputs, the declaration is wrong and the run stops with an error.

The classification is `_is_d0_state_block`, which reads the `D` matrix the
compiler actually built rather than re-deriving it from parameters, and a user
block's `direct_feedthrough` declaration. A user block with states that leaves
it at `True` runs in the middle group.

The **replay** that reconstructs Scope traces after the solve uses a different
order again: a topological sort over *feedthrough edges only*, because a state
block's replayed output is its known state and does not depend on this step's
inputs (`compiled_runner.replay_compiled_signals` / `replay_has_feedthrough`).

### 4.4 Algebraic loops

A cycle of feedthrough blocks with no memory block in it (`y = u - k*y`) has
no execution order. It is **solved**, not rejected (since 2026-10-10,
`src/diablos/core/engine/algebraic_loop.py`):

* When Loop 2 stalls, the uncomputed non-memory blocks are split into
  strongly connected components (`topo.cyclic_components`, Tarjan). Each
  component with a cycle is one `AlgebraicLoop`. Blocks downstream of a loop,
  such as its Scope, are not members.
* The unknowns `z` are the member output ports that feed other members. Each
  step solves `z = F(z)` with `scipy.optimize.root` (`hybr`, warm-started
  from the previous step), where `F` runs every member once with its loop
  inputs taken from `z`. Then the members run once more with the solution,
  which is the step's real execution, and propagate as usual.
* Trial evaluations start from a snapshot of the members' `params` /
  `exec_params`. All block state lives there (the block contract), so a
  stateful feedthrough block, such as a proper `TranFn` with `D != 0`, is
  iterated without advancing its state.
* Errors name the block: a loop through a block with a discrete sample time
  is rejected (its schedule lives on the `DBlock`, not in params), and a
  loop with no solution reports `"did not converge (residual ...)"`.
* **On the compiled path** (since 2026-10-10, `src/diablos/core/engine/compiled_loops.py`)
  the compiler finds the cycles itself, among the middle group's
  feedthrough blocks, and runs each as one unit in the position a single
  block would take (`order_units`). At every RHS evaluation the unit solves
  the same fixed point with `hybr` (`xtol 1e-12`, warm-started; a retry
  from `F(z0)` if that fails) and then runs the members once on the
  solution, which writes their outputs and `dy_vec`. The replay reads loop
  members from one compiled evaluation per output sample. A loop that does
  not converge fails the compiled run, which falls back to the interpreter
  and its solver. Linearization works through the loop, and the Python
  exporter emits it as a nested step function solved the same way.

Two stall outcomes remain errors: a loop that is unsupported (above), and no
cycle but blocks still uncomputed. In that case only memory blocks may
legitimately remain (they run in Loop 3), and any other uncomputed block is a
hard `"Hierarchy resolution stalled with uncomputed non-memory blocks"`
error rather than a block that silently never runs.

The preflight in `src/diablos/core/diagram_validator.py` still reports
`"Algebraic loop detected ..."`, but as a warning: it no longer blocks
drawing the wire or starting the run.

---

## 5. The interpreter path in detail

### 5.1 Stepping

`sim_dt` is the step, full stop: every continuous block advances `sim_dt` per
call, every discrete block advances its own `Ts` (section 3). The timeline is
accumulated as `_timeline_list` and the run ends once the last sample that fits
inside `execution_time` has been produced, which is deliberately the same grid
the compiled path writes (`arange(0, T + dt, dt)` clipped to `<= T`).

Per-block integration strategy lives in the `Integrator`'s `method` parameter
(`src/diablos/blocks/integrator.py`): `FWD_EULER`, `BWD_EULER`, `TUSTIN`, `RK4`,
`SOLVE_IVP` (the default; a one-step `solve_ivp` over `[t, t+dtime]` with a held
input). `"RK45"` in a saved file is a legacy spelling of the fixed-step `RK4`
and is mapped by `resolve_method()`.

If **any** integrator resolves to `RK4`, `count_rk45_integrators()` sets
`rk45_len` and the whole loop runs four sub-steps per `sim_dt`, advancing the
clock `+0, +h/2, +0, +h/2` and recording one timeline sample per cycle. Sinks
are told to skip the intermediate stages via `exec_params['_skip_']`.

PDE blocks self-integrate their field with Forward Euler inside `execute()`,
persisting it in `params`, and reuse the same spatial operators as the compiled
kernels (`src/diablos/core/engine/pde_ops.py`). FTCS stability limits apply.

### 5.2 Block state, `_init_start_`, and resets

All state that survives a time step must live in `params` / `exec_params`, never
on `self` (see the Block Contract in `CLAUDE.md`). The lifecycle:

* `_init_start_ = True` tells `execute()` to (re)build its state from
  parameters — allocate `mem`, discretise `A, B, C, D` at `dtime`, seed
  `_t_old_`, and so on — and to clear the flag afterwards.
* `SimulationEngine._resolve_block_params()` builds `exec_params` from `params`
  against the diagram's workspace (`engine.workspace`, the same object as
  `dsim.workspace`), copies every `_`-prefixed key across, and
  stamps `dtime`. It is skipped when `exec_params` is already current for this
  `dtime` and the parameter fingerprint is unchanged
  (`src/diablos/core/engine/compile_cache.py::source_params_fingerprint`); on that cache hit
  the narrow set of engine-owned keys is still pushed down
  (`src/diablos/core/engine/block_params.py::PUSH_DOWN_KEYS`).
* `SimulationEngine.reset_memblocks()` ends a run: it sets `_init_start_ = True`
  in both `params` and `exec_params` and deletes the stale accumulators
  `_prev`, `mem`, `output`. It never touches instance attributes — which is
  exactly why state on `self` leaks silently between runs.

---

## 6. The compiled path in detail

`compiled_runner.run_compiled_simulation()` does four things:

1. **Resolve and check.** Parameters are resolved for the flattened block list,
   then `SystemCompiler.check_compilability()` runs again on it. The first
   check, in `DSim`, reads the same flattened list, because inherited sample
   times are resolved only there (section 3).
2. **Compile.** `SimulationEngine._compile_system_cached()` builds (or reuses)
   `model_func`, `y0`, `state_map`, `block_matrices`. The cache is a single slot
   keyed on a fingerprint of the topology, the parameters and `dt`, because the
   hot path is re-running the same diagram after a scalar tweak.
3. **Solve** on `t_eval = arange(t0, t1 + dt, dt)` clipped to `<= t1`.
4. **Replay** the state trajectory through every block so Scope / FieldScope get
   their history — the solve itself only returns `y`.

### 6.1 Backends

The `backend` field of the diagnostics says which one ran:

| `backend` | When | Notes |
| --- | --- | --- |
| `algebraic` | `len(y0) == 0` | no ODE at all; the grid is generated and only the replay runs |
| `fixed_step` | method is `RK4` or `Euler` | in-house, steps on the output grid (`integrate_fixed_step`) |
| `fixed_step+hybrid` | method is `RK4` or `Euler` and at least one sampled block | the same steps on the output grid plus every sample instant (section 3); no event location. `zero_crossing.n_sample_hits` counts the instants |
| `scipy` | adaptive method, no events | one `solve_ivp` call, no `events=` argument |
| `scipy+events` | adaptive method and at least one event, detection on | segmented solve (`zero_crossing.solve_with_events`) |
| `scipy+hybrid` | adaptive method and at least one sampled block or `TransportDelay` | the same segmented solve, split at every sample instant (section 3) and every `k * tau` of each delay (section 6.2); events too when detection is on. `zero_crossing.n_sample_hits` counts the sample instants only, t0 included |

### 6.2 What compiles

The allowlist is `SystemCompiler.COMPILABLE_BLOCKS`, plus
`ZERO_CROSSING_ONLY_BLOCKS` (`Hysteresis`) when detection is on. The per-family
implementations are the `@kernel`-decorated builders in
`src/diablos/core/engine/compiler_kernels/`. [`FAST_SOLVER.md`](FAST_SOLVER.md) lists the
supported blocks by family.

Deliberate exclusions, each with a reason in the code:

| Block | Why it is not compiled |
| --- | --- |
| `Noise`, `PacketLoss`, `NetworkChannel`, `RandomSource` without a resolved clock | Only the interpreter defines an update per solver step. Set a positive `sample_time` for hybrid simulation. |
| `Impulse`, and `Step` with `type == "impulse"` | modelled as a `dt * 1e-3`-wide rectangle, which an adaptive step can jump clean over — the response would silently vanish. |
| `StateVariable` | performs a discrete update inside the RHS, keyed on a monotonic-time assumption `solve_ivp` violates (repeated, rejected and out-of-order probe times). |
| `Hysteresis` **with detection off** | its latch is path-dependent, so it can only be part of an RHS if the mode is frozen inside each segment and flipped at a located instant. |
| `Integrator` with `reset` set, **with detection off**, or under `Euler` / `RK4` | the reset is applied at a located edge, and these settings do not locate it. |
| `RateTransition` in `Average` or `Linear` mode; `FirstOrderHold` or `RateTransition` with a `sampling_time` as well; and any rated block outside `ZeroOrderHold` / `FirstOrderHold` / `RateTransition` / `DiscreteTranFn` / `DiscreteStateSpace` / `TranFn` / `StateSpace` / `PID` / `Integrator` / `Derivative` and the four clocked stochastic blocks | no held output to compile; section 3. |
| `TransportDelay` with `delay_time <= 0`, or under `Euler` / `RK4` | a zero delay would read its own unrecorded input; the fixed-step settings keep the interpreter, whose buffer is already a fixed-step scheme. |
| `VariableTransportDelay` with detection off, or under `Euler` / `RK4` | the jumps of its input come out at located instants. |
| `VariableTransportDelay` whose delay falls below one time step | the segments below would become shorter than the output step. This shows only during the run, which then restarts on the interpreter. |
| anything with no `@kernel` builder | including user blocks. A user block with a kernel compiles; its ODE states come from `BaseBlock.continuous_states()` ([`BLOCK_API.md`](BLOCK_API.md), section 7). |
| a user block that declares continuous states and has a discrete sample time | its states are not an ODE; only the interpreter steps `execute()` at the block's rate. |

**Rated `PID` and `Derivative`.** On the compiled path each runs its own
`execute()` at `t_k` on the inputs at `t_k` (with `dtime = Ts`) and holds the
result from `t_k`; the interpreter gives the same values, except that it
currently reports 0 for any PID at `t = 0` (logged in `tasks/todo.md`).
`tests/regression/test_hybrid_rated_blocks.py` pins both against the
interpreter and against an exact sampled oracle.

**`TransportDelay`** compiles by the method of steps
(`src/diablos/core/engine/compiled_delays.py`). The diagram becomes a delay differential
equation, and the RHS at `t` reads the delay's input at `t - tau`, so every
`k * tau` is a breakpoint of the segmented solve: no segment is longer than
the shortest delay, `t - tau` always falls into a finished segment, and each
discontinuity a delay carries forward from `t0` lands on a segment boundary.
A jump or a corner in a delayed input at any other time (a Step edge, a sample
instant, the start of another delay) becomes a breakpoint too, at the time it
leaves the delay. The solver finds it by comparing the recorded input on both
sides of each segment boundary. Jumps in the second derivative are not
compared, which leaves an error of about 1e-7 at `dt = 0.05`.
After each segment, before the updates at its end, the diagram is evaluated on
the solver's dense output (accepted steps only, nodes at most `dt / 3` apart)
and the delayed inputs are stored as a cubic spline; the delay block is a
source that reads it. Before `t0 + tau` the block reports `initial_value`, and
from `t0 + tau` on the delayed input, on both solvers. On a boundary the read is
right-continuous, except at the end of the running segment, where it takes the
value before the jump, so its RHS has no jump inside the step. The interpreter's buffer
interpolates linearly between fixed steps, which is first order: on
`x' = -x(t - 1)` it is 6e-3 off at `dt = 0.01`, the compiled path 1e-9
(`tests/regression/test_compiled_transport_delay.py`).

**`VariableTransportDelay`** reads `t - tau(t)` with `tau` from a signal, so its
breakpoints are not known in advance. Each segment gets an end estimated from
the current delay and its trend, and is repeated with an earlier end if a read
passes the recorded history. The jumps of the input split the history into
pieces; the block reads one piece at a time, and an event locates the instant at
which `t - tau(t)` reaches the next one. This needs zero-crossing detection; a
delay that jumps moves to its new piece at that instant
(`tests/regression/test_solver_agreement.py`).

**Edges of sources.** The instants at which a `Step`, a pulse train, a `Ramp`, a
square, triangle or sawtooth wave and a `PRBS` change are known. The segmented
solve ends one segment just before such an instant and starts the next one
behind it. A step of the solver across the edge would already move the states a
little before it, which gave false events in blocks behind a filter at rest.

### 6.3 Why a run fell back, and where to see it

`check_compilability` records the first blocking block on
`SystemCompiler.last_incompatibility`, formatted
`"<block name> (<block_fn>): <reason>"` and reachable as
`SimulationEngine.get_compile_fallback_reason()`. A block inside a Subsystem is
named by its path, e.g. `Subsystem4/discretetranfn2`. Three places surface it:

* **Property panel** — with nothing selected, the inspector's *Solver* section
  shows an `interpreter_because` row carrying that string
  (`src/diablos/gui/widgets/property_editor.py::_last_run_rows`). The row is absent
  when the diagram compiles and the compiled run succeeds.
* **Status bar** — `"Simulation finished [Standard (Interpreter)]"` tells you
  *that* it fell back. The one-line diagnostics summary is appended after a
  compiled run, and after an interpreter run that replaced a failed one, where
  it gives the failure (`DSim.last_solver_diagnostics_summary`).
* **Log** — a `DEBUG` line per rejected block, and `INFO`
  `"System not fully compilable. Using Interpreter Mode."`.

Failures *inside* the compiled run (as opposed to a refusal to compile) are
recorded in the diagnostics `failure_stage` field: `"initialize"`,
`"compilability"`, `"solve"` or `"exception"`. The engine is then initialized
again, because the replay may already have overwritten the Scope histories, and
the interpreter runs the diagram from t = 0 (`DSim._restart_on_interpreter`).
The run succeeds or fails by the interpreter's result. The compiled error is
logged as a warning and returned by `get_compile_fallback_reason()`.

### 6.4 Run diagnostics

Every compiled run stores a dict on `engine.last_solver_diagnostics`
(`src/diablos/core/engine/solver_diagnostics.py::build_diagnostics`) with, among others:
`success`, `failure_stage`, `backend`, `method_requested`, `method_used`,
`fallback_reason`, `rtol`, `atol`, `dt`, `n_states`, `n_blocks`, `n_lines`,
`n_time_points`, `nfev` / `njev` / `nlu`, the compile-cache counters, the four
wall-time fields, `output_range`, the `zero_crossing` summary, and
`stiffness` / `stiffness_suspected` (section 8).
`format_diagnostics_for_log()` renders the one-line version.

---

## 7. Zero-crossing events

Full treatment in [`FAST_SOLVER.md`](FAST_SOLVER.md#zero-crossing-detection);
the semantics in brief:

* **Scope.** Compiled path only — the interpreter is fixed-step and has no event
  machinery. On by default; the setting lives in Simulation settings and in the
  file's `sim_data.zero_crossing`.
* **What is detected.** Each discontinuous block declares its switching surfaces
  next to its kernel through the `@events(...)` registry, as `EventSpec`s with a
  `func(t, y, signals) -> float`, a `direction` (+1 rising, −1 falling, 0
  either), an optional `on_event` discrete update (a relay latch flip), an
  optional `on_start` seeding, an optional `on_jump` update, and a `monotonic`
  flag. The table of contributing blocks is in `FAST_SOLVER.md`.
* **How.** Every event is registered *terminal*; integration proceeds in
  segments, each ending at the earliest located root. Every event at that
  instant gets its update applied, then integration restarts a nudge
  (`1e-11` of the span) past the root, with the state advanced across that gap
  by one explicit Euler step of the post-event dynamics
  (`src/diablos/core/engine/zero_crossing.py::solve_with_events`). *Both* coordinates have to
  move: nudging only `t` is enough for a guard written on time (a `Step` edge,
  `t - delay`) but leaves a guard written on the state — `Saturation`'s
  `u - max`, with `u` an integrator output — exactly zero at the new segment
  start, where scipy counts it as an active event and re-locates the same root.
  The returned `(t, y)` is exactly the array a single `solve_ivp` call would
  have produced.
* **Signals that rest on a corner.** A clip limit or a zero that a signal
  reaches and stays on exactly (a `Constant 0.5` into a limit of 0.5, a Step
  from 0 into an `Abs`) counts as one side of the corner, so it does not fire
  the same event again after each restart.
* **Jumps.** A `Step` edge, a relay flip or a sample instant can carry another
  relay's input over its threshold without a crossing. After each located event
  and each sample instant the relays that did not fire are compared with their
  present inputs (`settle_latches`, through the `on_jump` hooks), repeatedly
  when relays feed each other. A relay whose own switch moves its input back
  over the other threshold, with no state in between, has no consistent mode.
  The run keeps the last mode tried, logs a warning that names the block, and
  marks the event summary with "contradictory relay".
* **Step cap.** `solve_ivp` only compares event signs at accepted step ends, so
  a state-dependent guard can cross and return inside one large step. Whenever
  any registered event is non-monotonic the step is capped at the output `dt`.
  Pure time events (`Step`, `Ramp`) are `monotonic` and skip the cap.
* **Chattering guard.** Two bounds: 20 consecutive events closer than `1e-9` of
  the span, or 10 000 events in a run (`DEFAULT_MAX_EVENTS`, overridable via
  `engine.zero_crossing_max_events`). Tripping either logs a warning naming the
  block and finishes the run with a **fixed step** (RK4 on the output grid),
  not with events merely switched off — an adaptive solver turned loose on a
  chattering system never terminates. Latching blocks are unfrozen at the same
  moment. The event summary in the diagnostics carries `guard_tripped` and
  `guard_reason`.
* **State resets.** An `Integrator` with `reset` set jumps its state at a located
  edge of its reset input ([`FAST_SOLVER.md`](FAST_SOLVER.md#state-resets)). A
  reset that cannot be applied, or resets that accumulate at a finite time, stop
  the run with an error. The run does not continue without events, and the
  interpreter does not take over, because either would produce a trace without
  the resets or with resets at the wrong times. On the interpreter the edge is
  the change of the trigger since the previous step, and the step that sees it
  sets the state for the next step without integrating.
* **Latched outputs in the replay.** The solve records every latch's mode at
  `t0` and after each located event (`EventSolveResult.mode_history`); the
  post-solve replay drives the holders from that record
  (`zero_crossing.ModeHistoryReplayer`) and runs `Hysteresis` through its
  kernel, so a Scope wired to a relay switches exactly where the solve did.
  Re-deriving the mode from grid samples cannot work: in a thermostat loop
  the error touches a threshold only at the located instant, between samples.
  After a guard trip, and under a fixed-step solver, the latches free-run in
  the replay too, restarting from the recorded mode at each sample instant.
* **Per-block opt-out.** Any contributing block has a `zero_crossing` parameter
  (`"auto"` / `"off"`); `"off"` drops that block's events while the rest of the
  diagram keeps theirs (`SystemCompiler._collect_event_specs`).
* **Headless.** `python diablos_modern.py run diagram.diablos --no-zero-crossing`
  turns detection off for one run; without the flag the file's own setting is
  used (`src/diablos/core/cli.py`).

Turning detection off also removes `Hysteresis`, and an `Integrator` with a
reset, from the compilable set, so a diagram containing one falls back to the
interpreter.

---

## 8. Choosing a solver

The setting is *Simulation settings → Solver Method*
(`src/diablos/gui/widgets/simulation_dialogs.py::SimulationDialog`), stored as `sim_data.solver_method`.

| Method | Kind | Use it when |
| --- | --- | --- |
| `RK45` | explicit adaptive, order 5(4) | the default. Smooth, non-stiff dynamics. |
| `RK23` | explicit adaptive, order 3(2) | loose tolerances, cheap right-hand sides. |
| `DOP853` | explicit adaptive, order 8 | very tight tolerances on smooth problems. |
| `Radau` | implicit (Runge-Kutta) | stiff problems; good on the stiff *and* highly oscillatory ones. |
| `BDF` | implicit (multistep) | stiff problems with smooth solutions; cheapest per step of the implicit three. |
| `LSODA` | switches Adams ↔ BDF | you are not sure. It detects stiffness itself and swaps formulas. |
| `auto` | resolves to `LSODA` | you want that decision made for you. |
| `RK4` | fixed step, 4 stages | you need every sample on the `dt` grid with no adaptivity. |
| `Euler` | fixed step, 1 stage | comparison against a hand-written Euler model; teaching. |

`auto` is a DiaBloS-level setting, not a scipy method: it is resolved once, at
the top of each run, by `compiled_runner.resolve_solver_method()`, and both the
requested and resolved names are recorded (`method_requested` / `method_used`).
The default stays `RK45` so no existing diagram's numbers move.

**Tolerances.** `rtol` (default `1e-9`) and `atol` (default `1e-12`) are passed
straight to `solve_ivp` and apply to the adaptive methods only; the fixed-step
schemes ignore them. These defaults are tight — deliberately, since the compiled
path is the reference — but they cost steps: loosening to `1e-6` / `1e-9` is
usually free accuracy-wise on a well-conditioned model and noticeably faster.

**Symptoms and what to change:**

* Trace is fine but the run is slow → try `LSODA`, or loosen `rtol`.
* Trace is jagged at a switch → check that zero-crossing detection is on.
* Trace changes when you change `dt` → you are on the interpreter, or a block
  with `requires_sample_time` has no rate (look for the warning in the log).
* Solver reports failure or the trace blows up → the system is probably stiff;
  see below.

### 8.1 The stiffness indicator

After a compiled run with an **explicit** method (`RK45`, `RK23`, `DOP853`),
`src/diablos/core/engine/solver_diagnostics.py::estimate_stiffness` decides whether an
implicit solver would have been the better tool. It measures two things, and
both gates must fire:

* **`work_ratio`** — estimated internal solver steps per *output* sample,
  `nfev / (stages * n_output_intervals)` with `stages` of 6 / 3 / 12 for
  RK45 / RK23 / DOP853. High means the solver stepped far finer than the output
  grid you asked for: the *cost* symptom. Threshold `STIFFNESS_WORK_RATIO = 4`.
* **`stiffness_index`** — `max|Re λ| · dt`, from a forward-difference Jacobian
  of the compiled right-hand side sampled at up to 5 points of the returned
  trajectory. High means the fastest *decaying* mode has a time constant far
  below one output step: the regime where an explicit method's step is bounded
  by its stability region rather than by accuracy, which is exactly what an
  implicit method fixes. Threshold `STIFFNESS_INDEX = 20`.

Neither alone is enough. A benign second-order oscillator written out every
0.5 s trips `work_ratio` (≈ 14 in the repo's test case) while its
`stiffness_index` is 0.3 — an implicit solver would buy nothing there. A fast
mode that has already died out trips nothing, because the solver has long since
stretched its step back out. Conversely the *real part* is what counts: a purely
imaginary spectrum (a fast oscillation) is not stiffness, and the index is 0
for it.

The classic max/min eigenvalue **ratio** is also recorded as `eig_ratio`, for
information, but it is not a gate: the textbook scalar stiff problem
`dy/dt = -10⁴(y - u(t))` has exactly one eigenvalue and a ratio of 1.

Costs are kept negligible. The Jacobian is only probed once `work_ratio` has
already cleared its gate. Up to `STIFFNESS_MAX_STATES = 64` states it is formed
densely (`n + 1` right-hand-side evaluations per sample point); above that (a
PDE has hundreds to thousands of states) it is never formed: ARPACK finds the
largest-magnitude eigenvalues from finite-difference Jacobian-vector products,
about `STIFFNESS_SPARSE_MAX_EVALS = 400` evaluations at most per sample point
(a 500-state heat equation takes ~260), stopping at the first point that
flags. That path reports no `eig_ratio`, and if the largest modes are
oscillations it underestimates, so it errs toward not flagging. Anything that raises
degrades to the work-ratio-only result rather than failing the run. Implicit and
fixed-step methods are not probed at all — there is nothing to suggest to
someone already using one — so `stiffness` is `None` there.

Measured on the repo's own test diagram (`tests/unit/test_solver_semantics.py`),
a Van der Pol oscillator with `mu = 1000` over `[0, 1]` at `dt = 0.05`:

| Method | `nfev` | `work_ratio` | `stiffness_index` | flagged |
| --- | --- | --- | --- | --- |
| RK45 | 6428 | 53.6 | 150 | **yes** |
| Radau | 270 | — | — | not probed |
| LSODA | 131 | — | — | not probed |

— i.e. the suggestion is worth a 25–50× reduction in right-hand-side
evaluations. The same diagram with `mu = 100` is *not* flagged
(`stiffness_index` 15.0, below the gate), and there Radau only halves the work:
the heuristic stays quiet on the marginal cases by design.

When it fires, three things happen:

* `logger.warning` with the full diagnosis (`format_stiffness_for_log`);
* `stiffness_suspected: True` plus the numbers in the diagnostics dict;
* a **non-modal** status-bar line at the end of the run —
  *"This diagram looks stiff — RK45 took 54 solver steps per output sample. Try
  the LSODA solver in Simulation settings."*
  (`src/diablos/gui/controllers/simulation_controller.py::_report_stiffness`, emitted
  on the same `status_changed` channel the run already reports through), and two
  rows in the property panel's *Solver* section (`stiffness`,
  `stiffness_detail`).

Nothing is changed automatically. Switching solver changes the numbers, and that
is the user's call.

---

## 9. What is saved

`FileService.serialize()` writes `sim_data` (`src/diablos/core/services/file_service.py`):

| Key | Meaning |
| --- | --- |
| `sim_time` | run duration in seconds |
| `sim_dt` | base solver step / output step |
| `sim_trange` | scope plot window in samples (`plot_trange` in memory) |
| `solver_method` | `RK45` … `Euler`, or `auto` |
| `rtol`, `atol` | adaptive-solver tolerances |
| `zero_crossing` | compiled-path event detection on/off |
| `wind_width`, `wind_height`, `fps` | window metadata, not solver settings |

`apply_loaded_data()` reads them back with the same defaults a fresh diagram has
(`RK45` / `1e-9` / `1e-12` / detection on), so a file written before a setting
existed loads as if the user had never touched it. `DSim.deserialize()` copies
them onto the facade, and `run_tuning_simulation` / `execution_init` push them
into the engine via `update_sim_params()`.

Solver-relevant settings that live **per block**, in `params`, and are saved with
the block: `sampling_time` / `sample_time` (section 3), the `Integrator`'s
`method` (section 5.1) and `reset` / `reset_to` (section 7), `zero_crossing`
(`"auto"` / `"off"`, section 7), and `init_conds`. An `Integrator` from a file
without `reset` has no reset and one input port.

**Headless runs honour all of it.** `src/diablos/core/cli.py::run_diagram` pushes the file's
`solver_method`, `rtol`, `atol` and `zero_crossing` onto the DSim before running;
`--method`, `--rtol`, `--atol` and `--no-zero-crossing` override individually,
and `--solver compiled|interpreter` picks the engine. (Before this, the CLI read
only `sim_time`/`sim_dt` from the file and silently integrated everything with
the built-in defaults.)

---

## 10. Known limitations

* **`RateLimiter` is an approximation when compiled.** The kernel is a stiff
  first-order chase `dy = clip((u − y)·K, falling, rising)` with `K = 1000`, not
  an exact per-step slew clamp (`src/diablos/core/engine/compiler_kernels/state.py`). It also
  deliberately contributes **no** zero-crossing events: while slew-limited the
  chase pins its error right at the clip bound, so a guard on it grazes zero
  repeatedly and trips the chattering guard within milliseconds. Turn the fast
  solver off for exact rate-limiter parity.
* **Per-block `Integrator` methods are ignored by the compiled path.** One state
  vector cannot be integrated with Euler in one block and RK4 in another; the
  run uses the method from Simulation settings and logs a warning naming every
  block whose setting it discarded.
* **State resets are late on the interpreter.** Each reset has an error of up to
  one step, and these add up: in `examples/bouncing_ball.diablos` the fourth
  impact is 0.19 s late at `dt = 0.01` and 0.025 s late at `dt = 0.00125`. When
  the time between edges is shorter than a step the interpreter misses them.
* **No linear model or exported script for a state reset.** Linearization, trim,
  transfer-function extraction and the Python export raise an error that names
  the `Integrator`.
* **`ceil` / `floor` in `MathFunction` contribute no events** — an unbounded
  event train at every integer.
* **Compiled and interpreted transients differ** for state-heavy diagrams (the
  feedback-delay difference of section 4.2). Steady states agree; do not assert
  tight trajectory equality across the two.
* **The stiffness heuristic is a heuristic.** It cannot see stiffness that has
  not cost anything yet, and it says nothing on implicit or fixed-step runs.
  Above 64 states it only sees the largest-magnitude modes, so stiffness
  hidden behind faster oscillations goes unflagged.
* **Sampled linearization** requires a single clock. The continuous ODE
  Jacobian alone would freeze the controller. With `sampled=True` the
  [linearizer](user-guide/analysis.md#linearization) differentiates a
  complete transition with controller memory and plant states. It refuses
  transport delays. The continuous model replaces each delay with a Padé
  approximation (`src/diablos/core/analysis/pade.py`), order 4 by default.
* **One segment per `tau`.** A compiled `TransportDelay` splits the solve at
  every `k * tau`, so a 1 ms delay over 10 s is 10^4 `solve_ivp` calls. Jumps
  that circulate in a loop with several delays multiply; after 20 000 of them the
  solver logs a warning and stops adding breakpoints for later ones. A
  zero-crossing guard trip in a diagram with delays ends the compiled run (the
  fixed-step tail records no delay history) and the interpreter takes over.
* **One `solve_ivp` call per sample interval.** A fast rate over a long span
  (`Ts = 1 ms` for 10 s is 10^4 segments) pays the call overhead each time, and
  implicit methods rebuild their Jacobian at every instant.
* **Algebraic loops cost one nonlinear solve per RHS evaluation** on the
  compiled path (and in an exported script). Loops through discrete-rate
  blocks are rejected on both paths.
* **`src/diablos/blocks/external.py` is a stub** and returns an error dict on both paths.

---

## 11. File map

| Concern | File |
| --- | --- |
| Engine, init loops, sample-time propagation, diagnostics wrappers | `src/diablos/core/engine/simulation_engine.py` |
| Compiled run: solve, replay, `auto` resolution, stiffness call | `src/diablos/core/engine/compiled_runner.py` |
| Diagram → ODE, allowlist, three-group order, event collection | `src/diablos/core/engine/system_compiler.py` |
| Per-block compiled kernels and their event declarations | `src/diablos/core/engine/compiler_kernels/` |
| Event solve, restart, chattering guard | `src/diablos/core/engine/zero_crossing.py` |
| Compiled transport delays (method of steps) | `src/diablos/core/engine/compiled_delays.py` |
| Diagnostics dict, log line, stiffness heuristic | `src/diablos/core/engine/solver_diagnostics.py` |
| Memory-block taxonomy | `src/diablos/core/engine/memory_blocks.py` |
| Subsystem flattening | `src/diablos/core/engine/flattener.py` |
| Interpreter loop | `src/diablos/core/lib.py` (`_interpreter_step`) |
| Sample-time state, held outputs, per-block step | `src/diablos/core/simulation/block.py` |
| Solver settings dialog | `src/diablos/gui/widgets/simulation_dialogs.py` |
| `.diablos` read/write | `src/diablos/core/services/file_service.py` |
| Headless runs and export | `src/diablos/core/cli.py` |
| Solver rows, fallback reason, stiffness rows | `src/diablos/gui/widgets/property_editor.py` |
| End-of-run status messages | `src/diablos/gui/controllers/simulation_controller.py` |
