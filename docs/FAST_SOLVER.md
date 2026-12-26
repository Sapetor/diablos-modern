# Fast Solver (Compiled Mode)

> This document covers the compiled path itself. For the surrounding execution
> semantics — continuous vs discrete vs hybrid blocks, sample times and
> multirate, execution order and algebraic loops, what the interpreter does
> instead, how to choose a solver and what the stiffness warning means, and what
> a `.diablos` file stores — see [SOLVER_SEMANTICS.md](SOLVER_SEMANTICS.md).

## Overview
The **Fast Solver** is a high-performance execution engine introduced in DiaBloS Modern. It compiles valid portions of a block diagram into a flat system of differential equations and solves them using extensive numerical libraries (`scipy.integrate`).

This approach typically yields **10x-100x speedups** compared to the standard Interpreted Mode, especially for stiff systems or long simulations.

## How it Works
1.  **Analysis**: The `SystemCompiler` analyzes the diagram connectivity and block types.
2.  **Compilation**:
    *   **State Mapping**: `Integrator`, `TransferFcn`, and `StateSpace` blocks are assigned slots in a global state vector $\mathbf{y}$.
    *   **Function Generation**: The system is flattened into a derivative function $\frac{d\mathbf{y}}{dt} = f(t, \mathbf{y})$.
    *   **Matrix Construction**: Linear Time-Invariant (LTI) subsystems are converted to State-Space ($A, B, C, D$) matrices for efficient computation.
3.  **Solving**: `scipy.integrate.solve_ivp` (default: RK45) integrates the system over the simulation time. Which method to pick, what the tolerances cost, and the automatic stiffness warning are covered in [SOLVER_SEMANTICS.md](SOLVER_SEMANTICS.md#8-choosing-a-solver).
4.  **Replay**: The solver's output ($\mathbf{y}$ over time) is "replayed" through the topological graph to reconstruct intermediate signals for `Scope` blocks.

## Supported Blocks
The compiler supports these block families under the conditions described below.
When a block needs the interpreter, the simulation reports the reason.

### Linear Dynamics
*   **Integrator**: Core state element. Its per-block `method` is an interpreter-only setting: the compiled path integrates the assembled system with the solver method from Simulation settings, and logs a warning when it discards a non-default per-block method.
*   **TransferFcn**: Automatically converted to State-Space. Supports identifying inputs.
*   **StateSpace**: Executed using vector-matrix multiplication.

### Math & Logic
*   **Gain**: Scalar multiplication.
*   **Sum**: Multi-input addition/subtraction.
*   **Product** (`SgProd`): Element-wise multiplication.
*   **Abs**: Absolute value.
*   **Saturation**: Min/Max clipping.
*   **Deadband**: Zero output in dead zone.
*   **MathFunction**: Standard math functions (sin, cos, exp, log, sqrt, etc.).

### Control
*   **PID**: Proportional-Integral-Derivative controller (compiled to 2 states + feedthrough).
*   **RateLimiter**: Limits the rate of change of the signal (compiled as dynamic state).
*   **Hysteresis**: Relay with upper/lower thresholds. Compiled only with
    zero-crossing detection on (see below); otherwise the diagram falls back to
    the interpreter.
*   **ZeroOrderHold**, **DiscreteTranFn**, **DiscreteStateSpace**: sampled-data
    blocks with a resolved rate, on the `scipy+hybrid` backend (see
    Sampled-Data Blocks below).
*   **FirstOrderHold**, **RateTransition** (modes ZOH, Sample and Filter): the
    same, at the rate of their own sample-time parameter.
*   **TransportDelay**: `y(t) = u(t - tau)` by the method of steps, on the
    `scipy+hybrid` backend (see Transport Delays below).
*   **VariableTransportDelay**: the same with a delay that is a signal, as long
    as it stays above one time step.

### Sources
*   **Step**: Delayed step input.
*   **Ramp**: Linear growth with delay ($slope \times (t-delay)$).
*   **Sine**: Sine wave with amplitude, frequency, phase, bias.
*   **WaveGenerator**: Multi-waveform source (Sine, Square, Triangle, Sawtooth).
*   **Constant**: Static value.
*   **Exponential**: Exponential source ($a \times e^{bx}$).
*   **Noise** and **RandomSource** draw at a positive `sample_time` and
    hold each value between ticks. Unclocked sources use the interpreter.
*   **From**: Tag receiver (compile-time resolution).

### Signal Routing
*   **Mux / Demux**
*   **Switch**: Routes signals based on control threshold or index.
*   **Selector**: Extracts specific elements from vector signals.
*   **Subsystems**: Recursive grouping supported. The compiler flattens subsystems into their primitive components.


### Sinks
*   **Scope**: Records data for the Waveform Inspector.
*   **Terminator**: Sink for unused signals.
*   **Display**: Sink.
*   **To**: Tag sender.

## Zero-Crossing Detection

A discontinuous block makes the assembled right-hand side *piecewise*, and an
adaptive Runge-Kutta step cannot represent a kink or a jump inside itself. Left
alone, `solve_ivp` either smears the switch across whatever step straddled it or
burns a pile of rejected steps shrinking onto it -- and either way the switching
instant is only located to step accuracy, so the answer moves when you change
the step size.

Zero-crossing detection gives the solver the switching surfaces instead. It is
**on by default** (Simulation settings -> *Detect zero crossings*), stored in the
`.diablos` `sim_data` alongside `solver_method`/`rtol`/`atol`, and it applies to
the compiled path only -- the interpreter is fixed-step and has no event
machinery.

### Which blocks contribute events

| Block | Event function(s) |
| --- | --- |
| `Saturation` | `u - min`, `u - max` (each finite limit only) |
| `Deadband` | `u - start`, `u - end` |
| `Switch` | `ctrl - threshold`, or each half-integer port boundary in index mode |
| `Hysteresis` | the *active* threshold: `u - upper` while low, `u - lower` while high |
| `Abs` | `u` (the corner at zero) |
| `MathFunction` | `u`, for `sign` and `abs` only |
| `Step` | `t - delay` (`up`/`down` shapes), monotonic; every half period of a `pulse` |
| `Ramp` | `t - delay` (the start kink), monotonic |
| `WaveGenerator` | the periodic edge of `Square`/`Sawtooth`, the kink of `Triangle` |
| `PRBS` | bit boundaries (`t` a multiple of `bit_time`) |
| `Integrator` with `reset` set | the reset input (see [State resets](#state-resets)) |

`Hysteresis` is compilable *only* while detection is on: its latch is
path-dependent, so it can be part of an ODE right-hand side only if the mode is
frozen for the length of each segment and flipped exclusively at a located
switching instant. With detection off the diagram falls back to the interpreter.
An `Integrator` with a reset is compilable only while detection is on, for the
same reason: its state jumps at the located instant and nowhere else.

Not covered: `RateLimiter` (its compiled form is a stiff first-order chase, and
a guard on that chase grazes its own clip boundary repeatedly rather than
crossing it cleanly), and `ceil`/`floor` in `MathFunction` (an unbounded event
train at every integer).

Each of these blocks carries a `zero_crossing` parameter (`auto` / `off`) to
drop just its own events while the rest of the diagram keeps theirs.

### Adding events to a new block

Declare them next to the kernel that implements the discontinuity, in
`src/diablos/core/engine/compiler_kernels/`:

```python
@events("MyBlock")
def events_myblock(ctx):
    src = ctx.input_sources[0]

    def g(t, y, signals):
        return signal_scalar(signals, src) - threshold

    return [EventSpec(block=ctx.b_name, label="threshold", func=g)]
```

`SystemCompiler.compile_system` collects every registered builder's specs onto
the compiled RHS; the runner never learns about individual block types. An
`EventSpec` may also carry `on_event` (a discrete update applied at the root --
this is how the relay latch flips), `on_start` (reconcile a mode with the
initial condition), `on_jump` (derive the mode again wherever a signal has
jumped, see [Relays at a jump](#relays-at-a-jump)), `direction`, `monotonic`, and
`state_reset` (the update writes the ODE state, see [State resets](#state-resets)).
A block that holds a latch needs `on_jump`, because a jump over its threshold
has no root to locate.

### The restart algorithm

Integration proceeds in segments. Every event is registered as *terminal*, so a
segment ends at the first located root:

1. Solve from the segment start to the end of the simulation, with `t_eval` set
   to the remaining output grid points and all events terminal.
2. If no event fired, the run is done -- the segment produced every remaining
   grid sample.
3. Otherwise take the earliest root, and apply the discrete update of *every*
   event at that instant (simultaneous crossings all get their update, not just
   the one scipy reported last).
4. Restart from the root plus a nudge of `1e-11` of the span, carrying the state
   across unchanged. The nudge is not optional: at the root `g == 0`, and
   scipy's `find_active_events` counts a zero as active, so a restart exactly at
   the root would re-detect the same crossing forever.
5. Write each segment's samples into the caller's grid. The returned `(t, y)`
   is exactly the array a single `solve_ivp` call would have returned, so
   replay, scope capture, `dense_output`, CSV/NPZ export and plotting see no
   difference.

`solve_ivp` compares event signs only at accepted step ends, so a *state*-
dependent guard can cross zero and come back inside one large step and be missed
entirely (a constant right-hand side happily takes one step across the whole
run). The step is therefore capped at the output `dt` whenever any registered
event is non-monotonic. Pure time events (`Step`, `Ramp`) are marked monotonic
and skip the cap, which keeps it away from the many diagrams whose only
discontinuity is a step.

### Relays at a jump

The root finder sees a relay's input cross a threshold only inside a segment. An
input that jumps between two segments (an Integrator is reset, a
`ZeroOrderHold` takes a sample, another relay switches) can pass a threshold
without a root. After every event and sample the solver therefore compares each
`Hysteresis` input with both thresholds and sets the mode as the interpreter
does: high at or above `upper`, low at or below `lower`, unchanged between them.
At a state reset this happens twice, with the value before the reset and with
the value after it. A sawtooth that is reset exactly when it reaches `upper`
switches the relay to high, and then to low if the reset value is at or below
`lower`. An output point at the instant of a reset shows the relay before it.

A relay that feeds its own input without a state in between has no consistent
mode when each switch moves the input past the other threshold. The solver logs
a warning that names the block and keeps the last mode it tried.

### The chattering guard

A relay in sliding mode switches infinitely often in finite time; each restart
then lands on the previous one and the run never reaches `t_end`. Two bounds
stop that:

* **Minimum separation** -- events closer together than `1e-9` of the span, 20
  times in a row, are chattering.
* **Event cap** -- 10000 located events per run.

Tripping either logs a warning naming the block, and the remainder of the run is
integrated with a **fixed step** (RK4 on the output grid) rather than with
events switched off. That distinction matters: an adaptive solver turned loose
on a chattering system does not finish either, because its error control keeps
shrinking the step toward machine precision. The fixed-step tail always
terminates and matches what the interpreter would have produced.

Blocks holding a discrete mode (`Hysteresis`) are unfrozen at the same moment,
so they resume updating from the right-hand side instead of waiting for events
that will no longer arrive.

A diagram with a state reset does not get the fixed-step tail. The run stops
with an error instead, as described next.

### State resets

An `Integrator` with `reset` set to `rising`, `falling` or `either` has a scalar
`reset` input. At an edge of that input its state jumps to `init_conds`, or to
the `x0` input when `reset_to` is `input`. `examples/bouncing_ball.diablos` uses
two of them.

* **Edge.** The trigger has two levels: positive, and zero or negative.
  `rising` is the change to positive, `falling` the change to zero or negative.
  The value at the start of the run is not an edge.
* **Value.** `x0` is read just before the reset. Integrators that reset at the
  same instant all read the values from before it.
* **Where edges are looked for.** The root finder locates an edge inside a
  segment. The trigger can also jump between two segments: at a `Step`, at a
  sample instant, or because another Integrator was reset. The solver compares
  the trigger before and after each of these instants and applies the reset
  there. scipy reports one root per segment, so a second trigger with the same
  root is found by the same comparison.
* **Output and samples.** A grid point or a sample instant that coincides with a
  reset takes the value before it, as on the interpreter: a `ZeroOrderHold` at
  the end of an integrate-and-dump period holds the full integral. Two instants
  coincide when they are less than 1e-9 of the run length apart. The sampled
  blocks update first, so a reset at the same instant uses their new outputs.
* **Accumulation.** The impacts of a bouncing ball get closer together and
  accumulate at a finite time. The solver cannot integrate past that time. This
  is only checked for a trigger that depends on the Integrator it resets. The
  run stops with `state resets of <block> accumulate near t=...`, no trace is
  kept, and the interpreter does not run instead. End the simulation before that
  time, or change the model. Resets that set each other off more than 20 times
  at one instant, a reset whose value has the wrong size, and a run that reaches
  the event cap are also errors.
* **Missed contact.** A ball that starts at rest exactly on the floor, or that
  hits it with a restitution of zero, leaves no further falling edge and falls
  through. The reset acts at an edge and does not hold the state afterwards.
* **Fallbacks.** The interpreter runs the diagram when detection is off, when
  the block's own `zero_crossing` is `off`, and under the fixed-step `Euler` and
  `RK4` settings. It sees an edge at the next time step, so each reset is late by
  up to one step.

### Cost

Registering no events costs nothing: the `events=` argument is skipped entirely
and the solver is called exactly as before. Measured on this repo's examples
(median of 7 runs), diagrams with no discontinuity are unchanged within noise
(`c03_bode_frequency_response` 3.3 ms, `c11_opinion_dynamics` 8.0 ms both ways),
while a single located step edge costs one extra restart:
`c05_mass_spring_state_space` 10.0 -> 11.4 ms and `c01_tank_feedback` 7.7 ->
9.0 ms.

## Sampled-Data Blocks

`ZeroOrderHold`, `DiscreteTranFn` and `DiscreteStateSpace` compile on the
`scipy+hybrid` backend: the solver integrates adaptively between sample
instants and stops exactly at each one, where the due blocks run their own
`execute()` in dataflow order (a ZOH before the discrete controller it feeds)
and the next segment restarts at the same time and state. Between instants
their outputs are held. The samples match the interpreter's; the continuous
plant in between gets the adaptive solver's accuracy instead of the
interpreter's fixed step. Details: [SOLVER_SEMANTICS.md, section 3](SOLVER_SEMANTICS.md#3-sample-times-and-multirate).

The same scheduler supports `Noise`, `RandomSource`, `PacketLoss` and
`NetworkChannel` with a positive resolved period. See the
[Monte Carlo example](user-guide/analysis.md#reproducibility-from-one-number).

## Transport Delays

`TransportDelay` makes the diagram a delay differential equation. The solver
stops at every `k * tau`, so inside each segment the delayed input comes from
a part of the trajectory that is already integrated; after each segment the
delayed inputs are recorded from the solver's dense output as a cubic spline.
It also stops where a jump or a corner of the input leaves the delay, so a Step
edge, a sampled signal or the start of another delay arrives at its exact time.
The result has the adaptive solver's accuracy: on the PathSim platoon
benchmark (`docs/BENCHMARK_PATHSIM.md`, S3) the 50-vehicle case went from
1.8e-2 in 16 s on the interpreter to 2.4e-9 in 7.4 s.

A `VariableTransportDelay` runs the same way. Its segments follow the current
value of the delay, and events locate the instants at which a jump of the input
comes out.

A delay of zero, a variable delay that falls below one time step and the
fixed-step `Euler`/`RK4` settings keep the interpreter, and so does a variable
delay with zero-crossing detection off. The linearizer replaces
each delay with a [Padé approximation](user-guide/analysis.md#transport-delays).
The Python exporter writes the same scheme into the script for a constant delay
and refuses a variable one. Details:
[SOLVER_SEMANTICS.md, section 6.2](SOLVER_SEMANTICS.md#62-what-compiles).

## Special Handling

### Zero-State Systems ("Pure Algebraic")
Systems without any states (e.g., `Ramp` -> `Gain` -> `Scope`) do not require an ODE solver. However, the Fast Solver stack handles them efficiently by:
1.  Detecting 0 states.
2.  Skipping `solve_ivp` overhead.
3.  Generating a time vector manually.
4.  Executing the **Replay Loop** to compute all algebraic signals at each time step.

### Mixed Mode / Fallback
If a diagram contains unsupported blocks (e.g., custom scripted blocks, `PythonFunction`, or legacy blocks), the Engine automatically falls back to **Interpreter Mode**. The block that caused it is recorded and shown in the property panel — see [SOLVER_SEMANTICS.md](SOLVER_SEMANTICS.md#63-why-a-run-fell-back-and-where-to-see-it). This is slower but guarantees compatibility. `ZeroOrderHold`, `DiscreteTranFn`, `DiscreteStateSpace`, rated `TranFn`/`StateSpace`/`PID`/`Integrator`/`Derivative` and `TransportDelay` compile on the hybrid backend (see Sampled-Data Blocks and Transport Delays above); so do `FirstOrderHold`, `RateTransition` and `VariableTransportDelay`. `RateTransition` in `Average` or `Linear` mode still forces the fallback, as do the delays under the fixed-step `Euler`/`RK4` settings.

## Troubleshooting

### "Solver returned no states" / Empty Plot
*   **Cause**: The system has no integrators or dynamic elements (0 states).
*   **Fix**: This occurred in older versions but is **Fixed** in the current release. The engine now correctly handles 0-state replay and syncs the timeline to the plotter.

### Algebraic Loops
*   **Issue**: A feedback loop without a delay/integrator (e.g., `Gain` -> `Sum` -> `Gain` -> ...).
*   **Behavior**: Solved, on both paths. The compiler runs each loop as one unit and solves it with Newton (`hybr`) at every right-hand-side evaluation (`src/diablos/core/engine/compiled_loops.py`), so the diagram stays compiled and can be linearized. A loop with no solution fails the compiled run, and the interpreter then reports it ("did not converge").
*   **Cost**: One nonlinear solve per RHS evaluation. If a loop is an artifact of the model rather than physics, an `Integrator` or a strictly proper `TransferFcn` in the feedback path removes it.

## Performance
For a benchmark system of 50 coupled oscillators (100 states), Fast Solver runs in **~0.1s** vs **~3.5s** for the Interpreter.
