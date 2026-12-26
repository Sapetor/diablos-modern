# DiaBloS vs PathSim: head-to-head benchmark

Measured 2026-10-10 on DiaBloS `b21f236` (S1 re-measured on `120b182`, after
the sampling-delay fix in `68e8289`), PathSim 0.27.0 (MIT), numpy 2.5.3,
scipy 1.18.1, Python 3.12.3, AMD Ryzen 7 9800X3D under WSL2. Harness:
`scripts/benchmarks/pathsim/` (one script per scenario, raw results in
`out/*.json`). Timings are the median of 5 runs (3 for S3) after one warm-up
and cover only the simulate call -- not diagram loading, Qt start-up or model
construction.

Accuracy is always measured against an independent reference (closed form,
exact `expm` discretization, or tight-tolerance `solve_ivp`), never against
either tool, and the reference is evaluated at each tool's own output times.

## Summary

| Scenario | DiaBloS | PathSim | Takeaway |
|---|---|---|---|
| S1a linear plant + digital PI | 1.6e-10 at 0.1 s, compiled (hybrid); exact (2e-14) on the interpreter | 6e-12 at 0.1 s (RKDP54) | Parity. A one-period control delay found here is fixed (`68e8289`) |
| S1b nonlinear stiff plant + digital PI | 2.2e-13 at 1.4 s, compiled (hybrid); interpreter was 1st order, 2.4e-5 at 44 s | 1.7e-10 at 0.9 s; 1.9e-13 at 1.8 s | Parity since the hybrid path and the `Function` kernel |
| S2 algebraic loop | solved to 1e-16, ~6 ms compiled (interpreter ~32 ms; rejected before `95f83ff`) | solved to 3e-13, 2 ms | Gap closed; DiaBloS ~3x slower |
| S3 delayed platoon, N=50 | 2.4e-9 at 7.4 s, compiled (method of steps); interpreter was 1.8e-2 at 16 s | 2.0e-3 at 11 s; 2.4e-5 at 106 s | DiaBloS ahead at every N since the compiled TransportDelay |
| S4 50-run seeded ensemble | 163 ms/run, bitwise reproducible | 164 ms/run (RK4, same dt), bitwise reproducible | Parity at matched settings |

## S1 - digital controller on a continuous plant

Until 2026-10-10 any block with a discrete sample time made the whole
diagram fall back to the fixed-step interpreter. Since phase 1 of the hybrid
compiled path (`tasks/hybrid_compiled_path.md`), `ZeroOrderHold`,
`DiscreteTranFn` and `DiscreteStateSpace` compile: adaptive `solve_ivp`
between sample instants, the blocks' own updates at each instant. S1a now
runs compiled, and so does S1b since its `Function` block got a compiled
kernel (`19497e1`). The step reference is placed at t=0.93 s, off every sampling grid, so "sample
before or after the step" is not a factor.

**S1a** (`examples/discrete_pi_zoh.diablos`: ZOH 0.1 s -> PI -> 2/((s+1)(s+2))).

| Tool | Setting | Wall | Max error |
|---|---|---|---|
| DiaBloS, compiled (hybrid, RK45 rtol 1e-9) | sim_dt = 0.01 / 0.005 / 0.001 | 0.10 / 0.11 / 0.23 s | 1.6e-10 / 1.8e-10 / 1.8e-10 |
| DiaBloS, interpreter (before phase 1) | sim_dt = 0.01 / 0.005 / 0.001 | 0.11 / 0.20 / 0.98 s | 2e-14 / 2e-14 / 1e-13 |
| PathSim RKDP54 | rtol 1e-4 / 1e-6 / 1e-8 / 1e-10 | 0.02 / 0.03 / 0.05 / 0.11 s | 8e-8 / 4e-8 / 6e-10 / 6e-12 |
| PathSim ESDIRK43 | rtol 1e-4 ... 1e-10 | 0.19 ... 1.8 s | 8e-7 ... 4e-9 |

Errors are against the standard semantics: u[k] computed from e[kT] is
applied on [kT, (k+1)T), as in Simulink and PathSim. `TranFn` is discretized
exactly (`cont2discrete`) in the interpreter, so for a linear plant the
fallback cost no accuracy. The compiled run's error is the adaptive solver's
tolerance (the default rtol 1e-9); its wall time grows with sim_dt only
through the output grid and the replay.

**Found and fixed: sampled blocks behind a ZOH acted one period late**
(`68e8289`, regression test `tests/regression/test_sampled_loop_delay.py`).
Before the fix, DiaBloS matched the exact solution only *with one extra
controller period of delay* (error 0.106 against the standard semantics), and
`u` changed at t~1.10 instead of 1.00. The interpreter's memory pass counted
the ZOH's stale held output as delivered. Whenever the ZOH's own input was
produced later in the step, the discrete block behind it ran first and
latched the stale sample for a whole period. That happened in closed loop,
and also in an open-loop ramp -> ZOH -> strictly proper DTF chain. This was
not the documented one-`sim_dt` interpreter delay (`docs/SOLVER_SEMANTICS.md`
4.2). It was a full period T of unmodelled phase lag, and in S1b it raised
the peak from 1.26 to 1.34.

**S1b** (pendulum `x1'' = -sin x1 - 0.5 x1' + a`, actuator `a' = (u-a)/1e-3`,
built from `Integrator` blocks; discrete PI Kp=1, Ki=0.5, T=0.05 s; 10 s).

| Tool | Setting | Wall | Max error |
|---|---|---|---|
| DiaBloS, compiled (hybrid, RK45 rtol 1e-9) | sim_dt 1e-3 / 5e-4 / 2.5e-4 / 1e-4 | 1.39 / 1.52 / 1.89 / 2.85 s | 2.2e-13 at every sim_dt |
| DiaBloS, interpreter, Integrator SOLVE_IVP (before the hybrid path) | sim_dt 1e-3 / 5e-4 / 2.5e-4 / 1e-4 | 3.3 / 5.8 / 11.2 / 27.3 s | 1.3e-3 / 6.5e-4 / 3.2e-4 / 1.3e-4 |
| DiaBloS, interpreter, Integrator RK4 (before the hybrid path) | sim_dt 1e-3 / 5e-4 / 2.5e-4 / 1e-4 | 4.3 / 8.7 / 17.6 / 43.8 s | 2.4e-4 / 1.2e-4 / 6.1e-5 / 2.4e-5 |
| PathSim RKDP54 | rtol 1e-4 / 1e-6 / 1e-8 | 0.9 / 1.1 / 1.8 s | 1.7e-10 / 1.8e-12 / 1.9e-13 |
| PathSim ESDIRK43 | rtol 1e-4 / 1e-6 / 1e-8 | 4.5 / 4.9 / 8.0 s | 4.1e-9 / 3.1e-10 / 1.7e-10 |

Compiled rows: rerun after the `Function` kernel (2026-10-10). The script
still sweeps the per-block Integrator method, but the compiled path ignores it
(one state vector, one scheme; it logs a warning), so its "RK4" rows equal the
SOLVE_IVP rows and are omitted. sim_dt only sets the output grid, which is
what the wall time grows with. Interpreter rows: the run just before. The delay fix costs about 2 % per interpreter step, measured on an
idle machine at sim_dt 1e-3.

Both interpreter integrator modes converge at **first order**. The
interpreter holds each block's input constant over a step: the SOLVE_IVP mode
integrates `x' = u_held` exactly, and the RK4 label does not give fourth
order in a closed loop. Reaching 2.4e-5 takes 44 s, while PathSim reaches
2e-12 in 1.2 s. For an explicit solver the 1 ms actuator is only mildly stiff over
this horizon; the implicit ESDIRK43 does not pay off here.

*Roadmap implication:* this is the strongest result for "adaptive integration
between scheduled sample instants". The compiled hybrid path -- `solve_ivp`
from sample instant to sample instant, the discrete updates at each instant --
landed for ZOH and discrete TF/SS on 2026-10-10, and with the `Function`
kernel S1b runs compiled at PathSim-class accuracy and cost.

## S2 - algebraic loops

`y = u - f(y)`, u = 1, 2 s at dt 0.01. Until `95f83ff` DiaBloS rejected every
case (`Algebraic loop detected involving blocks: [...]`), and the workaround a
user would try was a one-step `Delay` in the feedback path. DiaBloS now
solves the loop directly: first on the interpreter
(`src/diablos/core/engine/algebraic_loop.py`), and since phase 3 of the hybrid compiled path
inside the compiled RHS (`src/diablos/core/engine/compiled_loops.py`,
`docs/SOLVER_SEMANTICS.md` 4.4).

| Loop | Exact y | DiaBloS compiled | DiaBloS interpreter | DiaBloS + Delay (old workaround) | PathSim |
|---|---|---|---|---|---|
| f(y) = 0.5 y | 0.6667 | 2e-16, 5.8 ms | 1e-16, 39 ms | exact (contraction) | 2e-16, 2.1 ms |
| f(y) = 3 y | 0.25 | exact, 5.3 ms | exact, 32 ms | diverges (1e95) | exact, 2.2 ms |
| f(y) = tanh(3 y) | 0.2934 | exact, 6.0 ms | exact, 31 ms | wrong: period-2 oscillation between 0.006 and 0.984 | 3e-13, 2.2 ms |

The delay turns the loop into the fixed-point iteration y <- u - f(y), which
only converges when |f'(y*)| < 1. Both DiaBloS solvers run
`scipy.optimize.root` (warm-started); the interpreter's also restores the
members' params before each trial evaluation, which is most of its ~14x cost
against PathSim. The compiled loop costs one solve per RHS evaluation (about
3x PathSim here). Loops through discrete-rate blocks are still rejected, and
linearization and Python export both work through them.

## S3 - delayed platoon, scaling in N

Predecessor-following double integrators,
`a_i = 1 (p_{i-1}(t-0.1) - p_i) + 2 (v_{i-1}(t-0.1) - v_i)`, leader `p0 = t`,
20 s. Reference: method of steps with DOP853 at rtol 1e-12. Since `afaeb63`
`TransportDelay` compiles by the method of steps (`src/diablos/core/engine/compiled_delays.py`,
`docs/SOLVER_SEMANTICS.md` 6.2); before that it forced the interpreter.

| N (blocks) | DiaBloS compiled, dt=0.01 | DiaBloS compiled, dt=0.001 | DiaBloS interpreter, dt=0.01 (before) | PathSim rtol 1e-6 | PathSim rtol 1e-9 |
|---|---|---|---|---|---|
| 5 (48) | 0.8 s, 1.9e-8 | 4.9 s, 1.9e-8 | 1.5 s, 1.8e-2 | 0.9 s, 7.5e-2 | 3.2 s, 2.6e-5 |
| 10 (93) | 1.5 s, 2.7e-8 | - | 2.8 s, 3.8e-2 | 1.7 s, 9.0e-2 | 10.4 s, 1.2e-4 |
| 20 (183) | 3.1 s, 7.5e-8 | 17.8 s, 7.5e-8 | 5.6 s, 2.4e-1 | 3.6 s, 1.4e-2 | 34.3 s, 4.3e-4 |
| 50 (453) | 7.4 s, 2.4e-9 | - | 16.3 s, 1.8e-2 | 10.5 s, 2.0e-3 | 106.4 s, 2.4e-5 |

(median wall time of 3 runs, max error on the last vehicle's position; the
interpreter column is the earlier run, kept for comparison)

Both tools scale roughly linearly in N. The leader's velocity step at t=0
reaches each follower as a discontinuity at `k * 0.1`. DiaBloS now stops at
every `k * tau`, so each of those lands on a segment boundary, and the delayed
inputs come from the solver's dense output. PathSim is not told about them, so
its adaptive stepping crosses them, and tightening its tolerance from 1e-6 to
1e-9 costs it 4-10x the time. At every N the
compiled DiaBloS run is faster than PathSim at rtol 1e-6 and 3-4 orders more
accurate than PathSim at rtol 1e-9. The output step `dt` no longer sets the
accuracy (dt=0.001 gives the same error at 6x the cost: it only adds spline
nodes and grid points).

Errors are comparable across tools, not across N. The last vehicle's
excursion by t=20 depends on how far the transient has propagated. At N=20
its reference overshoots to 20.6 before settling at 15.0. At N=50 the last
vehicle has only moved 0.09, hence the small errors in that row.

## S4 - seeded Monte Carlo ensemble

`examples/monte_carlo_robustness.diablos` (PI on 1/(s+1), noisy measurement
over a 20 % Bernoulli packet-loss link sampled at 0.05 s, hold on drop), 50
runs x 20 s. DiaBloS uses `MonteCarloRunner`. PathSim is a plain Python loop
with a custom scheduled-event loss block and `default_rng([seed, i])`. Per-run
setup is included on both sides.

| | DiaBloS | PathSim (RK4, dt 0.01) |
|---|---|---|
| Per run | 163 ms | 164 ms |
| Same master seed twice | bitwise identical | bitwise identical |
| Different master seed | differs | differs |
| Final value mean / std | 1.002 / 0.020 | 0.999 / 0.021 |

Ensemble means agree within 3 standard errors at every t >= 5 s (the RNG
streams differ, so only statistics are comparable). PathSim's per-run cost
depends strongly on the solver: SSPRK22 fixed 92 ms, RK4 fixed 162 ms,
RKDP54 rtol 1e-6 1.1 s, rtol 1e-9 3.7 s. Tight adaptive tolerances are
expensive when sample events restart the step every 50 ms. Building the same
experiment in PathSim took about 40 lines, including a custom block. DiaBloS
gives it as a menu action with ensemble plots.

## What this means for the build-vs-adopt question

- The external analysis's two biggest claims held up under measurement:
  sampled-data accuracy (S1b) and algebraic loops (S2) were real gaps, not
  cosmetic ones. S2 is now closed (`95f83ff`).
- Two of its implicit worries do not: for linear plants the interpreter
  fallback is exact (S1a), and seeded ensembles are already on par in cost
  and reproducibility (S4). Delayed multi-agent models (S3) traded off at
  small N and favoured PathSim at N >= 20 until `TransportDelay` compiled
  (`afaeb63`); DiaBloS now leads at every N, faster and more accurate.
- New and more urgent than either: a **one-period sampling delay** behind
  every ZOH (S1), which silently changed digital-control results. It is
  fixed in `68e8289`, with a regression test against the S1a exact
  reference.
- The sampled-data gap (S1b) is closed: 2.2e-13 in 1.4 s compiled, against
  2.4e-5 in 44 s on the interpreter and 1.9e-13 in 1.8 s for PathSim.
  Rated continuous blocks (TranFn/PID/Integrator with `sampling_time > 0`)
  and diagrams with algebraic loops compile too, and loops linearize.
  FirstOrderHold, RateTransition and VariableTransportDelay compile since
  2026-12-26. Remaining engine gaps: RateTransition in Average or Linear mode,
  and delays under the fixed-step Euler/RK4 settings, run on the interpreter
  (`tasks/hybrid_compiled_path.md`).

## Reproducing

```bash
python3 -m venv ~/.venvs/diablos-bench
~/.venvs/diablos-bench/bin/pip install -r requirements.txt -r scripts/benchmarks/pathsim/requirements.txt
cd scripts/benchmarks/pathsim
~/.venvs/diablos-bench/bin/python s1_sampled_data.py   # ~6 min
~/.venvs/diablos-bench/bin/python s2_algebraic_loop.py # seconds
DIABLOS_BENCH_REPEATS=3 ~/.venvs/diablos-bench/bin/python s3_platoon.py  # ~25 min
~/.venvs/diablos-bench/bin/python s4_ensemble.py       # ~2 min
```

`DIABLOS_BENCH_REPEATS` sets the timed repeats (default 5), and
`DIABLOS_BENCH_OUT` the output directory.
