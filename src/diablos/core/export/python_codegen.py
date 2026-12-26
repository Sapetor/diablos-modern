"""Standalone Python script export ("code generation") for DiaBloS diagrams.

Turns a loaded diagram -- the same ``DBlock`` / ``DLine`` structures the
headless runner (``src/diablos/core/cli.py``) and
:class:`~diablos.core.engine.system_compiler.SystemCompiler` consume -- into the source
text of a self-contained ``.py`` file that depends only on numpy and scipy
(matplotlib is imported lazily, only when the script actually plots).

The generated script mirrors the **compiled** solver, not the interpreter: the
whole diagram becomes one ODE ``rhs(t, x)`` integrated by
``scipy.integrate.solve_ivp``.  Its ``evaluate(t, x)`` reproduces the compiled
path's three-group evaluation order documented in ``CLAUDE.md`` and implemented
in ``SystemCompiler.compile_system``:

1. outputs of strictly-proper (D = 0) state blocks are pre-populated from the
   state vector, so feedback loops resolve;
2. source blocks run;
3. algebraic blocks and feedthrough (D != 0) state blocks run in topological
   order over the feedthrough edges;
4. the strictly-proper state blocks contribute their derivatives last.

An algebraic loop among the step-3 blocks is emitted as one nested step
function, solved at each evaluation by the generated ``_solve_loop`` (scipy
``root``, warm-started), as ``src/diablos/core/engine/compiled_loops.py`` does.

Sampled-data blocks (ZeroOrderHold, DiscreteTranFn/StateSpace, and
TranFn/StateSpace/PID/Integrator/Deriv given a rate) follow the compiled hybrid
path (``compiler_kernels/discrete.py``): inside ``evaluate`` each is a read of
its held output; ``simulate`` integrates between the merged sample instants
(``compiled_runner.sample_schedule``) and at each one runs the blocks'
difference equations, transcribed from their ``execute()``, feeders first and
each on a fresh evaluation (``make_sample_hook``); the Scope replay shows the
value held at every output time.

A constant TransportDelay follows the compiled path's method of steps
(``src/diablos/core/engine/compiled_delays.py``): inside ``evaluate`` it is a read of
recorded history, ``simulate`` also stops at every ``k * tau``, and after each
segment ``_record_segment`` stores the delayed inputs as a cubic spline. The
spline is split where an Abs or Saturation has a corner, which the compiled path
gets from its located events.

Discontinuities follow the compiled path's zero-crossing events
(``src/diablos/core/engine/zero_crossing.py``): a Step edge or Ramp start is a time event
the engine stops its adaptive solver on, so the script integrates piecewise
between those known instants (``SWITCH_TIMES``) -- a pulse shorter than a free
solver step is not skipped. State-dependent events (Abs, Saturation) cap the
step at ``dt`` as the engine does; their roots are not located, which costs at
most solver tolerance on a kink.

Every emitted expression is a transcription of the corresponding kernel in
``src/diablos/core/engine/compiler_kernels/`` (param keys, defaults and quirks included), so
a generated script and a compiled run of the same diagram agree to solver
tolerance.  Scope traces are rebuilt by re-evaluating the diagram on the saved
time grid -- the same trick ``SimulationEngine._replay_compiled_signals`` uses
-- and are labelled exactly like ``src/diablos/core/analysis/resim.harvest_scope_signals``
names them, so the script's ``--out`` CSV/NPZ lines up column-for-column with
``python -m diablos.core.cli run``.

Only the block families that can be emitted faithfully are supported (see
:data:`SUPPORTED_FNS`); anything else raises :class:`CodegenUnsupportedError`
listing the offending blocks rather than emitting broken code.
"""

import json
import keyword
import logging
import math
import os
import re
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as _scipy_signal

from diablos.blocks.integrator import has_reset, resolve_method
from diablos.core.engine.block_names import canonical_fn
from diablos.core.engine.compiled_delays import DELAY_FNS, NODES_PER_DT
from diablos.core.engine.compiled_runner import resolve_solver_method, sample_schedule
from diablos.core.engine.compiled_loops import order_units
from diablos.core.engine.compiler_kernels.discrete import DISCRETE_FNS, RATED_FNS
from diablos.core.engine.sample_times import (
    SampleTimeError,
    declared_sample_time,
    propagate_sample_times,
)
from diablos.core.engine.topo import cyclic_components, kahn_topological_order
from diablos.core.engine.zero_crossing import RESTART_NUDGE_FRACTION

logger = logging.getLogger(__name__)

#: Delayed jumps examined per export (``_warn_delayed_jumps``): bounds a loop
#: through a short delay in a long run.
_MAX_JUMPS = 20000

__all__ = [
    "CodegenError",
    "CodegenUnsupportedError",
    "PythonCodeGenerator",
    "generate_python_script",
    "SUPPORTED_FNS",
    "SUPPORTED_BLOCK_NAMES",
]


# --------------------------------------------------------------------------
# Supported block set
# --------------------------------------------------------------------------

# Canonical fn-names (see diablos.core.engine.block_names.canonical_fn) this exporter
# knows how to write out as plain Python.  Deliberately a subset of
# SystemCompiler.COMPILABLE_BLOCKS: a block belongs here only when its compiled
# kernel is a short, state-free expression that can be transcribed literally.
# Excluded on purpose: Noise/PRBS/WaveGenerator and Hysteresis/StateVariable
# (path- or RNG-dependent), the PDE/Field families (large method-of-lines
# stencils), MathFunction (arbitrary user expressions), RateLimiter (the
# compiled stiff-chase approximation), Exponential/Switch/Selector/Deadband/
# LogicalOperator/MatrixGain (emittable, but not yet transcribed).
SUPPORTED_FNS = frozenset(
    {
        # sources
        "Constant",
        "Step",
        "Sine",
        "Ramp",
        # algebraic
        "Gain",
        "Sum",
        "Product",
        "Sgprod",
        "Sigproduct",
        "Abs",
        "Absblock",
        "Saturation",
        # routing
        "Mux",
        "Demux",
        # state
        "Integrator",
        "TransferFcn",
        "StateSpace",
        "PID",
        # sinks
        "Scope",
        "Terminator",
        "Display",
    }
)

#: Sampled-data blocks, exported as difference equations run at their sample
#: instants (the compiled hybrid path's holders, see
#: ``src/diablos/core/engine/compiler_kernels/discrete.py``). ``Deriv`` is supported only
#: with a rate; the others in :data:`SUPPORTED_FNS` that take a rate (TranFn,
#: StateSpace, PID, Integrator) are sampled when they have one.
SAMPLED_FNS = DISCRETE_FNS | {"Deriv"}

#: Blocks the compiled path runs first, before anything else.
SOURCE_FNS = frozenset({"Constant", "Step", "Sine", "Ramp"})

#: Blocks that allocate ODE state.
STATE_FNS = frozenset({"Integrator", "TransferFcn", "StateSpace", "PID"})

#: Blocks that consume signals but produce none.
SINK_FNS = frozenset({"Scope", "Terminator", "Display"})

#: User-facing spelling of the supported set, for error messages (SUPPORTED_FNS
#: holds canonical dispatch names such as "Sgprod").
SUPPORTED_BLOCK_NAMES = (
    "Abs",
    "Constant",
    "Deriv (with a sample time)",
    "Demux",
    "DiscreteStateSpace",
    "DiscreteTranFn",
    "Display",
    "Gain",
    "Integrator",
    "Mux",
    "PID",
    "Product",
    "Ramp",
    "Saturation",
    "Scope",
    "SgProd",
    "Sine",
    "StateSpace",
    "Step",
    "Sum",
    "Terminator",
    "TranFn",
    "TransportDelay (positive delay, adaptive solver)",
    "ZeroOrderHold",
)

#: Integrator methods a sampled Integrator can be exported with: one call per
#: sample instant. RK4 takes one of its four stages on each call.
_SAMPLED_INTEGRATOR_METHODS = ("FWD_EULER", "BWD_EULER", "TUSTIN", "SOLVE_IVP", "RK4")

_FIXED_STEP_METHODS = ("Euler", "RK4")
_SCIPY_METHODS = ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA")


class CodegenError(Exception):
    """Raised when a diagram cannot be turned into a standalone script."""


class CodegenUnsupportedError(CodegenError):
    """Raised when a diagram contains blocks the exporter cannot emit.

    ``blocks`` is a list of ``(block_name, block_fn, reason)`` triples so a UI
    can list the offenders without re-parsing the message.
    """

    def __init__(self, blocks: List[Tuple[str, str, str]]):
        self.blocks = list(blocks)
        lines = ["This diagram cannot be exported as a standalone Python script."]
        lines.append("")
        lines.append("Unsupported block(s):")
        for name, fn, reason in self.blocks:
            lines.append("  - {} ({}){}".format(name, fn, ": " + reason if reason else ""))
        lines.append("")
        lines.append("Supported blocks: " + ", ".join(SUPPORTED_BLOCK_NAMES))
        super().__init__("\n".join(lines))


# --------------------------------------------------------------------------
# Literal formatting
# --------------------------------------------------------------------------


def _num(value: Any) -> str:
    """Format a scalar as a Python literal (``np.inf``/``np.nan`` spelled out)."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        raise CodegenError("Expected a number, got {!r}".format(value))
    if math.isnan(val):
        return "np.nan"
    if math.isinf(val):
        return "np.inf" if val > 0 else "-np.inf"
    return repr(val)


def _array_literal(arr: np.ndarray) -> str:
    """Format an ndarray as ``np.array([...])`` source."""
    arr = np.asarray(arr, dtype=float)

    def _nest(a):
        if a.ndim == 0:
            return _num(a)
        return "[" + ", ".join(_nest(sub) for sub in a) + "]"

    return "np.array({})".format(_nest(arr))


# Names, labels and titles come from the diagram file, which someone else may
# have written. Every one of them enters the script through one of these two.


def _str_literal(text: Any) -> str:
    """Format text as a double-quoted Python string literal."""
    # A JSON string is a Python literal with the same value.
    return json.dumps(str(text), ensure_ascii=False)


def _plain_text(text: Any) -> str:
    """Text for a comment or docstring: one line, and nothing that can end either."""
    text = str(text).replace("\\", "/").replace('"', "'")
    return "".join(ch if ch.isprintable() else " " for ch in text)


# --------------------------------------------------------------------------
# Name allocation
# --------------------------------------------------------------------------

_RESERVED_NAMES = set(keyword.kwlist) | {
    "np",
    "os",
    "sys",
    "argparse",
    "solve_ivp",
    "plt",
    "t",
    "x",
    "dx",
    "signals",
    "evaluate",
    "rhs",
    "simulate",
    "scope_traces",
    "flatten_traces",
    "unique_label",
    "write_output",
    "plot_traces",
    "main",
    "SCOPES",
    "SAMPLED",
    "HELD_HISTORY",
    "reset_sampled",
    "sample_instants",
    "sample_hook",
    "SWITCH_TIMES",
    "switch_times",
    "round",
    "X0",
    "T_END",
    "DT",
    "METHOD",
    "RTOL",
    "ATOL",
    "abs",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "print",
    "range",
    "str",
    "sum",
    "type",
}


def _sanitize(name: str) -> str:
    """Turn an arbitrary block/user name into a candidate Python identifier."""
    ident = re.sub(r"\W", "_", str(name)).strip("_")
    if not ident or ident[0].isdigit():
        ident = "b_" + ident
    return ident


class _NameAllocator:
    """Hands out unique, valid Python identifiers."""

    def __init__(self):
        self._used = set(_RESERVED_NAMES)

    def take(self, preferred: str) -> str:
        base = _sanitize(preferred)
        if base in self._used:
            i = 2
            while "{}_{}".format(base, i) in self._used:
                i += 1
            base = "{}_{}".format(base, i)
        self._used.add(base)
        return base


# --------------------------------------------------------------------------
# Block bookkeeping
# --------------------------------------------------------------------------


class _Block:
    """Everything the emitter needs to know about one diagram block."""

    __slots__ = (
        "obj",
        "name",
        "fn",
        "raw_fn",
        "label",
        "params",
        "var",
        "in_ports",
        "out_ports",
        "state",
        "matrices",
        "port_vars",
        "rate",
        "sampled",
        "delay_index",
    )

    def __init__(self, obj: Any, params: Dict[str, Any]):
        self.obj = obj
        self.name = getattr(obj, "name", "")
        self.raw_fn = getattr(obj, "block_fn", "") or ""
        fn = canonical_fn(self.raw_fn)
        # canonical_fn only spells 'PID' when block_fn is exactly "PID"; the
        # compiler's allowlist also accepts "PiD", so fold that spelling here.
        self.fn = "PID" if fn == "Pid" else fn
        self.label = getattr(obj, "username", "") or self.name
        self.params = params
        self.var = ""
        self.in_ports = int(getattr(obj, "in_ports", 1) or 0)
        self.out_ports = int(getattr(obj, "out_ports", 1) or 0)
        self.state: Optional[Tuple[int, int]] = None  # (start, size)
        self.matrices: Optional[Tuple[np.ndarray, ...]] = None  # (A, B, C, D)
        self.port_vars: Dict[int, str] = {}  # output port -> variable name
        self.rate = -1.0  # resolved sample time (> 0 = discrete rate)
        self.sampled = False  # runs as a sampled holder (see SAMPLED_FNS)
        self.delay_index: Optional[int] = None  # row of _DELAYS (transport delays)

    @property
    def is_delay(self) -> bool:
        """A transport delay: inside the RHS, a read of recorded history."""
        return self.fn in DELAY_FNS

    @property
    def title(self) -> str:
        """Human-readable ``Gain 'Kp' (gain2)`` style tag for comments."""
        if self.label and self.label != self.name:
            title = "{} '{}' ({})".format(self.raw_fn, self.label, self.name)
        else:
            title = "{} ({})".format(self.raw_fn, self.name)
        return _plain_text(title)


def _exec_params_stale(exec_params: Dict[str, Any], params: Dict[str, Any], workspace) -> bool:
    """True when engine-stamped exec_params no longer match params/workspace.

    The engine stamps the raw-params and workspace fingerprints it resolved
    with; when either changed since (a variable edited after the last run),
    the exported value must come from a fresh resolution, not the old run.
    Unstamped exec_params (flattener clones, test doubles) are trusted as-is.
    """
    if "_source_params_fingerprint" not in exec_params:
        return False
    from diablos.core.engine.compile_cache import source_params_fingerprint, workspace_fingerprint

    if exec_params.get("_source_params_fingerprint") != source_params_fingerprint(params):
        return True
    # With no workspace given there is nothing to compare against: keep what
    # the run resolved rather than re-resolving against an empty workspace.
    return workspace is not None and exec_params.get(
        "_workspace_fingerprint"
    ) != workspace_fingerprint(workspace)


def _resolved_params(
    block: Any, warnings: Optional[List[str]] = None, workspace: Any = None
) -> Dict[str, Any]:
    """Params with workspace variables resolved, the way the engine reads them.

    Prefers ``exec_params`` when the diagram has been run (that is what
    ``SystemCompiler`` compiles from) and they are still current; otherwise
    resolves ``params`` against the diagram's workspace so ``gain = "Kp"``
    exports as its numeric value.

    Args:
        block: the diagram block whose params are being read.
        warnings: optional list collecting human-readable warnings; a failed
            resolution is appended here as well as logged, so the caller
            (:class:`PythonCodeGenerator.warnings`) can surface it to the user.
        workspace: the owning diagram's :class:`~diablos.core.workspace.Workspace`
            (``dsim.workspace``); ``None`` resolves with no variables.
    """
    exec_params = getattr(block, "exec_params", None)
    params = dict(getattr(block, "params", None) or {})
    if exec_params and not _exec_params_stale(exec_params, params, workspace):
        return dict(exec_params)
    try:
        if workspace is None:
            from diablos.core.workspace import Workspace

            workspace = Workspace()
        return dict(workspace.resolve_block_params(block))
    except Exception as exc:  # noqa: BLE001 - workspace is optional for export
        # Falling through silently used to bake the *unresolved* value (the
        # variable name, e.g. gain = "Kp") into the exported script, which then
        # fails at runtime with an obscure error. Name the block and the params
        # that stayed symbolic so the user knows what to fix.
        unresolved = sorted(
            key
            for key, value in params.items()
            if isinstance(value, str) and not key.startswith("_")
        )
        message = (
            "Block '{}': workspace variables could not be resolved ({}); the "
            "exported script keeps {} unresolved and may not run.".format(
                getattr(block, "name", "?"),
                exc,
                ", ".join(unresolved) if unresolved else "its parameters",
            )
        )
        logger.warning(message)
        if warnings is not None:
            warnings.append(message)
        return params


def _declared_sample_time(block: Any, resolved: Optional[Dict[str, Any]] = None) -> float:
    """Sample time declared on a block (>0 means a discrete rate).

    Read the way the engine reads it (``diablos.core.engine.sample_times``): a literal
    directly, a workspace name or expression from ``resolved`` -- the params
    this exporter resolved. Raises ``SampleTimeError`` when it does not resolve.
    """
    params = getattr(block, "params", None)
    if isinstance(params, dict):
        return declared_sample_time(params, resolved, getattr(block, "name", ""))
    resolver = getattr(block, "resolve_sample_time", None)
    if callable(resolver):
        return float(resolver())
    return -1.0


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------


class PythonCodeGenerator:
    """Generate a standalone simulation script from a diagram.

    Args:
        blocks: the diagram's blocks (``DBlock``-like: ``name``, ``block_fn``,
            ``params``, ``in_ports``, ``out_ports``).
        lines: the connections (``DLine``-like: ``srcblock``, ``srcport``,
            ``dstblock``, ``dstport``).
        sim_time: simulation duration baked in as the script's default.
        sim_dt: output/step grid spacing baked in as the script's default.
        solver: solver method (``RK45`` ... or the fixed-step ``Euler``/``RK4``).
        rtol / atol: solve_ivp tolerances (engine defaults 1e-9 / 1e-12).
        diagram_name: name shown in the generated docstring.
        workspace: the diagram's :class:`~diablos.core.workspace.Workspace`, used to
            resolve parameters of blocks that have not been run yet
            (:meth:`from_dsim` passes ``dsim.workspace``).
    """

    def __init__(
        self,
        blocks: List[Any],
        lines: List[Any],
        sim_time: float = 10.0,
        sim_dt: float = 0.01,
        solver: str = "RK45",
        rtol: float = 1e-9,
        atol: float = 1e-12,
        diagram_name: Optional[str] = None,
        workspace: Any = None,
    ):
        self.raw_blocks = list(blocks or [])
        self.workspace = workspace
        self.raw_lines = list(lines or [])
        self.sim_time = float(sim_time)
        self.sim_dt = float(sim_dt)
        # "auto" resolves the same way the engine resolves it (LSODA); an
        # unknown name degrades to RK45 exactly as the engine does.
        solver = resolve_solver_method(solver)
        self.solver = solver if solver in _SCIPY_METHODS + _FIXED_STEP_METHODS else "RK45"
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.diagram_name = diagram_name or "untitled diagram"

        self._names = _NameAllocator()
        self._blocks: List[_Block] = []
        self._by_name: Dict[str, _Block] = {}
        self._lines: List[Any] = []
        self._input_map: Dict[str, Dict[int, Tuple[str, int]]] = {}
        # (block order, block title, const name, literal, comment)
        self._consts: List[Tuple[int, str, str, str, str]] = []
        self._block_index: Dict[str, int] = {}
        self._matrix_names: Dict[str, Dict[str, str]] = {}
        self._helpers = set()
        self._n_loops = 0
        self._loop_sizes = []
        self._units = []
        self._n_states = 0
        self._x0: List[float] = []
        self._sampled: List[_Block] = []
        self._delays: List[_Block] = []
        self._delay_rows: List[Tuple[_Block, str, str]] = []  # (block, tau, initial)
        self._corners: List[Tuple[_Block, str]] = []  # (Abs/Saturation block, input level)
        self._dstate_init: Dict[str, str] = {}
        self._sampled_src: List[str] = []
        # Discontinuities the compiled path turns into zero-crossing events
        # (compiler_kernels @events): the constant names of the time-driven
        # sources' switching instants (Step edges, Ramp starts), and whether a
        # state-dependent (non-monotonic) event caps the solver step at dt.
        self._switch_consts: List[str] = []
        self._cap_step = False
        # Non-fatal problems found while generating (currently: params whose
        # workspace variables could not be resolved). Populated by generate();
        # callers surface these to the user alongside the exported script.
        self.warnings: List[str] = []

    # -- public API --------------------------------------------------------

    @classmethod
    def from_dsim(cls, dsim: Any, diagram_name: Optional[str] = None) -> "PythonCodeGenerator":
        """Build a generator from a live ``DSim`` facade (GUI / CLI runner)."""
        return cls(
            getattr(dsim, "blocks_list", []) or [],
            getattr(dsim, "line_list", []) or [],
            sim_time=getattr(dsim, "sim_time", 10.0) or 10.0,
            sim_dt=getattr(dsim, "sim_dt", 0.01) or 0.01,
            solver=getattr(dsim, "solver_method", "RK45") or "RK45",
            rtol=getattr(dsim, "rtol", 1e-9),
            atol=getattr(dsim, "atol", 1e-12),
            diagram_name=diagram_name or getattr(dsim, "filename", None),
            workspace=getattr(dsim, "workspace", None),
        )

    def generate(self) -> str:
        """Return the source text of the standalone script.

        Any non-fatal problem found on the way (see :attr:`warnings`) is logged
        and collected rather than raised.
        """
        self.warnings = []
        blocks, lines = self._flatten()
        self._prepare(blocks, lines)
        self._resolve_rates()
        self._check_supported()
        self._allocate_states()
        self._prepare_sampled()
        self._warn_delayed_jumps()
        order = self._execution_order()
        body = self._emit_evaluate(order)
        # Before _assemble: the update functions register their constants.
        self._sampled_src = self._sampled_source() if self._sampled else []
        return self._assemble(body)

    # -- preparation -------------------------------------------------------

    def _flatten(self):
        """Expand subsystems the way the engine does before compiling."""
        blocks, lines = self.raw_blocks, self.raw_lines
        has_subsystems = any(
            getattr(b, "block_type", "") == "Subsystem" or getattr(b, "block_fn", "") == "Subsystem"
            for b in blocks
        )
        if not has_subsystems:
            return blocks, lines
        try:
            from diablos.core.engine.flattener import Flattener

            ws = getattr(self.workspace, "variables", None)
            return Flattener().flatten(blocks, lines, workspace=ws)
        except Exception as exc:  # noqa: BLE001 - report as an unsupported block
            raise CodegenUnsupportedError(
                [
                    (
                        getattr(b, "name", "?"),
                        "Subsystem",
                        "could not be flattened ({})".format(exc),
                    )
                    for b in blocks
                    if getattr(b, "block_fn", "") == "Subsystem"
                ]
            )

    def _prepare(self, blocks, lines):
        for obj in blocks:
            blk = _Block(obj, _resolved_params(obj, self.warnings, self.workspace))
            self._block_index[blk.name] = len(self._blocks)
            self._blocks.append(blk)
            self._by_name[blk.name] = blk

        # Variable names: sinks get one too (kept out of the signals dict) so
        # a Scope named like a signal cannot shadow it.
        for blk in self._blocks:
            blk.var = self._names.take(blk.label or blk.name)
            blk.port_vars[0] = blk.var

        self._input_map = {b.name: {} for b in self._blocks}
        for line in lines:
            dst = getattr(line, "dstblock", None)
            src = getattr(line, "srcblock", None)
            if dst not in self._input_map or src not in self._by_name:
                continue
            self._input_map[dst][int(getattr(line, "dstport", 0) or 0)] = (
                src,
                int(getattr(line, "srcport", 0) or 0),
            )
        self._lines = [
            line
            for line in lines
            if getattr(line, "srcblock", None) in self._by_name
            and getattr(line, "dstblock", None) in self._by_name
        ]

    def _resolve_rates(self):
        """Each block's sample time, as ``SimulationEngine.propagate_sample_times``.

        The declared rate (``sampling_time``; -1 continuous, 0 inherit, > 0
        discrete), then inherited rates through the same order-independent
        fixed point the engine uses (``diablos.core.engine.sample_times``). A period
        that does not resolve to a number is reported as unsupported rather
        than exported as continuous.
        """
        sources: Dict[str, List[str]] = {b.name: [] for b in self._blocks}
        for line in self._lines:
            sources[line.dstblock].append(line.srcblock)
        declared: Dict[str, float] = {}
        bad: List[Tuple[str, str, str]] = []
        for blk in self._blocks:
            try:
                declared[blk.name] = _declared_sample_time(blk.obj, blk.params)
            except SampleTimeError as exc:
                bad.append((blk.name, blk.raw_fn, str(exc)))
        if bad:
            raise CodegenUnsupportedError(bad)
        rates = propagate_sample_times(declared, sources)
        for blk in self._blocks:
            blk.rate = rates[blk.name]

    def _check_supported(self):
        bad: List[Tuple[str, str, str]] = []
        for blk in self._blocks:
            fn = blk.fn
            if blk.is_delay:
                # The compiled path ignores any (inherited) rate on a delay.
                reason = self._delay_refusal(blk)
                if reason:
                    bad.append((blk.name, blk.raw_fn, reason))
                continue
            if fn not in SUPPORTED_FNS and fn not in SAMPLED_FNS:
                bad.append((blk.name, blk.raw_fn, "block type is not supported by the exporter"))
                continue
            if fn == "Step" and blk.params.get("type") == "impulse":
                bad.append(
                    (
                        blk.name,
                        blk.raw_fn,
                        "impulse steps run on the interpreter, not the compiled path",
                    )
                )
            elif fn == "Step" and blk.params.get("type") == "pulse":
                bad.append((blk.name, blk.raw_fn, "a repeating pulse is not exported"))
            elif fn == "Integrator" and has_reset(blk.params):
                bad.append((blk.name, blk.raw_fn, "an event-triggered state reset is not exported"))
            elif fn in SAMPLED_FNS and not blk.rate > 0:
                bad.append(
                    (
                        blk.name,
                        blk.raw_fn,
                        "no sample time (set sampling_time, or feed it from a sampled block)",
                    )
                )
            elif blk.rate > 0 and fn not in SAMPLED_FNS and fn not in RATED_FNS:
                bad.append(
                    (
                        blk.name,
                        blk.raw_fn,
                        "a sample time on a block the exporter cannot sample",
                    )
                )
            elif (
                blk.rate > 0
                and fn == "Integrator"
                and self._integrator_method(blk) not in _SAMPLED_INTEGRATOR_METHODS
            ):
                bad.append(
                    (
                        blk.name,
                        blk.raw_fn,
                        "a sampled Integrator needs method "
                        + ", ".join(_SAMPLED_INTEGRATOR_METHODS),
                    )
                )
            else:
                blk.sampled = blk.rate > 0
        if bad:
            raise CodegenUnsupportedError(bad)
        self._delays = [b for b in self._blocks if b.is_delay]

    @staticmethod
    def _integrator_method(blk: _Block) -> str:
        """The Integrator's own method, legacy "RK45" spelling resolved to RK4."""
        return resolve_method(blk.params.get("method", "SOLVE_IVP"))

    def _delay_refusal(self, blk: _Block) -> str:
        """Why a TransportDelay cannot be exported ("" when it can).

        The same two cases the compiled path leaves to the interpreter
        (``SystemCompiler`` / ``SimulationEngine.check_compilability``).
        """
        try:
            tau = float(blk.params.get("delay_time", 0.1))
        except (TypeError, ValueError):
            return "its delay_time is not a number"
        if not tau > 0:
            return "its delay is not positive, so it would read its own input"
        if self.solver in _FIXED_STEP_METHODS:
            return (
                "a transport delay needs an adaptive solver such as RK45; the app runs it "
                "on the interpreter under the fixed-step {} setting".format(self.solver)
            )
        return ""

    # -- state allocation (mirrors SystemCompiler.compile_system, section 2) --

    def _allocate_states(self):
        idx = 0
        for blk in self._blocks:
            params = blk.params
            if blk.sampled:
                continue  # holds its state between instants (_prepare_sampled)
            if blk.fn == "Integrator":
                ic = np.atleast_1d(np.array(params.get("init_conds", 0.0), dtype=float)).flatten()
                blk.state = (idx, ic.size)
                self._x0.extend(ic.tolist())
                idx += ic.size
            elif blk.fn == "StateSpace":
                try:
                    A = np.array(params["A"], dtype=float)
                    B = np.atleast_2d(np.array(params["B"], dtype=float))
                    C = np.atleast_2d(np.array(params["C"], dtype=float))
                    D = np.atleast_2d(np.array(params["D"], dtype=float))
                except (KeyError, TypeError, ValueError) as exc:
                    raise CodegenError(
                        "StateSpace block {} has unusable A/B/C/D matrices: {}".format(
                            blk.name, exc
                        )
                    )
                n = A.shape[0] if A.ndim > 1 else 1
                A = A.reshape(n, n)
                if B.shape[0] != n:
                    B = B.reshape(n, -1)
                blk.matrices = (A, B, C, D)
                blk.state = (idx, n)
                self._x0.extend(self._init_conds(params, n))
                idx += n
            elif blk.fn == "TransferFcn":
                num = params.get("numerator", [1.0])
                den = params.get("denominator", [1.0, 1.0])
                try:
                    A, B, C, D = _scipy_signal.tf2ss(num, den)
                except Exception as exc:  # noqa: BLE001 - surface as a codegen error
                    raise CodegenError(
                        "TransferFcn block {} could not be converted to state space: {}".format(
                            blk.name, exc
                        )
                    )
                A = np.atleast_2d(A)
                blk.matrices = (A, np.atleast_2d(B), np.atleast_2d(C), np.atleast_2d(D))
                n = A.shape[0]
                blk.state = (idx, n)
                self._x0.extend(self._init_conds(params, n))
                idx += n
            elif blk.fn == "PID":
                blk.state = (idx, 2)
                self._x0.extend([0.0, 0.0])
                idx += 2
        self._n_states = idx

    # -- sampled blocks (mirrors compiler_kernels/discrete.py) ----------------

    def _prepare_sampled(self):
        """Discrete matrices, initial state and update order of the sampled blocks.

        Each sampled block becomes a holder: inside ``evaluate`` its output is
        a read of ``_HELD``, and at each of its sample instants an update
        function runs the block's difference equation, transcribed from its
        ``execute()`` (the compiled path runs ``execute()`` itself).
        """
        self._sampled = [b for b in self._blocks if b.sampled]
        self._dstate_init: Dict[str, str] = {}
        for blk in self._sampled:
            fn, params = blk.fn, blk.params
            if fn in ("Discretetranfn", "Discretestatespace", "TransferFcn", "StateSpace"):
                blk.matrices = self._discrete_matrices(blk)
                n = blk.matrices[0].shape[0]
                x0 = np.array(self._init_conds(params, n)).reshape(-1, 1)
                self._dstate_init[blk.name] = '{{"x": {}}}'.format(_array_literal(x0))
            elif fn == "Integrator":
                mem = np.atleast_1d(np.array(params.get("init_conds", 0.0), dtype=float))
                extra = '"prev": np.zeros({})'.format(mem.size)
                if self._integrator_method(blk) == "RK4":
                    extra = '"aux": None, "stage": 0, "K": [0.0, 0.0, 0.0, 0.0]'
                self._dstate_init[blk.name] = '{{"mem": {m}, "out": {m}, {extra}}}'.format(
                    m=_array_literal(mem.ravel()), extra=extra
                )
            elif fn == "PID":
                self._dstate_init[blk.name] = '{"first": True, "int": 0.0, "xd": 0.0, "last": 0.0}'
            elif fn == "Deriv":
                self._dstate_init[blk.name] = (
                    '{"first": True, "t_old": 0.0, "i_old": None, "didt": None}'
                )
        self._published: List[_Block] = []
        self._sampled = self._sample_update_order(self._sampled)

    def _discrete_matrices(self, blk: _Block) -> Tuple[np.ndarray, ...]:
        """(Ad, Bd, Cd, Dd) exactly as the block's own initialization builds them."""
        params = blk.params
        try:
            if blk.fn in ("Discretetranfn", "TransferFcn"):
                num = np.array(params["numerator"], dtype=float)
                den = np.array(params["denominator"], dtype=float)
                mats = _scipy_signal.tf2ss(num, den)
                if blk.fn == "TransferFcn":
                    mats = _scipy_signal.cont2discrete(mats, blk.rate)[:4]
            else:
                A = np.array(params["A"], dtype=float)
                B = np.array(params["B"], dtype=float)
                C = np.array(params["C"], dtype=float)
                D = np.array(params["D"], dtype=float)
                n = A.shape[0]
                if A.shape != (n, n):
                    raise ValueError("A must be square")
                B = B.reshape(-1, 1) if B.ndim == 1 else B
                C = C.reshape(1, -1) if C.ndim == 1 else C
                if D.ndim == 1:
                    D = D.reshape(1, -1) if D.shape[0] > 1 else D.reshape(1, 1)
                if B.shape[0] != n or C.shape[1] != n or D.shape != (C.shape[0], B.shape[1]):
                    raise ValueError("A/B/C/D dimensions do not match")
                mats = (A, B, C, D)
                if blk.fn == "StateSpace":
                    mats = _scipy_signal.cont2discrete(mats, blk.rate, method="zoh")[:4]
        except Exception as exc:  # noqa: BLE001 - surface as a codegen error
            raise CodegenError("{} could not be discretized: {}".format(blk.title, exc))
        return tuple(np.atleast_2d(np.asarray(m, dtype=float)) for m in mats)

    def _sample_update_order(self, sampled: List[_Block]) -> List[_Block]:
        """Feeders first, as ``system_compiler._sample_update_order``.

        A sampled block updates after every sampled block that feeds it
        directly or through direct-feedthrough blocks, so it latches the
        feeder's fresh sample. A path through a strictly-proper state block or
        a transport delay carries no instantaneous dependency.

        A loop of sampled blocks needs the rule of the compiled run
        (``compiled_runner.make_sample_hook``): the output of a strictly proper
        block depends on its state only, so it is published before any block
        updates, and that block is nobody's feeder. ``self._published`` lists
        the blocks this applies to. It stays empty for a diagram without such a
        loop, where feeders-first gives the same values.

        A loop with no strictly proper block in it has no update order and is
        refused. A single one of those that feeds itself has only one order; it
        exports with a warning, since it reads its own previous sample.
        """
        names = {b.name for b in sampled}
        consumers: Dict[str, set] = {b.name: set() for b in self._blocks}
        for dst, ports in self._input_map.items():
            for src, _port in ports.values():
                consumers[src].add(dst)
        preds: Dict[str, set] = {name: set() for name in names}
        self_fed = set()
        for start in names:
            seen, stack = set(), list(consumers[start])
            while stack:
                name = stack.pop()
                if name in seen:
                    continue
                seen.add(name)
                if name == start:
                    self_fed.add(name)
                elif name in names:
                    preds[name].add(start)
                elif not self._is_d0_state(self._by_name[name]) and (
                    not self._by_name[name].is_delay
                ):
                    stack.extend(consumers[name])

        def loops():
            succ = {n: [m for m in names if n in preds[m]] for n in names}
            return cyclic_components([b.name for b in sampled], succ)

        if self_fed or loops():
            self._published = [b for b in sampled if self._holds_state_only(b)]
            published = {b.name for b in self._published}
            for deps in preds.values():
                deps -= published
            cycles = loops()
            if cycles:
                raise CodegenUnsupportedError(
                    [
                        (name, self._by_name[name].raw_fn, self._cycle_reason(cycle))
                        for cycle in cycles
                        for name in cycle
                    ]
                )
            for blk in sampled:
                if blk.name in self_fed - published:
                    self._warn(
                        "{}: this sampled block feeds itself with no delay in between. The fast "
                        "solver and the exported script both read its output from one sample "
                        "earlier.".format(blk.title)
                    )
        ordered: List[_Block] = []
        while preds:
            ready = [b for b in sampled if b.name in preds and not preds[b.name]]
            for b in ready:
                ordered.append(b)
                del preds[b.name]
            for deps in preds.values():
                deps -= {b.name for b in ready}
        return ordered

    def _reads_directly(self, name: str) -> set:
        """Delays and sampled blocks fed by ``name`` through algebraic blocks only."""
        found, seen, stack = set(), set(), [name]
        while stack:
            src = stack.pop()
            for dst, ports in self._input_map.items():
                if dst in seen or all(feeder != src for feeder, _port in ports.values()):
                    continue
                seen.add(dst)
                blk = self._by_name[dst]
                if blk.is_delay or blk.sampled:
                    found.add(dst)
                elif not self._is_d0_state(blk):
                    stack.append(dst)
        return found

    def _warn_delayed_jumps(self) -> None:
        """Warn where the compiled run, which the script repeats, mishandles a jump.

        A jump (a Step edge, a new sample) leaves a delay ``tau`` later. Two
        readers of it are wrong in ``compiled_delays``, checked here for the
        exported run length and time step:

        * a sampled block due at that instant reads the value from before the
          jump when ``t - tau`` falls below the start of the recorded segment,
          by rounding or by the solver's restart nudge;
        * a second delay records its input as one spline per segment, which runs
          across the jump unless a segment starts on it.
        """
        if not self._delays:
            return
        grid = np.arange(0.0, self.sim_time + self.sim_dt, self.sim_dt)
        grid = grid[grid <= self.sim_time + 1e-12]
        span = abs(self.sim_time) or 1.0
        tol, nudge = 1e-9 * span, RESTART_NUDGE_FRACTION * span

        def instants(periods):
            holders = [{"ts": period} for period in periods]
            return sample_schedule(holders, (0.0, self.sim_time), grid)

        def nearest(times, t):
            """The entry of sorted ``times`` within ``tol`` of ``t``, or None."""
            j = int(np.searchsorted(times, t - tol))
            return float(times[j]) if j < len(times) and times[j] <= t + tol else None

        taus = {b.name: float(b.params.get("delay_time", 0.1)) for b in self._delays}
        due = {b.name: instants([b.rate]) for b in self._sampled}
        edge = {}
        for blk in self._blocks:
            if blk.fn == "Step" and blk.params.get("type") == "constant":
                continue
            if blk.fn in ("Step", "Ramp") and self._is_finite(blk.params.get("delay", 0.0)):
                edge[blk.name] = float(blk.params.get("delay", 0.0))
        edges = sorted(edge.values())
        stops = np.sort(
            np.concatenate([instants([b.rate for b in self._sampled] + list(taus.values())), edges])
        )
        reads = {name: self._reads_directly(name) for name in taus}
        pending = deque()  # (delay, instant its input jumps)
        for blk in self._blocks:
            if blk.fn == "Step" and blk.name in edge:
                times = [edge[blk.name]]
            elif blk.sampled:
                times = due[blk.name]
            else:
                continue
            for name in self._reads_directly(blk.name) & set(taus):
                pending.extend((name, float(t)) for t in times if tol < t)
        late, smeared, seen = set(), set(), set()
        while pending and len(seen) < _MAX_JUMPS:
            name, jump = pending.popleft()
            arrives = jump + taus[name]
            key = (name, round(jump / tol))
            if key in seen or arrives > self.sim_time + tol:
                continue
            seen.add(key)
            # The recorded segment that holds the new value starts here.
            start = jump if nearest(edges, jump) is None else jump + nudge
            for reader in reads[name]:
                to_delay = reader in taus
                stop = nearest(stops if to_delay else due[reader], arrives)
                if to_delay:
                    pending.append((reader, arrives))
                    if stop is None or stop - taus[name] < start:
                        smeared.add((name, reader))
                elif stop is not None and stop - taus[name] < start:
                    late.add((name, reader))
        if pending and len(seen) >= _MAX_JUMPS:
            self._warn(
                "The check for jumps that a transport delay carries onto a sample instant or "
                "into a second delay stopped after {} jumps, so such a case may be missing from "
                "these warnings.".format(_MAX_JUMPS)
            )
        for name, reader in sorted(late):
            self._warn(
                "{}: at some of its sample instants a jump arrives through {} at that same "
                "instant. The fast solver and the exported script can then sample the value from "
                "before the jump, one sample period late. Compare with the fast solver turned "
                "off.".format(self._by_name[reader].title, self._by_name[name].title)
            )
        for name, reader in sorted(smeared):
            self._warn(
                "{}: a jump can reach its input through {}. Unless the jump crosses a limit of "
                "a Saturation or the zero of an Abs on the way, the fast solver and the exported "
                "script record it as a smooth curve, and this delay's output is wrong around the "
                "jump, by less with a smaller time step.".format(
                    self._by_name[reader].title, self._by_name[name].title
                )
            )

    def _cycle_reason(self, cycle: List[str]) -> str:
        """Why sampled blocks forming a same-instant loop are refused."""
        return (
            "sampled blocks feed each other at the same instant ({}), and none of them delays "
            "its input, so the loop has no defined update order".format(", ".join(cycle))
        )

    def _is_sampled_rk4(self, blk: _Block) -> bool:
        return blk.sampled and blk.fn == "Integrator" and self._integrator_method(blk) == "RK4"

    @property
    def _is_new_export(self) -> bool:
        """True for a diagram with a delay, a sampled RK4 or a loop of sampled blocks.

        These were refused, or exported another result, before 2026-12-25.

        Scripts for every other diagram stay byte-identical, so the two fixes in
        ``simulate()`` and ``scope_traces()`` that concern sampled blocks in
        general apply only here; ``tasks/todo.md`` records the rest.
        """
        return bool(self._delays or self._published) or any(
            self._is_sampled_rk4(b) for b in self._sampled
        )

    def _warn(self, message: str) -> None:
        logger.warning(message)
        self.warnings.append(message)

    @staticmethod
    def _holds_state_only(blk: _Block) -> bool:
        """True when a sampled block's output at ``k`` depends on its state only."""
        if blk.fn == "Integrator":
            return True
        return blk.matrices is not None and not np.any(blk.matrices[3] != 0)

    @staticmethod
    def _init_conds(params: Dict[str, Any], n: int) -> List[float]:
        """Initial state padded/truncated to ``n`` (as compile_system does)."""
        ic = np.atleast_1d(np.array(params.get("init_conds", [0.0] * n), dtype=float)).flatten()
        if ic.size < n:
            padded = np.zeros(n)
            padded[: ic.size] = ic
            ic = padded
        elif ic.size > n:
            ic = ic[:n]
        return ic.tolist()

    def _is_d0_state(self, blk: _Block) -> bool:
        """True for strictly-proper state blocks (output = C x, no D u)."""
        if blk.fn not in STATE_FNS or blk.sampled:
            return False
        if blk.matrices is not None:
            return not np.any(blk.matrices[3] != 0)
        return blk.fn == "Integrator"  # PID always feeds through

    # -- ordering ----------------------------------------------------------

    def _execution_order(self) -> List[_Block]:
        """sources -> algebraic/feedthrough -> strictly-proper state blocks."""
        adjacency: Dict[str, List[str]] = {b.name: [] for b in self._blocks}
        for line in self._lines:
            dst = self._by_name[line.dstblock]
            if self._is_d0_state(dst) or dst.sampled or dst.is_delay:
                continue  # not a feedthrough edge: output known from x / held / history
            adjacency[line.srcblock].append(dst.name)

        order_names, cyclic = kahn_topological_order(
            (b.name for b in self._blocks), adjacency, key=lambda n: n
        )

        # Algebraic loops (cycles among the middle blocks) become one unit each,
        # solved inside evaluate() as the compiled solver does
        # (src/diablos/core/engine/compiled_loops.py); ``cyclic`` also holds the blocks
        # downstream of a loop, which order_units places after it.
        ordered = [self._by_name[n] for n in order_names + cyclic]
        # A sampled block only reads its held output inside the RHS, a transport
        # delay only its recorded history: both are sources there.
        sources = [b for b in ordered if b.fn in SOURCE_FNS or b.sampled or b.is_delay]
        source_names = {b.name for b in sources}
        d0_state = [b for b in ordered if self._is_d0_state(b)]
        d0_names = {b.name for b in d0_state}
        middle = [b for b in ordered if b.name not in source_names and b.name not in d0_names]
        self._units = order_units(middle, self._input_map)
        middle = [b for u in self._units for b in (u if isinstance(u, list) else [u])]
        return sources + middle + d0_state

    # -- input lookup ------------------------------------------------------

    def _input_expr(self, blk: _Block, port: int) -> Optional[str]:
        """Variable holding the signal wired into ``port`` (None = unconnected)."""
        dep = self._input_map.get(blk.name, {}).get(port)
        if dep is None:
            return None
        src_name, src_port = dep
        src = self._by_name[src_name]
        return src.port_vars.get(src_port, src.var)

    def _input_or_zero(self, blk: _Block, port: int) -> str:
        return self._input_expr(blk, port) or "0.0"

    def _n_wired_inputs(self, blk: _Block) -> int:
        deps = self._input_map.get(blk.name, {})
        return (max(deps) + 1) if deps else 0

    # -- constants ---------------------------------------------------------

    def _const(self, blk: _Block, param: str, literal: str, comment: str = "") -> str:
        name = self._names.take("{}_{}".format(blk.var, param).upper())
        self._consts.append((self._block_index.get(blk.name, 0), blk.title, name, literal, comment))
        return name

    def _num_const(self, blk: _Block, param: str, value: Any, comment: str = "") -> str:
        return self._const(blk, param, _num(value), comment)

    # -- emission ----------------------------------------------------------

    def _emit_evaluate(self, order: List[_Block]) -> List[str]:
        """Body of the generated ``evaluate(t, x)`` (returns source lines)."""
        out: List[str] = []
        emitted: List[_Block] = []

        # 1. Strictly-proper state outputs, straight from the state vector.
        d0 = [b for b in order if self._is_d0_state(b)]
        out.append("    # --- Strictly-proper state outputs (D = 0), read from x ---")
        if not d0:
            out.append("    # (none)")
        for blk in d0:
            out.append("    # {}".format(blk.title))
            out.extend(self._emit_state_output(blk))
            emitted.append(blk)

        # 2. Sources.
        out.append("")
        out.append("    # --- Sources ---")
        sources = [b for b in order if b.fn in SOURCE_FNS or b.sampled or b.is_delay]
        if not sources:
            out.append("    # (none)")
        for blk in sources:
            if blk.sampled:
                out.append("    # {} (sampled every {} s)".format(blk.title, _num(blk.rate)))
                out.append('    {} = _HELD["{}"]'.format(blk.var, blk.var))
            else:
                out.extend(self._emit_block(blk))
            emitted.append(blk)

        # 3. Algebraic blocks and feedthrough state blocks, in topological order.
        out.append("")
        out.append("    # --- Algebraic blocks and feedthrough (D != 0) state blocks ---")
        emitted_any = False
        for unit in self._units:
            if isinstance(unit, list):
                out.extend(self._emit_loop(unit))
                emitted.extend(b for b in unit if b.fn not in SINK_FNS)
                emitted_any = True
                continue
            blk = unit
            chunk = self._emit_block(blk)
            if chunk:
                out.extend(chunk)
                emitted_any = True
            if blk.fn not in SINK_FNS:
                emitted.append(blk)
        if not emitted_any:
            out.append("    # (none)")

        # 4. Derivatives of the strictly-proper state blocks.
        out.append("")
        out.append("    # --- State derivatives (strictly-proper blocks) ---")
        if not d0:
            out.append("    # (none)")
        for blk in d0:
            out.append("    # {}".format(blk.title))
            out.extend(self._emit_state_derivative(blk))

        # 5. Signal dict (block outputs at this instant).
        out.append("")
        out.append("    signals = {")
        for blk in emitted:
            for port in sorted(blk.port_vars):
                var = blk.port_vars[port]
                out.append('        "{}": {},'.format(var, var))
        out.append("    }")
        out.append("    return dx, signals")
        return out

    def _emit_loop(self, members: List[_Block]) -> List[str]:
        """An algebraic loop as a nested step function solved by ``_solve_loop``.

        The step function takes the loop's internal signals (one per member
        output port feeding another member), runs the members once and returns
        the new values plus every member output; ``_solve_loop`` finds the fixed
        point (scipy ``root``, hybr, warm-started) like the compiled solver.
        """
        self._helpers.add("_solve_loop")
        k = self._n_loops
        self._n_loops += 1
        names = {b.name for b in members}
        slots = sorted(
            {
                dep
                for b in members
                for dep in self._input_map.get(b.name, {}).values()
                if dep[0] in names
            }
        )
        self._loop_sizes.append(len(slots))
        slot_vars = [
            self._by_name[src].port_vars.get(port, self._by_name[src].var) for src, port in slots
        ]
        body: List[str] = []
        for blk in members:
            body.extend("    " + line for line in self._emit_block(blk))
        outputs = []
        for blk in members:
            if blk.fn in SINK_FNS:
                continue
            for port in sorted(blk.port_vars):
                if blk.port_vars[port] not in outputs:
                    outputs.append(blk.port_vars[port])
        fn = "_loop{}".format(k)
        out = [
            "    # Algebraic loop: {}".format(", ".join(b.title for b in members)),
            "    def {}(_parts):".format(fn),
            "        ({},) = _parts".format(", ".join(slot_vars)),
        ]
        out += body
        out += [
            "        return [{}], ({},)".format(", ".join(slot_vars), ", ".join(outputs)),
            "",
            "    ({},) = _solve_loop({}, _LOOP_STATE[{}])".format(", ".join(outputs), fn, k),
        ]
        return out

    # -- per-block emitters -------------------------------------------------

    def _emit_block(self, blk: _Block) -> List[str]:
        fn = blk.fn
        if fn in SINK_FNS:
            return []
        emitter = getattr(self, "_emit_" + fn.lower(), None)
        if emitter is None:
            raise CodegenError("No emitter for supported block {}".format(blk.raw_fn))
        lines = emitter(blk)
        return ["    # {}".format(blk.title)] + lines

    # sources ---------------------------------------------------------------

    def _emit_constant(self, blk: _Block) -> List[str]:
        raw = blk.params.get("value", 0.0)
        if isinstance(raw, (list, tuple, np.ndarray)):
            literal = _array_literal(np.atleast_1d(np.asarray(raw, dtype=float)))
        else:
            literal = _num(raw)
        const = self._const(blk, "value", literal)
        return ["    {} = {}".format(blk.var, const)]

    def _emit_step(self, blk: _Block) -> List[str]:
        # Mirrors compiler_kernels.sources.build_step; 'impulse' and 'pulse' are
        # rejected above.
        step_type = blk.params.get("type", "up")
        if step_type == "constant":
            value = self._num_const(blk, "value", blk.params.get("value", 1.0))
            return ["    {} = {}".format(blk.var, value)]
        delay = self._num_const(blk, "delay", blk.params.get("delay", 0.0))
        value = self._num_const(blk, "value", blk.params.get("value", 1.0))
        self._add_switch_time(delay, blk.params.get("delay", 0.0))
        if step_type == "down":
            return ["    {} = 0.0 if t > {} else {}".format(blk.var, delay, value)]
        return ["    {} = {} if t >= {} else 0.0".format(blk.var, value, delay)]

    def _emit_sine(self, blk: _Block) -> List[str]:
        params = blk.params
        amp = self._num_const(blk, "amplitude", params.get("amplitude", 1.0))
        freq = self._num_const(
            blk, "frequency", params.get("frequency", params.get("omega", 1.0)), "rad/s"
        )
        phase = self._num_const(blk, "phase", params.get("phase", params.get("init_angle", 0.0)))
        bias = self._num_const(blk, "bias", params.get("bias", 0.0))
        return ["    {} = {} * np.sin({} * t + {}) + {}".format(blk.var, amp, freq, phase, bias)]

    def _emit_ramp(self, blk: _Block) -> List[str]:
        slope_val = float(blk.params.get("slope", 1.0))
        slope = self._num_const(blk, "slope", slope_val)
        delay = self._num_const(blk, "delay", blk.params.get("delay", 0.0))
        if slope_val != 0:
            self._add_switch_time(delay, blk.params.get("delay", 0.0))
        if slope_val > 0:
            return ["    {} = max(0.0, {} * (t - {}))".format(blk.var, slope, delay)]
        if slope_val < 0:
            return ["    {} = min(0.0, {} * (t - {}))".format(blk.var, slope, delay)]
        return ["    {} = 0.0".format(blk.var)]

    def _add_switch_time(self, const: str, value: Any) -> None:
        """Record a source's switching instant (``const`` names its value).

        Mirrors the monotonic time events ``t - delay`` of ``events_step`` /
        ``events_ramp``: the compiled path stops the solver exactly there.
        """
        if self._is_finite(value) and const not in self._switch_consts:
            self._switch_consts.append(const)

    @staticmethod
    def _is_finite(value: Any) -> bool:
        try:
            return bool(np.isfinite(float(value)))
        except (TypeError, ValueError):
            return False

    # algebraic -------------------------------------------------------------

    def _emit_gain(self, blk: _Block) -> List[str]:
        gain = self._num_const(blk, "gain", blk.params.get("gain", 1.0))
        return ["    {} = {} * {}".format(blk.var, self._input_or_zero(blk, 0), gain)]

    def _emit_sum(self, blk: _Block) -> List[str]:
        signs = blk.params.get("sign", blk.params.get("inputs", "++"))
        n_terms = max(len(signs), self._n_wired_inputs(blk))
        terms = []
        for i in range(n_terms):
            sign = signs[i] if i < len(signs) else "+"
            src = self._input_expr(blk, i)
            if src is None:
                continue  # unconnected port contributes 0.0
            terms.append(("-" if sign == "-" else "+", src))
        if not terms:
            return ["    {} = 0.0".format(blk.var)]
        first_sign, first_src = terms[0]
        expr = ("-" + first_src) if first_sign == "-" else first_src
        for sign, src in terms[1:]:
            expr += " {} {}".format(sign, src)
        return ["    {} = {}".format(blk.var, expr)]

    def _emit_product(self, blk: _Block) -> List[str]:
        ops = blk.params.get("ops", "**")
        n_terms = max(len(ops), self._n_wired_inputs(blk))
        expr = "1.0"
        for i in range(n_terms):
            op = ops[i] if i < len(ops) else "*"
            src = self._input_or_zero(blk, i)
            if op == "/":
                self._helpers.add("_safe_div")
                expr = "_safe_div({}, {})".format(expr, src)
            else:
                expr = "{} * {}".format(expr, src)
        if expr.startswith("1.0 * "):
            expr = expr[len("1.0 * ") :]
        return ["    {} = {}".format(blk.var, expr)]

    def _emit_sgprod(self, blk: _Block) -> List[str]:
        n_terms = self._n_wired_inputs(blk)
        if not n_terms:
            return ["    {} = 1.0".format(blk.var)]
        factors = [self._input_or_zero(blk, i) for i in range(n_terms)]
        return ["    {} = {}".format(blk.var, " * ".join(factors))]

    _emit_sigproduct = _emit_sgprod

    def _emit_abs(self, blk: _Block) -> List[str]:
        # events_abs: the input's zero crossing, a state-dependent event.
        if self._input_expr(blk, 0) is not None:
            self._cap_step = True
            self._corners.append((blk, "0.0"))
        return ["    {} = abs({})".format(blk.var, self._input_or_zero(blk, 0))]

    _emit_absblock = _emit_abs

    def _emit_saturation(self, blk: _Block) -> List[str]:
        lower = self._num_const(blk, "min", blk.params.get("min", -np.inf))
        upper = self._num_const(blk, "max", blk.params.get("max", np.inf))
        # events_saturation: each finite clip level is a state-dependent event.
        if self._input_expr(blk, 0) is not None:
            for level, key, default in ((lower, "min", -np.inf), (upper, "max", np.inf)):
                if np.isfinite(float(blk.params.get(key, default))):
                    self._cap_step = True
                    self._corners.append((blk, level))
        return [
            "    {} = np.clip({}, {}, {})".format(
                blk.var, self._input_or_zero(blk, 0), lower, upper
            )
        ]

    # transport delay --------------------------------------------------------

    def _emit_transportdelay(self, blk: _Block) -> List[str]:
        """Mirrors ``compiled_delays.build_delay``: a read of recorded history.

        ``_DELAYS`` rows are built by :meth:`_delay_source`, once every input
        variable name is allocated.
        """
        blk.delay_index = len(self._delay_rows)
        tau = self._num_const(blk, "delay_time", blk.params.get("delay_time", 0.1), "delay [s]")
        initial = self._num_const(
            blk,
            "initial_value",
            blk.params.get("initial_value", 0.0),
            "output until the delay has elapsed",
        )
        self._delay_rows.append((blk, tau, initial))
        return ["    {} = _delayed({}, t - {})".format(blk.var, blk.delay_index, tau)]

    # routing ---------------------------------------------------------------

    def _emit_mux(self, blk: _Block) -> List[str]:
        n_terms = self._n_wired_inputs(blk) or blk.in_ports
        parts = [self._input_or_zero(blk, i) for i in range(n_terms)]
        return ["    {} = np.array([{}])".format(blk.var, ", ".join(parts) if parts else "0.0")]

    def _emit_demux(self, blk: _Block) -> List[str]:
        width = int(blk.params.get("output_shape", 1) or 1)
        width = max(width, 1)
        n_out = int(blk.params.get("_outputs_", blk.out_ports) or 1)
        n_out = max(n_out, 1)
        tmp = "_{}_in".format(blk.var)
        lines = [
            "    {} = np.atleast_1d(np.asarray({}, dtype=float)).ravel()".format(
                tmp, self._input_or_zero(blk, 0)
            )
        ]
        for port in range(n_out):
            if port not in blk.port_vars:
                blk.port_vars[port] = self._names.take("{}_out{}".format(blk.var, port))
            lines.append(
                "    {} = {}[{}:{}]".format(
                    blk.port_vars[port], tmp, port * width, (port + 1) * width
                )
            )
        return lines

    # state blocks -----------------------------------------------------------

    def _slice(self, blk: _Block) -> str:
        start, size = blk.state
        return "x[{}:{}]".format(start, start + size)

    def _emit_state_output(self, blk: _Block) -> List[str]:
        """Output of a strictly-proper state block, pre-populated from x."""
        start, size = blk.state
        if blk.fn == "Integrator":
            if size == 1:
                return ["    {} = x[{}]".format(blk.var, start)]
            return ["    {} = {}".format(blk.var, self._slice(blk))]
        C = self._matrix_const(blk, "C")
        expr = "{} @ {}.reshape(-1, 1)".format(C, self._slice(blk))
        if blk.matrices[2].shape[0] == 1:
            return ["    {} = ({}).item()".format(blk.var, expr)]
        return ["    {} = ({}).ravel()".format(blk.var, expr)]

    def _emit_state_derivative(self, blk: _Block) -> List[str]:
        start, size = blk.state
        if blk.fn == "Integrator":
            src = self._input_or_zero(blk, 0)
            if size == 1:
                self._helpers.add("_scalar")
                return ["    dx[{}] = _scalar({})".format(start, src)]
            return ["    dx[{}:{}] = np.atleast_1d({}).ravel()".format(start, start + size, src)]
        A = self._matrix_const(blk, "A")
        B = self._matrix_const(blk, "B")
        u_var = "_{}_u".format(blk.var)
        lines = self._emit_input_vector(blk, u_var)
        lines.append(
            "    dx[{}:{}] = ({} @ {}.reshape(-1, 1) + {} @ {}).ravel()".format(
                start, start + size, A, self._slice(blk), B, u_var
            )
        )
        return lines

    def _emit_statespace(self, blk: _Block) -> List[str]:
        """Feedthrough (D != 0) state block: output and derivative together."""
        start, size = blk.state
        A = self._matrix_const(blk, "A")
        B = self._matrix_const(blk, "B")
        C = self._matrix_const(blk, "C")
        D = self._matrix_const(blk, "D")
        u_var = "_{}_u".format(blk.var)
        x_var = "_{}_x".format(blk.var)
        lines = self._emit_input_vector(blk, u_var)
        lines.append("    {} = {}.reshape(-1, 1)".format(x_var, self._slice(blk)))
        out_expr = "{} @ {} + {} @ {}".format(C, x_var, D, u_var)
        if blk.matrices[2].shape[0] == 1:
            lines.append("    {} = ({}).item()".format(blk.var, out_expr))
        else:
            lines.append("    {} = ({}).ravel()".format(blk.var, out_expr))
        lines.append(
            "    dx[{}:{}] = ({} @ {} + {} @ {}).ravel()".format(
                start, start + size, A, x_var, B, u_var
            )
        )
        return lines

    _emit_transferfcn = _emit_statespace

    def _emit_input_vector(self, blk: _Block, u_var: str) -> List[str]:
        """Assemble the ``u`` column vector for a state-space style block."""
        B = blk.matrices[1]
        n_inputs = B.shape[1]
        if n_inputs == 1:
            return [
                "    {} = np.atleast_1d({}).reshape(-1, 1)".format(
                    u_var, self._input_or_zero(blk, 0)
                )
            ]
        self._helpers.add("_pack_inputs")
        n_ports = max(self._n_wired_inputs(blk), blk.in_ports, n_inputs)
        parts = [self._input_expr(blk, i) or "None" for i in range(n_ports)]
        return ["    {} = _pack_inputs([{}], {})".format(u_var, ", ".join(parts), n_inputs)]

    def _emit_pid(self, blk: _Block) -> List[str]:
        start, _ = blk.state
        params = blk.params
        kp = self._num_const(blk, "kp", params.get("Kp", 1.0))
        ki = self._num_const(blk, "ki", params.get("Ki", 0.0))
        kd = self._num_const(blk, "kd", params.get("Kd", 0.0))
        n_filt = self._num_const(blk, "n", params.get("N", 20.0), "derivative filter pole")
        u_min = self._num_const(blk, "umin", params.get("u_min", -np.inf))
        u_max = self._num_const(blk, "umax", params.get("u_max", np.inf))
        method = params.get("anti_windup", "clamping")
        kb = (
            self._num_const(blk, "kb", params.get("kb", 1.0), "anti-windup tracking gain")
            if method == "back_calculation" and float(params.get("Ki", 0.0)) != 0
            else None
        )

        self._helpers.add("_scalar")
        sp = self._input_expr(blk, 0)
        meas = self._input_expr(blk, 1)
        v = blk.var
        lines = [
            "    _{}_e = {} - {}".format(
                v,
                "float(_scalar({}))".format(sp) if sp else "0.0",
                "float(_scalar({}))".format(meas) if meas else "0.0",
            ),
            "    _{}_xi = x[{}]".format(v, start),
            "    _{}_xd = x[{}]".format(v, start + 1),
            "    _{v}_dxi = _{v}_e".format(v=v),
            "    _{v}_dxd = {n} * (_{v}_e - _{v}_xd)".format(v=v, n=n_filt),
            "    _{v}_u = {kp} * _{v}_e + {ki} * _{v}_xi + {kd} * _{v}_dxd".format(
                v=v, kp=kp, ki=ki, kd=kd
            ),
            "    {} = np.clip(_{}_u, {}, {})".format(v, v, u_min, u_max),
        ]
        if method == "none":
            lines.append("    # anti-windup: none")
        elif method == "back_calculation":
            if float(params.get("Ki", 0.0)) != 0:
                lines += [
                    "    # anti-windup: back-calculation, dI/dt = Ki*e + Kb*(u_sat - u)",
                    "    _{v}_dxi = _{v}_e + {kb} * ({v} - _{v}_u) / {ki}".format(
                        v=v, kb=kb, ki=ki
                    ),
                ]
        else:
            lines += [
                "    # anti-windup: freeze the integrator while the output is saturated",
                "    if (_{v}_u > {hi} and _{v}_e > 0) or (_{v}_u < {lo} and _{v}_e < 0):".format(
                    v=v, hi=u_max, lo=u_min
                ),
                "        _{}_dxi = 0.0".format(v),
            ]
        lines += [
            "    dx[{}] = _{}_dxi".format(start, v),
            "    dx[{}] = _{}_dxd".format(start + 1, v),
        ]
        return lines

    # sampled-block updates ----------------------------------------------------

    def _rate_const(self, blk: _Block) -> str:
        """The block's ``<VAR>_TS`` sample-time constant (emitted once)."""
        cache = self._matrix_names.setdefault(blk.name, {})
        if "ts" not in cache:
            cache["ts"] = self._num_const(blk, "ts", blk.rate, "sample time [s]")
        return cache["ts"]

    def _sampled_source(self) -> List[str]:
        """Holders, update functions, schedule and hook of the sampled blocks."""
        src = [
            "# Held output and internal state of each sampled block. A sampled block",
            "# changes only at its sample instants k*Ts; between them evaluate() reads",
            "# the value it holds. HELD_HISTORY records the held values after each",
            "# instant, so scope_traces() shows the value that held at every output time.",
            "_HELD = {}",
            "_DSTATE = {}",
            "HELD_HISTORY = []",
            "",
            "",
            "def reset_sampled():",
            '    """Back to the start of a run: nothing sampled yet, outputs 0."""',
            "    _HELD.clear()",
            "    _DSTATE.clear()",
            "    del HELD_HISTORY[:]",
        ]
        for blk in self._sampled:
            src.append('    _HELD["{}"] = 0.0'.format(blk.var))
            if blk.name in self._dstate_init:
                src.append('    _DSTATE["{}"] = {}'.format(blk.var, self._dstate_init[blk.name]))
        src += ["", ""]
        for blk in self._sampled:
            src += self._emit_sample_update(blk) + ["", ""]
        src += [
            "# Updates at a shared instant run feeders first, each on a fresh",
            "# evaluation, so a block downstream of a ZOH latches its new sample.",
            "SAMPLED = [",
        ]
        for blk in self._sampled:
            src.append("    ({}, _sample_{}),".format(self._rate_const(blk), blk.var))
        src += [
            "]",
            "",
            "",
        ]
        publish = []
        if self._published:
            src += self._emit_published()
            publish = [
                "    for ts, output in PUBLISHED:",
                "        if abs(t - round(t / ts) * ts) <= tol:",
                "            output()",
            ]
        src += self._instants_source() + [
            "",
            "",
            "def sample_hook(t, x, tol):",
            '    """Update every sampled block due at ``t`` and record the held values."""',
            *publish,
            "    for ts, update in SAMPLED:",
            "        if abs(t - round(t / ts) * ts) <= tol:",
            "            update(t, evaluate(t, x)[1])",
            "    HELD_HISTORY.append((t, dict(_HELD)))",
        ]
        return src

    def _instants_source(self) -> List[str]:
        """``sample_instants``: where the solve stops, as ``sample_schedule``."""
        what, periods = "Every k*Ts", "ts, _ in SAMPLED"
        if self._delays:
            taus = "[tau for _, tau, _, _ in _DELAYS]"
            if self._sampled:
                what, periods = (
                    "Every k*Ts and k*tau",
                    "ts in [ts for ts, _ in SAMPLED] + " + taus,
                )
            else:
                what, periods = "Every k*tau", "ts in " + taus
        return [
            "def sample_instants(t_end, t_grid):",
            '    """{} in (0, t_end], merged and snapped onto the output grid."""'.format(what),
            "    tol = 1e-9 * (abs(t_end) or 1.0)",
            "    times = []",
            "    for {}:".format(periods),
            "        k = np.arange(1, int(np.floor(t_end / ts + 1e-9)) + 1)",
            "        times.extend(k * ts)",
            "    merged = []",
            "    for t in sorted(times):",
            "        if t <= tol:",
            "            continue",
            "        j = int(np.searchsorted(t_grid, t))",
            "        for cand in (j - 1, j):",
            "            if 0 <= cand < t_grid.size and abs(t_grid[cand] - t) <= tol:",
            "                t = float(t_grid[cand])",
            "                break",
            "        t = min(t, t_end)",
            "        if not merged or t - merged[-1] > tol:",
            "            merged.append(t)",
            "    return np.asarray(merged)",
        ]

    @staticmethod
    def _corner_times_source() -> List[str]:
        """``_corner_times``: the crossings ``events_saturation``/``events_abs`` locate."""
        return [
            "def _corner_times(dense, nodes, signals):",
            '    """Times inside the segment where a signal of _CORNERS reaches or leaves its level."""',
            "    found = []",
            "    for key, level in _CORNERS:",
            "        gaps = [np.ravel(np.asarray(s[key], dtype=float)) - level for s in signals]",
            "        for a, b, left, right in zip(nodes[:-1], nodes[1:], gaps[:-1], gaps[1:]):",
            "            for i, (ga, gb) in enumerate(zip(*np.broadcast_arrays(left, right))):",
            "                if (ga > 0 and gb > 0) or (ga < 0 and gb < 0) or ga == gb:",
            "                    continue",
            "                # A signal can also jump onto its level, or off it: count the level",
            "                # as the far side, so that the root is the instant of the jump.",
            "                on_level = -(ga or gb)",
            "",
            "                def gap(t):",
            "                    if t in (a, b):",
            "                        return (ga if t == a else gb) or on_level",
            "                    value = np.ravel(evaluate(t, dense(t))[1][key])",
            "                    return float(value[min(i, value.size - 1)]) - level or on_level",
            "",
            '                found.append(float(brentq(gap, a, b, xtol=1e-5 * _HISTORY["tol"])))',
            "    cuts = []",
            "    for t in sorted(found):",
            '        if nodes[0] < t < nodes[-1] and (not cuts or t - cuts[-1] > 0.1 * _HISTORY["tol"]):',
            "            cuts.append(t)",
            "    return cuts",
        ]

    def _delay_source(self) -> List[str]:
        """Recorded inputs of the delays, transcribed from ``DelayHistory``."""
        src = [
            "# (block, delay tau, output until tau has elapsed, input signal). The solve",
            "# stops at every k*tau, so t - tau always falls in a finished segment. After",
            "# each segment the delayed inputs are stored as a cubic spline through the",
            "# solver's dense output; _delayed() reads it back.",
            "_DELAYS = [",
        ]
        for blk, tau, initial in self._delay_rows:
            source = self._input_expr(blk, 0)
            src.append(
                '    ("{}", {}, {}, {}),'.format(
                    blk.var, tau, initial, '"{}"'.format(source) if source else "None"
                )
            )
        src += ["]", "_HISTORY = {}"]
        if self._corners:
            src += [
                "# (signal, level): crossing the level puts a corner in the output of a",
                "# Saturation or Abs, which a cubic spline must not run across.",
                "_CORNERS = [",
            ]
            for blk, level in self._corners:
                src.append('    ("{}", {}),'.format(self._input_expr(blk, 0), level))
            src += ["]"]
        src += [
            "",
            "",
            "def _reset_delays(t_end, dt):",
            '    """Back to the start of a run: no history recorded yet."""',
            "    _HISTORY.update(starts=[], ends=[], segments=[], slices=None, last=(None, None))",
            "    _HISTORY.update(tol=1e-9 * (abs(t_end) or 1.0), dt=dt)",
            "",
            "",
            "_reset_delays(T_END, DT)",
            "",
            "",
            "def _delay_inputs(signals):",
            '    """The delayed inputs, side by side in one row."""',
            "    parts = [",
            "        np.ravel(np.asarray(signals[key] if key else 0.0, dtype=float))",
            "        for _, _, _, key in _DELAYS",
            "    ]",
            '    if _HISTORY["slices"] is None:',
            "        stops = np.cumsum([p.size for p in parts])",
            '        _HISTORY["slices"] = [slice(e - p.size, e) for p, e in zip(parts, stops)]',
            "    return np.concatenate(parts)",
            "",
            "",
        ]
        if self._corners:
            src += self._corner_times_source() + ["", ""]
        src += [
            "def _record_segment(dense):",
            '    """Store the delayed inputs over the segment ``dense`` interpolates."""',
            "    ts = np.asarray(dense.ts, dtype=float)",
            "    if ts.size < 2 or ts[-1] <= ts[0]:",
            "        return",
            "    nodes = []",
            "    for a, b in zip(ts[:-1], ts[1:]):",
            '        n = max({n}, int(np.ceil({n} * (b - a) / _HISTORY["dt"])))'.format(
                n=NODES_PER_DT
            ),
            "        nodes.append(a + (b - a) * np.arange(n) / n)",
            "    # The last node sits just inside the segment: a source that jumps at its",
            "    # end already reads the new value there, and the spline would ring.",
            "    inside = max(1e-9 * (ts[-1] - ts[-2]), 4 * np.spacing(abs(ts[-1])))",
            "    nodes = np.unique(np.concatenate(nodes + [[ts[-1] - inside]]))",
            "    states = np.atleast_2d(dense(nodes))",
            "    signals = [evaluate(float(t), states[:, j])[1] for j, t in enumerate(nodes)]",
            "    rows = [_delay_inputs(s) for s in signals]",
            "    start = float(ts[0])",
        ]
        if self._segments_at_switches:
            src += [
                "    # Exactly tau after a source switches, the delay still gives the value",
                "    # before the jump (DiaBloS restarts its solver 1e-11 of the run later).",
                '    if any(abs(start - t) <= _HISTORY["tol"] for t in SWITCH_TIMES):',
                '        start += 1e-2 * _HISTORY["tol"]',
            ]
        if self._corners:
            src += [
                "    # One spline per smooth piece. The input can jump at a cut, so the pieces on",
                "    # either side end on a value from their own side. Nodes next to a cut are",
                "    # dropped: spacing far below dt would amplify rounding.",
                "    cuts = _corner_times(dense, nodes, signals)",
                "    known = dict(zip(nodes.tolist(), rows))",
                '    near, side = 1e-3 * _HISTORY["dt"], 1e-2 * _HISTORY["tol"]',
                "    left = float(nodes[0])",
                "    for k, cut in enumerate(cuts + [None]):",
                "        right = float(nodes[-1]) if cut is None else cut - side",
                "        if right > left:",
                "            inner = [",
                "                t",
                "                for t in known",
                "                if left < t < right and all(abs(t - c) > near for c in cuts)",
                "            ]",
                "            piece = [left] + inner + [right]",
                "            values = [",
                "                known[t] if t in known else _delay_inputs(evaluate(t, dense(t))[1])",
                "                for t in piece",
                "            ]",
                "            segment = CubicSpline(piece, np.asarray(values), axis=0)",
                "        elif k == 0:",
                "            segment = rows[0]  # the first cut is right behind the start",
                "        else:",
                "            break  # the last cut is right before the end",
                '        _HISTORY["starts"].append(start if k == 0 else left)',
                '        _HISTORY["ends"].append(right if cut is None else cut + side)',
                '        _HISTORY["segments"].append(segment)',
                "        if cut is not None:",
                "            left = cut + side",
                '    _HISTORY["ends"][-1] = float(ts[-1])',
            ]
        else:
            src += [
                '    _HISTORY["starts"].append(start)',
                '    _HISTORY["ends"].append(float(ts[-1]))',
                '    _HISTORY["segments"].append(',
                "        rows[0] if len(rows) < 2 else CubicSpline(nodes, np.asarray(rows), axis=0)",
                "    )",
            ]
        src += [
            '    _HISTORY["last"] = (None, None)',
            "",
            "",
            "def _delayed(i, q):",
            '    """Input of delay ``i`` at the earlier time ``q`` (its initial value up to 0)."""',
            '    if q <= _HISTORY["tol"]:',
            "        return np.atleast_1d(float(_DELAYS[i][2]))",
            '    if _HISTORY["last"][0] != q:',
            '        starts, ends = _HISTORY["starts"], _HISTORY["ends"]',
            "        j = bisect_right(starts, q) - 1",
            '        if j < 0 or q > ends[j] + _HISTORY["tol"]:',
            '            raise RuntimeError("delay history read at t={:.6g}, not integrated yet".format(q))',
            '        row = _HISTORY["segments"][j]',
            "        if not isinstance(row, np.ndarray):",
            "            row = row(min(max(q, starts[j]), ends[j]))",
            '        _HISTORY["last"] = (q, row)',
            '    return np.array(_HISTORY["last"][1][_HISTORY["slices"][i]], dtype=float)',
        ]
        return src

    def _signal_ref(self, blk: _Block, port: int) -> Optional[str]:
        """``signals["<var>"]`` for the signal wired into ``port``, or None."""
        src = self._input_expr(blk, port)
        return 'signals["{}"]'.format(src) if src else None

    def _emit_published(self) -> List[str]:
        """``PUBLISHED``: outputs that depend on a state only, latched before the updates."""
        src = []
        for blk in self._published:
            v = blk.var
            value = 's["out"]'
            if blk.fn == "Integrator":
                if self._is_sampled_rk4(blk):
                    value = 's["aux"] if s["stage"] else s["out"]'
                body = ['    _HELD["{}"] = np.array({}, dtype=float)'.format(v, value)]
            else:
                body = [
                    '    y = {} @ s["x"]'.format(self._matrix_const(blk, "C")),
                    '    _HELD["{}"] = np.array(y.item() if y.size == 1 else y.flatten())'.format(
                        v
                    ),
                ]
            src += [
                "def _output_{}():".format(v),
                '    """{}: its output at an instant, from its state alone."""'.format(blk.title),
                '    s = _DSTATE["{}"]'.format(v),
                *body,
                "",
                "",
            ]
        src += [
            "# These outputs do not depend on the input of the same instant. They are",
            "# latched first, so a loop of sampled blocks reads the present ones.",
            "PUBLISHED = [",
            *(
                "    ({}, _output_{}),".format(self._rate_const(blk), blk.var)
                for blk in self._published
            ),
            "]",
            "",
            "",
        ]
        return src

    def _emit_sample_update(self, blk: _Block) -> List[str]:
        """``_sample_<var>(t, signals)``: one sample of ``blk`` at instant ``t``.

        ``signals`` is the diagram evaluated at ``t`` with every block that
        updated before this one already holding its new sample.
        """
        v = blk.var
        head = [
            "def _sample_{}(t, signals):".format(v),
            '    """{} at a sample instant."""'.format(blk.title),
        ]
        fn = blk.fn
        if fn == "Zeroorderhold":
            src = self._signal_ref(blk, 0) or "0.0"
            body = [
                '    _HELD["{}"] = np.atleast_1d(np.asarray({}, dtype=float)).flatten()'.format(
                    v, src
                ),
            ]
        elif fn in ("Discretetranfn", "Discretestatespace", "TransferFcn", "StateSpace"):
            self._helpers.add("_column")
            A, B, C, D = (self._matrix_const(blk, w) for w in "ABCD")
            n_in = blk.matrices[1].shape[1]
            body = [
                '    s = _DSTATE["{}"]'.format(v),
                "    u = _column({}, {})".format(self._signal_ref(blk, 0) or "0.0", n_in),
                '    y = {} @ s["x"] + {} @ u'.format(C, D),
                '    s["x"] = {} @ s["x"] + {} @ u'.format(A, B),
                '    _HELD["{}"] = np.array(y.item() if y.size == 1 else y.flatten())'.format(v),
            ]
        elif fn == "Integrator":
            ts = self._rate_const(blk)
            method = self._integrator_method(blk)
            src = self._signal_ref(blk, 0)
            if src is None:
                raise CodegenError("{} has no input".format(blk.title))
            if self._integrator_method(blk) == "RK4":
                return head + self._emit_sampled_rk4(blk, ts, src)
            step = {
                "FWD_EULER": "{ts} * u",
                "SOLVE_IVP": "{ts} * u",
                "BWD_EULER": '{ts} * s["prev"]',
                "TUSTIN": '0.5 * {ts} * (u + s["prev"])',
            }[method].format(ts=ts)
            body = [
                '    s = _DSTATE["{}"]'.format(v),
                "    u = np.atleast_1d(np.asarray({}, dtype=float)).copy()".format(src),
                '    held = s["out"]  # the output before this sample\'s update',
                '    if s["mem"].shape != u.shape:',
                '        if s["mem"].size != 1:',
                "            raise RuntimeError({})".format(
                    _str_literal(blk.name + ": input dimension mismatch")
                ),
                '        s["mem"] = np.full(u.shape, s["mem"].item())',
                '    s["mem"] = s["mem"] + {}  # method {}'.format(step, method),
                '    s["prev"] = u',
                '    s["out"] = s["mem"].copy()',
                '    _HELD["{}"] = np.array(held, dtype=float)'.format(v),
            ]
        elif fn == "PID":
            body = self._emit_sampled_pid(blk)
        elif fn == "Deriv":
            src = self._signal_ref(blk, 0)
            body = ['    s = _DSTATE["{}"]'.format(v), '    if s["first"]:']
            body += [
                "        s['i_old'] = np.array({}, dtype=float)".format(src or "np.zeros(1)"),
                "        s['t_old'] = t",
                "        s['didt'] = np.zeros_like(s['i_old'])",
                "        s['first'] = False",
            ]
            if src is None:
                body += ['    _HELD["{}"] = np.array(s["didt"])'.format(v)]
            else:
                body += [
                    "    elif abs(t - s['t_old']) < 1e-12:",
                    "        s['i_old'] = np.array({}, dtype=float)".format(src),
                    "    else:",
                    "        u = np.array({}, dtype=float)".format(src),
                    "        s['didt'] = (u - s['i_old']) / (t - s['t_old'])",
                    "        s['t_old'] = t",
                    "        s['i_old'] = u",
                    '    _HELD["{}"] = np.array(s["didt"])'.format(v),
                ]
        else:  # pragma: no cover - _check_supported admits nothing else
            raise CodegenError("No sampled emitter for {}".format(blk.raw_fn))
        return head + body

    def _emit_sampled_rk4(self, blk: _Block, ts: str, src: str) -> List[str]:
        """src/diablos/blocks/integrator.py, method RK4, called once per sample.

        The block takes one Runge-Kutta stage per call and holds the stage
        state in between, so its integral moves by one Ts every four samples.
        The app does the same on both solvers; the warning says so because the
        result is not the integral of the input over elapsed time.
        """
        message = (
            "{}: a sampled Integrator with method RK4 takes one of its four stages per "
            "sample, so in the app and in the exported script it advances by one sample "
            "time every four samples; use FWD_EULER or TUSTIN to integrate over elapsed "
            "time.".format(blk.title)
        )
        self._warn(message)
        v = blk.var
        return [
            '    s = _DSTATE["{}"]'.format(v),
            "    u = np.atleast_1d(np.asarray({}, dtype=float)).copy()".format(src),
            "    # method RK4: one stage per sample, holding the stage state in between, so",
            "    # the integral advances by one Ts every four samples (as DiaBloS runs it).",
            '    stage = s["stage"]',
            '    held = s["aux"] if stage else s["out"]',
            '    if s["mem"].shape != u.shape:',
            '        if s["mem"].size != 1:',
            "            raise RuntimeError({})".format(
                _str_literal(blk.name + ": input dimension mismatch")
            ),
            '        s["mem"] = np.full(u.shape, s["mem"].item())',
            '    s["K"][stage] = {} * u'.format(ts),
            '    k1, k2, k3, k4 = s["K"]',
            "    if stage == 0:",
            '        s["aux"] = s["mem"] + 0.5 * k1',
            "    elif stage == 1:",
            '        s["aux"] = s["mem"] + 0.5 * k2',
            "    elif stage == 2:",
            '        s["aux"] = s["mem"] + k3',
            "    else:",
            '        s["mem"] = s["mem"] + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)',
            '        s["out"] = s["mem"].copy()',
            '    s["stage"] = (stage + 1) % 4',
            '    _HELD["{}"] = np.array(held, dtype=float)'.format(v),
        ]

    def _emit_sampled_pid(self, blk: _Block) -> List[str]:
        """src/diablos/blocks/pid.py at a sample instant: backward-Euler filter, Ts steps."""
        v = blk.var
        params = blk.params
        sp = self._signal_ref(blk, 0)
        if sp is None:
            # Without a setpoint input the block only reports its last output.
            return ['    _HELD["{}"] = np.atleast_1d(_DSTATE["{}"]["last"])'.format(v, v)]
        meas = self._signal_ref(blk, 1)
        self._helpers.add("_first")
        ts = self._rate_const(blk)
        kp = self._num_const(blk, "kp", params.get("Kp", 0.0))
        ki = self._num_const(blk, "ki", params.get("Ki", 0.0))
        kd = self._num_const(blk, "kd", params.get("Kd", 0.0))
        n_filt = self._num_const(blk, "n", params.get("N", 20.0), "derivative filter pole")
        u_min = self._num_const(blk, "umin", params.get("u_min", -np.inf))
        u_max = self._num_const(blk, "umax", params.get("u_max", np.inf))
        method = params.get("anti_windup", "clamping")
        lines = [
            '    s = _DSTATE["{}"]'.format(v),
            "    e = _first({}) - {}".format(sp, "_first({})".format(meas) if meas else "0.0"),
            '    first = s["first"]',
            "    if first:",
            '        s["int"] = 0.0',
            '        s["xd"] = 0.0',
            '        s["first"] = False',
            "    d_int = e * {} if not first else 0.0".format(ts),
            '    xd = (s["xd"] + {n} * {ts} * e) / (1.0 + {n} * {ts})'.format(n=n_filt, ts=ts),
            '    s["xd"] = xd',
            '    u_unsat = {kp} * e + {ki} * (s["int"] + d_int) + {kd} * {n} * (e - xd)'.format(
                kp=kp, ki=ki, kd=kd, n=n_filt
            ),
            "    u = min(max(u_unsat, {}), {})".format(u_min, u_max),
        ]
        if method == "back_calculation":
            if float(params.get("Ki", 0.0)) != 0:
                kb = self._num_const(blk, "kb", params.get("kb", 1.0), "anti-windup tracking gain")
                lines.append("    d_int += {} * (u - u_unsat) / {} * {}".format(kb, ki, ts))
        elif method != "none":
            lines += [
                "    if (u_unsat > {hi} and e > 0) or (u_unsat < {lo} and e < 0):".format(
                    hi=u_max, lo=u_min
                ),
                "        d_int = 0.0",
            ]
        lines += [
            '    s["int"] += d_int',
            '    s["last"] = float(u)',
            '    _HELD["{}"] = np.atleast_1d(np.asarray(u, dtype=float))'.format(v),
        ]
        return lines

    def _matrix_const(self, blk: _Block, which: str) -> str:
        """Emit (once) the A/B/C/D constant for a state block and return its name."""
        cache = self._matrix_names.setdefault(blk.name, {})
        if which in cache:
            return cache[which]
        idx = "ABCD".index(which)
        mat = np.atleast_2d(np.asarray(blk.matrices[idx], dtype=float))
        name = self._names.take("{}_{}".format(which, blk.var))
        self._consts.append(
            (
                self._block_index.get(blk.name, 0),
                blk.title,
                name,
                _array_literal(mat),
                "{} matrix".format(which),
            )
        )
        cache[which] = name
        return name

    # -- scopes --------------------------------------------------------------

    def _scope_specs(self) -> List[Dict[str, Any]]:
        specs = []
        for blk in self._blocks:
            if blk.fn != "Scope":
                continue
            n_inputs = blk.in_ports or 1
            sources = [self._input_expr(blk, port) for port in range(n_inputs)]
            raw = blk.params.get("labels", "")
            labels: List[str] = []
            if isinstance(raw, str) and raw and raw != "default":
                # The engine strips *all* spaces before splitting; mirror it so
                # the exported column names match a headless run exactly.
                labels = [lab.strip() for lab in raw.replace(" ", "").split(",") if lab.strip()]
            specs.append(
                {
                    "name": blk.name,
                    "title": str(blk.params.get("title", "") or blk.label or blk.name),
                    "sources": sources,
                    "labels": labels,
                }
            )
        return specs

    # -- assembly ------------------------------------------------------------

    def _assemble(self, evaluate_body: List[str]) -> str:
        out: List[str] = []
        add = out.append

        n_blocks = len(self._blocks)
        n_lines = len(self._lines)
        diagram = _plain_text(os.path.basename(str(self.diagram_name)))
        script_name = (os.path.splitext(diagram)[0] or "model") + ".py"

        add('"""Standalone simulation exported from DiaBloS Modern.')
        add("")
        add("Source diagram: {} ({} blocks, {} connections).".format(diagram, n_blocks, n_lines))
        add("")
        add("The diagram is compiled to a single ODE and integrated with")
        add("scipy.integrate.solve_ivp, matching DiaBloS' compiled (fast) solver.")
        if self._sampled:
            add("Sampled blocks hold their output between sample instants; the solver")
            add("stops exactly at each instant, where their difference equations run.")
        if self._delays:
            add("Transport delays read their input's recorded history; the solver also")
            add("stops at every multiple of each delay (method of steps).")
        add("Requires numpy and scipy; matplotlib is only needed for the plots.")
        add("")
        add("Usage:")
        add("    python {}                # simulate and plot".format(script_name))
        add(
            "    python {} --no-plot      # headless (also honours DIABLOS_NO_PLOT=1)".format(
                script_name
            )
        )
        add(
            "    python {} --out run.csv  # write the Scope traces to CSV or NPZ".format(
                script_name
            )
        )
        add('"""')
        add("")
        add("import argparse")
        add("import os")
        add("import sys")
        if self._delays:
            add("from bisect import bisect_right")
        add("")
        add("import numpy as np")
        add("from scipy.integrate import solve_ivp")
        if self._delays:
            add("from scipy.interpolate import CubicSpline")
            if self._corners:
                add("from scipy.optimize import brentq")
        add("")
        add("")
        add("# ==========================================================================")
        add("# Simulation settings")
        add("# ==========================================================================")
        add("")
        add("T_END = {}      # simulation duration [s]".format(_num(self.sim_time)))
        add("DT = {}         # output/step grid spacing [s]".format(_num(self.sim_dt)))
        add('METHOD = "{}"'.format(self.solver))
        add("RTOL = {}".format(_num(self.rtol)))
        add("ATOL = {}".format(_num(self.atol)))
        add("")
        add("")
        add("# ==========================================================================")
        add("# Block parameters")
        add("# ==========================================================================")
        add("")
        if not self._consts:
            add("# (this diagram has no numeric parameters)")
        last_title = None
        for _, title, name, literal, comment in sorted(self._consts, key=lambda c: c[0]):
            if title != last_title:
                if last_title is not None:
                    add("")
                add("# {}".format(title))
                last_title = title
            add("{} = {}{}".format(name, literal, "  # " + comment if comment else ""))
        add("")
        add("")
        add("# ==========================================================================")
        add("# Initial state")
        add("# ==========================================================================")
        add("#")
        add("# State vector layout:")
        if self._n_states:
            for blk in self._blocks:
                if blk.state is None:
                    continue
                start, size = blk.state
                add("#   x[{}:{}]  {}".format(start, start + size, blk.title))
        else:
            add("#   (no continuous states -- the diagram is purely algebraic)")
        add("")
        add("X0 = np.array([{}])".format(", ".join(_num(v) for v in self._x0)))
        add("")
        add("")

        helpers = self._helper_source()
        if helpers:
            add("# ==========================================================================")
            add("# Helpers (transcribed from the DiaBloS compiled kernels)")
            add("# ==========================================================================")
            add("")
            out.extend(helpers)
            add("")

        add("# ==========================================================================")
        add("# Diagram")
        add("# ==========================================================================")
        add("")
        add("")
        add("def evaluate(t, x):")
        add('    """Evaluate every block at time ``t`` and state ``x``.')
        add("")
        add("    Returns ``(dx, signals)``: the state derivative and each block's")
        add("    output signal. The evaluation order mirrors the DiaBloS compiled")
        add("    solver -- strictly-proper state outputs first (so feedback loops")
        add("    resolve), then sources, then the algebraic blocks, then the")
        add("    remaining state derivatives.")
        add('    """')
        add("    dx = np.zeros_like(x)")
        add("")
        out.extend(evaluate_body)
        add("")
        add("")
        add("def rhs(t, x):")
        add('    """State derivative for scipy.integrate.solve_ivp."""')
        add("    return evaluate(t, x)[0]")
        add("")
        add("")
        if self._delays:
            add("# ==========================================================================")
            add("# Transport delays")
            add("# ==========================================================================")
            add("")
            add("")
            out.extend(self._delay_source())
            if not self._sampled:
                out.extend(["", ""] + self._instants_source())
            add("")
            add("")
        if self._sampled_src:
            add("# ==========================================================================")
            add("# Sampled blocks")
            add("# ==========================================================================")
            add("")
            add("")
            out.extend(self._sampled_src)
            add("")
            add("")
        add("# ==========================================================================")
        add("# Simulation")
        add("# ==========================================================================")
        add("")
        add("")
        out.extend(self._switch_source())
        out.extend(self._simulate_source())
        add("")
        add("")
        out.extend(self._scope_source())
        add("")
        add("")
        out.extend(self._io_source())
        add("")
        add("")
        out.extend(self._main_source())
        return "\n".join(out) + "\n"

    def _helper_source(self) -> List[str]:
        src: List[str] = []
        if "_scalar" in self._helpers:
            src += [
                "def _scalar(value):",
                '    """First element of a possibly-vector signal."""',
                "    return np.ravel(value)[0] if np.ndim(value) else value",
                "",
                "",
            ]
        if "_first" in self._helpers:
            src += [
                "def _first(value):",
                '    """First element of a signal as a float (the blocks\' get_scalar)."""',
                "    return float(np.atleast_1d(np.asarray(value, dtype=float)).flat[0])",
                "",
                "",
            ]
        if "_column" in self._helpers:
            src += [
                "def _column(value, n_inputs):",
                '    """Input of a discrete state-space block as an (n_inputs, 1) column."""',
                "    u = np.atleast_2d(np.asarray(value, dtype=float)).reshape(-1, 1)",
                "    if u.shape[0] != n_inputs:",
                "        raise RuntimeError(",
                '            "input dimension mismatch: expected {}, got {}".format(n_inputs, u.shape[0])',
                "        )",
                "    return u",
                "",
                "",
            ]
        if "_safe_div" in self._helpers:
            src += [
                "def _safe_div(num, den):",
                '    """Element-wise divide with the solver\'s guards (inf -> +-1e308, nan -> 0)."""',
                "    num = np.asarray(num, dtype=float)",
                "    den = np.asarray(den, dtype=float)",
                '    with np.errstate(divide="ignore", invalid="ignore"):',
                "        res = num / den",
                "        res = np.where(np.isinf(res), np.sign(res) * 1e308, res)",
                "        res = np.where(np.isnan(res), 0.0, res)",
                "    return res",
                "",
                "",
            ]
        if "_solve_loop" in self._helpers:
            src += [
                "# Warm starts of the algebraic loops, one per loop (evaluate() order).",
                "_LOOP_STATE = [{}]".format(
                    ", ".join(
                        '{{"n": {}, "z": None, "shapes": None}}'.format(n) for n in self._loop_sizes
                    )
                ),
                "",
                "",
                "def _solve_loop(step, state, xtol=1e-12):",
                '    """Solve one algebraic loop: parts with step(parts)[0] == parts.',
                "",
                "    Mirrors src/diablos/core/engine/compiled_loops.py: scipy root (hybr), warm-started",
                "    from the previous call, retried from F(z0); returns the member",
                "    outputs of a final step on the solution.",
                '    """',
                "    from scipy.optimize import root",
                "",
                '    if state["shapes"] is None:',
                "        # Discover the signal shapes with one step from zero.",
                '        first = [np.asarray(p, dtype=float) for p in step([0.0] * state["n"])[0]]',
                '        state["shapes"] = [p.shape for p in first]',
                '        state["z"] = np.concatenate([p.ravel() for p in first])',
                "",
                "    def unpack(z):",
                "        parts, i = [], 0",
                '        for shape in state["shapes"]:',
                "            n = int(np.prod(shape)) if shape else 1",
                "            parts.append(z[i : i + n].reshape(shape) if shape else float(z[i]))",
                "            i += n",
                "        return parts",
                "",
                "    def residual(z):",
                "        new = step(unpack(z))[0]",
                "        return np.concatenate([np.ravel(np.asarray(p, dtype=float)) for p in new]) - z",
                "",
                '    z0 = np.where(np.abs(state["z"]) < 1e-100, 0.0, state["z"])',
                "    r0 = residual(z0)",
                "    z = z0",
                "    if not np.all(np.abs(r0) <= xtol * (1.0 + np.abs(z0))):",
                "        for guess in (z0, z0 + r0):",
                '            sol = root(residual, guess, method="hybr", options={"xtol": xtol})',
                "            z = sol.x",
                "            r = residual(z)",
                "            if np.all(np.isfinite(r)) and np.max(np.abs(r)) <= 1e-9 * (",
                "                1.0 + np.max(np.abs(z))",
                "            ):",
                "                break",
                "        else:",
                '            raise RuntimeError("algebraic loop did not converge: " + str(sol.message))',
                '    state["z"] = z',
                "    return step(unpack(z))[1]",
                "",
                "",
            ]
        if "_pack_inputs" in self._helpers:
            src += [
                "def _pack_inputs(values, n_inputs):",
                '    """Pack several ports into one column input vector (vectors unpacked)."""',
                "    u = np.zeros((n_inputs, 1))",
                "    idx = 0",
                "    for val in values:",
                "        if val is None:",
                "            idx += 1",
                "            continue",
                "        flat = np.atleast_1d(val).ravel()",
                "        for j in range(len(flat)):",
                "            if idx < n_inputs:",
                "                u[idx, 0] = flat[j]",
                "                idx += 1",
                "    return u",
                "",
                "",
            ]
        return src

    @property
    def _segments_at_switches(self) -> bool:
        """Whether the adaptive solve stops at the sources' switching times."""
        return bool(self._switch_consts) and self.solver not in _FIXED_STEP_METHODS

    def _ivp_options(self) -> str:
        """Extra ``solve_ivp`` keywords: the compiled path's step cap."""
        return ", max_step=dt" if self._cap_step else ""

    def _switch_source(self) -> List[str]:
        """``SWITCH_TIMES`` and ``switch_times()`` (adaptive methods only)."""
        if not self._segments_at_switches:
            return []
        return [
            "# Instants where a time-driven source jumps or kinks (Step edges, Ramp",
            "# starts). DiaBloS stops its adaptive solver on each one (a zero-crossing",
            "# event), so simulate() integrates piecewise between them: an adaptive",
            "# step never straddles a switch, and a pulse shorter than the solver's",
            "# stride is still seen.",
            "SWITCH_TIMES = [{}]".format(", ".join(self._switch_consts)),
            "",
            "",
            "def switch_times(t_end, also=()):",
            '    """SWITCH_TIMES (and ``also``) inside (0, t_end], sorted, de-duplicated."""',
            "    tol = 1e-9 * (abs(t_end) or 1.0)",
            "    merged = []",
            "    for t in sorted(float(v) for v in list(SWITCH_TIMES) + list(also)):",
            "        if tol < t <= t_end and (not merged or t - merged[-1] > tol):",
            "            merged.append(t)",
            "    return np.asarray(merged)",
            "",
            "",
        ]

    def _hybrid_simulate_source(self) -> List[str]:
        """simulate() for sampled blocks or transport delays (the compiled hybrid path).

        Adaptive methods: one ``solve_ivp`` per interval between sample
        instants, as ``zero_crossing.solve_with_events`` does with breakpoints;
        Euler/RK4: the output grid plus every instant, as
        ``solve_fixed_step_with_breakpoints``. Either way ``sample_hook`` runs
        at t = 0 and at each instant, on the state reached there. Transport
        delays (adaptive methods only) add every ``k * tau`` to the instants and
        record each finished segment before the updates at its end.
        """
        src = [
            "def simulate(t_end=T_END, dt=DT):",
            '    """Integrate the diagram; returns (t, x_hist) with x_hist shape (n_states, n).',
            "",
        ]
        if self._sampled:
            src += [
                "    Integration stops at every sample instant, where the sampled blocks",
                "    update; HELD_HISTORY records what they held from then on.",
            ]
        if self._delays:
            src += [
                "    Integration stops at every multiple of each delay; the delayed inputs",
                "    of the finished segment are recorded before the next one starts.",
            ]
        src += [
            '    """',
            "    t_grid = np.arange(0.0, t_end + dt, dt)",
            "    t_grid = t_grid[t_grid <= t_end + 1e-12]",
            "    t_grid[-1] = min(t_grid[-1], t_end)",
            "    tol = 1e-9 * (abs(t_end) or 1.0)",
            "    instants = sample_instants(t_end, t_grid)",
        ]
        if self._segments_at_switches:
            src += [
                "    # Also stop at the source switching times (no samples are due there).",
                *(["    samples = list(instants)"] if self._delays and self._sampled else []),
                "    instants = switch_times(t_end, also=instants)",
            ]
        src += [
            *(["    reset_sampled()"] if self._sampled else []),
            *(["    _reset_delays(t_end, dt)"] if self._delays else []),
            "    x = X0.copy()"
            if self._n_states or not self._delays
            else "    x = np.zeros(1)  # no states: a constant dummy gives segments to record",
            *(["    sample_hook(0.0, x, tol)"] if self._sampled else []),
        ]
        if self._delays:
            src += ["    x_hist = np.zeros((x.size, len(t_grid)))"]
        else:
            src += [
                "    x_hist = np.zeros((X0.size, len(t_grid)))",
                "    if X0.size == 0:",
                "        for t_hit in instants:",
                "            sample_hook(t_hit, x, tol)",
                "        return t_grid, x_hist",
            ]
        src += [
            "    n = len(t_grid)",
            "    idx, t_start = 0, 0.0",
        ]
        if self.solver in _FIXED_STEP_METHODS:
            src += [
                "    # Fixed step on the output grid plus every instant (METHOD = {}).".format(
                    self.solver
                ),
                "    x_hist[:, 0] = x",
                "    idx = 1",
                "    for t_hit in list(instants) + [None]:",
                "        while idx < n and t_grid[idx] < t_start:",
                "            x_hist[:, idx] = x",
                "            idx += 1",
                "        if t_hit is None or t_hit > t_grid[-1]:",
                "            end, hi = t_grid[-1], n",
                "        else:",
                "            end = float(t_hit)",
                '            hi = int(np.searchsorted(t_grid, end, side="right"))',
                "        grid = np.concatenate(([t_start], t_grid[idx:hi]))",
                "        if grid[-1] < end:",
                "            grid = np.append(grid, end)",
                "        if grid.size > 1:",
                "            history = _fixed_step(grid, x)",
                "            x_hist[:, idx:hi] = history[:, 1 : 1 + (hi - idx)]",
                "            x = history[:, -1].copy()",
                "        idx, t_start = hi, end",
                "        if t_hit is None or t_hit > t_grid[-1]:",
                "            break",
                "        sample_hook(end, x, tol)",
                "    return t_grid, x_hist",
                "",
                "",
                "def _fixed_step(grid, x0):",
                '    """{} on ``grid`` from ``x0``; returns the state at every grid point."""'.format(
                    self.solver
                ),
                "    hist = np.zeros((x0.size, grid.size))",
                "    xk = x0.copy()",
                "    hist[:, 0] = xk",
                "    for k in range(1, grid.size):",
                "        tk = grid[k - 1]",
                "        h = grid[k] - tk",
            ]
            if self.solver == "RK4":
                src += [
                    "        k1 = np.asarray(rhs(tk, xk), dtype=float)",
                    "        k2 = np.asarray(rhs(tk + h / 2.0, xk + h / 2.0 * k1), dtype=float)",
                    "        k3 = np.asarray(rhs(tk + h / 2.0, xk + h / 2.0 * k2), dtype=float)",
                    "        k4 = np.asarray(rhs(tk + h, xk + h * k3), dtype=float)",
                    "        xk = xk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)",
                ]
            else:
                src += ["        xk = xk + h * np.asarray(rhs(tk, xk), dtype=float)"]
            src += ["        hist[:, k] = xk", "    return hist"]
            return src
        next_start = ["        t_start = seg_end"]
        if self._sampled:
            next_start.insert(0, "        sample_hook(seg_end, x, tol)")
        if self._delays and self._segments_at_switches:
            next_start = [
                "        # k*tau can round to just below a source's switching time. Start the next",
                "        # segment on the switch, so that its first point sees the new value.",
                "        edges = [t for t in SWITCH_TIMES if abs(t - seg_end) <= tol and t <= t_end]",
                "        t_start = max([seg_end] + edges)",
            ]
            if self._sampled:
                next_start += [
                    "        # A switching time can also round to just below a sample instant. Sample",
                    "        # at the instant itself: t - tau can be another block's sample instant,",
                    "        # and a time just below that reads its previous sample.",
                    "        while samples and samples[0] <= seg_end + tol:",
                    "            t_start = max(t_start, samples[0])",
                    "            sample_hook(samples.pop(0), x, tol)",
                ]
            next_start += [
                "        while idx < n and t_grid[idx] <= t_start:",
                "            x_hist[:, idx] = x",
                "            idx += 1",
            ]
        src += [
            "    for t_hit in list(instants) + [None]:",
            *(
                [
                    "        if idx >= n:",
                    "            break  # t_end is off the output grid: nothing left to fill",
                ]
                if self._is_new_export
                else []
            ),
            "        at_instant = t_hit is not None",
            "        seg_end = min(t_end, t_hit) if at_instant else t_end",
            '        hi = int(np.searchsorted(t_grid, seg_end, side="right"))',
            "        seg_eval = t_grid[idx:hi]",
            "        n_grid = seg_eval.size",
            "        if at_instant and (n_grid == 0 or seg_eval[-1] < seg_end):",
            "            seg_eval = np.append(seg_eval, seg_end)",
            "        sol = solve_ivp(",
            "            rhs,",
            "            (t_start, seg_end),",
            "            x,",
            "            t_eval=seg_eval,",
            "            method=METHOD,",
            "            rtol=RTOL,",
            "            atol=ATOL{},".format(self._ivp_options()),
            *(["            dense_output=True,"] if self._delays else []),
            "        )",
            "        if not sol.success:",
            '            raise RuntimeError("solve_ivp failed: " + str(sol.message))',
            *(["        _record_segment(sol.sol)"] if self._delays else []),
            "        produced = min(sol.t.size, n_grid)",
            "        x_hist[:, idx : idx + produced] = sol.y[:, :produced]",
            "        idx += produced",
            "        if not at_instant:",
            "            break",
            "        x = sol.y[:, -1].copy()",
            *next_start,
            "        if seg_end >= t_end:",
            "            break",
            "    return t_grid, x_hist[: X0.size]" if self._delays else "    return t_grid, x_hist",
        ]
        return src

    def _simulate_source(self) -> List[str]:
        if self._sampled or self._delays:
            return self._hybrid_simulate_source()
        src = [
            "def simulate(t_end=T_END, dt=DT):",
            '    """Integrate the diagram; returns (t, x_hist) with x_hist shape (n_states, n)."""',
            "    t_grid = np.arange(0.0, t_end + dt, dt)",
            "    t_grid = t_grid[t_grid <= t_end + 1e-12]",
            "    t_grid[-1] = min(t_grid[-1], t_end)",
            "    if X0.size == 0:",
            "        return t_grid, np.zeros((0, len(t_grid)))",
        ]
        if self.solver in _FIXED_STEP_METHODS:
            scheme = "rk4" if self.solver == "RK4" else "euler"
            src += [
                "    # Fixed-step integration on the output grid (METHOD = {}).".format(
                    self.solver
                ),
                "    x_hist = np.zeros((X0.size, len(t_grid)))",
                "    xk = X0.copy()",
                "    x_hist[:, 0] = xk",
                "    for k in range(1, len(t_grid)):",
                "        tk = t_grid[k - 1]",
                "        h = t_grid[k] - tk",
            ]
            if scheme == "rk4":
                src += [
                    "        k1 = np.asarray(rhs(tk, xk), dtype=float)",
                    "        k2 = np.asarray(rhs(tk + h / 2.0, xk + h / 2.0 * k1), dtype=float)",
                    "        k3 = np.asarray(rhs(tk + h / 2.0, xk + h / 2.0 * k2), dtype=float)",
                    "        k4 = np.asarray(rhs(tk + h, xk + h * k3), dtype=float)",
                    "        xk = xk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)",
                ]
            else:
                src += [
                    "        xk = xk + h * np.asarray(rhs(tk, xk), dtype=float)",
                ]
            src += [
                "        x_hist[:, k] = xk",
                "    return t_grid, x_hist",
            ]
        elif self._segments_at_switches:
            src += [
                "    # One solve_ivp per interval between switching times; the state is",
                "    # continuous across each switch, so a segment starts where the last ended.",
                "    x_hist = np.zeros((X0.size, len(t_grid)))",
                "    x, idx, t_start = X0.copy(), 0, 0.0",
                "    for seg_end in list(switch_times(t_end)) + [t_end]:",
                "        if seg_end <= t_start:",
                "            continue",
                '        hi = int(np.searchsorted(t_grid, seg_end, side="right"))',
                "        seg_eval = t_grid[idx:hi]",
                "        n_grid = seg_eval.size",
                "        if n_grid == 0 or seg_eval[-1] < seg_end:",
                "            seg_eval = np.append(seg_eval, seg_end)",
                "        sol = solve_ivp(",
                "            rhs,",
                "            (t_start, seg_end),",
                "            x,",
                "            t_eval=seg_eval,",
                "            method=METHOD,",
                "            rtol=RTOL,",
                "            atol=ATOL{},".format(self._ivp_options()),
                "        )",
                "        if not sol.success:",
                '            raise RuntimeError("solve_ivp failed: " + str(sol.message))',
                "        x_hist[:, idx : idx + n_grid] = sol.y[:, :n_grid]",
                "        idx += n_grid",
                "        x, t_start = sol.y[:, -1].copy(), seg_end",
                "    return t_grid, x_hist",
            ]
        else:
            src += [
                "    sol = solve_ivp(",
                "        rhs,",
                "        (0.0, t_end),",
                "        X0,",
                "        t_eval=t_grid,",
                "        method=METHOD,",
                "        rtol=RTOL,",
                "        atol=ATOL{},".format(self._ivp_options()),
                "    )",
                "    if not sol.success:",
                '        raise RuntimeError("solve_ivp failed: " + str(sol.message))',
                "    return sol.t, sol.y",
            ]
        return src

    def _scope_source(self) -> List[str]:
        specs = self._scope_specs()
        src = [
            "# Scope blocks: which signals each one records, in port order.",
            "SCOPES = [",
        ]
        for spec in specs:
            sources = ", ".join(('"{}"'.format(s) if s else "None") for s in spec["sources"]) or ""
            labels = ", ".join(_str_literal(lab) for lab in spec["labels"])
            src += [
                "    {",
                '        "name": {},'.format(_str_literal(spec["name"])),
                '        "title": {},'.format(_str_literal(spec["title"])),
                '        "sources": [{}],'.format(sources),
                '        "labels": [{}],'.format(labels),
                "    },",
            ]
        src.append("]")
        src += [
            "",
            "",
            "def scope_traces(t_grid, x_hist):",
            '    """Rebuild each Scope\'s channels by re-evaluating the diagram.',
            "",
            "    Returns ``[(title, {label: trace}), ...]`` in diagram order. Channel",
            "    labels follow the Scope's ``labels`` parameter, padded with",
            '    ``"<scope>-<index>"`` exactly as DiaBloS names them; a label already',
            "    used by an earlier channel gets the first free ``#k`` suffix.",
            '    """',
            "    buffers = [[] for _ in SCOPES]",
        ]
        if self._sampled:
            src += [
                "    held = -1",
                "    for i, ti in enumerate(t_grid):",
                "        # The values the sampled blocks held at ti (post-sample at an instant).",
                "        while held + 1 < len(HELD_HISTORY) and HELD_HISTORY[held + 1][0] <= ti:",
                "            held += 1",
                "        if held >= 0:",
                "            _HELD.clear()",
                "            _HELD.update(HELD_HISTORY[held][1])",
                "        _, signals = evaluate(ti, x_hist[:, i])",
            ]
        else:
            src += [
                "    for i, ti in enumerate(t_grid):",
                "        _, signals = evaluate(ti, x_hist[:, i])",
            ]
        row = "np.concatenate(parts) if parts else np.zeros(1)"
        src += [
            "        for spec, buf in zip(SCOPES, buffers):",
            "            parts = [",
            "                np.atleast_1d(np.asarray(signals[key] if key else 0.0, dtype=float)).ravel()",
            '                for key in spec["sources"]',
            "            ]",
        ]
        if self._is_new_export:
            src += [
                "            row = {}".format(row),
                "            if buf and row.size != buf[0].size:",
                "                # A delayed or integrated vector can start as a scalar: keep the",
                "                # first width, padding or truncating, as the DiaBloS Scope does.",
                "                n = min(row.size, buf[0].size)",
                "                row = np.concatenate([row[:n], np.zeros(buf[0].size - n)])",
                "            buf.append(row)",
            ]
        else:
            src += ["            buf.append({})".format(row)]
        src += [
            "    results = []",
            "    taken = set()",
            "    for spec, buf in zip(SCOPES, buffers):",
            "        data = np.array(buf) if buf else np.zeros((len(t_grid), 1))",
            '        labels = list(spec["labels"])',
            "        while len(labels) < data.shape[1]:",
            '            labels.append("{}-{}".format(spec["name"], len(labels)))',
            "        traces = {}",
            "        for j, lab in enumerate(labels[: data.shape[1]]):",
            "            # Unique across every Scope, so no channel overwrites another.",
            "            name = unique_label(lab, taken)",
            "            taken.add(name)",
            "            traces[name] = data[:, j]",
            '        results.append((spec["title"], traces))',
            "    return results",
            "",
            "",
            "def unique_label(name, taken):",
            '    """``name``, or the first ``name#k`` (k = 1, 2, ...) not in ``taken``."""',
            "    if name not in taken:",
            "        return name",
            "    k = 1",
            '    while "{}#{}".format(name, k) in taken:',
            "        k += 1",
            '    return "{}#{}".format(name, k)',
            "",
            "",
            "def flatten_traces(results):",
            '    """Flatten per-scope traces into one ordered {label: trace} mapping.',
            "",
            "    ``scope_traces`` already made every label unique across Scopes.",
            '    """',
            "    flat = {}",
            "    for _, traces in results:",
            "        flat.update(traces)",
            "    return flat",
        ]
        return src

    def _io_source(self) -> List[str]:
        return [
            "def write_output(t_grid, results, path):",
            '    """Write the Scope traces to ``path`` (.npz or .csv)."""',
            "    flat = flatten_traces(results)",
            '    if path.lower().endswith(".npz"):',
            "        np.savez(path, t=t_grid, **flat)",
            "    else:",
            "        columns = [t_grid] + [flat[k] for k in flat]",
            '        header = ",".join(["t"] + list(flat))',
            "        np.savetxt(",
            '            path, np.column_stack(columns), delimiter=",", header=header, comments=""',
            "        )",
            "    return len(flat)",
            "",
            "",
            "def plot_traces(t_grid, results):",
            '    """Plot one figure per Scope block."""',
            "    import matplotlib.pyplot as plt",
            "",
            "    for title, traces in results:",
            "        fig, ax = plt.subplots()",
            "        for label, values in traces.items():",
            "            ax.plot(t_grid, values, label=label)",
            "        ax.set_title(title)",
            '        ax.set_xlabel("time [s]")',
            "        ax.grid(True, alpha=0.3)",
            "        if traces:",
            "            ax.legend()",
            "        fig.tight_layout()",
            "    plt.show()",
        ]

    def _main_source(self) -> List[str]:
        return [
            "def main(argv=None):",
            "    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])",
            '    parser.add_argument("--time", type=float, default=T_END,',
            '                        help="simulation duration in seconds")',
            '    parser.add_argument("--dt", type=float, default=DT,',
            '                        help="output grid spacing in seconds")',
            '    parser.add_argument("--out", default=None,',
            '                        help="write the Scope traces to this .csv or .npz file")',
            '    parser.add_argument("--no-plot", action="store_true",',
            '                        help="skip the plots (also set by DIABLOS_NO_PLOT=1)")',
            "    args = parser.parse_args(argv)",
            "",
            "    t_grid, x_hist = simulate(args.time, args.dt)",
            "    results = scope_traces(t_grid, x_hist)",
            "",
            "    if args.out:",
            "        n = write_output(t_grid, results, args.out)",
            '        print("wrote {} signal(s) to {}".format(n, args.out))',
            "",
            '    no_plot = args.no_plot or os.environ.get("DIABLOS_NO_PLOT") == "1"',
            "    if not no_plot and results:",
            "        plot_traces(t_grid, results)",
            "    return 0",
            "",
            "",
            'if __name__ == "__main__":',
            "    sys.exit(main())",
        ]


def generate_python_script(blocks, lines, **kwargs) -> str:
    """Convenience wrapper: build a :class:`PythonCodeGenerator` and run it."""
    return PythonCodeGenerator(blocks, lines, **kwargs).generate()
