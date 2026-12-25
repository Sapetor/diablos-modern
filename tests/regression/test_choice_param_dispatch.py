"""Guardrail against dropdown ("choice") parameter drift.

A block's set of selectable values lives in TWO hand-maintained places that
nothing keeps in sync: the ``options`` list in the ``params`` property (drives
the dropdown in the property editor) and the dispatch logic in ``execute()``
(the ``if/elif <param> == "..."`` chain, often re-implemented in the compiled
solver and replay loop too). When they drift you get bugs like the historical
``MathFunction`` one: ``cube`` was implemented in every code path and documented
but missing from the dropdown ``options`` list, so the working feature was
unreachable from the UI.

This module locks that class of bug down three ways:

1. ``test_every_dropdown_option_executes`` -- run ``execute()`` once per dropdown
   option for every block we can cleanly stimulate, and assert it neither raises
   nor returns an ``{'E': True}`` error. Catches dropdown values the dispatch
   does not handle (and any option that crashes the block).
2. ``test_all_dropdown_params_are_covered`` -- discover *every* dropdown param in
   the whole block library and assert each is either exercised by ``SPECS`` or
   explicitly allow-listed with a reason. A NEW dropdown param that is neither
   fails the suite, forcing a conscious decision.
3. ``test_math_function_options_match_dispatch`` -- the precise ``cube`` guard:
   the option list and the dispatched function set must be exactly equal.

NB: the property editor renders a QComboBox for ANY param carrying an ``options``
or ``choices`` list regardless of its declared ``type`` (see
``src/diablos/gui/widgets/property_editor.py``), so "dropdown param" here means "has an
options/choices list", not ``type == 'choice'``.
"""

import inspect
import re

import numpy as np
import pytest

from diablos.core.block_loader import load_blocks

pytestmark = pytest.mark.regression


# --------------------------------------------------------------------------- #
# Stimulus specs: how to exercise each block's execute() once per option.
# Each spec supplies the inputs/params/time/dtime needed to reach the dispatch
# without tripping unrelated errors. Options themselves are read from the live
# block.params (the source of truth) -- never duplicated here.
# --------------------------------------------------------------------------- #
def _spec(factory, *, inputs=None, params=None, time=0.5, dtime=0.01, needs_csv=False):
    return {
        "factory": factory,
        "inputs": inputs or {},
        "params": params or {},
        "time": time,
        "dtime": dtime,
        "needs_csv": needs_csv,
    }


def _math_function():
    from diablos.blocks.math_function import MathFunctionBlock

    return MathFunctionBlock()


def _logical():
    from diablos.blocks.logical_operator import LogicalOperatorBlock

    return LogicalOperatorBlock()


def _relational():
    from diablos.blocks.relational_operator import RelationalOperatorBlock

    return RelationalOperatorBlock()


def _pid():
    from diablos.blocks.pid import PIDBlock

    return PIDBlock()


def _compare():
    from diablos.blocks.compare_to_constant import CompareToConstantBlock

    return CompareToConstantBlock()


def _chirp():
    from diablos.blocks.chirp import ChirpBlock

    return ChirpBlock()


def _wave():
    from diablos.blocks.wave_generator import WaveGeneratorBlock

    return WaveGeneratorBlock()


def _random_source():
    from diablos.blocks.random_source import RandomSourceBlock

    return RandomSourceBlock()


def _packet_loss():
    from diablos.blocks.packet_loss import PacketLossBlock

    return PacketLossBlock()


def _network_channel():
    from diablos.blocks.network_channel import NetworkChannelBlock

    return NetworkChannelBlock()


def _residual_norm():
    from diablos.blocks.optimization_primitives.residual_norm import ResidualNormBlock

    return ResidualNormBlock()


def _numerical_gradient():
    from diablos.blocks.optimization_primitives.numerical_gradient import NumericalGradientBlock

    return NumericalGradientBlock()


def _linear_solver():
    from diablos.blocks.optimization_primitives.linear_system_solver import LinearSystemSolverBlock

    return LinearSystemSolverBlock()


def _lookup_1d():
    from diablos.blocks.lookup_table import LookupTable1DBlock

    return LookupTable1DBlock()


def _lookup_2d():
    from diablos.blocks.lookup_table import LookupTable2DBlock

    return LookupTable2DBlock()


def _from_file():
    from diablos.blocks.from_file import FromFileBlock

    return FromFileBlock()


def _export():
    from diablos.blocks.export import ExportBlock

    return ExportBlock()


def _switch():
    from diablos.blocks.switch import SwitchBlock

    return SwitchBlock()


def _field_probe():
    from diablos.blocks.pde.field_processing import FieldProbeBlock

    return FieldProbeBlock()


def _field_max():
    from diablos.blocks.pde.field_processing import FieldMaxBlock

    return FieldMaxBlock()


def _field_probe_2d():
    from diablos.blocks.pde.field_processing_2d import FieldProbe2DBlock

    return FieldProbe2DBlock()


def _heat_1d():
    from diablos.blocks.pde.heat_equation_1d import HeatEquation1DBlock

    return HeatEquation1DBlock()


def _heat_2d():
    from diablos.blocks.pde.heat_equation_2d import HeatEquation2DBlock

    return HeatEquation2DBlock()


def _wave_1d():
    from diablos.blocks.pde.wave_equation_1d import WaveEquation1DBlock

    return WaveEquation1DBlock()


def _wave_2d():
    from diablos.blocks.pde.wave_equation_2d import WaveEquation2DBlock

    return WaveEquation2DBlock()


def _diffusion_reaction_1d():
    from diablos.blocks.pde.diffusion_reaction_1d import DiffusionReaction1DBlock

    return DiffusionReaction1DBlock()


# --- blocks that gained a `zero_crossing` dropdown (compiled-solver event
# detection, see src/diablos/core/engine/zero_crossing.py). execute() ignores the param --
# it steers the fast solver, not the interpreter -- so these stimuli only
# assert the option list cannot make a block misbehave.
def _abs_block():
    from diablos.blocks.abs_block import AbsBlock

    return AbsBlock()


def _saturation():
    from diablos.blocks.saturation import SaturationBlock

    return SaturationBlock()


def _deadband():
    from diablos.blocks.deadband import DeadbandBlock

    return DeadbandBlock()


def _hysteresis():
    from diablos.blocks.hysteresis import HysteresisBlock

    return HysteresisBlock()


def _step():
    from diablos.blocks.step import StepBlock

    return StepBlock()


def _ramp():
    from diablos.blocks.ramp import RampBlock

    return RampBlock()


def _prbs():
    from diablos.blocks.prbs import PRBSBlock

    return PRBSBlock()


# Keyed by block_name so the coverage test can cross-reference the live library.
SPECS = {
    "MathFunction": _spec(_math_function, inputs={0: np.array([0.5])}),
    "LogicalOperator": _spec(_logical, inputs={0: np.array([1.0]), 1: np.array([0.0])}),
    "RelationalOperator": _spec(_relational, inputs={0: np.array([1.0]), 1: np.array([2.0])}),
    # Saturating setpoint so every anti-windup branch is reached.
    "PID": _spec(
        _pid,
        inputs={0: np.array([5.0]), 1: np.array([0.0])},
        params={"Kp": 1.0, "Ki": 1.0, "u_min": -1.0, "u_max": 1.0},
    ),
    "CompareToConstant": _spec(_compare, inputs={0: np.array([1.0])}),
    # Chirp: f0 MUST be > 0 or the 'logarithmic' sweep raises in scipy.
    "Chirp": _spec(_chirp, params={"f0": 1.0, "f1": 10.0, "t1": 10.0}),
    "WaveGenerator": _spec(_wave, time=0.25),
    "RandomSource": _spec(_random_source, params={"seed": 42}),
    "PacketLoss": _spec(_packet_loss, inputs={0: np.array([1.0])}, params={"seed": 42}),
    "NetworkChannel": _spec(_network_channel, inputs={0: np.array([1.0])}, params={"seed": 42}),
    "ResidualNorm": _spec(_residual_norm, inputs={0: np.array([1.0, 2.0, 3.0])}),
    "NumericalGradient": _spec(
        _numerical_gradient,
        inputs={0: 1.0, 1: 1.1, 2: 1.2, 3: 0.9, 4: 0.8},
        params={"dimension": 2},
    ),
    "LinearSystemSolver": _spec(
        _linear_solver,
        inputs={0: [[2.0, 1.0], [1.0, 3.0]], 1: [5.0, 7.0]},
        params={"dimension": 2},
    ),
    "LookupTable1D": _spec(_lookup_1d, inputs={0: np.array([1.5])}),
    "LookupTable2D": _spec(_lookup_2d, inputs={0: np.array([1.0]), 1: np.array([0.5])}),
    "FromFile": _spec(
        _from_file,
        params={"time_col": "t", "signal_col": "y"},
        needs_csv=True,
    ),
    "Export": _spec(_export, inputs={0: np.array([1.0])}),
    # Newly-constrained dropdowns (mode/position_mode gained explicit options).
    "Switch": _spec(
        _switch,
        inputs={0: np.array([0.0]), 1: np.array([1.0]), 2: np.array([2.0])},
    ),
    "FieldProbe": _spec(_field_probe, inputs={0: np.array([0.0, 1.0, 2.0, 3.0, 4.0])}),
    "FieldMax": _spec(_field_max, inputs={0: np.array([1.0, 2.0, 3.0])}),
    "FieldProbe2D": _spec(_field_probe_2d, inputs={0: np.ones((4, 4))}),
    # PDE blocks: bc_type_* became dropdowns (Dirichlet/Neumann/Robin/Periodic)
    # in PDE Phase 1. Small grids + a tiny dt keep the explicit interpreter step
    # stable so one execute() reaches the BC dispatch for every edge type.
    "HeatEquation1D": _spec(_heat_1d, params={"N": 8}, dtime=1e-4),
    "HeatEquation2D": _spec(_heat_2d, params={"Nx": 5, "Ny": 5}, dtime=1e-4),
    "WaveEquation1D": _spec(_wave_1d, params={"N": 8}, dtime=1e-4),
    "WaveEquation2D": _spec(_wave_2d, params={"Nx": 5, "Ny": 5}, dtime=1e-4),
    "DiffusionReaction1D": _spec(_diffusion_reaction_1d, params={"N": 8}, dtime=1e-4),
    # zero_crossing dropdowns (fast-solver event detection).
    "Abs": _spec(_abs_block, inputs={0: np.array([-1.5])}),
    "Saturation": _spec(_saturation, inputs={0: np.array([2.0])}, params={"min": -1.0, "max": 1.0}),
    "Deadband": _spec(_deadband, inputs={0: np.array([1.0])}),
    "Hysteresis": _spec(_hysteresis, inputs={0: np.array([1.0])}),
    "Step": _spec(_step),
    "Ramp": _spec(_ramp),
    "PRBS": _spec(_prbs, params={"seed": 1}),
}


# Dropdown params we intentionally do NOT smoke-test here, each with a reason.
# Stateful / complex blocks whose dropdown values are already exercised by
# dedicated tests; a single-step execute() would be a poor (or misleading) probe.
ALLOWLIST = {
    (
        "Integrator",
        "method",
    ): "stateful ODE block; methods covered by tests/integration + tests/test_blocks.py",
    ("Integrator", "ivp_method"): "solve_ivp method selector; covered by integration/solver tests",
    ("Integrator", "reset"): "adds a trigger port; every edge covered by "
    "tests/regression/test_integrator_reset.py",
    ("Integrator", "reset_to"): "adds an x0 port; both values covered by "
    "tests/regression/test_integrator_reset.py",
    (
        "RateTransition",
        "transition_mode",
    ): "stateful sampled-data block; covered by tests/unit/test_multirate.py",
    (
        "Scope",
        "verify_mode",
    ): "GUI sink verification mode (no signal dispatch); covered by tests/unit/test_sink_blocks.py",
    ("UDPReceive", "format"): "opens a UDP socket; both formats covered by "
    "tests/unit/test_hardware_io_blocks.py (localhost only)",
    ("UDPSend", "format"): "opens a UDP socket; both formats covered by "
    "tests/unit/test_hardware_io_blocks.py (localhost only)",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _dropdown_params(block):
    """Return {param_name: [options]} for every dropdown param on a block.

    A dropdown is any param carrying an ``options`` or ``choices`` list -- the
    same rule the property editor uses to decide on a QComboBox.
    """
    out = {}
    for pname, meta in (block.params or {}).items():
        if not isinstance(meta, dict):
            continue
        opts = meta.get("options") or meta.get("choices")
        if opts and isinstance(opts, (list, tuple)):
            out[pname] = list(opts)
    return out


def _build_params(block, overrides, choice_name, option):
    """Flatten block param defaults, apply overrides, then pin the choice value."""
    params = {
        pname: meta["default"]
        for pname, meta in (block.params or {}).items()
        if isinstance(meta, dict) and "default" in meta
    }
    params.update(overrides)
    params[choice_name] = option
    params.setdefault("_init_start_", True)
    params["_name_"] = block.block_name + "_test"
    return params


# Flat list of (block_name, param_name, option) cases, built from SPECS.
def _build_cases():
    cases = []
    for label, spec in SPECS.items():
        block = spec["factory"]()
        for pname, opts in _dropdown_params(block).items():
            for opt in opts:
                cases.append((label, pname, opt))
    return cases


CASES = _build_cases()


@pytest.fixture(scope="session")
def from_file_csv(tmp_path_factory):
    """A small (t, y) CSV so FromFile.execute() has real data to interpolate."""
    path = tmp_path_factory.mktemp("choice_dispatch") / "series.csv"
    path.write_text("t,y\n0.0,0.0\n1.0,1.0\n2.0,4.0\n3.0,9.0\n")
    return str(path)


# --------------------------------------------------------------------------- #
# 1. Every dropdown option must execute cleanly.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label,param,option",
    CASES,
    ids=[f"{lbl}.{p}={o}" for lbl, p, o in CASES],
)
def test_every_dropdown_option_executes(label, param, option, from_file_csv):
    spec = SPECS[label]
    block = spec["factory"]()
    overrides = dict(spec["params"])
    if spec["needs_csv"]:
        overrides["data_file"] = from_file_csv

    params = _build_params(block, overrides, param, option)
    result = block.execute(
        time=spec["time"], inputs=dict(spec["inputs"]), params=params, dtime=spec["dtime"]
    )

    assert isinstance(result, dict), (
        f"{label} {param}={option!r}: execute() returned {type(result).__name__}, not a dict"
    )
    assert not result.get("E"), (
        f"{label} {param}={option!r}: dropdown option not handled by execute() -- "
        f"error: {result.get('error')}"
    )
    assert 0 in result, (
        f"{label} {param}={option!r}: execute() produced no output on port 0 -- "
        f"the option likely fell through the dispatch chain"
    )


# --------------------------------------------------------------------------- #
# 2. Suite-level coverage guard: no dropdown param may go untracked.
# --------------------------------------------------------------------------- #
def _discover_all_dropdowns():
    """Every (block_name, param) in the library that renders as a dropdown."""
    found = set()
    for cls in load_blocks():
        try:
            block = cls()
            params = block.params
        except Exception:
            continue  # not instantiable without context; not our concern here
        for pname in _dropdown_params(block):
            found.add((block.block_name, pname))
    return found


def test_all_dropdown_params_are_covered():
    found = _discover_all_dropdowns()
    covered = {(label, pname) for label, pname, _ in CASES} | set(ALLOWLIST)

    missing = found - covered
    assert not missing, (
        "New dropdown param(s) are neither smoke-tested nor allow-listed: "
        f"{sorted(missing)}. Add a stimulus to SPECS (preferred) or, for a "
        "stateful/complex block already covered elsewhere, an ALLOWLIST entry "
        "with a reason."
    )

    # Keep the registries honest: every tracked param must still exist.
    stale = covered - found
    assert not stale, (
        f"SPECS/ALLOWLIST reference dropdown params that no longer exist: {sorted(stale)}"
    )


def test_specs_and_allowlist_are_disjoint():
    """A param should be smoke-tested OR allow-listed, never both (avoids rot)."""
    spec_params = {(label, pname) for label, pname, _ in CASES}
    overlap = spec_params & set(ALLOWLIST)
    assert not overlap, f"Params both tested and allow-listed: {sorted(overlap)}"


# --------------------------------------------------------------------------- #
# 3. The precise cube guard: options list == dispatched function set.
# --------------------------------------------------------------------------- #
def test_math_function_options_match_dispatch():
    from diablos.blocks.math_function import MathFunctionBlock

    src = inspect.getsource(MathFunctionBlock.execute)
    handled = set(re.findall(r'func == "([^"]+)"', src))
    options = set(MathFunctionBlock().params["function"]["options"])

    assert options == handled, (
        "MathFunction dropdown/dispatch drift -- "
        f"handled but not selectable: {sorted(handled - options)}; "
        f"selectable but not handled: {sorted(options - handled)}"
    )
