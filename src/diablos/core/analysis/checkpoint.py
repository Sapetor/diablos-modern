"""Checkpoints of a running Monte-Carlo ensemble or sweep (``checkpoint_dir=...``).

``<checkpoint_dir>/checkpoint.npz`` holds the accumulator state and the index
of the next run. It is an ordinary ``.npz`` of numeric arrays plus one JSON
text, read with ``allow_pickle=False``, so loading it cannot execute code. Each
save replaces the file atomically.

The file also holds a fingerprint: one SHA-256 per part of the experiment that
can change its numbers (diagram, data files, seed, solver, library versions, ...).
A checkpoint is continued only if every part matches; otherwise
:class:`CheckpointError` names the parts that differ. Nothing here falls back
to a fresh start, because that would hide the loss of the earlier runs.

Kept traces are not in the checkpoint. They are in the trace file next to it
(:mod:`diablos.core.analysis.trace_store`), tied to it by a token.
"""

import hashlib
import io
import json
import logging
import os
import platform
import sys

import numpy as np

from diablos.core.analysis.resim import OUTCOME_METRICS, iter_blocks_qualified, root_blocks_of
from diablos.core.atomic_io import atomic_write_bytes
from diablos.core.masks import (
    MaskError,
    get_mask,
    mask_values,
    resolve_mask_scope,
    resolve_params_in_scope,
)
from diablos.core.user_blocks import user_block_source

logger = logging.getLogger(__name__)

__all__ = ["Checkpoint", "CheckpointError", "experiment_fingerprint", "make_checkpoint"]

FORMAT = "diablos-experiment-checkpoint"
FORMAT_VERSION = 1

# Fields of a serialized block or line that cannot change a result. ``b_type``
# is recomputed by every run, so it differs between a fresh and a used diagram.
_COSMETIC_BLOCK_KEYS = frozenset(
    {
        "coords_left",
        "coords_top",
        "coords_width",
        "coords_height",
        "coords_height_base",
        "dragging",
        "selected",
        "b_color",
        "b_type",
        "io_edit",
        "flipped",
    }
)
_COSMETIC_LINE_KEYS = frozenset(
    {"points", "cptr", "selected", "modified", "routing_mode", "auto_routed"}
)


class CheckpointError(ValueError):
    """A checkpoint cannot be continued: it is damaged or of another experiment."""


# --------------------------------------------------------------- fingerprint
def _canonical(value, what):
    """``value`` as JSON data that is equal only for equal values and types."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return ["float", value.hex()]
    if isinstance(value, complex):
        return ["complex", value.real.hex(), value.imag.hex()]
    if isinstance(value, np.ndarray) and not value.dtype.hasobject:
        digest = hashlib.sha256(value.tobytes()).hexdigest()
        return ["array", value.dtype.str, list(value.shape), digest]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_canonical(v, what) for v in value]]
    if isinstance(value, dict):
        items = [[_canonical(k, what), _canonical(v, what)] for k, v in value.items()]
        return ["dict", sorted(items, key=lambda kv: json.dumps(kv[0]))]
    raise CheckpointError(
        f"checkpoint_dir cannot be used: the {what} contains a value of "
        f"type {type(value).__name__}, which cannot be compared between sessions"
    )


def _digest(value, what):
    text = json.dumps(_canonical(value, what), separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _bare_block(block):
    """A serialized block (Subsystem contents included) without cosmetic fields."""
    out = {k: v for k, v in block.items() if k not in _COSMETIC_BLOCK_KEYS}
    if "sub_blocks" in out:
        out["sub_blocks"] = [_bare_block(b) for b in out["sub_blocks"]]
    if "sub_lines" in out:
        out["sub_lines"] = [_bare_line(ln) for ln in out["sub_lines"]]
    if isinstance(out.get("ports"), dict):
        out["ports"] = {
            side: [{k: v for k, v in port.items() if k != "pos"} for port in ports]
            for side, ports in out["ports"].items()
        }
    return out


def _bare_line(line):
    return {k: v for k, v in line.items() if k not in _COSMETIC_LINE_KEYS}


def _user_block_digests(dsim):
    """``{block type: hash of its source file}`` for the user blocks in use."""
    out = {}
    for _name, block in iter_blocks_qualified(root_blocks_of(dsim)):
        source = user_block_source(getattr(block, "block_instance", None))
        if source and block.block_fn not in out:
            try:
                with open(source, "rb") as fh:
                    out[block.block_fn] = hashlib.sha256(fh.read()).hexdigest()
            except OSError as e:
                raise CheckpointError(
                    f"checkpoint_dir cannot be used: the source of user block "
                    f"{block.block_fn!r} cannot be read ({e})"
                ) from e
    return out


def _data_paths(dsim, blocks, run, prefix="", scope=None):
    """Yield the resolved ``data_file`` of every block, as one run will see it.

    ``run`` is that run's ``{(block, param): value}``. The value is resolved as
    in ``DSim._resolve_block_params``: subsystem masks first, then the workspace.
    """
    for block in blocks:
        name = f"{prefix}{block.name}"
        params = getattr(block, "params", None) or {}
        if "data_file" in params:
            raw = {"data_file": run.get((name, "data_file"), params["data_file"])}
            resolved = dsim.workspace.resolve_params(resolve_params_in_scope(raw, scope))
            yield str(resolved["data_file"] or "")
        children = getattr(block, "sub_blocks", None)
        if children:
            inner, mask = scope, get_mask(block)
            if mask:
                values = {k: run.get((name, k), v) for k, v in mask_values(block).items()}
                inner = resolve_mask_scope(mask, values, scope, dsim.workspace.variables, name)
            yield from _data_paths(dsim, children, run, f"{name}/", inner)


def _file_digest(path):
    """SHA-256 of the file a block gets for ``path``, or ``None`` without one."""
    # np.loadtxt opens the compressed file when only that one exists.
    for candidate in (path, path + ".bz2", path + ".gz", path + ".xz"):
        if os.path.isfile(candidate):
            digest = hashlib.sha256()
            with open(candidate, "rb") as fh:
                while chunk := fh.read(1 << 20):
                    digest.update(chunk)
            return digest.hexdigest()
    return None


def _data_file_digests(dsim, assignments):
    """``{path: hash}`` of the data files that the blocks read during the runs."""
    blocks = root_blocks_of(dsim)
    by_name = dict(iter_blocks_qualified(blocks))
    if not any("data_file" in (getattr(b, "params", None) or {}) for b in by_name.values()):
        return {}
    # Every run assigns the same parameters. One run is enough unless they can
    # change a path: a data_file itself or a parameter of a subsystem mask.
    runs = assignments or [{}]
    if not any(pn == "data_file" or get_mask(by_name[bn]) for bn, pn in runs[0]):
        runs = runs[:1]
    paths = set()
    for run in runs:
        try:
            paths.update(_data_paths(dsim, blocks, run))
        except MaskError:
            pass  # this run fails before it reads a file
    try:
        return {path: _file_digest(path) for path in paths if path}
    except OSError as e:
        raise CheckpointError(
            f"checkpoint_dir cannot be used: a data file is unreadable ({e})"
        ) from e


def _environment():
    """What the last bits of a result depend on besides the experiment itself."""
    import scipy

    import diablos

    return {
        "DiaBloS": diablos.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "Python": "{}.{}".format(*sys.version_info[:2]),
        "platform": f"{sys.platform} {platform.machine()}",
    }


def experiment_fingerprint(dsim, sim_time, sim_dt, assignments, **experiment):
    """``{component: sha256}`` of everything the experiment's numbers depend on.

    ``assignments`` is the list of every run's ``{(block, param): value}``. It
    covers what callable samplers return, since a callable cannot be hashed.
    ``experiment`` adds the caller's own components. Compute this before the
    first run: the runners overwrite block parameters while they work.
    """
    data = dsim.serialize_root()
    parts = {
        "diagram": {
            "blocks": [_bare_block(b) for b in data["blocks_data"]],
            "lines": [_bare_line(ln) for ln in data["lines_data"]],
        },
        "data_files": _data_file_digests(dsim, assignments),
        "user_blocks": _user_block_digests(dsim),
        "workspace": dict(dsim.workspace.variables),
        "solver": {
            "use_fast_solver": bool(getattr(dsim, "use_fast_solver", True)),
            "solver_method": dsim.solver_method,
            "rtol": float(dsim.rtol),
            "atol": float(dsim.atol),
            "zero_crossing": bool(dsim.zero_crossing),
        },
        "horizon": {"t": float(sim_time), "dt": float(sim_dt)},
        "metrics": list(OUTCOME_METRICS),
        "draws": assignments,
        "environment": _environment(),
        **experiment,
    }
    return {name: _digest(value, name) for name, value in parts.items()}


# --------------------------------------------------------------- file
class Checkpoint:
    """The checkpoint file of one experiment, identified by ``fingerprint``."""

    def __init__(self, directory, every, fingerprint):
        # Absolute, so a later chdir cannot redirect the output.
        self.directory = os.path.abspath(directory)
        self.path = os.path.join(self.directory, "checkpoint.npz")
        self.every = every
        self.fingerprint = fingerprint

    def save(self, next_index, state, trace):
        """Replace the file. ``state`` is the accumulator's ``(meta, arrays)``."""
        acc_meta, arrays = state
        meta = {
            "format": FORMAT,
            "version": FORMAT_VERSION,
            "fingerprint": self.fingerprint,
            "environment": _environment(),
            "next_index": next_index,
            "accumulator": acc_meta,
            "trace": trace,
        }
        text = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        buf = io.BytesIO()
        np.savez(buf, meta=text, **arrays)
        os.makedirs(self.directory, exist_ok=True)
        atomic_write_bytes(self.path, buf.getvalue())

    def load(self):
        """``(meta, arrays)`` of the saved experiment, or ``None`` without a file."""
        try:
            with open(self.path, "rb") as fh:
                data = fh.read()
        except (FileNotFoundError, NotADirectoryError):
            return None  # an unusable folder fails in the first save()
        except OSError as e:
            raise CheckpointError(f"Checkpoint {self.path} cannot be read ({e})") from e
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as npz:
                meta = json.loads(npz["meta"].tobytes().decode("utf-8"))
                known = meta["format"] == FORMAT
                version = meta["version"]
                if known and version == FORMAT_VERSION:
                    arrays = {k: npz[k] for k in npz.files if k != "meta"}
                    saved, next_index = dict(meta["fingerprint"]), int(meta["next_index"])
        except Exception as e:  # zip, zlib, JSON, header and pickle errors alike
            raise self.damaged(e) from e
        if not known:
            raise CheckpointError(f"{self.path} is not a DiaBloS experiment checkpoint")
        if version != FORMAT_VERSION:
            raise CheckpointError(
                f"Checkpoint {self.path} has format version {version!r}; this DiaBloS "
                f"reads version {FORMAT_VERSION}. Use another checkpoint_dir or delete it."
            )
        self._check_fingerprint(saved, meta.get("environment"))
        if next_index < 0:
            raise self.damaged("negative run index")
        return meta, arrays

    def _check_fingerprint(self, saved, environment):
        now = self.fingerprint
        differ = [k for k in sorted({*saved, *now}) if saved.get(k) != now.get(k)]
        if not differ:
            return
        note = ""
        if "environment" in differ:
            note = f" It was written with {environment}, this session has {_environment()}."
        raise CheckpointError(
            f"Checkpoint {self.path} belongs to a different experiment (differs in: "
            f"{', '.join(differ)}).{note} Use another checkpoint_dir or delete it."
        )

    def damaged(self, reason):
        return CheckpointError(
            f"Checkpoint {self.path} is damaged ({reason}). "
            "Use another checkpoint_dir or delete it to start again."
        )

    def delete(self):
        """Remove the file of a completed experiment."""
        try:
            os.remove(self.path)
        except OSError as e:
            logger.warning("Could not delete the finished checkpoint %s: %s", self.path, e)


def make_checkpoint(directory, every, *args, **kwargs):
    """The runners' :class:`Checkpoint`; the rest goes to :func:`experiment_fingerprint`."""
    if every != int(every) or every < 1:
        raise ValueError(f"checkpoint_every must be a positive integer, got {every!r}")
    return Checkpoint(directory, int(every), experiment_fingerprint(*args, **kwargs))
