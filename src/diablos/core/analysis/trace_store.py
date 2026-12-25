"""Kept experiment traces on disk instead of in memory (``trace_dir=...``).

One experiment writes one 3-D array of little-endian float64, shape
``(rows, n_signals, W)`` in C order: one row per kept Monte-Carlo run or sweep
point, one column per signal (sorted names), ``W`` samples. A finished run is
therefore one contiguous append, and the whole result appears through one
rename.

Files, all with fixed names inside the directory the caller chose (signal
labels are user text, so they are stored in the JSON and never in a path):

  * ``traces.npy.part`` while the experiment runs. Its first 128 bytes hold a
    marker that ``np.load`` rejects.
  * ``traces.npy`` once the experiment is complete, readable by ``np.load``.
  * ``traces.json`` with the signal names, the run index of each row and the
    timeline. It is written just before the rename, so ``traces.npy`` present
    means that both files are complete.

:class:`DiskTraces` is the array-like view the result dictionaries carry. It
opens the file for each read and closes it again, because an open handle or a
live ``np.memmap`` stops Windows from deleting the file.
"""

import logging
import math
import mmap
import os
import struct
import time
import uuid

import numpy as np

from diablos.core.analysis.checkpoint import CheckpointError
from diablos.core.analysis.resim import OUTCOME_METRICS
from diablos.core.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)

__all__ = ["DiskTraces", "TraceStore", "column_percentiles", "row_metrics"]

# Upper bound on the trace data copied into memory by one chunked read.
CHUNK_BYTES = 16 * 1024 * 1024

FORMAT = "diablos-traces"
FORMAT_VERSION = 1
HEADER_BYTES = 128
PARTIAL_MARK = b"DIABLOS-PARTIAL\0"

_DTYPE = np.dtype("<f8")
_ITEM = _DTYPE.itemsize


def _npy_header(shape):
    """A version 1.0 ``.npy`` header of exactly :data:`HEADER_BYTES` bytes."""
    text = repr({"descr": _DTYPE.str, "fortran_order": False, "shape": tuple(shape)})
    magic = np.lib.format.magic(1, 0)
    room = HEADER_BYTES - len(magic) - 2
    if len(text) > room - 1:
        raise ValueError(f"Trace array shape {shape!r} does not fit the .npy header")
    body = text.ljust(room - 1).encode("latin1") + b"\n"
    return magic + struct.pack("<H", room) + body


def _write_all(fh, data):
    """Write every byte of ``data`` to the unbuffered file ``fh``."""
    view = memoryview(data)
    done = 0
    while done < len(view):
        n = fh.write(view[done:])
        if not n:
            raise OSError(f"Could not write to {fh.name}")
        done += n


def _write_array(fh, arr):
    _write_all(fh, np.ascontiguousarray(arr, dtype=_DTYPE).reshape(-1).view(np.uint8))


def _replace(src, dst):
    """``os.replace``, retried briefly while another program holds ``src``.

    On Windows a virus scanner or indexer can open a file that was just
    written; giving up at once would lose the whole experiment.
    """
    for delay in (0.1, 0.2, 0.4, 0.8):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(src, dst)


class DiskTraces:
    """Read-only ``(rows, L)`` view of one signal in a trace file.

    Index it like a 2-D array (``runs[0]``, ``runs[:, 3]``, ``runs[2:5, ::10]``)
    to read just that part as an ordinary ndarray. ``np.asarray(runs)`` loads
    the whole matrix; arithmetic needs one of the two first. The object holds
    no open file, and reads fail once the file has been deleted.
    """

    __slots__ = ("path", "_file_shape", "_column", "_length")

    dtype = np.dtype(float)
    ndim = 2

    def __init__(self, path, file_shape, column, length):
        self.path = path
        self._file_shape = tuple(file_shape)
        self._column = column
        self._length = length

    @property
    def shape(self):
        return (self._file_shape[0], self._length)

    @property
    def size(self):
        return self._file_shape[0] * self._length

    def __len__(self):
        return self._file_shape[0]

    def __repr__(self):
        return f"DiskTraces({self.path!r}, shape={self.shape})"

    def __getitem__(self, key):
        mapped = part = None
        with open(self.path, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                # Not np.prod: it wraps at 2**31 with numpy 1.x on Windows.
                count = math.prod(self._file_shape)
                mapped = np.frombuffer(mm, _DTYPE, count=count, offset=HEADER_BYTES)
                mapped = mapped.reshape(self._file_shape)
                part = mapped[:, self._column, : self._length][key]
                if isinstance(part, np.ndarray):
                    return np.array(part, dtype=float, order="C")
                return part  # a scalar, already a copy
            finally:
                # The mapping cannot close while an array still points into it.
                mapped = part = None
                mm.close()

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Traces on disk cannot be converted to an array without a copy")
        data = self[:]
        return data if dtype is None else data.astype(dtype, copy=False)


def column_percentiles(view, qs=(5, 50, 95)):
    """Exact per-sample percentiles of ``view``, read a block of columns at a time.

    A column's percentile depends on that column only, so each result equals
    ``np.percentile(matrix, q, axis=0)`` bit for bit.
    """
    rows, length = view.shape
    out = [np.empty(length) for _ in qs]
    step = max(1, CHUNK_BYTES // (_ITEM * max(rows, 1)))
    for a in range(0, length, step):
        block = view[:, a : a + step]
        for res, q in zip(out, qs):
            res[a : a + step] = np.percentile(block, q, axis=0)
    return out


def row_metrics(view):
    """``{metric: vector}`` over the rows of ``view``, read a block of rows at a time."""
    rows, length = view.shape
    out = {m: np.empty(rows) for m in OUTCOME_METRICS}
    step = max(1, CHUNK_BYTES // (_ITEM * max(length, 1)))
    for a in range(0, rows, step):
        block = view[a : a + step]
        for m, fn in OUTCOME_METRICS.items():
            out[m][a : a + step] = fn(block)
    return out


class TraceStore:
    """Writes the kept traces of one experiment into ``directory``.

    Rows arrive in increasing order through :meth:`put`; skipped rows are
    filled with NaN. The caller ends with :meth:`commit` (complete),
    :meth:`close` (cancelled: the ``.part`` file stays readable through
    :meth:`view`) or :meth:`discard` (failed: nothing is left behind).

    Raises ``FileExistsError`` rather than touching traces that are already in
    the directory, finished or not.

    To continue the unfinished file of a checkpoint, pass the :meth:`state`
    saved with it. Rows written after that are dropped. A file that is missing,
    too short or not the one with that ``token`` raises ``CheckpointError``.
    """

    def __init__(self, directory, token=None, rows=None, names=None, width=0):
        # Absolute, so a later chdir cannot redirect the output.
        self.directory = os.path.abspath(directory)
        self.path = os.path.join(self.directory, "traces.npy")
        self.meta_path = os.path.join(self.directory, "traces.json")
        self.part_path = self.path + ".part"
        self._copy_path = self.path + ".copy.part"
        self.token = token or uuid.uuid4().hex
        self.names = None  # sorted signal names, fixed by the first kept run
        self.rows = 0
        self._width = 0
        self._fh = None
        self._created = []  # files of this store that a failure must remove
        # Where view() reads: (path, signal names, samples per row).
        self._layout = None
        os.makedirs(self.directory, exist_ok=True)
        if rows is None:
            self._refuse_existing()
        else:
            self._reopen(rows, names, width)

    def state(self):
        """What continues this file later: ``TraceStore(directory, **state)``."""
        return {
            "token": self.token,
            "rows": self.rows,
            "names": self.names,
            "width": self._width,
        }

    def sync(self):
        """Force the rows written so far to disk."""
        if self._fh is not None:
            os.fsync(self._fh.fileno())

    def _mark(self):
        return (PARTIAL_MARK + self.token.encode("ascii")).ljust(HEADER_BYTES, b"\0")

    def _reopen(self, rows, names, width):
        if os.path.lexists(self.path):
            raise CheckpointError(
                f"{self.path} already holds finished traces, but the checkpoint is of an "
                "unfinished experiment. If they belong to another experiment, keep them and "
                "repeat the call with the trace_dir of the interrupted one. If they are from "
                "this experiment, the process stopped before it returned the result; to run "
                "it again, use other folders or delete the traces and the checkpoint."
            )
        try:
            fh = open(self.part_path, "r+b", buffering=0)
        except FileNotFoundError:
            if rows:
                raise CheckpointError(
                    f"The checkpoint needs the traces in {self.part_path}, "
                    "but that file does not exist"
                ) from None
            return
        try:
            # The first rows may have been cut short by a crash; only a file
            # with counted rows must be complete up to them.
            if not self._mark().startswith(fh.read(HEADER_BYTES)):
                raise CheckpointError(f"{self.part_path} does not belong to the checkpoint")
            end = HEADER_BYTES + rows * len(names or ()) * width * _ITEM
            if rows and os.fstat(fh.fileno()).st_size < end:
                raise CheckpointError(
                    f"{self.part_path} is shorter than the {rows} rows the checkpoint counts"
                )
            if rows:
                fh.truncate(end)
                fh.seek(end)
        except BaseException:
            fh.close()
            raise
        # Left by a process that stopped while it finished this file.
        self._remove(self._copy_path)
        self._remove(self.meta_path)
        if not rows:
            fh.close()
            os.remove(self.part_path)
            return
        self._fh = fh
        self._created.append(self.part_path)
        self.rows = rows
        self._set_layout(names, width)

    def _set_layout(self, names, width):
        self.names = sorted(names)
        self._width = width
        self._layout = (self.part_path, self.names, width)

    def _refuse_existing(self):
        for path in (self.path, self.part_path, self._copy_path, self.meta_path):
            if os.path.lexists(path):
                state = "unfinished traces" if path.endswith(".part") else "traces"
                raise FileExistsError(
                    f"{path} already holds {state} of another experiment. "
                    "Choose another folder or delete the file."
                )

    def _open(self, names, width):
        self._refuse_existing()  # another experiment may have finished since
        self._fh = open(self.part_path, "x+b", buffering=0)
        self._created.append(self.part_path)
        self._set_layout(names, width)
        _write_all(self._fh, self._mark())

    def _append(self, block):
        _write_array(self._fh, block)
        self.rows += 1

    def put(self, row, signals, names, length):
        """Store ``signals[name][:length]`` for each of ``names`` as row ``row``."""
        if self._fh is None:
            self._open(names, length)
        if row < self.rows:
            raise ValueError(f"Trace row {row} was already written")
        self.pad_to(row)
        block = np.full((len(self.names), self._width), np.nan, dtype=_DTYPE)
        for s, nm in enumerate(self.names):
            if nm in names:
                block[s, :length] = signals[nm][:length]
        self._append(block)

    def pad_to(self, n_rows):
        """Append NaN rows until there are ``n_rows`` (no-op before the first run)."""
        if self._fh is None or self.rows >= n_rows:
            return
        blank = np.full((len(self.names), self._width), np.nan, dtype=_DTYPE)
        while self.rows < n_rows:
            self._append(blank)

    def view(self, name, length):
        """The first ``length`` samples of signal ``name`` in every row so far."""
        path, names, width = self._layout
        return DiskTraces(path, (self.rows, len(names), width), names.index(name), length)

    def commit(self, names, length, meta):
        """Turn the ``.part`` file into the finished ``traces.npy``.

        ``names`` and ``length`` are the signals and samples common to every
        run. When a later run reduced them, the common part is copied to a
        second ``.part`` file first. ``meta`` is added to ``traces.json``.
        After a failure the ``.part`` file is an unfinished one again.
        """
        try:
            self._commit(names, length, meta)
        except BaseException:
            self.close()
            try:
                with open(self.part_path, "r+b", buffering=0) as fh:
                    _write_all(fh, self._mark())
            except OSError:
                pass  # already renamed, or the disk failed: a resume will say so
            raise

    def _commit(self, names, length, meta):
        names = sorted(names)
        shape = (self.rows, len(names), length)
        source = self.part_path
        if names == self.names and length == self._width:
            self._fh.seek(0)
            _write_all(self._fh, _npy_header(shape))
            os.fsync(self._fh.fileno())
        else:
            source = self._copy_path
            self._copy_common(names, length, shape)
        self.close()
        atomic_write_json(
            self.meta_path,
            {
                "format": FORMAT,
                "version": FORMAT_VERSION,
                "signals": names,
                "shape": list(shape),
                **meta,
            },
            indent=None,
        )
        self._created.append(self.meta_path)
        _replace(source, self.path)
        self._layout = (self.path, names, length)
        if source != self.part_path:
            self._remove(self.part_path)

    def _copy_common(self, names, length, shape):
        views = [self.view(nm, length) for nm in names]
        step = max(1, CHUNK_BYTES // (_ITEM * len(names) * length))
        with open(self._copy_path, "xb", buffering=0) as out:
            self._created.append(self._copy_path)
            _write_all(out, _npy_header(shape))
            for a in range(0, self.rows, step):
                _write_array(out, np.stack([v[a : a + step] for v in views], axis=1))
            os.fsync(out.fileno())

    def close(self):
        """Close the file being written, if any."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def discard(self):
        """Close and delete what this store wrote, unless it was committed."""
        self.close()
        committed = os.path.lexists(self.path)
        for path in self._created:
            if not (committed and path == self.meta_path):
                self._remove(path)

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning("Could not delete %s: %s", path, e)
