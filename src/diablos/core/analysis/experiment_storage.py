"""What a Monte-Carlo ensemble or parameter sweep writes to disk, and when.

Both runners wrap their run loop in an :class:`ExperimentStorage`. It decides
the fate of the trace file: a complete experiment gets its final name, a
cancelled one keeps the ``.part`` file its partial result reads from, and an
exception (``KeyboardInterrupt`` included) removes what was written.

With a checkpoint it also saves the accumulator every few runs and once more
when the experiment stops early, for whatever reason, and it keeps the trace
file instead of removing it. The trace file is flushed before each checkpoint,
so it always holds at least the rows the checkpoint counts.

Without a ``trace_dir`` or checkpoint it does nothing and touches no file.
"""

import logging

import numpy as np

from diablos.core.analysis.trace_store import TraceStore

logger = logging.getLogger(__name__)

__all__ = ["ExperimentStorage"]


class ExperimentStorage:
    """Context manager around one experiment of ``n`` runs.

    Give :attr:`store` to the accumulator, pass that to :meth:`attach`, feed
    :meth:`record` from the run loop, starting at the index ``attach``
    returned, and return :meth:`finish`.
    """

    def __init__(self, n, trace_dir, kind, checkpoint=None, keep_traces=True):
        self.n = n
        self.kind = kind
        self.acc = None
        self.folded = 0  # the next run index too, as long as there is no gap
        self._checkpoint = checkpoint
        self._saved = None if checkpoint is None else checkpoint.load()
        self._saved_at = None  # value of ``folded`` in the checkpoint on disk
        self._saving = False
        self._clean = True  # False while a run is half folded
        # Traces of a checkpointed run live in a file even if the caller wants
        # arrays: saving them again with each checkpoint would cost O(n^2).
        self._load_traces = checkpoint is not None and trace_dir is None
        directory = checkpoint.directory if self._load_traces and keep_traces else trace_dir
        self.store = None
        if directory is not None:
            trace = self._saved[0]["trace"] if self._saved else {}
            self.store = TraceStore(directory, **trace)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and self._saving and self._clean:
            self._save()
        if self.store is not None:
            if exc_type is None or self._checkpoint is not None:
                self.store.close()
            else:
                self.store.discard()
        return False

    def attach(self, acc):
        """Use ``acc`` and return the index of the first run to execute.

        Restores ``acc`` from the checkpoint if there is one, else writes the
        first checkpoint, which also shows that the folder is writable.
        """
        self.acc = acc
        checkpoint = self._checkpoint
        if checkpoint is None:
            return 0
        if self._saved is None:
            self._write()
        else:
            meta, arrays = self._saved
            self._saved = None
            try:
                acc.restore(meta["accumulator"], arrays)
            except (KeyError, ValueError, TypeError) as e:
                raise checkpoint.damaged(repr(e)) from e
            self.folded = self._saved_at = int(meta["next_index"])
            logger.info(
                "Resuming the experiment at run %d/%d from %s",
                self.folded,
                self.n,
                checkpoint.path,
            )
        self._saving = True
        return self.folded

    def record(self, index, rec):
        """Fold one run's record (called in run-index order)."""
        if self._saving and index != self.folded:
            # A cancelled pool reports finished runs beyond one that was
            # aborted. A resume needs the runs up to that gap only.
            self._save()
            self._saving = False
        self._clean = False
        self.acc.add(index, rec)
        self.folded += 1
        self._clean = True
        if self._saving and self.folded % self._checkpoint.every == 0:
            self._save()

    def _write(self):
        trace = None
        if self.store is not None:
            self.store.sync()
            trace = self.store.state()
        self._checkpoint.save(self.folded, self.acc.state(), trace)
        self._saved_at = self.folded

    def _save(self):
        """Write a checkpoint; on failure the previous one stays valid."""
        if self._saved_at == self.folded:
            return
        try:
            self._write()
        except OSError as e:
            logger.warning(
                "Could not write %s: %s. The checkpoint still holds the first %d runs.",
                self._checkpoint.path,
                e,
                self._saved_at,
            )

    def finish(self, build, key):
        """``build()`` the result dict and give the trace file its final name.

        ``key`` is where the result keeps each signal's traces. The file is
        committed only after the result (percentiles included) was built from
        it and only if every run was folded.
        """
        if self._saving:
            # Before build(), which pads the trace file of a cancelled sweep.
            self._save()
            self._saving = False
        result = build()
        complete = self.folded >= self.n
        if self.store is not None:
            self._finish_traces(result, key, complete)
        if complete and self._checkpoint is not None:
            self._checkpoint.delete()
        return result

    def _finish_traces(self, result, key, complete):
        store, signals = self.store, result["signals"]
        if self._load_traces:
            for entry in signals.values():
                if entry[key] is not None:
                    entry[key] = np.asarray(entry[key])
            if complete:
                store.discard()
        elif not signals or not store.rows:
            # No run succeeded, no signal is common to all of them, or (with a
            # sample of traces) none of the sampled runs succeeded.
            if complete or self._checkpoint is None:
                store.discard()
        elif complete:
            length = len(result["timeline"])
            meta = {
                "kind": self.kind,
                "row_index": self.acc.row_index,
                "timeline": result["timeline"].tolist(),
            }
            store.commit(signals, length, meta)
            for name, entry in signals.items():
                entry[key] = store.view(name, length)
        else:
            logger.info(
                "Experiment stopped after %d/%d runs; its traces stay in %s",
                self.folded,
                self.n,
                store.part_path,
            )
