"""What a Monte-Carlo ensemble or parameter sweep writes to disk, and when.

Both runners wrap their run loop in an :class:`ExperimentStorage`. It decides
the fate of the trace file: a complete experiment gets its final name, a
cancelled one keeps the ``.part`` file its partial result reads from, and an
exception (``KeyboardInterrupt`` included) removes what was written. Without a
``trace_dir`` it does nothing and touches no file.
"""

import logging

from diablos.core.analysis.trace_store import TraceStore

logger = logging.getLogger(__name__)

__all__ = ["ExperimentStorage"]


class ExperimentStorage:
    """Context manager around one experiment of ``n`` runs.

    Give :attr:`store` to the accumulator, set :attr:`acc` to it, feed
    :meth:`record` from the run loop and return :meth:`finish`.
    """

    def __init__(self, n, trace_dir, kind):
        self.n = n
        self.kind = kind
        self.acc = None
        self.folded = 0
        self.store = None if trace_dir is None else TraceStore(trace_dir)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.store is not None:
            if exc_type is None:
                self.store.close()
            else:
                self.store.discard()
        return False

    def record(self, index, rec):
        """Fold one run's record (called in run-index order)."""
        self.acc.add(index, rec)
        self.folded += 1

    def finish(self, build, key):
        """``build()`` the result dict and give the trace file its final name.

        ``key`` is where the result keeps each signal's traces. The file is
        committed only after the result (percentiles included) was built from
        it and only if every run was folded.
        """
        result = build()
        store = self.store
        if store is None:
            return result
        signals = result["signals"]
        if not signals or not store.rows:
            # No run succeeded, no signal is common to all of them, or (with a
            # sample of traces) none of the sampled runs succeeded.
            store.discard()
        elif self.folded == self.n:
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
        return result
