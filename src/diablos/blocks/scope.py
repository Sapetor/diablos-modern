from diablos.blocks.base_block import BaseBlock
from diablos.blocks.input_helpers import fit_channels
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ScopeBlock(BaseBlock):
    def __init__(self):
        super().__init__()

    @property
    def block_name(self):
        return "Scope"

    @property
    def category(self):
        return "Sinks"

    @property
    def b_type(self):
        """Sink block - consumes output without producing further output."""
        return 3

    @property
    def color(self):
        return "red"

    @property
    def io_editable(self):
        return "input"

    @property
    def params(self):
        from diablos.blocks.param_templates import verification_mode_param

        return {
            "labels": {
                "default": "default",
                "type": "string",
                "doc": "Comma-separated legend labels for the plotted signals",
            },
            **verification_mode_param(),
            "_init_start_": {"default": True, "type": "bool"},
        }

    @property
    def doc(self):
        return (
            "Oscilloscope / Plotter."
            "\n\nDisplays time-domain signals during or after simulation."
            "\n\nParameters:"
            "\n- Title: Plot window title."
            "\n- Labels: Comma-separated legend labels."
            "\n\nUsage:"
            "\nThe primary way to visualize simulation results."
            "\nDouble-click after simulation to re-open the plot."
        )

    @property
    def inputs(self):
        return [{"name": "in", "type": "any"}]

    @property
    def outputs(self):
        return []

    def draw_icon(self, block_rect):
        """Draw oscilloscope icon in normalized 0-1 coordinates."""
        from diablos.core.icon_path import IconPath

        path = IconPath()
        path.moveTo(0.1, 0.9)
        path.lineTo(0.9, 0.9)  # x-axis
        path.moveTo(0.1, 0.9)
        path.lineTo(0.1, 0.1)  # y-axis
        path.moveTo(0.1, 0.6)
        path.quadTo(0.3, 0.2, 0.5, 0.6)
        path.quadTo(0.7, 1.0, 0.9, 0.6)
        return path

    @staticmethod
    def _channel_labels(params):
        """One label per channel: the ``labels`` parameter, padded or cut."""
        labels = params.get("labels", "default")
        if labels == "default":
            labels = params.get("_name_", "scope") + "-0"
        labels = labels.replace(" ", "").split(",")[: params["vec_dim"]]
        for i in range(len(labels), params["vec_dim"]):
            labels.append(params["_name_"] + "-" + str(i))
        return labels

    def execute(self, time, inputs, params, **kwargs):
        """
        Collect input signals for plotting.
        """
        logger.debug(f"SCOPE EXECUTE: {self.block_name} time={time} inputs={inputs}")
        # To prevent saving data in wrong iterations (RK45 integration)
        if "_skip_" in params.keys() and params["_skip_"]:
            params["_skip_"] = False
            return {0: np.array([0.0]), "E": False}

        def _coerce(val):
            """Coerce any port value to a 1-d float array.

            Handles None (returns [0.0]) and 0-d numpy arrays (which np.concatenate
            rejects). Without this, an upstream block returning None or a stale
            params['vector'] from a prior fast-path run (which writes a Python
            list, not an ndarray) crashes scope.execute() with
            'zero-dimensional arrays cannot be concatenated'.
            """
            if val is None:
                return np.array([0.0])
            arr = np.atleast_1d(val).flatten()
            return arr if arr.size > 0 else np.array([0.0])

        # The fast-path replay loop writes a Python list to exec_params['vector']
        # after each simulation. If we land here on a later sim with a stale
        # non-ndarray vector, we cannot safely concatenate. Force re-init.
        prev_vec = params.get("vector", None)
        if not isinstance(prev_vec, np.ndarray) or prev_vec.ndim != 1:
            params["_init_start_"] = True

        # Initialization of the saving vector
        # Handle multiple input ports by concatenating all inputs
        if params.get("_init_start_", True):
            logger.debug(f"Scope {params.get('_name_', 'unknown')} initializing, inputs: {inputs}")
            combined_input = [_coerce(inputs[p]) for p in sorted(inputs.keys())]
            aux_vector = np.concatenate(combined_input) if combined_input else np.array([0.0])
            params["_port_widths_"] = [part.size for part in combined_input] or [1]
            params["vec_dim"] = len(aux_vector)
            params["vec_labels"] = self._channel_labels(params)
            params["_init_start_"] = False
            logger.debug(
                f"Scope {params.get('_name_', 'unknown')} initialized, vec_labels: {params['vec_labels']}"
            )
            # Amortized-O(1) append: keep samples in a geometrically-grown flat
            # buffer and expose params['vector'] as a length-bounded view, instead
            # of np.concatenate-ing the entire history every step (which was
            # O(n^2) total for long runs). _scope_buf_/_scope_len_ are runtime
            # state (trailing-underscore => excluded from save and the dialog).
            buf = np.asarray(aux_vector, dtype=float).copy()
            params["_scope_buf_"] = buf
            params["_scope_len_"] = buf.size
            params["vector"] = buf[: buf.size]
        else:
            combined_input = [_coerce(inputs[p]) for p in sorted(inputs.keys())]
            combined_input = combined_input or [np.array([0.0])]
            widths = params.get("_port_widths_")
            if not isinstance(widths, list) or len(widths) != len(combined_input):
                # The number of connected ports changed: start over.
                new_sample = np.concatenate(combined_input).astype(float)
                params["_port_widths_"] = [part.size for part in combined_input]
                params["_scope_buf_"] = new_sample
                params["_scope_len_"] = new_sample.size
                params["vec_dim"] = new_sample.size
                params["vector"] = new_sample[: new_sample.size]
            else:
                new_sample, widths, columns = fit_channels(combined_input, widths)
                if columns is not None:
                    recorded = params["vector"].reshape(-1, params["vec_dim"])[:, columns]
                    params["_scope_buf_"] = params["vector"] = recorded.ravel()
                    params["_scope_len_"] = recorded.size
                    params["_port_widths_"] = widths
                    params["vec_dim"] = new_sample.size
                    params["vec_labels"] = self._channel_labels(params)
                buf = params.get("_scope_buf_")
                cur_len = int(params.get("_scope_len_", 0))
                # Rebuild if the buffer is missing/stale (e.g. a prior fast-path
                # run wrote a plain list to params['vector']).
                if not isinstance(buf, np.ndarray) or buf.ndim != 1 or cur_len > buf.size:
                    buf = (
                        np.atleast_1d(params.get("vector", np.array([0.0])))
                        .astype(float)
                        .flatten()
                        .copy()
                    )
                    cur_len = buf.size
                need = cur_len + new_sample.size
                if need > buf.size:
                    grown = np.empty(max(need, buf.size * 2), dtype=float)
                    grown[:cur_len] = buf[:cur_len]
                    buf = grown
                buf[cur_len:need] = new_sample
                params["_scope_buf_"] = buf
                params["_scope_len_"] = need
                params["vector"] = buf[:need]
        return {0: np.array([0.0]), "E": False}
