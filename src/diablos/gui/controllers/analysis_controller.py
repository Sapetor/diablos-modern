"""
AnalysisController - headless orchestration for the "Linearize & Analyze" feature.

Wraps :class:`diablos.core.analysis.linearizer.Linearizer` and produces the shared
result-dict contract consumed by the results window. This module is HEADLESS:
it imports no Qt. The two BaseAnalyzer frequency-domain helpers it reuses
(``_auto_frequency_range`` and ``_compute_stability_margins``) are imported
lazily inside :meth:`analyze` so that merely importing this controller never
pulls in PyQt6 / pyqtgraph.

Result-dict contract (see also the results window which consumes EXACTLY this):

    {
      "ok": bool, "error": str,
      "n_states": int,
      "state_names": [str], "input_names": [str], "output_names": [str],
      "A": [[float]], "B": [[float]]|[], "C": [[float]]|[], "D": [[float]]|[],
      "poles": [[re,im], ...], "zeros": [[re,im], ...],
      "stability": str|None, "is_bibo_stable": bool|None, "loop_transfer": bool,
      "gain_margin_status": str|None, "phase_margin_status": str|None,
      "is_stable": bool, "time_constants": [float],
      "oscillatory_modes": [{"omega_n","zeta","period"}],
      "gain_margin_db": float|None, "phase_margin_deg": float|None,
      "gain_crossover": float|None, "phase_crossover": float|None,
      "tf_num": [float]|None, "tf_den": [float]|None,
      "bode": {"w":[float], "mag_db":[float], "phase_deg":[float]}|None,
      "step_response": {"t":[float], "y":[float]}|None,
      "impulse_response": {"t":[float], "y":[float]}|None,
      "controllable": bool|None, "observable": bool|None,
      "operating_point": {block_name: value},
      "summary": str,
    }
"""

import logging

import numpy as np

from diablos.core.analysis.linearizer import Linearizer
from diablos.core.i18n import tr

logger = logging.getLogger(__name__)


def _empty_result(error=""):
    """A fully-populated failure result so the consuming window never KeyErrors."""
    return {
        "ok": False,
        "error": error,
        "n_states": 0,
        "state_names": [],
        "input_names": [],
        "output_names": [],
        "A": [],
        "B": [],
        "C": [],
        "D": [],
        "poles": [],
        "zeros": [],
        "is_stable": False,
        "stability": None,
        "is_bibo_stable": None,
        "loop_transfer": False,
        "gain_margin_status": None,
        "phase_margin_status": None,
        "time_constants": [],
        "oscillatory_modes": [],
        "gain_margin_db": None,
        "phase_margin_deg": None,
        "gain_crossover": None,
        "phase_crossover": None,
        "tf_num": None,
        "tf_den": None,
        "bode": None,
        "step_response": None,
        "impulse_response": None,
        "controllable": None,
        "observable": None,
        "operating_point": {},
        "summary": "",
    }


class AnalysisController:
    """Headless orchestrator: linearize a diagram and assemble the result dict."""

    def __init__(self, dsim):
        self.dsim = dsim

    # ------------------------------------------------------------------ public

    def analyze(
        self,
        input_blocks=None,
        output_blocks=None,
        find_trim=False,
        loop_transfer=False,
        *,
        sampled=False,
        loop_break=False,
    ):
        """Linearize ``self.dsim`` and return the shared result-dict contract.

        Args:
            input_blocks: optional list of source-block names treated as inputs.
            output_blocks: optional list of block names whose signal is output.
            loop_transfer: caller confirms the selected SISO path is L(s).
            find_trim: if True, solve for an equilibrium first and linearize there.

        Returns:
            The result dict. On any failure (uncompilable diagram, bad I/O,
            internal error) returns ``{"ok": False, "error": <msg>, ...}`` rather
            than raising.
        """
        try:
            # Compiling marks the engine initialized. The live canvas would
            # interpret that as a request to start stepping the simulation.
            lin = Linearizer(self.dsim.clone_for_analysis())

            if sampled and find_trim:
                raise ValueError(tr("Trim is available only for continuous models."))
            operating_point = None
            trim_note = None
            if find_trim:
                trim = lin.find_operating_point()
                operating_point = trim.get("operating_point")
                if trim.get("success"):
                    trim_note = tr("Operating point found (trim succeeded).")
                else:
                    trim_note = tr(
                        "Trim solve did not converge; linearizing at the best "
                        "estimate ({message}).",
                        message=trim.get("message", tr("no message")),
                    )

            lin_res = lin.linearize_at_point(
                operating_point=operating_point,
                input_blocks=input_blocks,
                output_blocks=output_blocks,
                **({"sampled": True} if sampled else {}),
                **({"loop_break": loop_break} if loop_break else {}),
            )
            if lin_res is None:
                return _empty_result(tr("Diagram has no continuous states; nothing to linearize."))

            return self._assemble(lin_res, trim_note=trim_note, loop_transfer=loop_transfer)

        except ValueError as exc:
            # Uncompilable diagram / unknown I/O block: expected, surfaced cleanly.
            logger.info("AnalysisController: linearization unavailable: %s", exc)
            res = _empty_result(str(exc))
            res["summary"] = tr("Analysis unavailable:\n{error}", error=exc)
            return res
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("AnalysisController: unexpected failure")
            res = _empty_result(tr("Unexpected error: {error}", error=exc))
            res["summary"] = tr("Analysis failed:\n{error}", error=exc)
            return res

    def find_trim(self, input_overrides=None):
        """Solve for an operating point (equilibrium) of ``self.dsim``.

        Solves f(0, y*) = 0 on the compiled ODE RHS via the linearizer's
        :meth:`find_operating_point`. This is the find-equilibrium half of the
        trim -> linearize -> analyze workflow, surfaced as a standalone tool.

        Args:
            input_overrides: optional {source_block: value} held fixed while
                solving (e.g. a constant control input).

        Returns:
            A headless result dict::

                {
                  "ok": bool, "error": str,
                  "success": bool, "message": str,
                  "residual_norm": float|None,
                  "states": [{"name": str, "value": float}],
                  "operating_point": {block_name: value},
                  "summary": str,
                }

            On any failure returns ``{"ok": False, "error": <msg>, ...}`` rather
            than raising.
        """
        try:
            # Compiling marks the engine initialized. The live canvas would
            # interpret that as a request to start stepping the simulation.
            lin = Linearizer(self.dsim.clone_for_analysis())
            trim = lin.find_operating_point(input_overrides=input_overrides)

            y = np.atleast_1d(np.asarray(trim.get("y", []), dtype=float)).flatten()
            if y.size == 0:
                res = self._empty_trim(
                    tr("Diagram has no continuous states; no operating point to solve for.")
                )
                res["summary"] = res["error"]
                return res

            names = list(trim.get("state_names", []))
            if len(names) != y.size:
                names = [f"x{i}" for i in range(y.size)]
            residual = np.atleast_1d(np.asarray(trim.get("residual", []), dtype=float)).flatten()
            residual_norm = float(np.linalg.norm(residual)) if residual.size else None

            result = self._empty_trim()
            result["ok"] = True
            result["success"] = bool(trim.get("success", False))
            result["message"] = str(trim.get("message", ""))
            result["residual_norm"] = residual_norm
            result["states"] = [{"name": str(n), "value": float(v)} for n, v in zip(names, y)]
            result["operating_point"] = self._operating_point_to_dict(
                trim.get("operating_point"), names
            )
            result["summary"] = self._build_trim_summary(result)
            return result

        except ValueError as exc:
            logger.info("AnalysisController: trim unavailable: %s", exc)
            res = self._empty_trim(str(exc))
            res["summary"] = tr("Operating-point search unavailable:\n{error}", error=exc)
            return res
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("AnalysisController: unexpected trim failure")
            res = self._empty_trim(tr("Unexpected error: {error}", error=exc))
            res["summary"] = tr("Operating-point search failed:\n{error}", error=exc)
            return res

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _empty_trim(error=""):
        """A fully-populated trim failure result (window never KeyErrors)."""
        return {
            "ok": False,
            "error": error,
            "success": False,
            "message": "",
            "residual_norm": None,
            "states": [],
            "operating_point": {},
            "summary": "",
        }

    @staticmethod
    def _build_trim_summary(result):
        lines = []
        if result["success"]:
            lines.append(tr("Operating point found (trim converged)."))
        else:
            lines.append(tr("Trim did NOT converge; showing the best estimate."))
        msg = result.get("message")
        if msg:
            lines.append(tr("Solver: {message}", message=msg))
        rn = result.get("residual_norm")
        if rn is not None:
            lines.append(tr("Residual ||f(y*)||: {value}", value=f"{rn:.4g}"))
        lines.append(tr("States: {count}", count=len(result["states"])))
        return "\n".join(lines)

    def _assemble(self, lin_res, trim_note=None, loop_transfer=False):
        """Convert a Linearizer result into the shared result-dict contract."""
        A = np.atleast_2d(np.asarray(lin_res["A"], dtype=float))
        n_states = int(lin_res.get("n_states", A.shape[0]))

        eigenvalues = lin_res.get("eigenvalues")
        if eigenvalues is None:
            eigenvalues = np.linalg.eigvals(A) if A.size else np.array([])
        poles = self._complex_to_pairs(eigenvalues)

        has_io = "B" in lin_res and "C" in lin_res and "D" in lin_res

        result = _empty_result()
        result["ok"] = True
        result["error"] = ""
        result["n_states"] = n_states
        result["state_names"] = list(lin_res.get("state_names", []))
        result["A"] = A.tolist()
        result["poles"] = poles
        result["stability"] = lin_res.get("stability")
        result["is_bibo_stable"] = self._opt_bool(lin_res.get("is_bibo_stable"))
        dt = lin_res.get("sample_time", 0.0)
        result["sample_time"] = dt
        result["loop_break"] = lin_res.get("loop_break")
        loop_transfer = loop_transfer or bool(result["loop_break"])
        result["loop_transfer"] = loop_transfer
        result["is_stable"] = bool(lin_res.get("is_stable", False))
        result["time_constants"] = [float(t) for t in lin_res.get("time_constants", [])]
        result["oscillatory_modes"] = [
            {
                "omega_n": float(m.get("omega_n", 0.0)),
                "zeta": float(m.get("zeta", 0.0)),
                "period": float(m.get("period", float("inf"))),
            }
            for m in lin_res.get("oscillatory_modes", [])
        ]
        result["operating_point"] = self._operating_point_to_dict(
            lin_res.get("operating_point"), result["state_names"]
        )

        tf_num = tf_den = None
        if has_io:
            result["B"] = np.atleast_2d(np.asarray(lin_res["B"], dtype=float)).tolist()
            result["C"] = np.atleast_2d(np.asarray(lin_res["C"], dtype=float)).tolist()
            result["D"] = np.atleast_2d(np.asarray(lin_res["D"], dtype=float)).tolist()
            result["input_names"] = list(lin_res.get("input_names", []))
            result["output_names"] = list(lin_res.get("output_names", []))
            result["controllable"] = self._opt_bool(lin_res.get("controllable"))
            result["observable"] = self._opt_bool(lin_res.get("observable"))

            tf = lin_res.get("transfer_function") or {}
            tf_num = tf.get("num")
            tf_den = tf.get("den")

        # ss2tf defaults to the first input even for a multi-input model.
        siso = (
            has_io
            and np.shape(result["B"])[1] == 1
            and len(result["C"]) == 1
            and self._is_siso_tf(tf_num, tf_den)
        )
        if loop_transfer and not siso:
            raise ValueError(tr("Loop margins require one input and one output channel."))
        if siso:
            num = np.atleast_1d(np.asarray(tf_num, dtype=float)).flatten()
            den = np.atleast_1d(np.asarray(tf_den, dtype=float)).flatten()
            result["tf_num"] = num.tolist()
            result["tf_den"] = den.tolist()
            result["zeros"] = self._tf_zeros(num)
            bode, margins = self._bode_and_margins(num, den, loop_transfer, dt)
            result["bode"] = bode
            if margins is not None:
                for kind, unit in (("gain", "db"), ("phase", "deg")):
                    status = f"{kind}_margin_status"
                    result[status] = margins[status]
                    if margins[status] == "found":
                        key = f"{kind}_margin_{unit}"
                        result[key] = margins[key]
                        result[f"{kind}_crossover"] = margins[f"{kind}_crossover_w"]
            step, impulse = self._step_impulse(num, den, dt)
            result["step_response"] = step
            result["impulse_response"] = impulse

        result["summary"] = self._build_summary(result, lin_res, trim_note)
        return result

    # -- conversions ----------------------------------------------------------

    @staticmethod
    def _complex_to_pairs(values):
        """[[re, im], ...] for a 1-D array of (possibly complex) numbers."""
        arr = np.atleast_1d(np.asarray(values, dtype=complex))
        return [[float(np.real(v)), float(np.imag(v))] for v in arr]

    @staticmethod
    def _opt_bool(val):
        return None if val is None else bool(val)

    @staticmethod
    def _operating_point_to_dict(op, state_names):
        """Map the operating-point vector to {state_name: value}."""
        if op is None:
            return {}
        if isinstance(op, dict):
            out = {}
            for k, v in op.items():
                arr = np.atleast_1d(np.asarray(v, dtype=float))
                out[k] = float(arr[0]) if arr.size == 1 else arr.tolist()
            return out
        arr = np.atleast_1d(np.asarray(op, dtype=float)).flatten()
        names = state_names if len(state_names) == arr.size else [f"x{i}" for i in range(arr.size)]
        return {nm: float(v) for nm, v in zip(names, arr)}

    @staticmethod
    def _is_siso_tf(num, den):
        """True only for a usable single-input single-output TF."""
        if num is None or den is None:
            return False
        num_a = np.asarray(num)
        # ss2tf returns a 2D num for multi-output systems; only SISO is 1-D.
        if num_a.ndim > 1 and num_a.shape[0] != 1:
            return False
        den_a = np.atleast_1d(np.asarray(den, dtype=float)).flatten()
        return den_a.size >= 1 and np.any(den_a)

    @staticmethod
    def _tf_zeros(num):
        """Finite zeros (roots of the numerator) as [[re, im], ...]."""
        num = np.atleast_1d(np.asarray(num, dtype=float)).flatten()
        if num.size <= 1 or not np.any(num):
            return []
        try:
            roots = np.roots(num)
        except (np.linalg.LinAlgError, ValueError):
            return []
        roots = roots[np.isfinite(roots)]
        return [[float(np.real(r)), float(np.imag(r))] for r in roots]

    @staticmethod
    def _bode_and_margins(num, den, loop_transfer=False, dt=0.0):
        """Compute a continuous Bode response and gain/phase margins.

        Reuses BaseAnalyzer's static helpers for the frequency grid and the
        margin extraction. Imported lazily to keep this module Qt-free at import.

        Returns (bode_dict, margins_dict). On failure (bode_dict, None) or
        (None, None).
        """
        from scipy import signal
        from diablos.gui.analysis.analyzers.base_analyzer import BaseAnalyzer

        try:
            if dt:
                w = np.minimum(
                    BaseAnalyzer._auto_frequency_range(num, den, dt=dt, n_points=2048), np.pi / dt
                )
                z = np.exp(1j * w * dt)
                with np.errstate(divide="ignore", invalid="ignore"):
                    response = np.polyval(num, z) / np.polyval(den, z)
            else:
                w = BaseAnalyzer._auto_frequency_range(num, den)
                tf = signal.TransferFunction(num, den)
                w, response = tf.freqresp(w=w)
            with np.errstate(divide="ignore", invalid="ignore"):
                mag_db = 20.0 * np.log10(np.abs(response))
            phase_deg = np.degrees(np.angle(response))
            # Preserve gaps for crossover detection. Filter only the plot data.
            samples = w, mag_db, phase_deg
            finite = np.isfinite(w) & np.isfinite(mag_db) & np.isfinite(phase_deg)
            w = np.asarray(w)[finite]
            mag_db = np.asarray(mag_db)[finite]
            phase_deg = np.degrees(np.unwrap(np.angle(response[finite])))
        except Exception:
            logger.warning("Bode computation failed", exc_info=True)
            return None, None

        bode = {
            "w": [float(v) for v in w],
            "mag_db": [float(v) for v in mag_db],
            "phase_deg": [float(v) for v in phase_deg],
        }

        if not loop_transfer:
            return bode, None
        try:
            margins = BaseAnalyzer._compute_stability_margins(*samples)
        except Exception:
            logger.warning("Stability-margin computation failed", exc_info=True)
            margins = None

        return bode, margins

    @staticmethod
    def _step_impulse(num, den, dt=0.0):
        """Time-domain step and impulse responses of a SISO num/den system.

        Returns (step_dict, impulse_dict), each ``{"t": [...], "y": [...]}`` or
        None. scipy auto-selects the time horizon from the system poles.
        """
        from scipy import signal

        out = {}
        for name, fn in (("step", signal.step), ("impulse", signal.impulse)):
            try:
                if dt:
                    discrete = signal.dstep if name == "step" else signal.dimpulse
                    t, y = discrete((num, den, dt), n=201)
                else:
                    t, y = fn((num, den))
                t = np.asarray(t, dtype=float).flatten()
                y = np.asarray(y, dtype=float).flatten()
                finite = np.isfinite(t) & np.isfinite(y)
                t, y = t[finite], y[finite]
                out[name] = (
                    {"t": [float(v) for v in t], "y": [float(v) for v in y]} if t.size else None
                )
            except Exception:
                logger.warning("%s-response computation failed", name, exc_info=True)
                out[name] = None
        return out["step"], out["impulse"]

    # -- summary --------------------------------------------------------------

    @staticmethod
    def _fmt_complex(v):
        re = float(np.real(v))
        im = float(np.imag(v))
        if abs(im) < 1e-9:
            return f"{re:.4g}"
        sign = "+" if im >= 0 else "-"
        return f"{re:.4g} {sign} {abs(im):.4g}j"

    def _build_summary(self, result, lin_res, trim_note):
        """Human-readable multi-line summary."""
        lines = []

        if trim_note:
            lines.append(trim_note)

        lines.append(tr("States: {count}", count=result["n_states"]))

        if result["loop_break"]:
            junction, port = result["loop_break"]
            lines.append(
                tr(
                    "Feedback opened at {block}, input {port}. Stability refers to the open loop.",
                    block=junction,
                    port=port + 1,
                )
            )
        pade = lin_res.get("pade")
        if pade:
            lines.append(
                tr(
                    "Transport delays approximated (Padé, order {order}): {blocks}",
                    order=pade["order"],
                    blocks=", ".join(f"{k} = {v:.6g} s" for k, v in pade["delays"].items()),
                )
            )
        if result["sample_time"]:
            lines.append(tr("Sample period (s): {dt}", dt=result["sample_time"]))
            verdict = {
                "asymptotically_stable": tr("Stable"),
                "marginal": tr("Marginal"),
                "unstable": tr("Unstable"),
            }.get(result["stability"], tr("Inconclusive"))
        elif result["is_stable"]:
            verdict = tr("STABLE (all poles in the open left-half plane)")
        elif lin_res.get("is_marginally_stable"):
            verdict = tr("MARGINALLY STABLE (semisimple imaginary-axis poles)")
        elif result["stability"] == "inconclusive":
            verdict = tr("INCONCLUSIVE (near the stability boundary)")
        else:
            verdict = tr("UNSTABLE (right-half-plane or defective imaginary-axis pole)")
        lines.append(tr("Internal stability: {verdict}", verdict=verdict))
        if result["B"]:
            bibo = result["is_bibo_stable"]
            answer = tr("inconclusive") if bibo is None else (tr("yes") if bibo else tr("no"))
            lines.append(tr("BIBO stable for selected I/O: {answer}", answer=answer))

        dom = lin_res.get("dominant_pole")
        if dom is not None:
            lines.append(tr("Dominant pole: {value}", value=self._fmt_complex(dom)))

        if result["poles"]:
            ev_str = ", ".join(self._fmt_complex(complex(re, im)) for re, im in result["poles"])
            lines.append(tr("Eigenvalues: {values}", values=ev_str))

        if result["time_constants"]:
            tcs = ", ".join(f"{t:.4g}s" for t in sorted(result["time_constants"]))
            lines.append(tr("Time constants: {values}", values=tcs))

        if result["oscillatory_modes"]:
            for m in result["oscillatory_modes"]:
                lines.append(
                    tr(
                        "Oscillatory mode: omega_n={omega_n} rad/s, zeta={zeta}, period={period}s",
                        omega_n=f"{m['omega_n']:.4g}",
                        zeta=f"{m['zeta']:.4g}",
                        period=f"{m['period']:.4g}",
                    )
                )

        if result["controllable"] is not None:
            lines.append(
                tr(
                    "Controllable: {answer}",
                    answer=tr("yes") if result["controllable"] else tr("no"),
                )
            )
        if result["observable"] is not None:
            lines.append(
                tr(
                    "Observable: {answer}",
                    answer=tr("yes") if result["observable"] else tr("no"),
                )
            )

        if result["tf_num"] is not None and result["tf_den"] is not None:
            lines.append(
                tr(
                    "Transfer function: num={num}, den={den}",
                    num=self._fmt_poly(result["tf_num"]),
                    den=self._fmt_poly(result["tf_den"]),
                )
            )

        if result["loop_transfer"]:

            def display_margin(kind, unit, suffix):
                status = result[f"{kind}_margin_status"]
                if status == "nonisolated":
                    return tr("non-isolated crossover")
                if status == "not_found_in_band":
                    return tr("no crossover detected in sweep")
                value = result[f"{kind}_margin_{unit}"]
                if value is None:
                    return tr("n/a")
                frequency = result[f"{kind}_crossover"]
                return f"{value:.4g} {suffix}" + tr(" @ {v} rad/s", v=f"{frequency:.4g}")

            lines.append(tr("Open-loop L(z)") if result["sample_time"] else tr("Open-loop L(s)"))
            lines.append(
                tr(
                    "Gain margin: {gain_margin}, Phase margin: {phase_margin}",
                    gain_margin=display_margin("gain", "db", "dB"),
                    phase_margin=display_margin("phase", "deg", "deg"),
                )
            )
        elif result["tf_num"] is not None:
            lines.append(
                tr("Margins require an open loop.")
                if result["sample_time"]
                else tr("Margins require an explicitly selected open-loop transfer L(s).")
            )

        return "\n".join(lines)

    @staticmethod
    def _fmt_poly(coeffs):
        return "[" + ", ".join(f"{c:.4g}" for c in coeffs) + "]"
