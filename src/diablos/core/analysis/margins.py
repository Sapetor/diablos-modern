"""Classical loop margins estimated from a finite frequency response."""

import numpy as np


def _crossings(w, distance, other):
    """Isolated zeros and interpolated values on a log-frequency grid."""
    exact = np.abs(distance) <= 1e-12
    adjacent = exact[1:] & exact[:-1]
    isolated = exact.copy()
    isolated[1:] &= ~adjacent
    isolated[:-1] &= ~adjacent
    hits = [(float(w[i]), float(other[i])) for i in np.flatnonzero(isolated)]
    changes = (np.signbit(distance[1:]) != np.signbit(distance[:-1])) & ~exact[1:] & ~exact[:-1]
    for i in np.flatnonzero(changes):
        f = distance[i] / (distance[i] - distance[i + 1])
        frequency = np.exp((1 - f) * np.log(w[i]) + f * np.log(w[i + 1]))
        hits.append((float(frequency), float((1 - f) * other[i] + f * other[i + 1])))
    return hits, bool(adjacent.any())


def stability_margins(w, mag_db, phase_deg):
    """Find the signed margin nearest zero among all sampled crossings.

    Legacy crossover keys refer to the frequency *of the margin*: GM is
    evaluated at an odd multiple of 180 degrees, PM at unity magnitude.
    An infinite sentinel for an empty search is preserved for older callers.
    Consult the status before displaying a result. A finite sweep cannot
    establish infinite margin, and a plateau has no unique crossover.
    """
    w, mag, phase = (np.asarray(x, dtype=float) for x in (w, mag_db, phase_deg))
    if w.ndim != 1 or w.shape != mag.shape or w.shape != phase.shape:
        raise ValueError("Expected matching 1-D frequency, magnitude and phase arrays")
    valid = np.isfinite(w) & (w > 0) & np.isfinite(mag) & np.isfinite(phase)
    gain, angle = [], []
    flat_gain = flat_phase = False
    # Never interpolate or unwrap across a singularity or a missing sample.
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in edges.reshape(-1, 2):
        freq, db = w[start:stop], mag[start:stop]
        phi = np.degrees(np.unwrap(np.radians(phase[start:stop])))
        if len(freq) < 2:
            continue
        hits, flat = _crossings(freq, db, phi)
        flat_gain |= flat
        # Signed displacement from the nearest odd multiple of 180°.
        angle.extend((f, 180.0 - (-p % 360.0)) for f, p in hits)
        first = int(np.ceil((phi.min() - 180.0 - 1e-12) / 360.0))
        last = int(np.floor((phi.max() - 180.0 + 1e-12) / 360.0))
        for k in range(first, last + 1):
            hits, flat = _crossings(freq, phi - (180.0 + 360.0 * k), db)
            flat_phase |= flat
            gain.extend((f, -m) for f, m in hits)

    result = {}
    for kind, unit, candidates, plateau in (
        ("gain", "db", gain, flat_phase),
        ("phase", "deg", angle, flat_gain),
    ):
        candidates.sort()
        status = "nonisolated" if plateau else ("found" if candidates else "not_found_in_band")
        frequency, value = None, float("inf")
        if status == "found":
            frequency, value = min(candidates, key=lambda pair: abs(pair[1]))
        result[f"{kind}_margin_{unit}"] = value
        result[f"{kind}_crossover_w"] = frequency
        result[f"{kind}_margin_status"] = status
        result[f"{kind}_margin_crossings"] = candidates
    return result
