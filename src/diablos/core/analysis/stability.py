"""Continuous and discrete stability of a linearization and its selected I/O map."""

import numpy as np


def internal_stability(A, poles, *, discrete=False):
    """Classify boundedness of exp(At), allowing only semisimple axis poles.

    Use a narrow roundoff threshold for testing multiplicities and a wider
    uncertainty band for a numerical Jacobian. A small real part alone is
    insufficient evidence that a pole lies on the imaginary axis.
    """
    if discrete:
        # Test powers of A on the unit circle, including defective repeated poles.
        radius = np.abs(poles)
        if np.any(radius > 1 + 1e-9):
            return "unstable"
        boundary = poles[radius >= 1 - 1e-9]
        if not boundary.size:
            return "asymptotically_stable"
        tol = np.finfo(float).eps * len(A) * 8
        if np.any(abs(abs(boundary) - 1) > tol):
            return "inconclusive"
        for pole in boundary:
            count = np.count_nonzero(abs(boundary - pole) <= tol)
            if count > 1:
                singular = np.linalg.svd(A - pole * np.eye(len(A)), compute_uv=False)
                if np.count_nonzero(singular <= tol * max(1.0, singular[0])) < count:
                    return "unstable"
        return "marginal"
    scale = np.maximum(1.0, np.abs(poles))
    band = 1e-9 * scale
    if np.any(poles.real > band):
        return "unstable"
    boundary = poles[poles.real >= -band]
    if not boundary.size:
        return "asymptotically_stable"

    n = len(A)
    eps = np.finfo(float).eps * n
    uncertain = False
    boundary = boundary[np.argsort(boundary.imag)]
    frequencies = boundary.imag
    gaps = np.diff(frequencies)
    for group in np.split(
        boundary, np.flatnonzero(gaps > 1e-9 * np.maximum(1, abs(frequencies[:-1]))) + 1
    ):
        omega = np.mean(group.imag)
        scale = max(1.0, abs(omega))
        if np.ptp(group.imag) > 8 * eps * scale or np.any(np.abs(group.real) > eps * abs(omega)):
            uncertain = True
            continue
        if len(group) == 1:
            continue
        # Equal algebraic and geometric multiplicities exclude Jordan chains.
        singular = np.linalg.svd(A - 1j * omega * np.eye(n), compute_uv=False)
        tol = eps * max(scale, singular[0])
        if np.count_nonzero(singular <= tol) == len(group):
            continue
        if np.count_nonzero(singular <= max(1e-9 * scale, 8 * tol)) < len(group):
            return "unstable"
        uncertain = True
    return "inconclusive" if uncertain else "marginal"


def _basis(matrix):
    """Orthonormal column basis, refusing to split a borderline singular spectrum."""
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    tol = np.finfo(float).eps * max(matrix.shape) * s[0]
    if np.any((s > tol / 4) & (s <= 4 * tol)):
        raise np.linalg.LinAlgError("Uncertain numerical rank")
    return u[:, s > tol]


def bibo_stability(A, B, C, stability, *, discrete=False):
    """Test asymptotic stability on the reachable, observable subsystem only.

    D is a finite static gain. Remove unreachable modes first, then quotient
    out unobservable modes. Neither can contribute poles to the I/O map.
    """
    if stability == "asymptotically_stable":
        return True
    try:
        for output_side in (False, True):
            operator, seed = (A.T, C.T) if output_side else (A, B)
            # Grow a block Krylov space without forming high powers of A.
            q = _basis(seed)
            if not q.shape[1]:
                return True
            while q.shape[1] < len(A):
                expanded = _basis(np.hstack((q, operator @ q)))
                if expanded.shape[1] < q.shape[1]:
                    return None
                if expanded.shape[1] == q.shape[1]:
                    break
                q = expanded
            if q.shape[1] < len(A):
                A = q.T @ A @ q
                C = C @ q
                stability = internal_stability(A, np.linalg.eigvals(A), discrete=discrete)
        return None if stability == "inconclusive" else stability == "asymptotically_stable"
    except np.linalg.LinAlgError:
        return None
