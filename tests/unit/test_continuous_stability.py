"""Internal stability can differ from stability of the selected transfer."""

import numpy as np
import pytest

from diablos.core.analysis.linearizer import Linearizer
from diablos.core.analysis.stability import bibo_stability

pytestmark = pytest.mark.unit
rotation = np.array([[0.0, -1.0], [1.0, 0.0]])


@pytest.mark.parametrize(
    "A, expected",
    [
        (np.diag([-1.0, -2.0]), "asymptotically_stable"),
        (np.diag([0.0, 0.0, -2.0]), "marginal"),
        (np.array([[0.0, 1.0], [0.0, 0.0]]), "unstable"),
        (np.kron(np.eye(2), rotation), "marginal"),
        (np.block([[rotation, np.eye(2)], [np.zeros((2, 2)), rotation]]), "unstable"),
        (np.diag([-1.0, 1.0]), "unstable"),
        (np.diag([1e-18]), "inconclusive"),
        (np.diag([1e-12]), "inconclusive"),
        (np.diag([-1e-12]), "inconclusive"),
        (np.array([[0.0, 1e-12], [0.0, 0.0]]), "inconclusive"),
    ],
)
def test_internal_stability(A, expected):
    result = Linearizer().analyze_stability(A)
    assert result["stability"] == expected
    assert result["is_stable"] == (expected == "asymptotically_stable")
    assert result["is_marginally_stable"] == (expected == "marginal")
    assert result["is_bibo_stable"] is None


@pytest.mark.parametrize(
    "a, b, c, expected",
    [
        (1.0, 0.0, 1.0, True),
        (1.0, 1.0, 0.0, True),
        (1.0, 1.0, 1.0, False),
        (0.0, 1.0, 1.0, False),
        (1e-12, 1.0, 1.0, None),
    ],
)
def test_bibo_uses_only_visible_modes(a, b, c, expected):
    A = np.diag([-1.0, a])
    stability = Linearizer().analyze_stability(A)["stability"]
    assert bibo_stability(A, np.array([[1.0], [b]]), np.array([[1.0, c]]), stability) is expected
