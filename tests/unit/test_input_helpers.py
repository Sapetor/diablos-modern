"""Unit tests for the shared sample-time gating helpers in ``diablos.blocks.input_helpers``.

Sample-instant gating used to be copy-pasted into every discrete-rate block with
two different tolerances (1e-9 in ZeroOrderHold/FirstOrderHold/RateTransition,
1e-12 in PacketLoss/NetworkChannel/RandomSource) and, in two of them, with no
guard against a non-positive period. Both now live here.
"""

import numpy as np
import pytest

from diablos.blocks.input_helpers import (
    SAMPLE_TIME_EPS,
    advance_sample_time,
    fit_channels,
    sample_due,
)


@pytest.mark.unit
class TestSampleDue:
    def test_due_at_and_after_the_scheduled_instant(self):
        assert sample_due(0.1, 0.1)
        assert sample_due(0.2, 0.1)

    def test_not_due_before_the_scheduled_instant(self):
        assert not sample_due(0.09, 0.1)

    def test_tolerates_accumulated_floating_point_drift(self):
        """0.1 summed ten times lands just below 1.0; the sample must still fire."""
        scheduled = 0.0
        for _ in range(10):
            scheduled += 0.1
        assert scheduled != 1.0  # the drift this tolerance exists for
        assert sample_due(1.0, scheduled)

    def test_one_epsilon_for_every_block(self):
        assert SAMPLE_TIME_EPS == 1e-9


@pytest.mark.unit
@pytest.mark.timeout(10)
class TestAdvanceSampleTime:
    def test_advances_by_whole_periods_past_the_current_time(self):
        params = {"_next_": 0.0}
        advance_sample_time(params, "_next_", 0.0, 0.1)
        assert params["_next_"] == pytest.approx(0.1)

    def test_catches_up_after_a_large_time_jump(self):
        params = {"_next_": 0.0}
        advance_sample_time(params, "_next_", 1.0, 0.1)
        assert params["_next_"] > 1.0
        assert params["_next_"] == pytest.approx(1.1, abs=1e-9)

    @pytest.mark.parametrize("step", [0.0, -0.1, float("nan"), float("inf")])
    def test_non_positive_or_non_finite_period_returns_promptly(self, step):
        """This is the ZOH/FOH hang: the naive loop never terminates here."""
        params = {"_next_": 0.0}
        advance_sample_time(params, "_next_", 0.25, step)
        assert params["_next_"] == pytest.approx(0.25)

    def test_missing_key_is_seeded_from_the_current_time(self):
        params = {}
        advance_sample_time(params, "_next_", 0.5, 0.1)
        assert params["_next_"] == pytest.approx(0.6)


@pytest.mark.unit
class TestFitChannels:
    """One sample of a recorder against the channels recorded so far."""

    @pytest.mark.parametrize(
        "parts, widths, row, new_widths, columns",
        [
            ([[1.0, 2.0], [3.0]], [2, 1], [1, 2, 3], [2, 1], None),
            # A scalar holds for every channel of its port.
            ([[9.0], [3.0]], [2, 1], [9, 9, 3], [2, 1], None),
            # A port that was a scalar becomes a vector.
            ([[3.0], [1.0, 2.0]], [1, 1], [3, 1, 2], [1, 2], [0, 1, 1]),
            ([[1.0, 2.0], [5.0, 6.0]], [1, 2], [1, 2, 5, 6], [2, 2], [0, 0, 1, 2]),
            # Other widths are padded or cut.
            ([[1.0, 2.0]], [3], [1, 2, 0], [3], None),
            ([[1.0, 2.0, 3.0]], [2], [1, 2], [2], None),
        ],
    )
    def test_cases(self, parts, widths, row, new_widths, columns):
        out = fit_channels([np.array(p) for p in parts], widths)
        assert out[0].tolist() == row
        assert out[1] == new_widths
        assert (None if out[2] is None else out[2].tolist()) == columns
