"""Check stochastic compilation policy and fixed-step behavior."""

from types import SimpleNamespace

import numpy as np
import pytest

from diablos.core.engine.system_compiler import SystemCompiler


@pytest.mark.parametrize("name", ["Noise", "RandomSource", "PacketLoss", "NetworkChannel"])
def test_stochastic_kernels_require_a_clock(name):
    compiler = SystemCompiler()
    block = SimpleNamespace(block_fn=name, name="b", effective_sample_time=-1.0)
    assert not compiler.check_compilability([block])
    assert "positive sample_time" in compiler.last_incompatibility
    block.effective_sample_time = 0.2
    assert compiler.check_compilability([block])
    assert compiler.last_has_discrete
    assert not compiler.check_compilability([block], allow_discrete=False)


@pytest.mark.parametrize("name", ["PRBS", "Step"])
def test_deterministic_sources_do_not_need_a_clock(name):
    compiler = SystemCompiler()
    block = SimpleNamespace(block_fn=name, name="src")
    assert compiler.check_compilability([block])
    assert not compiler.last_has_discrete


class TestFixedStepEuler:
    """Test the fixed-step Euler integration used for stochastic systems."""

    def test_euler_simple_exponential_decay(self):
        """Euler on dy/dt = -y should approximate y(t) = exp(-t)."""
        dt = 0.001
        t_eval = np.arange(0, 1.0 + dt, dt)
        y0 = np.array([1.0])

        def model_func(t, y):
            return -y

        # Fixed-step Euler (same as in simulation_engine.py)
        n_states = len(y0)
        n_steps = len(t_eval)
        y_history = np.zeros((n_states, n_steps))
        y = y0.copy()
        y_history[:, 0] = y
        for idx in range(1, n_steps):
            dy = model_func(t_eval[idx - 1], y)
            y = y + dt * np.asarray(dy)
            y_history[:, idx] = y

        # At t=1, y should be close to exp(-1) ≈ 0.3679
        assert np.isclose(y_history[0, -1], np.exp(-1.0), atol=0.01)

    def test_euler_with_noise_completes(self):
        """Euler with random RHS should complete without hanging."""
        dt = 0.01
        t_eval = np.arange(0, 1.0 + dt, dt)
        y0 = np.array([0.0])

        def model_func(t, y):
            noise = np.random.randn()
            return np.array([-y[0] + noise])

        n_states = len(y0)
        n_steps = len(t_eval)
        y_history = np.zeros((n_states, n_steps))
        y = y0.copy()
        y_history[:, 0] = y
        for idx in range(1, n_steps):
            dy = model_func(t_eval[idx - 1], y)
            y = y + dt * np.asarray(dy)
            y_history[:, idx] = y

        assert y_history.shape == (1, n_steps)
        assert not np.any(np.isnan(y_history))
        assert not np.any(np.isinf(y_history))

    def test_euler_preserves_shape_multi_state(self):
        """Euler should handle multi-state systems correctly."""
        dt = 0.01
        t_eval = np.arange(0, 0.1 + dt, dt)
        y0 = np.array([1.0, 0.0])

        def model_func(t, y):
            return np.array([y[1], -y[0]])  # harmonic oscillator

        n_states = len(y0)
        n_steps = len(t_eval)
        y_history = np.zeros((n_states, n_steps))
        y = y0.copy()
        y_history[:, 0] = y
        for idx in range(1, n_steps):
            dy = model_func(t_eval[idx - 1], y)
            y = y + dt * np.asarray(dy)
            y_history[:, idx] = y

        assert y_history.shape == (2, n_steps)
        # Energy should be roughly conserved (Euler drifts slightly)
        energy_start = y_history[0, 0] ** 2 + y_history[1, 0] ** 2
        energy_end = y_history[0, -1] ** 2 + y_history[1, -1] ** 2
        assert np.isclose(energy_start, energy_end, rtol=0.05)


def test_user_block_named_noise_cannot_bypass_kernel_check():
    from diablos.core.user_blocks import USER_BLOCK_FLAG

    custom = type("Custom", (), {USER_BLOCK_FLAG: True})
    block = SimpleNamespace(
        block_fn="Noise", name="b", effective_sample_time=0.1, block_instance=custom()
    )
    assert not SystemCompiler().check_compilability([block])
