"""Linearization of diagrams with transport delays (Pade approximation).

Such diagrams were refused: a delay has no finite-dimensional state. Each delay
now becomes a strictly proper rational approximation of it.
"""

import numpy as np
import pytest

from diablos.core.analysis.margins import stability_margins
from diablos.core.analysis.pade import DEFAULT_ORDER, MAX_ORDER, pade_delay


def _response(A, B, C, D, w):
    eye = np.eye(len(A))
    return np.array([(C @ np.linalg.solve(1j * x * eye - A, B) + D)[0, 0] for x in w])


def _diagram(tmp_path, blocks, wires):
    from diablos.core.api import load
    from diablos.core.diagram_builder import DiagramBuilder

    b = DiagramBuilder(sim_time=1.0, sim_dt=0.01)
    ids = {}
    for i, (name, fn, params, *ports) in enumerate(blocks):
        kwargs = {"in_ports": ports[0], "out_ports": ports[1]} if ports else {}
        ids[name] = b.add_block(fn, 100 + 120 * i, 100, name=name, params=params, **kwargs)
    for src, dst, port in wires:
        b.connect(ids[src], 0, ids[dst], port)
    path = tmp_path / "delay.diablos"
    b.save(str(path))
    d = load(str(path))
    return d, dict(zip(ids, (block.name for block in d.dsim.blocks_list)))


def _loop(tmp_path, K=2.0, tau=0.4, delay="TransportDelay"):
    """r -> (+-) -> K -> delay -> 1/(s + 1) -> back."""
    if delay == "TransportDelay":
        delay_blocks, wires = [("d", delay, {"delay_time": tau})], []
    else:
        delay_blocks = [("d", delay, {"max_delay": 2.0}, 2, 1), ("tau", "Constant", {"value": tau})]
        wires = [("tau", "d", 1)]
    lag = {"numerator": [1.0], "denominator": [1.0, 1.0]}
    blocks = [
        ("r", "Step", {"value": 1.0, "delay": 0.0}),
        ("e", "Sum", {"sign": "+-"}, 2, 1),
        ("k", "Gain", {"gain": K}),
        *delay_blocks,
        ("p", "TranFn", lag),
        ("s", "Scope", {}, 1, 0),
    ]
    wires += [("r", "e", 0), ("p", "e", 1), ("e", "k", 0), ("k", "d", 0), ("d", "p", 0)]
    return _diagram(tmp_path, blocks, [*wires, ("p", "s", 0)])


@pytest.mark.unit
class TestPadeDelay:
    @pytest.mark.parametrize("order", [1, 2, 3, 4, 7, MAX_ORDER])
    def test_low_frequencies_and_dc(self, order):
        A, B, C = pade_delay(order)
        assert A.shape == (order, order)
        w = np.linspace(0.0, 0.3, 7)
        got = _response(A, B, C, np.zeros((1, 1)), w)
        assert got[0] == pytest.approx(1.0, abs=1e-9)
        # An [n-1/n] approximant matches the series up to s^(2n-1).
        assert np.max(np.abs(got - np.exp(-1j * w))) < (0.05 if order == 1 else 1e-3)
        assert np.all(np.linalg.eigvals(A).real < 0)

    def test_documented_accuracy_of_the_default_order(self):
        got = _response(*pade_delay(DEFAULT_ORDER), np.zeros((1, 1)), [np.pi])[0]
        assert abs(20 * np.log10(abs(got))) < 0.05
        assert abs(np.degrees(np.angle(got * np.exp(1j * np.pi)))) < 0.15


@pytest.mark.unit
class TestDelayedLoop:
    @pytest.mark.parametrize("delay", ["TransportDelay", "VariableTransportDelay"])
    def test_margins_match_the_exact_ones(self, qapp, tmp_path, delay):
        from scipy.optimize import brentq

        K, tau = 2.0, 0.4
        d, _ids = _loop(tmp_path, K, tau, delay)
        res = d.linearize(loop_break=True)
        assert list(res["pade"]["delays"].values()) == [pytest.approx(tau)]
        assert res["pade"]["order"] == DEFAULT_ORDER
        w = np.logspace(-2, 1.2, 4000)
        L = _response(res["A"], res["B"], res["C"], res["D"], w)
        margins = stability_margins(w, 20 * np.log10(np.abs(L)), np.degrees(np.angle(L)))
        wc = np.sqrt(K**2 - 1)
        pm = 180.0 - np.degrees(np.arctan(wc) + wc * tau)
        wg = brentq(lambda x: np.arctan(x) + x * tau - np.pi, 1.0, 10.0)
        gm = 20 * np.log10(np.sqrt(1 + wg**2) / K)
        assert margins["phase_margin_deg"] == pytest.approx(pm, abs=0.01)
        assert margins["gain_margin_db"] == pytest.approx(gm, abs=0.01)

    def test_stability_changes_at_the_critical_delay(self, qapp, tmp_path):
        K = 2.0
        wc = np.sqrt(K**2 - 1)
        critical = (np.pi - np.arctan(wc)) / wc
        for tau, stable in ((0.97 * critical, True), (1.03 * critical, False)):
            assert _loop(tmp_path, K, tau)[0].linearize()["is_stable"] is stable

    def test_order_is_selectable(self, qapp, tmp_path):
        d, _ids = _loop(tmp_path)
        assert d.linearize(pade_order=2)["n_states"] == 3
        assert d.linearize(pade_order=6)["n_states"] == 7
        with pytest.raises(ValueError, match="order"):
            d.linearize(pade_order=0)

    def test_equilibrium_passes_the_delays_through(self, qapp, tmp_path):
        d, ids = _loop(tmp_path)
        point = d.find_operating_point()
        assert point["success"]
        assert np.ravel(point["operating_point"][ids["p"]])[0] == pytest.approx(2.0 / 3.0)


@pytest.mark.unit
class TestDelayPlacement:
    def test_a_chain_of_delays_adds_up(self, qapp, tmp_path):
        d, ids = _diagram(
            tmp_path,
            [
                ("u", "Constant", {"value": 0.0}),
                ("a", "TransportDelay", {"delay_time": 0.2}),
                ("b", "TransportDelay", {"delay_time": 0.3}),
                ("p", "TranFn", {"numerator": [1.0], "denominator": [1.0, 1.0]}),
                ("s", "Scope", {}, 1, 0),
            ],
            [("u", "a", 0), ("a", "b", 0), ("b", "p", 0), ("p", "s", 0)],
        )
        res = d.linearize([ids["u"]], [ids["p"]])
        w = np.logspace(-1, 0.7, 20)
        exact = np.exp(-0.5j * w) / (1j * w + 1)
        got = _response(res["A"], res["B"], res["C"], res["D"], w)
        assert np.max(np.abs(got - exact)) < 1e-4

    def test_a_kink_is_linearized_at_the_delayed_operating_point(self, qapp, tmp_path):
        """x' = -square(x(t - tau)) + 4 at x = 2: the slope behind the delay is 4."""
        d, ids = _diagram(
            tmp_path,
            [
                ("c", "Constant", {"value": 4.0}),
                ("e", "Sum", {"sign": "+-"}, 2, 1),
                ("x", "Integrator", {"init_conds": 0.0}),
                ("d", "TransportDelay", {"delay_time": 0.1}),
                ("f", "MathFunction", {"function": "square"}),
                ("s", "Scope", {}, 1, 0),
            ],
            [
                ("c", "e", 0),
                ("f", "e", 1),
                ("e", "x", 0),
                ("x", "d", 0),
                ("d", "f", 0),
                ("x", "s", 0),
            ],
        )
        poles = np.linalg.eigvals(d.linearize(operating_point={ids["x"]: 2.0})["A"])
        # s + 4 exp(-0.1 s) = 0
        s = poles[np.argmin(np.abs(poles))]
        assert abs(s + 4.0 * np.exp(-0.1 * s)) < 1e-3

    def test_a_sampled_analysis_still_refuses_a_delay(self, qapp, tmp_path):
        d, _ids = _loop(tmp_path)
        with pytest.raises(ValueError, match="no transport delays|ample"):
            d.linearize(sampled=True)
