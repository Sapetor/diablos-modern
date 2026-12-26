"""Random diagrams whose exact samples both solvers must reproduce.

The interpreter integrates with the step ``DT``, so on an arbitrary diagram it
agrees with the compiled solver only up to a step-size error, and a tolerance
that absorbs it also hides a real difference. The diagrams made here have no
such error. Every signal is of one of two kinds:

* ``held``: constant between the points of the output grid;
* ``grid``: anything else whose value at a grid point depends only on values at
  grid points (a ramp, a function of one, a delay by whole steps).

Whatever integrates over time (Integrator, TranFn, StateSpace) gets a ``held``
input, for which the interpreter's one-step formula is exact. Sample times and
delays are multiples of ``DT``. Thresholds and slopes have irregular values, so
no signal meets a threshold exactly at a grid point.

Every feedback loop closes through a block that delays the signal, so its samples
are defined without solving an algebraic loop.

``exportable`` diagrams contain only what the Python exporter supports. They are
compared between the compiled solver and the script, which both integrate
adaptively, so there the input of the continuous dynamics is any signal.
"""

import random

DT = 0.01
T_END = 1.2
RATES = (0.02, 0.03, 0.05, 0.1)

HELD, GRID = "held", "grid"


class RandomDiagram:
    """``blocks``: ``(name, fn, params, n_in, n_out)``; ``wires``: ``(src, port, dst, port)``."""

    def __init__(self, seed, n_blocks=12, n_loops=1, exportable=False):
        self.rng = random.Random(seed)
        self.exportable = exportable
        self.blocks, self.wires = [], []
        self.signals = []  # (block, port, kind, width)
        self._open = []
        self._sources()
        for _ in range(n_loops):
            self._open_loop()
        makers = [m for m, weight in self._MAKERS for _ in range(weight)]
        if exportable:
            makers = [m for m in makers if m not in self._MAKERS_NOT_EXPORTED]
        while len(self.blocks) < n_blocks:
            self.rng.choice(makers)(self)
        for junction in self._open:
            self._close_loop(junction)

    # -- helpers -------------------------------------------------------------

    def _add(self, fn, params=None, inputs=(), n_out=1, kind=None, width=1, n_in=None):
        name = f"b{len(self.blocks)}"
        n_in = len(inputs) if n_in is None else n_in
        self.blocks.append((name, fn, dict(params or {}), n_in, n_out))
        for port, src in enumerate(inputs):
            self.wires.append((src[0], src[1], name, port))
        out = [(name, port, kind, width) for port in range(n_out)]
        if kind is not None:
            self.signals.extend(out)
        return out[0] if out else None

    def _pick(self, kind=None, width=None):
        """A random signal, or a ``held`` one made from it, or None."""
        found = [s for s in self.signals if width is None or s[3] == width]
        if kind is not None:
            found = [s for s in found if s[2] == kind]
        return self.rng.choice(found) if found else None

    def _number(self, low, high):
        return round(self.rng.uniform(low, high), 4) + 1.7e-5

    def _steps(self, low, high):
        return round(DT * self.rng.randint(low, high), 10)

    def _rate(self):
        return self.rng.choice(RATES)

    @staticmethod
    def _worst(*signals):
        return HELD if all(s[2] == HELD for s in signals) else GRID

    # -- blocks --------------------------------------------------------------

    def _sources(self):
        self._add("Constant", {"value": self._number(-1.5, 1.5)}, kind=HELD)
        for _ in range(2):
            step = {"value": self._number(-1.5, 1.5), "delay": self._steps(1, 80)}
            self._add("Step", step, kind=HELD)
        ramp = {"slope": self._number(-2.0, 2.0), "delay": self._steps(0, 40)}
        self._add("Ramp", ramp, kind=GRID)

    def _gain(self):
        u = self._pick()
        self._add("Gain", {"gain": self._number(-1.5, 1.5)}, [u], kind=u[2], width=u[3])

    def _sum(self):
        u, v = self._pair()
        self._add("Sum", {"sign": self.rng.choice(["++", "+-", "-+"])}, [u, v], 1, *self._mix(u, v))

    def _product(self):
        u, v = self._pair()
        self._add("Product", {"ops": "**"}, [u, v], 1, *self._mix(u, v))

    def _pair(self):
        """Two signals of the same width, or one of them a scalar."""
        u = self._pick()
        v = self._pick(width=self.rng.choice([1, u[3]]) if u[3] > 1 else None)
        return self.rng.sample([u, v], 2)

    def _mix(self, u, v):
        return self._worst(u, v), max(u[3], v[3])

    def _memoryless(self):
        u = self._pick()
        low = self._number(-0.9, -0.1)
        fn, params = self.rng.choice(
            [
                ("Abs", {}),
                ("Saturation", {"min": low, "max": self._number(0.1, 0.9)}),
                ("Deadband", {"start": low, "end": self._number(0.1, 0.9)}),
                ("MathFunction", {"function": self.rng.choice(["sin", "cos", "square"])}),
            ]
        )
        if self.exportable and fn in ("Deadband", "MathFunction"):
            fn, params = "Abs", {}
        self._add(fn, params, [u], kind=u[2], width=u[3])

    def _switch(self):
        u, control, v = self._pick(width=1), self._pick(width=1), self._pick(width=1)
        params = {"threshold": self._number(-0.5, 0.5)}
        self._add("Switch", params, [u, control, v], kind=self._worst(u, control, v))

    def _relay(self):
        # Of the unheld signals only the ramp cannot cross a threshold and come
        # back between two grid points, where the interpreter does not look.
        u = self._pick(self.rng.choice([HELD, HELD, None]), 1)
        if u[2] == GRID:
            u = ("b3", 0, GRID, 1)
        params = {"upper": self._number(0.05, 0.6), "lower": self._number(-0.6, -0.05)}
        params.update(high=self._number(0.2, 1.0), low=self._number(-1.0, 0.1))
        self._add("Hysteresis", params, [u], kind=u[2])

    def _mux(self):
        u, v = self._pick(width=1), self._pick(width=1)
        self._add("Mux", {}, [u, v], kind=self._worst(u, v), width=2)

    def _demux(self):
        u = self._pick(width=2)
        if u is not None:
            self._add("Demux", {"output_shape": 1}, [u], n_out=2, kind=u[2])

    def _hold(self):
        u = self._pick()
        mode = self.rng.choice(["ZOH", "Sample", "Filter"])
        fn, params = self.rng.choice(
            [
                ("ZeroOrderHold", {"sampling_time": self._rate()}),
                ("RateTransition", {"output_sample_time": self._rate(), "transition_mode": mode}),
            ]
        )
        self._add(fn, params, [u], kind=HELD, width=u[3])

    def _first_order_hold(self):
        u = self._pick()
        self._add("FirstOrderHold", {"input_sample_time": self._rate()}, [u], kind=GRID, width=u[3])

    def _discrete_filter(self):
        u, a = self._pick(width=1), self._number(-0.8, 0.8)
        num = self.rng.choice([[self._number(0.1, 0.6)], [0.4, self._number(-0.5, 0.5)]])
        fn, params = self.rng.choice(
            [
                ("DiscreteTranFn", {"numerator": num, "denominator": [1.0, a]}),
                (
                    "DiscreteStateSpace",
                    {
                        "A": [[a, 0.2], [0.0, 0.5]],
                        "B": [[0.0], [0.4]],
                        "C": [[1.0, 0.0]],
                        "D": [[self.rng.choice([0.0, 0.3])]],
                        "init_conds": [self._number(-0.5, 0.5), 0.0],
                    },
                ),
            ]
        )
        self._add(fn, {**params, "sampling_time": self._rate()}, [u], kind=HELD)

    def _rated(self):
        u, rate = self._pick(width=1), self._rate()
        kind = self.rng.choice(["TranFn", "PID", "Integrator", "Deriv", "StateSpace"])
        x0 = self._number(-0.5, 0.5)
        params = {
            "TranFn": {"numerator": [2.0], "denominator": [1.0, self._number(0.5, 4.0)]},
            "PID": {
                "Kp": self._number(0.2, 1.5),
                "Ki": self._number(0.1, 1.5),
                "Kd": self.rng.choice([0.0, 0.05]),
                "u_min": -1.1,
                "u_max": 1.3,
                "anti_windup": self.rng.choice(["clamping", "back_calculation", "none"]),
            },
            "Integrator": {
                "init_conds": x0,
                "method": self.rng.choice(["FWD_EULER", "BWD_EULER", "TUSTIN", "RK4"]),
            },
            "Deriv": {},
            "StateSpace": {"A": [[-1.3]], "B": [[1.0]], "C": [[0.8]], "D": [[0.2]]},
        }[kind]
        inputs = [u, self._pick(width=1)] if kind == "PID" else [u]
        self._add(kind, {**params, "sampling_time": rate}, inputs, kind=HELD)

    def _dynamic(self):
        """Continuous dynamics, driven by a held signal."""
        u = self._pick(None if self.exportable else HELD, 1)
        fn, params = self.rng.choice(
            [
                ("Integrator", {"init_conds": self._number(-0.5, 0.5)}),
                ("TranFn", {"numerator": [1.0], "denominator": [1.0, 1.4, self._number(1, 9)]}),
                ("TranFn", {"numerator": [0.5, 1.0], "denominator": [1.0, 3.0]}),
                ("StateSpace", {"A": [[-2.0]], "B": [[1.5]], "C": [[1.0]], "D": [[0.0]]}),
            ]
        )
        self._add(fn, params, [u], kind=GRID)

    def _delay(self, u=None):
        u = u or self._pick()
        initial = self.rng.choice([0.0, self._number(-0.5, 0.5)])
        if self.exportable or self.rng.random() < 0.5:
            params = {"delay_time": self._steps(1, 45), "initial_value": initial}
            return self._add("TransportDelay", params, [u], kind=u[2], width=u[3])
        first = self._add("Constant", {"value": self._steps(20, 40)}, kind=HELD)
        change = {"value": self._steps(-15, 25), "delay": self._steps(10, 100)}
        later = self._add("Step", change, kind=HELD)
        tau = self._add("Sum", {"sign": "++"}, [first, later], kind=HELD)
        params = {"max_delay": 1.0, "initial_value": initial}
        return self._add("VariableTransportDelay", params, [u, tau], kind=u[2], width=u[3])

    # -- loops ---------------------------------------------------------------

    def _open_loop(self):
        ref = self._pick(width=1)
        junction = self._add("Sum", {"sign": "+-"}, [ref], kind=GRID, n_in=2)
        self._open.append(junction[0])
        # Something that follows the junction, so that the loop is a loop.
        limits = {"min": -2.0, "max": 2.0}
        self._add("Saturation", limits, [junction], kind=GRID)

    def _close_loop(self, junction):
        start = 1 + next(i for i, s in enumerate(self.signals) if s[0] == junction)
        after = [s for s in self.signals[start:] if s[3] == 1]
        u = self._add("Saturation", {"min": -2.0, "max": 2.0}, [self.rng.choice(after)], kind=GRID)
        closing = self.rng.randrange(4)
        if closing == 0:
            y = self._delay(u)
        elif closing == 1:
            a = self._number(-0.6, 0.6)
            params = {"numerator": [0.5], "denominator": [1.0, a], "sampling_time": self._rate()}
            y = self._add("DiscreteTranFn", params, [u], kind=HELD)
        else:
            z = self._add("ZeroOrderHold", {"sampling_time": self._rate()}, [u], kind=HELD)
            lag = {"numerator": [2.0], "denominator": [1.0, 2.0]}
            fn, params = ("TranFn", lag) if closing == 2 else ("Integrator", {"init_conds": 0.3})
            y = self._add(fn, params, [z], kind=GRID)
        self.wires.append((y[0], y[1], junction, 1))

    _MAKERS = [
        (_gain, 1),
        (_sum, 2),
        (_product, 1),
        (_memoryless, 2),
        (_switch, 1),
        (_relay, 2),
        (_mux, 1),
        (_demux, 1),
        (_hold, 3),
        (_first_order_hold, 1),
        (_discrete_filter, 2),
        (_rated, 3),
        (_dynamic, 3),
        (_delay, 3),
    ]
    _MAKERS_NOT_EXPORTED = (_switch, _relay)

    # -- output --------------------------------------------------------------

    @property
    def labels(self):
        """One label per recorded channel, ``block.port[.channel]``."""
        return [
            f"{b}.{port}" + (f".{c}" if width > 1 else "")
            for b, port, _kind, width in self.signals
            for c in range(width)
        ]

    def save(self, path):
        from diablos.core.diagram_builder import DiagramBuilder

        builder = DiagramBuilder(sim_time=T_END, sim_dt=DT)
        ids = {}
        for i, (name, fn, params, n_in, n_out) in enumerate(self.blocks):
            ids[name] = builder.add_block(
                fn, 100 + 120 * i, 100, name=name, params=params, in_ports=n_in, out_ports=n_out
            )
        for src, port, dst, dst_port in self.wires:
            builder.connect(ids[src], port, ids[dst], dst_port)
        scope = builder.add_block(
            "Scope",
            100 + 120 * len(self.blocks),
            300,
            name="scope",
            params={"labels": ", ".join(self.labels)},
            in_ports=len(self.signals),
            out_ports=0,
        )
        for i, (name, port, _kind, _width) in enumerate(self.signals):
            builder.connect(ids[name], port, scope, i)
        builder.save(str(path))
        return str(path)

    def describe(self):
        """The diagram as text, for the report of a failing seed."""
        lines = [f"{name}: {fn} {params}" for name, fn, params, _i, _o in self.blocks]
        return "\n".join(lines + [f"{s}.{p} -> {d}[{q}]" for s, p, d, q in self.wires])
