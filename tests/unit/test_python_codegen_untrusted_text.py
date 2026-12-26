"""Text from a diagram file never becomes code in the exported script.

A ``.diablos`` file can come from someone else, and its names, labels and
titles are written into the script's comments, docstrings and strings.
"""

import ast
import json

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("qapp")]

PAYLOADS = {
    "newline": "a\nPWNED()\n#",
    "return": "a\rPWNED()\r#",
    "indented": "a\n    PWNED()\n    #",
    "quote": 'a"+PWNED()+"',
    "quote_paren": 'a")+PWNED()#',
    "docstring": 'a"""\nPWNED()\n"""',
    "docstring_indented": 'a"""\n    PWNED()\n    """',
    "backslash": "a\\",
    "nul": "a\0b",
}

SS = {"A": [[0.5]], "B": [[1.0]], "C": [[1.0]], "D": [[0.0]], "sampling_time": 0.1}
DIAGRAMS = {
    # A loop of sampled blocks: the published outputs, the sample update.
    "sampled": (
        [
            ("r", "Constant", {"value": 1.0}, 0, 1),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("d", "DiscreteStateSpace", SS, 1, 1),
            ("sc", "Scope", {"labels": "y", "title": "plot"}, 1, 0),
        ],
        [("r", "e", 0), ("d", "e", 1), ("e", "d", 0), ("d", "sc", 0)],
    ),
    # Continuous states, a delay, an algebraic loop and a D != 0 state block.
    "continuous": (
        [
            ("r", "Step", {"value": 1.0, "delay": 0.2, "type": "up"}, 0, 1),
            ("e", "Sum", {"sign": "+-"}, 2, 1),
            ("k", "Gain", {"gain": 0.5}, 1, 1),
            (
                "p",
                "StateSpace",
                {"A": [[-1.0]], "B": [[1.0]], "C": [[1.0]], "D": [[1.0]]},
                1,
                1,
            ),
            ("w", "TransportDelay", {"delay_time": 0.3, "initial_value": 0.0}, 1, 1),
            ("x", "Integrator", {"init_conds": 0.0}, 1, 1),
            ("sc", "Scope", {"labels": "y,z", "title": "plot"}, 2, 0),
        ],
        [
            ("r", "e", 0),
            ("k", "e", 1),
            ("e", "k", 0),
            ("e", "p", 0),
            ("p", "w", 0),
            ("w", "x", 0),
            ("x", "sc", 0),
            ("p", "sc", 1),
        ],
    ),
}


def _file(tmp_path, kind, payload=None):
    """Save the diagram, with ``payload`` in every name, label and title."""
    from diablos.core.diagram_builder import DiagramBuilder

    blocks, wires = DIAGRAMS[kind]
    b = DiagramBuilder(sim_time=1.0, sim_dt=0.05)
    for name, fn, params, n_in, n_out in blocks:
        b.add_block(fn, 0, 0, name=name, params=params, in_ports=n_in, out_ports=n_out)
    for src, dst, port in wires:
        b.connect(src, 0, dst, port)
    path = tmp_path / "diagram.diablos"
    b.save(str(path))
    if payload is not None:
        data = json.loads(path.read_text())
        # The type and the sid make up a block's name; lines use the username.
        renamed = {}
        for blk in data["blocks_data"]:
            renamed[blk["username"]] = f"u{blk['sid']}{payload}"
            blk["username"] = renamed[blk["username"]]
            blk["sid"] = f"{blk['sid']}{payload}"
            for key in ("labels", "title"):
                if key in blk["params"]:
                    blk["params"][key] = payload
        for line in data["lines_data"]:
            line["srcblock"] = renamed[line["srcblock"]]
            line["dstblock"] = renamed[line["dstblock"]]
        path.write_text(json.dumps(data))
    return str(path)


def _export(path, tmp_path):
    from diablos.core import cli

    out = tmp_path / "diagram.py"
    cli.export_python(path, out_path=str(out))
    return out.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", list(DIAGRAMS))
@pytest.mark.parametrize("payload", list(PAYLOADS))
def test_names_labels_and_titles_stay_text(tmp_path, kind, payload):
    source = _export(_file(tmp_path, kind, PAYLOADS[payload]), tmp_path)
    called = {
        node.func.id
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "PWNED" not in called


def test_a_hostile_file_name_stays_text(tmp_path):
    from diablos.core.export.python_codegen import PythonCodeGenerator
    from diablos.core.lib import DSim

    dsim = DSim()
    path = _file(tmp_path, "continuous")
    dsim.file_service.apply_loaded_data(dsim.file_service.load(filepath=path))
    name = 'a"""\nPWNED()\n"""'
    source = PythonCodeGenerator.from_dsim(dsim, diagram_name=name).generate()
    assert not any(isinstance(n, ast.Name) and n.id == "PWNED" for n in ast.walk(ast.parse(source)))


def test_the_literal_keeps_the_text():
    from diablos.core.export.python_codegen import _str_literal

    for text in [*PAYLOADS.values(), "Velocidad angular ω", "\\alpha", "it's", "\u2028", "\x7f"]:
        assert ast.literal_eval(_str_literal(text)) == text
    assert _str_literal("y") == '"y"'
