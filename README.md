# DiaBloS Modern

**Draw a feedback loop. Tune the controller. Compare the responses.**

DiaBloS is an open-source block diagram simulator for dynamics and control.
Build a model in the desktop editor, then use the same `.diablos` file in a
Python notebook, a script, or a classroom demonstration.

[![CI](https://github.com/Sapetor/diablos-modern/actions/workflows/ci.yml/badge.svg)](https://github.com/Sapetor/diablos-modern/actions/workflows/ci.yml)
[![Python 3.10 or newer](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![Interface in English and Spanish](https://img.shields.io/badge/Interface-EN%20%2F%20ES-087F68)](docs/user-guide/localization.md)
[![Source license MIT](https://img.shields.io/badge/Source-MIT-2563EB)](LICENSE)
[![Bundled binaries GPL-3.0](https://img.shields.io/badge/Bundles-GPL--3.0-6952BA)](THIRD_PARTY_LICENSES.md)

**[Install](#install)** · **[Try the tank experiment](#try-the-tank-experiment)** · **[Example gallery](examples/README.md)** · **[Python API](#run-the-same-model-in-python)** · **[Documentation](https://sapetor.github.io/diablos-modern/)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tank-editor-dark.png">
  <img src="docs/images/tank-editor-light.png" alt="DiaBloS editor with a tank feedback loop, its transfer function and three overlaid step responses for proportional gains of 1, 4 and 12.">
</picture>

*One tank, three controller gains. With a gain of 12 (green), the level enters the 2% band in 0.46 seconds and stays there for the rest of the run.*

## Install

**[Download DiaBloS Modern v1.2.0](https://github.com/Sapetor/diablos-modern/releases/tag/v1.2.0)**

[macOS · Apple Silicon](https://github.com/Sapetor/diablos-modern/releases/download/v1.2.0/DiaBloS-1.2.0-arm64.dmg) · [Windows · x64](https://github.com/Sapetor/diablos-modern/releases/download/v1.2.0/DiaBloS-1.2.0-windows-x64.zip) · [Linux · x86-64](https://github.com/Sapetor/diablos-modern/releases/download/v1.2.0/DiaBloS-1.2.0-linux-x86_64.tar.gz)

The desktop apps include Python and are unsigned. See the [installation guide](docs/getting-started/installation.md)
for platform instructions.

**[What's new in v1.2.0](CHANGELOG.md)** · Sampled feedback now uses the current
sample after a zero-order hold. If you used v1.1.0, rerun affected simulations
to see the corrected timing.

**Install with Python** · With Python 3.10+ and Git, run these commands in a virtual environment.

```bash
python -m pip install "diablos-modern[gui] @ git+https://github.com/Sapetor/diablos-modern.git@v1.2.0"
diablos
```

### Preview on `main`

For these features, use the [development checkout](#development) or replace
`@v1.2.0` with `@main` in the install command.

- **Measure stability margins without rewiring.** Open [the digital PI loop](examples/discrete_pi_zoh.diablos), choose **Analysis → Linearize & Analyze**, then **Open feedback for margins**. At a 0.1 s sample period, expect about **37.1°** of phase margin. Switch back to **Analyze as wired** to inspect the closed-loop poles.
- **Compare delayed steps.** The inspector measures settling from the command, even when the reference changes between recorded samples. Check the detected time in **Step at (s)**.
- **Drive a plant in class.** Open [Live controls](examples/live_controls.diablos), enable **Run in real-time** and **Enable Dynamic Plotting**, then press **F5**. Move the slider, click the switch and drag the knob up or down. Watch how the output follows the command.

![Two adjustable setpoints routed through a manual switch to a first-order plant and a scope](docs/images/examples/live_controls.png)

## Try the tank experiment

**Can a proportional controller bring the water level all the way to 8?**

1. Open **File → Examples** and choose [`c01_tank_feedback`](examples/c01_tank_feedback.diablos).
2. Set the **ref** block's delay to `0`. Click the solver in the toolbar and set the duration to `5` seconds.
3. Set the **Kp** block's gain to `1`, `4` and `12` in turn. Press **F5** after each change.
4. Open **Simulation → Show Plots**. Double-click each run to name it, select just the tank level traces, then click **Compare steps** and set **Target** to `8`.

At five seconds, the three levels are **6.65**, **7.62** and **7.87**.
Increasing the gain reduces the error. Why does even the fastest response stop short?

<details>
<summary><strong>Check the answer with the closed-loop transfer function</strong></summary>

Set **Kp** back to `1`. In **Analysis → Linearize & Analyze**, click **ref**
and **tank**. Leave the open-loop option off and click **Analyze**.
The **Step** tab shows the response to a unit step.

| Select the input and output | Inspect the closed-loop response |
|:---:|:---:|
| ![Reference and tank selected on the diagram](docs/images/linearize-picker.png) | ![Stable first-order system with a unit-step response approaching 0.833](docs/images/tank-step-response.png) |

For this plant, the closed-loop transfer function is
$T(s)=K_p/(s+0.2+K_p)$. Its DC gain is less than one for every finite
positive $K_p$. With $K_p=1$, the unit step approaches $1/1.2$.
A reference of 8 therefore gives a limiting level of $8/1.2$, or about **6.67**.

The comparison table reports the error at the **last recorded sample**.
Version 1.2.0 measures settling from the first sample. A zero delay gives the same comparison on both versions.

</details>

**Teaching with a projector?** Press **F11** for [presentation mode](docs/images/presentation-mode.png).
Press it again to restore the panels and zoom. Switch between English and Spanish under **View → Language**.

## Explore the examples

Open any of the [50+ bundled diagrams](examples/README.md) and press **F5**.

| Question | Experiment |
|---|---|
| When does the small-angle approximation break down? | [Compare linear and nonlinear pendulums](examples/pendulum_nonlinear_vs_linear.diablos) at 0.2 and 2 radians. |
| What changes when a controller samples more slowly? | [Change the sample period of a digital PI loop](examples/discrete_pi_zoh.diablos) and compare the command with the plant output. |
| How sensitive is feedback to lost measurements? | [Run a noisy PI loop with packet loss](examples/monte_carlo_robustness.diablos) using a fixed Monte Carlo seed. |
| Can state feedback balance an inverted pendulum? | [Inspect the cart position and pendulum angle](examples/inverted_pendulum_lqr.diablos) under LQR control. |
| How does heat spread across a plate? | [Move through a 2D temperature field](examples/heat_equation_2d_demo.diablos) and compare two probes. |

## Run the same model in Python

The engine needs only NumPy and SciPy. The desktop install already includes it.
For a notebook or CI environment without Qt, install the engine alone.

```bash
python -m pip install "git+https://github.com/Sapetor/diablos-modern.git@v1.2.0"
```

This script loads the bundled example from the installation and reproduces the three readings above.

```python
from diablos.api import load
from diablos.core.app_paths import resource_path

tank = load(resource_path("examples/c01_tank_feedback.diablos"))
tank.set_param("step0", "delay", 0.0)

for gain in (1, 4, 12):
    tank.set_param("gain2", "gain", gain)
    result = tank.run(t=5)
    print(f"Kp = {gain:2d}   level at 5 s = {result['tanklevel'][-1]:.2f}")
```

<details>
<summary><strong>Run a reproducible networked control experiment</strong></summary>

The sensor and link update every 50 ms. Change the packet loss probability
and repeat with the same master seed to compare the two settings.

```python
from diablos.api import load
from diablos.core.app_paths import resource_path

loop = load(resource_path("examples/monte_carlo_robustness.diablos"))
result = loop.monte_carlo(10, seed=42, t=5)
measurement = result["signals"]["measuredoutput"]
print(measurement["mean"][-1], measurement["std"][-1])
```

</details>

<details>
<summary><strong>Simulate, export and compare diagrams from the command line</strong></summary>

Run these commands from a checkout. The `diablos` command works without a display.

```bash
diablos run examples/first_order_step_response.diablos -o out.csv --time 30 --dt 0.005
diablos export-python examples/first_order_step_response.diablos -o model.py
python model.py --out run.csv --no-plot
diablos diff examples/first_order_step_response.diablos examples/c01_tank_feedback.diablos
```

The last command returns exit code 1 because the two diagrams differ.
Use `diablos run --help` for solver selection, zero-crossing options and verification.
Standalone Python export supports a [subset of blocks](docs/user-guide/running-simulations.md#supported-blocks).

</details>

## Features and guides

| Task | What you can do |
|---|---|
| [Build a model](docs/getting-started/quickstart.md) | Connect blocks, route wires around obstacles, group subsystems and save reusable blocks to your library. |
| [Choose a solver](docs/user-guide/running-simulations.md) | Simulate continuous and sampled dynamics, detect zero crossings and inspect solver diagnostics. The compiled SciPy solver falls back to the fixed-step interpreter for unsupported blocks. |
| [Analyze a controller](docs/user-guide/analysis.md) | Find an operating point, linearize a continuous-time model and inspect poles, Bode and Nyquist plots. On `main`, also open a feedback return for margins or analyze a single-rate sampled model. |
| [Compare designs](docs/user-guide/analysis.md) | Sweep one or two parameters, tune gains live or run seeded Monte Carlo experiments with percentile bands. |
| [Share results](docs/user-guide/running-simulations.md#viewing-results) | Export traces to CSV, diagrams to SVG or TikZ, and publication figures to PDF. |

[Block reference](docs/wiki/Home.md) · [Python API guide](docs/user-guide/python-api.md) · [Architecture](docs/ARCHITECTURE.md)

## Development

<details>
<summary><strong>Set up a checkout and run the checks</strong></summary>

```bash
git clone https://github.com/Sapetor/diablos-modern.git
cd diablos-modern
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gui,dev]"
diablos
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
python -m pytest
ruff check .
ruff format --check .
python tools/sync_block_registry.py --check
```

Set `QT_QPA_PLATFORM=offscreen` when running GUI tests without a display.

</details>

Contributions are welcome. The [developer guide](docs/DEVELOPER_GUIDE.md)
covers the block contract, localization and project conventions.
See [releasing](docs/RELEASING.md) for packaging and versioning.

## Citation

DiaBloS Modern grew out of DiaBloS. If you use it in research, please cite the original paper.

M. Torres-Torriti and M. Rojas-Sepúlveda,
[An algorithm for processing block diagram models of dynamical systems and an open-source visual-programming simulation tool](https://doi.org/10.1016/j.simpat.2024.103030),
*Simulation Modelling Practice and Theory* **138** (2025), 103030.

## License

The source code is [MIT licensed](LICENSE). The prebuilt desktop bundles include
PyQt6 and are distributed under GPL v3. See [third-party notices](THIRD_PARTY_LICENSES.md)
for redistribution terms, the corresponding source offer and [license texts](licenses/).
