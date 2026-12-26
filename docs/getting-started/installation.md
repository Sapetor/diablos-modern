# Installation

[Download v1.3.0](https://github.com/Sapetor/diablos-modern/releases/tag/v1.3.0)
for a [standalone desktop app](#prebuilt-apps). To install with Python 3.10+
and Git, choose one of these commands in a virtual environment.

```bash
# Desktop editor, analysis tools and Python API
python -m pip install "diablos-modern[gui] @ git+https://github.com/Sapetor/diablos-modern.git@v1.3.0"

# Engine and Python API only
python -m pip install "git+https://github.com/Sapetor/diablos-modern.git@v1.3.0"
```

Launch the installed editor with `diablos` or see the
[Python API](../user-guide/python-api.md) for headless use.

!!! note "Upgrading sampled feedback models"
    Version 1.2.0 fixes a one-sample delay in v1.1.0. If a digital controller
    follows a zero-order hold in your feedback loop, rerun the simulation
    with v1.2.0 or later to obtain the corrected response.

## Prebuilt apps

Every tagged release publishes three artifacts on the
[GitHub Releases page](https://github.com/Sapetor/diablos-modern/releases),
built by `.github/workflows/release.yml` from a green CI run:

| Platform | Artifact | How to run it |
|---|---|---|
| macOS (Apple Silicon) | `DiaBloS-<version>-arm64.dmg` | Open the DMG, drag the app to Applications |
| Windows (x64) | `DiaBloS-<version>-windows-x64.zip` | Extract the whole `DiaBloS` folder, run `DiaBloS.exe` |
| Linux (x86_64) | `DiaBloS-<version>-linux-x86_64.tar.gz` | `tar -xzf …`, then run `./DiaBloS/DiaBloS` |

No Python installation is needed — the interpreter and every dependency are
bundled.

!!! warning "The builds are unsigned"
    They are produced by a public CI workflow with no code-signing certificate,
    so both desktop platforms will object the first time.

    **macOS** — after dragging the app to Applications, clear the quarantine
    flag once:

    ```bash
    xattr -rd com.apple.quarantine /Applications/DiaBloS-arm64.app
    ```

    **Windows** — SmartScreen shows "Windows protected your PC". Choose
    **More info**, then **Run anyway**.

    Extract the Windows zip fully before running: `DiaBloS.exe` needs the rest
    of the `DiaBloS` folder next to it, and running it from inside the zip
    viewer will fail.

There is no Intel-macOS or ARM-Linux artifact in the automated release. Build
one yourself from source — see [Building & Packaging](../building.md).

## From source

The commands below install the GUI from an editable checkout. The test
matrix covers Python 3.10 and 3.12.

=== "venv"

    ```bash
    git clone https://github.com/Sapetor/diablos-modern.git
    cd diablos-modern

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    python -m pip install -e ".[gui]"

    python diablos_modern.py
    ```

=== "conda"

    ```bash
    git clone https://github.com/Sapetor/diablos-modern.git
    cd diablos-modern

    conda create -n diablos python=3.12
    conda activate diablos
    python -m pip install -e ".[gui]"

    python diablos_modern.py
    ```

    Install the requirements with `pip` inside the conda environment rather than
    from conda channels — the Qt build on some channels is too old (or is a
    PyQt5 build) and will not start the app.

The engine depends on NumPy and SciPy. The GUI adds PyQt6, pyqtgraph,
Matplotlib, tqdm and Pillow. See `pyproject.toml` for version constraints.

Optional external tool: **ffmpeg** for MP4 animation export from the field
scopes (`brew install ffmpeg`, `apt install ffmpeg`). GIF export needs only
Pillow, which is already a requirement.

### Linux system libraries

On a bare Ubuntu or a container, PyQt6 needs its Qt platform plugin libraries.
Qt 6 links a slightly wider set than Qt 5 did — `libxcb-cursor0` is the classic
addition, and its absence is the usual cause of *"could not load the Qt platform
plugin xcb"*. This is the same list the CI jobs install:

```bash
sudo apt-get install -y --no-install-recommends \
  libgl1 libegl1 libdbus-1-3 libfontconfig1 libfreetype6 \
  libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 \
  libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 \
  libxcb-render-util0 libxcb-shape0 libxcb-xfixes0 libxcb-xinerama0
```

### Development install

```bash
pip install -r requirements-dev.txt

QT_QPA_PLATFORM=offscreen pytest      # the suite, headless
ruff check .                          # lint gate
ruff format --check .                 # format gate
```

`tests/conftest.py` forces `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg` at
import time, so the suite is headless however you launch it. See the
[Developer Guide](../DEVELOPER_GUIDE.md).

## Headless and CLI use

DiaBloS has three subcommands that never build a GUI, so they work over SSH, in a
container and in CI:

```bash
# Simulate a diagram and write every Scope trace to CSV (or .npz)
python diablos_modern.py run model.diablos -o out.csv

# Override the diagram's stored settings for this run
python diablos_modern.py run model.diablos -o out.npz --time 30 --dt 0.005
python diablos_modern.py run model.diablos --solver interpreter
python diablos_modern.py run model.diablos --no-zero-crossing

# Export the diagram as a standalone numpy + scipy script
python diablos_modern.py export-python model.diablos -o model.py

# Compare blocks, parameters and connections
python diablos_modern.py diff before.diablos after.diablos
```

Opening the GUI on a file:

```bash
python diablos_modern.py path/to/model.diablos
```

If you are running the GUI itself in a headless environment (a test harness,
for example), set `QT_QPA_PLATFORM=offscreen`.

## Choosing the interface language

DiaBloS ships English and Spanish. Pick one from **View ▸ Language**:

- **System default** follows your OS locale (the packaged default).
- **English**
- **Español**

The choice is applied immediately and remembered across sessions. Windows that
are already open keep the language they were built with until you reopen them.

Adding another language is one JSON file and no code — see
[Language & Translations](../user-guide/localization.md).

## Where DiaBloS keeps your files

In a source checkout, user data lives in the project folder. In a packaged
build it goes to the platform's user-data directory:

| Platform | Location |
|---|---|
| macOS | `~/Library/Application Support/DiaBloS/` |
| Windows | `%APPDATA%\DiaBloS\` |
| Linux | `~/.local/share/DiaBloS/` |

That folder holds your writable `config/`, `user_preferences.json` and your
`library/` of saved blocks.

## Next steps

- [Quick start](quickstart.md) — build and run your first diagram
- [User Manual](../USER_MANUAL.md)
- [Building & Packaging](../building.md) — make your own binaries
