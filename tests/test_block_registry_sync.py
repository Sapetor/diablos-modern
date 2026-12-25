"""Guard against dual block-registry drift.

Blocks load two ways (see ``src/diablos/core/block_loader.py``):

* **dev** — a live filesystem scan of ``blocks/`` (``load_blocks``);
* **frozen / PyInstaller** — the hardcoded ``_BLOCK_MODULES`` list.

``tools/sync_block_registry.py`` regenerates ``_BLOCK_MODULES`` from the same
scan. If a developer adds (or removes) a block file and forgets to run the
sync, everything works in dev but the block is *silently* missing from the
packaged app. This test recomputes the expected module list exactly the way
the sync script does and asserts it matches the checked-in ``_BLOCK_MODULES``.
"""

import importlib.util
import os

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_sync_tool():
    """Import ``tools/sync_block_registry.py`` as a module.

    Source of truth for the scan logic — we deliberately reuse the sync
    tool's own functions rather than reimplement them, so the test and the
    tool can never disagree about which files count as blocks.
    """
    tool_path = os.path.join(_PROJECT_ROOT, "tools", "sync_block_registry.py")
    spec = importlib.util.spec_from_file_location("sync_block_registry", tool_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_block_modules_registry_is_in_sync():
    from diablos.core.block_loader import _BLOCK_MODULES

    scan_block_modules = _load_sync_tool().scan_block_modules
    expected = set(scan_block_modules())
    actual = set(_BLOCK_MODULES)

    missing = sorted(expected - actual)  # block files not yet in the registry
    stale = sorted(actual - expected)  # registry entries with no block file

    assert expected == actual, (
        "diablos/core/block_loader._BLOCK_MODULES is out of sync with the blocks/ "
        "directory — the frozen/PyInstaller build would ship the wrong set "
        "of blocks.\n"
        f"  missing from _BLOCK_MODULES (present on disk): {missing}\n"
        f"  stale in _BLOCK_MODULES (no matching file):    {stale}\n"
        "Run:  python tools/sync_block_registry.py"
    )


@pytest.mark.unit
def test_sync_rewrite_is_byte_identical(tmp_path):
    """Re-running the sync must leave ``block_loader.py`` byte-for-byte unchanged.

    The registry can be in sync by *content* while the tool still renders it
    differently: it used to emit single-quoted module names into a repo that
    ``ruff format`` keeps double-quoted. Every ``tools/build.sh`` run then left
    ``src/diablos/core/block_loader.py`` dirty with pure quote churn, and committing that
    state failed the ``ruff format --check`` CI gate. The set-equality test
    above cannot see this, so assert on the rendered bytes.

    Runs against a copy in ``tmp_path`` so the real file is never written.
    """
    tool = _load_sync_tool()
    loader_path = os.path.join(_PROJECT_ROOT, "src", "diablos", "core", "block_loader.py")
    with open(loader_path) as f:
        original = f.read()

    scratch = tmp_path / "block_loader.py"
    scratch.write_text(original)

    changed = tool.update_block_loader(tool.scan_block_modules(), path=str(scratch))

    assert scratch.read_text() == original, (
        "tools/sync_block_registry.py re-renders src/diablos/core/block_loader.py "
        "differently than the checked-in copy, so every build will leave the "
        "tree dirty and fail `ruff format --check`."
    )
    assert changed is False, "sync reported a change while the bytes are identical"


@pytest.mark.unit
def test_sync_writes_lf_line_endings(tmp_path):
    """A sync that has something to write must write LF on every platform.

    ``.gitattributes`` pins ``*.py`` to ``eol=lf``, but a text-mode write on
    Windows translates every newline to CRLF. The test above cannot see that:
    the tool returns before writing when the registry is current, and text-mode
    reads fold CRLF back to LF. Start from a stale copy so the write happens,
    and compare bytes. Only a Windows run can fail here.
    """
    tool = _load_sync_tool()
    loader_path = os.path.join(_PROJECT_ROOT, "src", "diablos", "core", "block_loader.py")
    with open(loader_path, "rb") as f:
        original = f.read().replace(b"\r\n", b"\n")

    modules = tool.scan_block_modules()
    stale = original.replace(f'    "{modules[0]}",\n'.encode(), b"", 1)
    assert stale != original, "could not build a stale copy of block_loader.py"

    scratch = tmp_path / "block_loader.py"
    scratch.write_bytes(stale)

    assert tool.update_block_loader(modules, path=str(scratch)) is True
    assert scratch.read_bytes() == original
