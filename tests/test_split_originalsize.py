"""Unit tests for the standalone reversible originalsize collection splitter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load_splitter_module() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "tools" / "split_originalsize.py"
    spec = importlib.util.spec_from_file_location("split_originalsize", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_split_and_restore_originalsize_preserves_originalart_and_flattens_hd(
    outputs_root: Path,
) -> None:
    """Split moves originalsize folders/files cleanly without matching originalart."""
    mod = _load_splitter_module()
    base = outputs_root / "ds_split_originalsize_roundtrip"
    src = base / "Collection"
    hd = base / "Collection HD"
    manifest = base / "Collection HD.split_manifest.json"

    expected_files = {
        "fanart/01 Single/01.jpg": b"sd_single",
        "fanart/01 Single/textless.jpg": b"tl_single",
        "fanart/01 Single/originalsize.jpg": b"hd_single",
        "fanart/02 Multi/01.jpg": b"sd_m1",
        "fanart/02 Multi/textless/Day 1.jpg": b"tl_m1",
        "fanart/02 Multi/originalsize/Day 1.jpg": b"hd_m1",
        "originalart/03 Work/01.jpg": b"origart_sd",
        "originalart/03 Work/originalsize/01.jpg": b"origart_hd",
        "originalart/04 Single/02 originalsize.jpg": b"origart_single_hd",
    }
    for rel, data in expected_files.items():
        target = src / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    # Dry run leaves filesystem untouched
    dry = mod.split_originalsize(src, hd, manifest_path=manifest, dry_run=True)
    assert dry.moved_count == 4
    assert not hd.exists()

    # Execute split
    res = mod.split_originalsize(src, hd, manifest_path=manifest, dry_run=False)
    assert res.moved_count == 4
    assert res.removed_dirs == 2
    assert manifest.is_file()

    # HD tree has flattened originalsize/ folders and standalone originalsize files
    hd_files = {
        p.relative_to(hd).as_posix(): p.read_bytes()
        for p in sorted(hd.rglob("*"))
        if p.is_file()
    }
    assert hd_files == {
        "fanart/01 Single/originalsize.jpg": b"hd_single",
        "fanart/02 Multi/Day 1.jpg": b"hd_m1",
        "originalart/03 Work/01.jpg": b"origart_hd",
        "originalart/04 Single/02 originalsize.jpg": b"origart_single_hd",
    }

    # SD tree keeps all SD/textless files including under originalart/
    sd_files = {
        p.relative_to(src).as_posix(): p.read_bytes()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }
    assert sd_files == {
        "fanart/01 Single/01.jpg": b"sd_single",
        "fanart/01 Single/textless.jpg": b"tl_single",
        "fanart/02 Multi/01.jpg": b"sd_m1",
        "fanart/02 Multi/textless/Day 1.jpg": b"tl_m1",
        "originalart/03 Work/01.jpg": b"origart_sd",
    }

    # Restore brings every single file back to its original path
    restored = mod.restore_originalsize(manifest)
    assert restored == 4
    after_restore = {
        p.relative_to(src).as_posix(): p.read_bytes()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }
    assert after_restore == expected_files


def test_split_originalsize_rejects_destination_collision(outputs_root: Path) -> None:
    """Planner raises ValueError if two originalsize paths map to the same HD target."""
    mod = _load_splitter_module()
    src = outputs_root / "ds_split_originalsize_collision"
    for rel in (
        "fanart/Work/originalsize.jpg",
        "fanart/Work/originalsize/originalsize.jpg",
    ):
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")

    with pytest.raises(ValueError, match="Destination collision"):
        mod.plan_originalsize_moves(src)
