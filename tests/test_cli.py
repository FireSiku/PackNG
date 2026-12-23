"""Unit tests for the packng CLI subcommands."""

from __future__ import annotations

from pathlib import Path

import pytest

from packng import archive as archive_mod
from packng.archive import PackngArchive, verify_archive
from packng.cli import main


def test_cli_pack_info_verify_unpack_and_export_ora(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "cli_test.packng"
    unpack_dir = outputs_root / "cli_unpacked_geom"
    ora_path = outputs_root / "cli_export.ora"

    rc_pack = main(
        [
            "pack",
            str(combinatorial_dataset),
            "-o",
            str(arc_path),
            "--codec",
            "zstd-filtered",
            "--level",
            "3",
        ]
    )
    assert rc_pack == 0
    assert arc_path.exists()

    assert main(["verify", str(arc_path)]) == 0
    assert main(["info", str(arc_path), "--layers"]) == 0
    assert main(["unpack", str(arc_path), "-o", str(unpack_dir)]) == 0
    assert len(list(unpack_dir.rglob("*.png"))) == 12
    assert main(["export-ora", str(arc_path), "-o", str(ora_path)]) == 0
    assert ora_path.exists()


def test_cli_returns_nonzero_on_missing_archive(outputs_root: Path) -> None:
    missing = outputs_root / "does_not_exist.packng"
    assert main(["verify", str(missing)]) == 1


def test_cli_compare_identifies_lossless_match_and_mismatch(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "cli_cmp.packng"
    out_dir = outputs_root / "cli_cmp_out"
    assert main(["pack", str(combinatorial_dataset), "-o", str(arc_path), "--level", "3"]) == 0
    assert main(["unpack", str(arc_path), "-o", str(out_dir)]) == 0

    orig_files = sorted(combinatorial_dataset.rglob("*.png"))
    rel0 = orig_files[0].relative_to(combinatorial_dataset)
    rel1 = orig_files[1].relative_to(combinatorial_dataset)
    assert main(["compare", str(orig_files[0]), str(out_dir / rel0)]) == 0
    assert main(["compare", str(orig_files[0]), str(out_dir / rel1)]) == 1


def test_cli_set_thumbnail_single_archive_and_directory_batch(
    combinatorial_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notified: list[Path] = []
    monkeypatch.setattr(archive_mod, "notify_file_updated", notified.append)

    thumb_dir = outputs_root / "cli_set_thumb_dir"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    arc_a = thumb_dir / "set_a.packng"
    arc_b = thumb_dir / "set_b.packng"

    assert (
        main(
            [
                "pack",
                str(combinatorial_dataset),
                "-o",
                str(arc_a),
                "--level",
                "3",
                "--no-thumbnail",
            ]
        )
        == 0
    )
    assert (
        main(["pack", str(combinatorial_dataset), "-o", str(arc_b), "--level", "3"])
        == 0
    )
    with PackngArchive(arc_a) as arc:
        assert arc.read_thumbnail() is None

    # Batch-upgrade directory of archives to stacked PNG-8 preambles
    notified.clear()
    assert main(["set-thumbnail", str(thumb_dir)]) == 0
    assert len(notified) == 2
    for path in (arc_a, arc_b):
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert verify_archive(path) == 12

    with PackngArchive(arc_a) as arc:
        default_thumb = arc.read_thumbnail()
        assert default_thumb is not None

    # Select explicit non-default variant on single archive
    assert main(["set-thumbnail", str(arc_a), "--scene", "0", "--variant", "5"]) == 0
    with PackngArchive(arc_a) as arc:
        updated_thumb = arc.read_thumbnail()
        assert updated_thumb is not None
        assert updated_thumb != default_thumb
        assert arc.verify_all() == 12

    # Out-of-range variant returns non-zero exit code
    assert main(["set-thumbnail", str(arc_a), "--variant", "999"]) == 1


def test_cli_pack_split_packages_writes_separate_archives(
    multi_scene_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(archive_mod, "notify_file_updated", lambda _p: None)
    out_dir = outputs_root / "cli_split_packages_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    base_out = out_dir / "MultiPkg.packng"

    rc = main(
        [
            "pack",
            str(multi_scene_dataset),
            "-o",
            str(base_out),
            "--level",
            "3",
            "--split-packages",
        ]
    )
    assert rc == 0
    created = sorted(out_dir.glob("*.packng"))
    assert len(created) == 3
    for pkg in created:
        assert pkg.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert verify_archive(pkg) >= 1
