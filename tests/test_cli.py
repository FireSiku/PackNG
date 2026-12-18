"""Unit tests for the packng CLI subcommands."""

from __future__ import annotations

from pathlib import Path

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
