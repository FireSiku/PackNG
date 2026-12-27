"""Command-line interface for PackNG."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from packng import __version__
from packng.archive import (
    PackngArchive,
    export_ora,
    pack_batch,
    pack_inputs,
    unpack_archive,
    update_archive_thumbnail,
    verify_archive,
)
from packng.io_image import compare_images, natural_sort_key
from packng.models import PackConfig, UnpackConfig, infer_default_variant_index


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse parser for the packng CLI."""
    parser = argparse.ArgumentParser(
        prog="packng",
        description="Lossless multi-scene layered image archiver and viewer.",
    )
    parser.add_argument(
        "--version", action="version", version=f"packng {__version__}"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose diagnostic logging."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # pack
    p_pack = subparsers.add_parser(
        "pack", help="Pack image files or directories into a .packng archive."
    )
    p_pack.add_argument(
        "inputs", nargs="+", type=Path, help="Input image files and/or directories."
    )
    p_pack.add_argument(
        "-o", "--output", required=True, type=Path, help="Output .packng archive path."
    )
    _add_pack_options(p_pack)

    # batch
    p_batch = subparsers.add_parser(
        "batch", help="Pack every child folder under a root directory into .packng files."
    )
    p_batch.add_argument(
        "root_dir", type=Path, help="Root directory containing one subfolder per art set."
    )
    p_batch.add_argument(
        "-o", "--output-dir", required=True, type=Path, help="Destination directory for archives."
    )
    _add_pack_options(p_batch)

    # unpack
    p_unpack = subparsers.add_parser(
        "unpack", help="Unpack variants losslessly to PNG (or explicitly requested JPEG)."
    )
    p_unpack.add_argument("archive", type=Path, help="Source .packng archive.")
    p_unpack.add_argument(
        "-o", "--output-dir", required=True, type=Path, help="Destination folder."
    )
    p_unpack.add_argument(
        "--scene", action="append", default=None, help="Filter by scene_id or scene label."
    )
    p_unpack.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Filter by variant relative path, filename, or numeric id.",
    )
    p_unpack.add_argument(
        "--format",
        choices=("png", "jpg"),
        default="png",
        help="Output image format (default: png for 100% lossless extraction).",
    )
    p_unpack.add_argument(
        "--quality", type=int, default=95, help="JPEG quality when --format jpg is used."
    )
    p_unpack.add_argument(
        "--no-mtime", action="store_true", help="Do not restore original file mtime."
    )
    p_unpack.add_argument(
        "--no-verify", action="store_true", help="Skip SHA-256 verification during unpack."
    )

    # verify
    p_verify = subparsers.add_parser(
        "verify", help="Verify 100% SHA-256 pixel integrity across all scenes."
    )
    p_verify.add_argument("archive", type=Path, help="Archive to verify.")

    # info
    p_info = subparsers.add_parser(
        "info", help="Display scenes, compression metrics, controls, and optional layers."
    )
    p_info.add_argument("archive", type=Path, help="Archive to inspect.")
    p_info.add_argument(
        "--layers", action="store_true", help="Also list every physical layer."
    )

    # export-ora
    p_ora = subparsers.add_parser(
        "export-ora", help="Export a scene to OpenRaster (.ora) for Krita or GIMP."
    )
    p_ora.add_argument("archive", type=Path, help="Source .packng archive.")
    p_ora.add_argument("-o", "--output", required=True, type=Path, help="Output .ora file.")
    p_ora.add_argument(
        "--scene", type=int, default=0, help="Zero-based scene index to export (default: 0)."
    )

    # view
    p_view = subparsers.add_parser(
        "view", help="Open a .packng archive in the PySide6 interactive viewer."
    )
    p_view.add_argument(
        "archive", nargs="?", type=Path, default=None, help="Optional archive to open."
    )

    # set-thumbnail
    p_thumb = subparsers.add_parser(
        "set-thumbnail",
        help="Update Explorer preview thumbnail preamble for one or more .packng archives.",
    )
    p_thumb.add_argument(
        "targets",
        nargs="+",
        type=Path,
        help="One or more .packng archive files or directories containing .packng archives.",
    )
    p_thumb.add_argument(
        "--scene",
        type=int,
        default=0,
        help="Zero-based scene index to render (default: 0).",
    )
    p_thumb.add_argument(
        "--variant",
        type=int,
        default=None,
        help="Zero-based variant index (defaults to the scene's inferred default variant).",
    )

    # compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="Verify pixel-for-pixel equality between two image files (independent of PNG zlib level).",
    )
    p_cmp.add_argument("file_a", type=Path, help="First image file (e.g., original PNG).")
    p_cmp.add_argument("file_b", type=Path, help="Second image file (e.g., exported PNG).")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the packng CLI and return a process exit code.

    Args:
        argv: Optional list of CLI arguments (defaults to sys.argv[1:]).

    Returns:
        Zero on success, non-zero on failure.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    try:
        if args.command == "pack":
            return _cmd_pack(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "unpack":
            return _cmd_unpack(args)
        if args.command == "verify":
            return _cmd_verify(args)
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "export-ora":
            return _cmd_export_ora(args)
        if args.command == "view":
            return _cmd_view(args)
        if args.command == "set-thumbnail":
            return _cmd_set_thumbnail(args)
        if args.command == "compare":
            return _cmd_compare(args)
    except (FileNotFoundError, ValueError, RuntimeError, IndexError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


def _add_pack_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--codec",
        choices=("zstd-filtered", "png", "jxl-lossless"),
        default="zstd-filtered",
        help="Layer payload codec (default: zstd-filtered).",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=16,
        help="Compression level (Zstd 1-22, PNG 0-9, or JXL effort 1-9; default: 16/6/7).",
    )
    parser.add_argument(
        "--no-auto-split-scenes",
        action="store_true",
        help="Do not split same-resolution images into separate scenes by similarity.",
    )
    parser.add_argument(
        "--split-subfolders",
        action="store_true",
        help="Pack each top-level input subfolder into its own separate .packng package.",
    )
    parser.add_argument(
        "--split-packages",
        action="store_true",
        help="Save each detected scene as its own separate .packng package.",
    )
    parser.add_argument(
        "--scene-diff-threshold",
        type=float,
        default=0.95,
        help="Max textured exact pixel diff ratio for same-scene merge (default: 0.95).",
    )
    parser.add_argument(
        "--scene-edge-threshold",
        type=float,
        default=0.45,
        help="Min Sobel edge_NCC for same-scene merge across lighting shifts (default: 0.45).",
    )
    parser.add_argument(
        "--no-thumbnail",
        action="store_true",
        help="Omit Explorer preview thumbnail preamble.",
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="Skip mandatory post-pack verification."
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Return non-zero error if archive size >= total source size.",
    )
    parser.add_argument(
        "--no-jpeg-transcode",
        action="store_true",
        help="Disable lossless jxl-jpeg fallback for JPEG singletons and regressing JPEG scenes.",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable all duplicate curation (pack every input image including copies).",
    )
    parser.add_argument(
        "--no-dedupe-lower-res",
        action="store_true",
        help="Keep lower-resolution downscaled copies alongside higher-resolution variants.",
    )
    parser.add_argument(
        "--no-dedupe-lossy",
        action="store_true",
        help="Keep same-resolution lossy re-encodes alongside lossless/higher-bitrate copies.",
    )
    parser.add_argument(
        "--ram-budget-mb",
        type=int,
        default=4096,
        help="In-memory pixel matrix budget in MiB before spilling to memmap (default: 4096).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=None,
        help="Directory for temporary memmap spillover files (or set PACKNG_TEMP_DIR).",
    )


def _config_from_args(args: argparse.Namespace) -> PackConfig:
    level = int(args.level)
    if args.codec == "png" and level > 9:
        level = 6
    elif args.codec == "jxl-lossless" and level > 9:
        level = 7
    return PackConfig(
        codec=args.codec,
        compression_level=level,
        auto_split_scenes=not bool(args.no_auto_split_scenes),
        split_subfolders=bool(args.split_subfolders),
        split_packages=bool(args.split_packages),
        scene_diff_threshold=float(args.scene_diff_threshold),
        scene_edge_threshold=float(args.scene_edge_threshold),
        include_thumbnail=not bool(args.no_thumbnail),
        verify_after_pack=not bool(args.no_verify),
        fail_on_regression=bool(args.fail_on_regression),
        jpeg_transcode=not bool(args.no_jpeg_transcode),
        dedupe_exact=not bool(args.no_dedupe),
        dedupe_lower_res=not bool(args.no_dedupe or args.no_dedupe_lower_res),
        dedupe_lossy_reencodes=not bool(args.no_dedupe or args.no_dedupe_lossy),
        ram_budget_bytes=max(1, int(args.ram_budget_mb)) * 1024 * 1024,
        temp_dir=str(args.temp_dir) if args.temp_dir is not None else None,
    )


def _cmd_pack(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    stats = pack_inputs(args.inputs, args.output, config=cfg)
    if cfg.split_packages or cfg.split_subfolders:
        print(
            f"Packed {stats.variant_count} variant(s) into {len(stats.output_paths)} "
            f"package(s) ({stats.layer_count} layers) in {stats.elapsed_seconds:.2f}s"
        )
        for out_item in stats.output_paths:
            print(f"  - {Path(out_item).name}")
    else:
        print(
            f"Packed {stats.variant_count} variant(s) across {stats.scene_count} scene(s) "
            f"({stats.layer_count} layers) in {stats.elapsed_seconds:.2f}s"
        )
    print(
        f"Size: {stats.source_bytes / 1e6:.2f} MB -> {stats.archive_bytes / 1e6:.2f} MB "
        f"({stats.space_saved_percent:.1f}% saved, {stats.compression_ratio:.2f}x)"
    )
    if stats.curated_duplicates:
        curated_mb = sum(d.skipped_bytes for d in stats.curated_duplicates) / 1e6
        print(
            f"Curated {len(stats.curated_duplicates)} duplicate image(s) "
            f"({curated_mb:.2f} MB omitted):"
        )
        for dup in stats.curated_duplicates:
            print(
                f"  - [{dup.reason}] {dup.skipped_path} "
                f"({dup.skipped_size[0]}x{dup.skipped_size[1]}) -> "
                f"kept {dup.kept_path} ({dup.kept_size[0]}x{dup.kept_size[1]})"
            )
    if stats.skipped_non_images > 0:
        print(f"Skipped {stats.skipped_non_images} non-image file(s).")
    if stats.warning_message is not None:
        print(f"WARNING: {stats.warning_message}", file=sys.stderr)
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    results = pack_batch(args.root_dir, args.output_dir, config=cfg)
    total_src = 0
    total_arc = 0
    failures = 0

    for item in results:
        name = Path(item.source_dir).name
        if item.stats is None:
            failures += 1
            print(f"[FAIL] {name}: {item.error}", file=sys.stderr)
            continue
        total_src += item.stats.source_bytes
        total_arc += item.stats.archive_bytes
        flag = " [REGRESSION]" if item.stats.size_regression else ""
        curated_part = (
            f", curated={item.stats.curated_count}"
            if item.stats.curated_count > 0
            else ""
        )
        print(
            f"[OK]   {name}: {item.stats.variant_count} imgs, {item.stats.scene_count} scenes, "
            f"{item.stats.source_bytes / 1e6:.2f} MB -> {item.stats.archive_bytes / 1e6:.2f} MB "
            f"({item.stats.compression_ratio:.2f}x){curated_part}{flag}"
        )

    if total_arc > 0:
        ratio = total_src / total_arc
        saved = (1.0 - total_arc / total_src) * 100.0
        print(
            f"Batch total: {total_src / 1e6:.2f} MB -> {total_arc / 1e6:.2f} MB "
            f"({saved:.1f}% saved, {ratio:.2f}x), failures={failures}"
        )
    return 1 if failures > 0 else 0


def _cmd_unpack(args: argparse.Namespace) -> int:
    opts = UnpackConfig(
        output_format=args.format,
        jpeg_quality=int(args.quality),
        scene_filter=tuple(args.scene) if args.scene else None,
        variant_filter=tuple(args.variant) if args.variant else None,
        verify=not bool(args.no_verify),
        restore_mtime=not bool(args.no_mtime),
    )
    written = unpack_archive(args.archive, args.output_dir, options=opts)
    print(f"Unpacked {len(written)} image(s) to {args.output_dir}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    count = verify_archive(args.archive)
    print(f"Verified OK: {count} variant(s) matched SHA-256 pixel digests exactly.")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    with PackngArchive(args.archive) as archive:
        m = archive.manifest
        size_mb = args.archive.stat().st_size / 1e6
        print(
            f"Archive: {args.archive.name} ({size_mb:.2f} MB) | "
            f"Format v{m.format_version} | Generator: {m.generator}"
        )
        print(
            f"Scenes: {len(m.scenes)} | Variants: {m.total_variants} | "
            f"Layers: {m.total_layers} | Metadata blobs: {len(m.metadata_blobs)}"
        )
        for scene in m.scenes:
            c = scene.canvas
            size_part = f"packed {scene.packed_bytes / 1e6:.2f} MB"
            if scene.source_bytes is not None and scene.source_bytes > 0:
                saved = (1.0 - scene.packed_bytes / scene.source_bytes) * 100.0
                ratio = scene.source_bytes / max(1, scene.packed_bytes)
                size_part = (
                    f"{scene.source_bytes / 1e6:.2f} MB -> "
                    f"{scene.packed_bytes / 1e6:.2f} MB ({saved:.2f}% saved, {ratio:.2f}x)"
                )
            print(
                f"\n  Scene {scene.scene_id} ({scene.label}): "
                f"{c.width}x{c.height}x{c.storage_channels} | {size_part} | "
                f"{len(scene.variants)} variants | {1 + len(scene.layers)} layers"
            )
            if scene.controls:
                print("    Controls:")
                for ctrl in scene.controls:
                    opt_labels = ", ".join(opt.label for opt in ctrl.options)
                    print(f"      - [{ctrl.kind}] {ctrl.label}: {opt_labels}")
            if args.layers:
                print("    Layers:")
                for lyr in (scene.base_layer, *scene.layers):
                    b = lyr.bbox
                    print(
                        f"      - {lyr.layer_id} z={lyr.z_order:3d} role={lyr.role:8s} "
                        f"codec={lyr.codec} mode={lyr.mode} "
                        f"bbox=({b.x},{b.y},{b.width}x{b.height}) "
                        f"px={lyr.pixel_count:,} bytes={lyr.compressed_bytes:,}"
                    )
    return 0


def _cmd_export_ora(args: argparse.Namespace) -> int:
    warnings = export_ora(args.archive, args.output, scene_index=int(args.scene))
    print(f"Exported OpenRaster archive to {args.output}")
    for msg in warnings:
        print(f"WARNING: {msg}", file=sys.stderr)
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    try:
        from packng.viewer.launcher import launch_with_splash
    except ImportError as exc:
        print(
            "PySide6 is required for the desktop viewer. "
            "Install it with: pip install \".[viewer]\"",
            file=sys.stderr,
        )
        raise RuntimeError(f"Viewer import failed: {exc}") from exc
    return launch_with_splash(args.archive)


def _resolve_thumbnail_targets(targets: list[Path]) -> list[Path]:
    archives: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if target.is_dir():
            candidates = sorted(
                (p for p in target.glob("*.packng") if p.is_file()),
                key=lambda p: natural_sort_key(p.name),
            )
            for arc in candidates:
                resolved = arc.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    archives.append(arc)
        elif target.is_file():
            resolved = target.resolve()
            if resolved not in seen:
                seen.add(resolved)
                archives.append(target)
        else:
            raise FileNotFoundError(f"Target not found: {target}")
    if not archives:
        raise ValueError("No .packng archives found in the specified target(s).")
    return archives


def _update_single_archive_thumbnail(
    arc_path: Path, scene_idx: int, variant_override: int | None
) -> tuple[int, int]:
    with PackngArchive(arc_path) as archive:
        if scene_idx < 0 or scene_idx >= len(archive.manifest.scenes):
            raise IndexError(
                f"Scene index {scene_idx} out of range (0..{len(archive.manifest.scenes) - 1})"
            )
        scene = archive.manifest.scenes[scene_idx]
        if variant_override is None:
            default_idx = infer_default_variant_index(
                scene.controls, len(scene.variants)
            )
            variant_idx = default_idx if default_idx is not None else 0
        else:
            variant_idx = variant_override
            if variant_idx < 0 or variant_idx >= len(scene.variants):
                raise IndexError(
                    f"Variant index {variant_idx} out of range "
                    f"(0..{len(scene.variants) - 1}) in scene {scene.scene_id}"
                )
        pixels = archive.reconstruct_variant(scene_idx, variant_idx)
    written = update_archive_thumbnail(arc_path, pixels)
    return variant_idx, written


def _cmd_set_thumbnail(args: argparse.Namespace) -> int:
    archives = _resolve_thumbnail_targets(list(args.targets))
    scene_idx = int(args.scene)
    variant_override = int(args.variant) if args.variant is not None else None
    if len(archives) == 1:
        arc_path = archives[0]
        variant_idx, written = _update_single_archive_thumbnail(
            arc_path, scene_idx, variant_override
        )
        print(
            f"[OK] {arc_path.name}: updated thumbnail from S{scene_idx:03d} "
            f"variant {variant_idx} ({written / 1024:.1f} KB PNG-8)"
        )
        return 0

    failures = 0
    for arc_path in archives:
        try:
            variant_idx, written = _update_single_archive_thumbnail(
                arc_path, scene_idx, variant_override
            )
            print(
                f"[OK]   {arc_path.name}: S{scene_idx:03d} variant {variant_idx} "
                f"({written / 1024:.1f} KB PNG-8)"
            )
        except (FileNotFoundError, ValueError, IndexError, OSError) as exc:
            failures += 1
            print(f"[FAIL] {arc_path.name}: {exc}", file=sys.stderr)
    print(
        f"Updated thumbnails for {len(archives) - failures}/{len(archives)} archive(s)."
    )
    return 1 if failures > 0 else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_images(args.file_a, args.file_b)
    print(f"File A: {res.path_a.name} ({res.bytes_a:,} B, mode={res.mode_a}, shape={res.shape_a})")
    print(f"File B: {res.path_b.name} ({res.bytes_b:,} B, mode={res.mode_b}, shape={res.shape_b})")
    if res.pixels_identical:
        print(
            f"IDENTICAL: 0 differing pixels (SHA-256 pixel digest: {res.sha256_a})"
        )
        return 0
    print(
        f"DIFFERENT: {res.differing_pixels:,} differing pixels "
        f"(max channel delta={res.max_channel_delta})"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
