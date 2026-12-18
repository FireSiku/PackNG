"""Reversible utility to split originalsize HD assets out of a collection folder."""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

_TOKEN: str = "originalsize"


@dataclass(frozen=True, slots=True)
class PlannedMove:
    """Single planned file relocation between the SD source tree and HD tree."""

    source_rel: str
    hd_rel: str


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Summary returned after planning or executing an originalsize split."""

    moved_count: int
    moved_bytes: int
    removed_dirs: int
    manifest_path: Path | None


def plan_originalsize_moves(source_dir: Path) -> list[PlannedMove]:
    """Identify all originalsize files and compute their flattened HD relative paths.

    Files inside an ``originalsize`` directory have that directory segment removed
    so they sit directly inside their parent work folder in the HD tree.
    Standalone files with ``originalsize`` in their filename keep their relative
    path inside their work folder.

    Args:
        source_dir: Root directory of the combined SD+HD collection.

    Returns:
        Sorted list of PlannedMove entries.

    Raises:
        FileNotFoundError: If ``source_dir`` does not exist.
        ValueError: If two source files would collide at the same HD destination path.
    """
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    moves: list[PlannedMove] = []
    seen_dst: dict[str, str] = {}

    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        parts = rel.parts
        dir_idx = next(
            (i for i, part in enumerate(parts[:-1]) if _TOKEN in part.lower()),
            None,
        )
        if dir_idx is not None:
            dst_rel = Path(*(parts[:dir_idx] + parts[dir_idx + 1 :]))
        elif _TOKEN in path.name.lower():
            dst_rel = rel
        else:
            continue

        src_posix = rel.as_posix()
        dst_posix = dst_rel.as_posix()
        key = dst_posix.lower()
        if key in seen_dst:
            raise ValueError(
                f"Destination collision for {dst_posix!r}: "
                f"{seen_dst[key]!r} and {src_posix!r}"
            )
        seen_dst[key] = src_posix
        moves.append(PlannedMove(source_rel=src_posix, hd_rel=dst_posix))

    return moves


def split_originalsize(
    source_dir: Path,
    hd_dir: Path,
    manifest_path: Path | None = None,
    dry_run: bool = False,
) -> SplitResult:
    """Move all originalsize files from ``source_dir`` into ``hd_dir``.

    Args:
        source_dir: Combined collection directory (will retain SD/story files).
        hd_dir: Destination directory for the moved HD files.
        manifest_path: Optional path to write the reversible JSON move manifest.
            Defaults to ``<hd_dir>.split_manifest.json`` beside ``hd_dir``.
        dry_run: When True, validate and report counts without moving files.

    Returns:
        SplitResult summarizing file count, byte volume, and manifest location.

    Raises:
        FileExistsError: If any destination file already exists inside ``hd_dir``.
        ValueError: If planned destination paths collide.
    """
    source_root = source_dir.resolve()
    hd_root = hd_dir.resolve()
    moves = plan_originalsize_moves(source_root)
    total_bytes = sum((source_root / m.source_rel).stat().st_size for m in moves)

    for move in moves:
        dst_file = hd_root / move.hd_rel
        if dst_file.exists():
            raise FileExistsError(f"Destination file already exists: {dst_file}")

    resolved_manifest = (
        manifest_path.resolve()
        if manifest_path is not None
        else hd_root.parent / f"{hd_root.name}.split_manifest.json"
    )
    if dry_run:
        return SplitResult(
            moved_count=len(moves),
            moved_bytes=total_bytes,
            removed_dirs=0,
            manifest_path=None,
        )

    hd_root.mkdir(parents=True, exist_ok=True)
    for move in moves:
        src_file = source_root / move.source_rel
        dst_file = hd_root / move.hd_rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_file), str(dst_file))

    removed_dirs = _remove_empty_originalsize_dirs(source_root)
    manifest_payload = {
        "source_dir": str(source_root),
        "hd_dir": str(hd_root),
        "moves": [
            {"source_rel": move.source_rel, "hd_rel": move.hd_rel} for move in moves
        ],
    }
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)
    with resolved_manifest.open("w", encoding="utf-8") as handle:
        json.dump(manifest_payload, handle, indent=2)

    return SplitResult(
        moved_count=len(moves),
        moved_bytes=total_bytes,
        removed_dirs=removed_dirs,
        manifest_path=resolved_manifest,
    )


def restore_originalsize(manifest_path: Path) -> int:
    """Restore previously split originalsize files back to their original paths.

    Args:
        manifest_path: Path to the JSON manifest written by ``split_originalsize``.

    Returns:
        Number of files moved back to their original source locations.

    Raises:
        FileNotFoundError: If the manifest or any recorded HD file is missing.
        FileExistsError: If a target original path already exists.
    """
    with manifest_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    source_root = Path(payload["source_dir"])
    hd_root = Path(payload["hd_dir"])
    entries: list[dict[str, str]] = payload["moves"]

    for entry in entries:
        hd_file = hd_root / entry["hd_rel"]
        src_file = source_root / entry["source_rel"]
        if not hd_file.is_file():
            raise FileNotFoundError(f"Expected HD file missing: {hd_file}")
        if src_file.exists():
            raise FileExistsError(f"Restore destination already exists: {src_file}")

    for entry in entries:
        hd_file = hd_root / entry["hd_rel"]
        src_file = source_root / entry["source_rel"]
        src_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(hd_file), str(src_file))

    _remove_empty_dirs_bottom_up(hd_root)
    return len(entries)


def _remove_empty_originalsize_dirs(root: Path) -> int:
    removed = 0
    dirs = sorted(
        (p for p in root.rglob("*") if p.is_dir() and _TOKEN in p.name.lower()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for directory in dirs:
        if not any(directory.iterdir()):
            directory.rmdir()
            removed += 1
    return removed


def _remove_empty_dirs_bottom_up(root: Path) -> None:
    if not root.is_dir():
        return
    dirs = sorted(
        (p for p in root.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    )
    for directory in dirs:
        if not any(directory.iterdir()):
            directory.rmdir()
    if not any(root.iterdir()):
        root.rmdir()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for splitting or restoring originalsize collections."""
    parser = argparse.ArgumentParser(
        description="Split originalsize HD assets out of a collection folder reversibly."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("split", help="Move originalsize files into an HD tree.")
    p_split.add_argument("source_dir", type=Path)
    p_split.add_argument("hd_dir", type=Path)
    p_split.add_argument("--manifest", type=Path, default=None)
    p_split.add_argument("--dry-run", action="store_true")

    p_restore = sub.add_parser(
        "restore", help="Move split HD files back using a split manifest."
    )
    p_restore.add_argument("manifest", type=Path)

    args = parser.parse_args(argv)
    if args.command == "split":
        result = split_originalsize(
            source_dir=args.source_dir,
            hd_dir=args.hd_dir,
            manifest_path=args.manifest,
            dry_run=args.dry_run,
        )
        mode = "DRY-RUN" if args.dry_run else "MOVED"
        gb = result.moved_bytes / (1024**3)
        print(
            f"[{mode}] {result.moved_count} files ({gb:.2f} GB), "
            f"removed {result.removed_dirs} empty originalsize dirs"
        )
        if result.manifest_path is not None:
            print(f"Manifest: {result.manifest_path}")
        return 0

    restored = restore_originalsize(args.manifest)
    print(f"[RESTORED] {restored} files back to original paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
