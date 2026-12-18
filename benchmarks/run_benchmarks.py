"""Strictly sequential benchmark suite across all real datasets in scratch/.

Benchmarks are executed one at a time (never in parallel) to avoid CPU, memory,
and disk contention. Output archives and JSON report are written under
test_outputs/benchmarks/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from packng.archive import PackngArchive, pack_inputs
from packng.io_image import natural_sort_key
from packng.models import CodecName, PackConfig
from packng.viewer.compositor import ArchiveCompositor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_ROOT = PROJECT_ROOT / "scratch"
BENCH_OUT = PROJECT_ROOT / "test_outputs" / "benchmarks"


def discover_benchmark_datasets(requested: list[str] | None = None) -> list[str]:
    """Return sorted dataset folder names under scratch/ (or an explicit subset)."""
    if requested:
        return [name for name in requested if (SCRATCH_ROOT / name).is_dir()]
    if not SCRATCH_ROOT.is_dir():
        return []
    return sorted(
        (p.name for p in SCRATCH_ROOT.iterdir() if p.is_dir()),
        key=natural_sort_key,
    )


def benchmark_dataset(
    dataset_name: str, codec: CodecName, level: int
) -> dict[str, object]:
    """Run one sequential pack + verify + warm-composite benchmark on a single dataset."""
    src_dir = SCRATCH_ROOT / dataset_name
    out_arc = BENCH_OUT / f"{dataset_name}_{codec}.packng"
    cfg = PackConfig(
        codec=codec,
        compression_level=level,
        verify_after_pack=True,
    )

    stats = pack_inputs([src_dir], out_arc, config=cfg)

    t_ver0 = time.perf_counter()
    with PackngArchive(out_arc) as arc:
        verified = arc.verify_all()
        t_ver1 = time.perf_counter()

        comp = ArchiveCompositor(arc, cache_budget_mb=512)
        # Warm base and first layer decode
        comp.render_variant(0, 0)
        scene0 = comp.get_scene(0)
        # Measure warm stepping across all variants of scene 0
        t_comp0 = time.perf_counter()
        for v_idx in range(len(scene0.variants)):
            comp.render_variant(0, v_idx)
        t_comp1 = time.perf_counter()
        warm_ms = (t_comp1 - t_comp0) * 1000.0 / max(1, len(scene0.variants))

        controls_summary = [
            f"{c.kind}:{c.label}({len(c.options)})"
            for sc in arc.manifest.scenes
            for c in sc.controls
        ]

    return {
        "dataset": dataset_name,
        "codec": codec,
        "level": level,
        "scenes": stats.scene_count,
        "variants": stats.variant_count,
        "verified": verified,
        "layers": stats.layer_count,
        "source_mb": round(stats.source_bytes / 1e6, 2),
        "archive_mb": round(stats.archive_bytes / 1e6, 2),
        "ratio": round(stats.compression_ratio, 2),
        "saved_pct": round(stats.space_saved_percent, 1),
        "pack_s": round(stats.elapsed_seconds, 2),
        "verify_s": round(t_ver1 - t_ver0, 2),
        "warm_composite_ms": round(warm_ms, 2),
        "size_regression": stats.size_regression,
        "controls": controls_summary,
    }


def main(argv: list[str] | None = None) -> None:
    """Run strictly sequential benchmarks for zstd-filtered (L12) and png (L6)."""
    datasets = discover_benchmark_datasets(
        sys.argv[1:] if argv is None else argv
    )
    if not datasets:
        print(f"No dataset folders found under {SCRATCH_ROOT}.")
        return
    BENCH_OUT.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []

    print(
        f"{'Dataset':20s} {'Codec':13s} {'Scn':>3s} {'Var':>3s} {'Lyr':>3s} "
        f"{'Src MB':>8s} {'Arc MB':>8s} {'Ratio':>6s} {'Saved':>6s} "
        f"{'Pack(s)':>7s} {'Ver(s)':>6s} {'Comp(ms)':>8s}"
    )
    print("-" * 105)

    for codec, level in [("zstd-filtered", 12), ("png", 6)]:
        for name in datasets:
            if not (SCRATCH_ROOT / name).is_dir():
                continue
            row = benchmark_dataset(name, codec, level)  # type: ignore[arg-type]
            results.append(row)
            print(
                f"{str(row['dataset']):20s} {str(row['codec']):13s} "
                f"{int(row['scenes']):3d} {int(row['variants']):3d} {int(row['layers']):3d} "
                f"{float(row['source_mb']):8.2f} {float(row['archive_mb']):8.2f} "
                f"{float(row['ratio']):5.2f}x {float(row['saved_pct']):5.1f}% "
                f"{float(row['pack_s']):7.2f} {float(row['verify_s']):6.2f} "
                f"{float(row['warm_composite_ms']):8.2f}"
            )
            if row["controls"]:
                print(f"    Controls: {', '.join(row['controls'])}")

    report_path = BENCH_OUT / "benchmark_results.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved sequential benchmark report to {report_path}")


if __name__ == "__main__":
    main()
