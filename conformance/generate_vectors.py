"""Generate compact golden .packng conformance test vectors for cross-language decoders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from packng.archive import PackngArchive, pack_inputs
from packng.models import PackConfig

ROOT = Path(__file__).resolve().parent
VECTORS_DIR = ROOT / "vectors"
SOURCES_DIR = ROOT / "sources"


def _make_base_canvas(height: int, width: int, channels: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, channels), dtype=np.uint8)
    arr[:, :, 0] = ((xx * 3 + yy) % 256).astype(np.uint8)
    arr[:, :, 1] = ((xx + yy * 5) % 256).astype(np.uint8)
    arr[:, :, 2] = (((xx ^ yy) * 2) % 256).astype(np.uint8)
    if channels == 4:
        arr[:, :, 3] = 255
    return arr


def _save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    Image.fromarray(arr, mode=mode).save(path, format="PNG", compress_level=6)


def generate_all_vectors() -> Path:
    """Create all golden .packng conformance vectors and conformance_index.json.

    Returns:
        Path to the generated conformance_index.json file.
    """
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    index: dict[str, object] = {"format_version": 1, "vectors": []}
    entries: list[dict[str, object]] = []

    # Vector 1: ZSTF RGB + combinatorial 2x2 (bottom red rect x top cyan rect)
    v1_src = SOURCES_DIR / "zstf_combinatorial"
    base_rgb = _make_base_canvas(96, 80, 3)
    for bottom_idx, bottom_col in enumerate([(0, 0, 0), (200, 40, 60)]):
        for top_idx, top_col in enumerate([(0, 0, 0), (30, 180, 220)]):
            img = base_rgb.copy()
            if bottom_idx > 0:
                img[50:90, 10:70] = bottom_col
            if top_idx > 0:
                img[15:35, 25:55] = top_col
            _save_png(img, v1_src / f"rect_bottom{bottom_idx}_top{top_idx}.png")
    v1_out = VECTORS_DIR / "zstf_combinatorial.packng"
    pack_inputs(
        [v1_src],
        v1_out,
        PackConfig(codec="zstd-filtered", compression_level=6, min_shared_savings=64),
    )
    entries.append(_summarize_vector(v1_out))

    # Vector 2: PNG codec with alpha=254 and alpha-erasing (255 -> 0)
    v2_src = SOURCES_DIR / "png_alpha_erasing"
    base_rgba = _make_base_canvas(64, 64, 4)
    base_rgba[0:8, 0:8, 3] = 254
    _save_png(base_rgba, v2_src / "base.png")
    erased = base_rgba.copy()
    erased[20:44, 20:44] = (0, 0, 0, 0)
    erased[10:18, 10:18, 3] = 128
    _save_png(erased, v2_src / "erased.png")
    v2_out = VECTORS_DIR / "png_alpha_erasing.packng"
    pack_inputs([v2_src], v2_out, PackConfig(codec="png", compression_level=6))
    entries.append(_summarize_vector(v2_out))

    # Vector 3: Occlusion Z-order (dark horizontal bar < orange vertical bar + AA seam)
    v3_src = SOURCES_DIR / "occlusion_z_order"
    base = _make_base_canvas(96, 96, 4)
    _save_png(base, v3_src / "00_base.png")
    horiz_bar = base.copy()
    horiz_bar[20:50, 15:80] = (30, 30, 45, 255)
    _save_png(horiz_bar, v3_src / "01_horiz_bar.png")
    vert_bar = base.copy()
    vert_bar[10:85, 42:54] = (180, 90, 40, 255)
    _save_png(vert_bar, v3_src / "02_vert_bar.png")
    combo = horiz_bar.copy()
    combo[10:85, 42:54] = (180, 90, 40, 255)
    # 1px anti-aliased seam where vertical bar crosses horizontal bar
    combo[20:50, 41] = (105, 60, 42, 255)
    combo[20:50, 54] = (105, 60, 42, 255)
    _save_png(combo, v3_src / "03_cross_overlap.png")
    v3_out = VECTORS_DIR / "occlusion_z_order.packng"
    pack_inputs(
        [v3_src],
        v3_out,
        PackConfig(codec="zstd-filtered", compression_level=6, min_shared_savings=32),
    )
    entries.append(_summarize_vector(v3_out))

    # Vector 4: Multi-scene archive (2 distinct resolutions)
    v4_src = SOURCES_DIR / "multi_scene"
    s0 = _make_base_canvas(64, 64, 3)
    _save_png(s0, v4_src / "sceneA_0.png")
    s0_v1 = s0.copy()
    s0_v1[10:30, 10:30] = (240, 200, 10)
    _save_png(s0_v1, v4_src / "sceneA_1.png")
    s1 = _make_base_canvas(80, 48, 4)
    _save_png(s1, v4_src / "sceneB_0.png")
    s1_v1 = s1.copy()
    s1_v1[20:60, 5:40] = (10, 220, 140, 200)
    _save_png(s1_v1, v4_src / "sceneB_1.png")
    v4_out = VECTORS_DIR / "multi_scene.packng"
    pack_inputs([v4_src], v4_out, PackConfig(codec="zstd-filtered", compression_level=6))
    entries.append(_summarize_vector(v4_out))

    index["vectors"] = entries
    index_path = VECTORS_DIR / "conformance_index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index_path


def _summarize_vector(archive_path: Path) -> dict[str, object]:
    with PackngArchive(archive_path) as arc:
        arc.verify_all()
        scenes_info = []
        for sc in arc.manifest.scenes:
            scenes_info.append(
                {
                    "scene_id": sc.scene_id,
                    "width": sc.canvas.width,
                    "height": sc.canvas.height,
                    "storage_channels": sc.canvas.storage_channels,
                    "variants": [
                        {
                            "relative_path": v.relative_path,
                            "export_mode": v.export_mode,
                            "pixel_sha256": v.pixel_sha256,
                        }
                        for v in sc.variants
                    ],
                }
            )
    return {
        "file": archive_path.name,
        "bytes": archive_path.stat().st_size,
        "scenes": scenes_info,
    }


if __name__ == "__main__":
    out = generate_all_vectors()
    print(f"Generated conformance vectors and index at {out}")
