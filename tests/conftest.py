"""Shared pytest fixtures writing persistent test artifacts under test_outputs/."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_OUTPUTS_DIR = PROJECT_ROOT / "test_outputs" / "pytest_artifacts"


def _make_textured_canvas(
    height: int, width: int, channels: int, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    canvas = np.zeros((height, width, channels), dtype=np.uint8)
    canvas[:, :, 0] = ((xx * 2 + yy + seed * 37) % 256).astype(np.uint8)
    canvas[:, :, 1] = ((xx + yy * 3 + seed * 19) % 256).astype(np.uint8)
    canvas[:, :, 2] = (((xx * 5) ^ (yy * 3) ^ (seed * 13)) % 256).astype(np.uint8)
    noise = rng.integers(0, 12, size=(height, width, 3), dtype=np.uint8)
    canvas[:, :, :3] = ((canvas[:, :, :3].astype(np.uint16) + noise) % 256).astype(
        np.uint8
    )
    if channels == 4:
        canvas[:, :, 3] = 255
    return canvas


def _write_png_with_meta(
    arr: np.ndarray,
    path: Path,
    text: dict[str, str] | None = None,
    mtime_sec: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "RGBA" if arr.shape[2] == 4 else "RGB"
    pnginfo = PngImagePlugin.PngInfo()
    if text:
        for k, v in text.items():
            pnginfo.add_text(k, v)
    Image.fromarray(arr, mode=mode).save(
        path,
        format="PNG",
        compress_level=4,
        dpi=(144.0, 144.0),
        pnginfo=pnginfo,
    )
    if mtime_sec is not None:
        os.utime(path, (mtime_sec, mtime_sec))


@pytest.fixture(scope="session")
def outputs_root() -> Path:
    """Return persistent root directory for test outputs (ignored in .gitignore)."""
    TEST_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return TEST_OUTPUTS_DIR


@pytest.fixture(scope="session")
def combinatorial_dataset(outputs_root: Path) -> Path:
    """Create 3 Bottom Rectangles x 2 Top Bars x 2 Center Squares = 12 RGBA PNGs."""
    root = outputs_root / "ds_geom_combinatorial"
    base = _make_textured_canvas(120, 100, 4, seed=1)
    bottom_names = ["Plain", "RedRect", "BlueRect"]
    bottom_colors = [None, (180, 40, 60, 255), (40, 90, 200, 255)]
    center_names = ["NoCenter", "RedSquare"]
    top_names = ["NoTop", "NavyBar"]

    ts_base = 1_700_000_000.0
    counter = 0
    for b_idx, (b_name, b_col) in enumerate(zip(bottom_names, bottom_colors)):
        for t_idx, t_name in enumerate(top_names):
            for c_idx, c_name in enumerate(center_names):
                img = base.copy()
                if b_col is not None:
                    img[70:115, 10:90] = b_col
                if t_idx == 1:
                    img[15:32, 20:80] = (25, 25, 35, 255)
                if c_idx == 1:
                    img[42:58, 35:65] = (220, 30, 30, 255)
                rel = Path(b_name) / f"grid_{b_name}_{t_name}_{c_name}.png"
                _write_png_with_meta(
                    img,
                    root / rel,
                    text={"Software": "PackNGTest", "VariantTag": f"{b_idx}-{t_idx}-{c_idx}"},
                    mtime_sec=ts_base + counter * 60.0,
                )
                counter += 1

    # Add a non-image file to verify skipping
    (root / "notes.txt").write_text("sample notes\n", encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def overlapping_seam_dataset(outputs_root: Path) -> Path:
    """Create Horizontal Bar under Vertical Bar crossing with anti-aliased seam."""
    root = outputs_root / "ds_geom_overlapping_seam"
    base = _make_textured_canvas(100, 100, 4, seed=2)
    _write_png_with_meta(base, root / "00_base.png")

    horiz_bar = base.copy()
    horiz_bar[25:55, 10:90] = (30, 30, 50, 255)
    _write_png_with_meta(horiz_bar, root / "01_horiz_bar.png")

    vert_bar = base.copy()
    vert_bar[10:90, 42:58] = (200, 110, 35, 255)
    _write_png_with_meta(vert_bar, root / "02_vert_bar.png")

    combo = horiz_bar.copy()
    combo[10:90, 42:58] = (200, 110, 35, 255)
    # Anti-aliased seam pixels where vertical bar crosses horizontal bar
    combo[25:55, 41] = (115, 70, 42, 255)
    combo[25:55, 58] = (115, 70, 42, 255)
    _write_png_with_meta(combo, root / "03_cross_overlap.png")

    # Fifth variant with plain base plus a small corner square so base is strict majority
    extra = base.copy()
    extra[2:10, 2:10] = (250, 240, 20, 255)
    _write_png_with_meta(extra, root / "04_base_corner_square.png")
    return root


@pytest.fixture(scope="session")
def alpha_edge_dataset(outputs_root: Path) -> Path:
    """Create RGBA PNGs testing alpha=254 and alpha-erasing (255 -> 0)."""
    root = outputs_root / "ds_alpha_edge"
    base = _make_textured_canvas(80, 80, 4, seed=3)
    base[0:10, 0:10, 3] = 254
    _write_png_with_meta(base, root / "v0_base.png")

    erased = base.copy()
    erased[20:60, 20:60] = (0, 0, 0, 0)
    erased[5:15, 5:15, 3] = 120
    _write_png_with_meta(erased, root / "v1_erased.png")

    semi = base.copy()
    semi[30:50, 30:50] = (120, 210, 90, 254)
    _write_png_with_meta(semi, root / "v2_semi254.png")
    return root


@pytest.fixture(scope="session")
def story_sequence_dataset(outputs_root: Path) -> Path:
    """Create 6-frame story with shifting speech bubbles + darkened night frame."""
    root = outputs_root / "ds_story"
    bg = _make_textured_canvas(128, 128, 4, seed=4)
    bubble_boxes = [
        (5, 5, 45, 45),
        (5, 75, 45, 120),
        (75, 5, 120, 45),
        (20, 20, 110, 110),  # large temporary white overlay rectangle
        (75, 75, 120, 120),
    ]
    for idx, (y0, x0, y1, x1) in enumerate(bubble_boxes):
        frame = bg.copy()
        frame[y0:y1, x0:x1] = (255, 255, 255, 255)
        _write_png_with_meta(frame, root / f"page_{idx + 1}.png")

    # Darkened frame with spatially varying blue tint
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) / 128.0
    scale = 0.55 - 0.15 * (xx + yy) * 0.5
    night = bg.copy()
    night[:, :, 0] = np.clip(bg[:, :, 0] * scale, 0, 255).astype(np.uint8)
    night[:, :, 1] = np.clip(bg[:, :, 1] * (scale * 1.03), 0, 255).astype(np.uint8)
    night[:, :, 2] = np.clip(bg[:, :, 2] * (scale * 1.45), 0, 255).astype(np.uint8)
    _write_png_with_meta(night, root / "page_6_night.png")
    return root


@pytest.fixture(scope="session")
def multi_scene_dataset(outputs_root: Path) -> Path:
    """Create folder with 2 unrelated same-resolution scenes + 1 different-res scene."""
    root = outputs_root / "ds_multi_scene"
    # Scene A: 128x128 textured scene (2 variants)
    sa0 = _make_textured_canvas(128, 128, 3, seed=10)
    sa1 = sa0.copy()
    sa1[10:40, 10:40] = (250, 20, 20)
    _write_png_with_meta(sa0, root / "sceneA_0.png")
    _write_png_with_meta(sa1, root / "sceneA_1.png")

    # Scene B: SAME 128x128 resolution, completely unrelated art on white margin
    sb0 = np.full((128, 128, 3), 255, dtype=np.uint8)
    sb0[20:108, 20:108] = _make_textured_canvas(88, 88, 3, seed=99)
    sb1 = sb0.copy()
    sb1[50:70, 50:70] = (10, 240, 80)
    _write_png_with_meta(sb0, root / "sceneB_0.png")
    _write_png_with_meta(sb1, root / "sceneB_1.png")

    # Scene C: Different resolution 96x64
    sc0 = _make_textured_canvas(64, 96, 4, seed=20)
    _write_png_with_meta(sc0, root / "sceneC_0.png")
    return root


@pytest.fixture(scope="session")
def incomplete_unlabeled_dataset(outputs_root: Path) -> Path:
    """Create incomplete unlabeled 3x2x2 set (2 combos omitted) to test snapping."""
    root = outputs_root / "ds_incomplete_unlabeled_v2"
    base = _make_textured_canvas(100, 100, 3, seed=7)
    # 3 outfits x 2 accessories x 2 hats = 12 theoretical combos; omit (Outfit 2, Acc 1, *)
    combos = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
        (2, 0, 0),
        (2, 0, 1),
    ]
    out_cols = [None, (210, 50, 50), (50, 70, 210)]
    for idx, (o_idx, a_idx, h_idx) in enumerate(combos, start=1):
        img = base.copy()
        if out_cols[o_idx] is not None:
            img[55:95, 10:90] = out_cols[o_idx]
        if a_idx == 1:
            img[25:45, 30:70] = (40, 220, 190)
        if h_idx == 1:
            img[2:18, 20:80] = (230, 190, 40)
        _write_png_with_meta(img, root / f"img ({idx}).png")
    return root
