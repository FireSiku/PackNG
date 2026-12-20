"""Unit and integration tests for duplicate image curation during packing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from packng.analyzer import curate_and_partition_scenes
from packng.archive import PackngArchive, pack_inputs
from packng.cli import main as cli_main
from packng.io_image import discover_images
from packng.models import PackConfig


def _make_textured_art(width: int, height: int, seed: int = 11) -> np.ndarray:
    """Create a realistic smooth-gradient + crisp-shapes art canvas."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((yy * 200) // max(1, height) + 30).astype(np.uint8)
    g = ((xx * 180) // max(1, width) + 40).astype(np.uint8)
    b = (((xx + yy) * 140) // max(1, width + height) + 60).astype(np.uint8)
    canvas = np.stack((r, g, b), axis=2)

    # Add deterministic crisp geometric shapes resembling character lineart/blocks
    for _ in range(18):
        y0 = int(rng.integers(20, height - 60))
        x0 = int(rng.integers(20, width - 60))
        bh = int(rng.integers(24, 90))
        bw = int(rng.integers(24, 90))
        color = rng.integers(20, 240, size=3, dtype=np.uint8)
        canvas[y0 : min(height, y0 + bh), x0 : min(width, x0 + bw)] = color
    return canvas


def test_curate_exact_duplicates_keeps_cleanest_lossless_copy(
    outputs_root: Path,
) -> None:
    src = outputs_root / "curate_exact_src"
    src.mkdir(parents=True, exist_ok=True)
    base = _make_textured_art(256, 256, seed=1)
    alt = base.copy()
    alt[80:140, 80:140] = (220, 40, 60)

    # Save exact duplicate PNGs (including RGB vs opaque RGBA) + a distinct variant
    Image.fromarray(base, mode="RGB").save(src / "art_01.png")
    Image.fromarray(base, mode="RGB").save(src / "art_01_copy_extra.png")
    rgba_opaque = np.concatenate(
        (base, np.full((256, 256, 1), 255, dtype=np.uint8)), axis=2
    )
    Image.fromarray(rgba_opaque, mode="RGBA").save(src / "art_01_rgba_copy.png")
    Image.fromarray(alt, mode="RGB").save(src / "art_02.png")

    discovered, _ = discover_images([src])
    pairs, curated = curate_and_partition_scenes(discovered, PackConfig())

    assert len(pairs) == 1
    kept_names = [img.relative_path for img in pairs[0][0].images]
    assert kept_names == ["art_01.png", "art_02.png"]
    assert len(curated) == 2
    assert all(dup.reason == "exact" for dup in curated)
    assert all(dup.kept_path == "art_01.png" for dup in curated)

    # Disabling dedupe_exact preserves all 4 files
    pairs_off, curated_off = curate_and_partition_scenes(
        discovered,
        PackConfig(dedupe_exact=False, dedupe_lower_res=False, dedupe_lossy_reencodes=False),
    )
    assert len(pairs_off[0][0].images) == 4
    assert curated_off == ()


def test_curate_lower_res_drops_downscales_but_preserves_unique_variants_and_alpha(
    outputs_root: Path,
) -> None:
    src = outputs_root / "curate_lower_res_src"
    src.mkdir(parents=True, exist_ok=True)
    hd_a = _make_textured_art(640, 896, seed=21)
    hd_b = hd_a.copy()
    hd_b[200:340, 220:420] = (230, 50, 80)

    Image.fromarray(hd_a, mode="RGB").save(src / "art_HD_1.png")
    Image.fromarray(hd_b, mode="RGB").save(src / "art_HD_2.png")

    # Quarter-res Lanczos PNG downscale of hd_a + Q85 JPEG downscale of hd_b
    lo_a = Image.fromarray(hd_a, mode="RGB").resize(
        (160, 224), Image.Resampling.LANCZOS
    )
    lo_a.save(src / "art_1.png")
    lo_b = Image.fromarray(hd_b, mode="RGB").resize(
        (160, 224), Image.Resampling.LANCZOS
    )
    lo_b.save(src / "art_2_web.jpg", format="JPEG", quality=85)

    # Unique low-res-only variant with a small localized 24x24 edit -> MUST BE KEPT!
    lo_unique_arr = np.asarray(lo_a, dtype=np.uint8).copy()
    lo_unique_arr[90:114, 70:94] = (250, 250, 20)
    Image.fromarray(lo_unique_arr, mode="RGB").save(src / "art_3_lowres_only.png")

    # Cropped lower-res image (different aspect ratio) -> MUST BE KEPT!
    Image.fromarray(hd_a[:400, :400], mode="RGB").resize(
        (200, 200), Image.Resampling.LANCZOS
    ).save(src / "art_crop_square.png")

    # Transparent lower-res copy of hd_a (alpha erased in a corner) -> MUST BE KEPT!
    lo_alpha = np.concatenate(
        (np.asarray(lo_a, dtype=np.uint8), np.full((224, 160, 1), 255, dtype=np.uint8)),
        axis=2,
    )
    lo_alpha[10:60, 10:60, 3] = 0
    Image.fromarray(lo_alpha, mode="RGBA").save(src / "art_1_transparent.png")

    discovered, _ = discover_images([src])
    pairs, curated = curate_and_partition_scenes(discovered, PackConfig())

    curated_map = {d.skipped_path: d for d in curated}
    assert set(curated_map.keys()) == {"art_1.png", "art_2_web.jpg"}
    assert curated_map["art_1.png"].reason == "lower_res"
    assert curated_map["art_1.png"].kept_path == "art_HD_1.png"
    assert curated_map["art_2_web.jpg"].reason == "lower_res"
    assert curated_map["art_2_web.jpg"].kept_path == "art_HD_2.png"

    kept_all = {img.relative_path for sc, _ in pairs for img in sc.images}
    assert kept_all == {
        "art_HD_1.png",
        "art_HD_2.png",
        "art_3_lowres_only.png",
        "art_crop_square.png",
        "art_1_transparent.png",
    }


def test_curate_same_res_lossy_reencodes_prefers_lossless_and_high_bitrate(
    outputs_root: Path,
) -> None:
    src = outputs_root / "curate_lossy_src"
    src.mkdir(parents=True, exist_ok=True)
    art1 = _make_textured_art(320, 320, seed=31)
    # Subtle localized variant (24x24 edit) saved as both PNG and JPG -> MUST NOT merge!
    art2 = art1.copy()
    art2[120:144, 140:164] = (240, 30, 30)

    # Case 1: Lossless PNG + Q80 JPEG re-encode -> keep PNG, curate JPG
    Image.fromarray(art1, mode="RGB").save(src / "v1_master.png")
    Image.fromarray(art1, mode="RGB").save(src / "v1_twitter.jpg", format="JPEG", quality=80)

    # Case 2: Two JPEGs of art2 at Q95 vs Q65 -> keep larger Q95, curate Q65
    Image.fromarray(art2, mode="RGB").save(src / "v2_hq.jpg", format="JPEG", quality=95)
    Image.fromarray(art2, mode="RGB").save(src / "v2_lq.jpg", format="JPEG", quality=65)

    # Case 3: Two lossless PNGs with a tiny subtle difference -> NEVER curated as lossy
    art1_subtle = art1.copy()
    art1_subtle[20:40, 20:40] = np.clip(art1_subtle[20:40, 20:40].astype(np.int16) + 5, 0, 255).astype(
        np.uint8
    )
    Image.fromarray(art1_subtle, mode="RGB").save(src / "v1_subtle_png.png")

    discovered, _ = discover_images([src])
    pairs, curated = curate_and_partition_scenes(discovered, PackConfig())

    curated_map = {d.skipped_path: d for d in curated}
    assert set(curated_map.keys()) == {"v1_twitter.jpg", "v2_lq.jpg"}
    assert curated_map["v1_twitter.jpg"].reason == "lossy_reencode"
    assert curated_map["v1_twitter.jpg"].kept_path == "v1_master.png"
    assert curated_map["v2_lq.jpg"].reason == "lossy_reencode"
    assert curated_map["v2_lq.jpg"].kept_path == "v2_hq.jpg"

    kept_all = {img.relative_path for sc, _ in pairs for img in sc.images}
    assert kept_all == {"v1_master.png", "v1_subtle_png.png", "v2_hq.jpg"}


def test_pack_inputs_and_cli_curate_and_respect_no_dedupe_flag(
    outputs_root: Path,
) -> None:
    src = outputs_root / "curate_e2e_src"
    src.mkdir(parents=True, exist_ok=True)
    hd1 = _make_textured_art(384, 512, seed=41)
    hd2 = hd1.copy()
    hd2[100:220, 120:260] = (30, 210, 220)

    Image.fromarray(hd1, mode="RGB").save(src / "pic_HD_1.png")
    Image.fromarray(hd1, mode="RGB").save(src / "pic_HD_1_dup.png")
    Image.fromarray(hd2, mode="RGB").save(src / "pic_HD_2.png")
    Image.fromarray(hd2, mode="RGB").save(src / "pic_HD_2_reenc.jpg", format="JPEG", quality=85)
    Image.fromarray(hd1, mode="RGB").resize((192, 256), Image.Resampling.LANCZOS).save(
        src / "pic_small_1.png"
    )

    arc_curated = outputs_root / "curate_e2e_default.packng"
    stats = pack_inputs([src], arc_curated, PackConfig(compression_level=3))
    assert stats.scene_count == 1
    assert stats.variant_count == 2
    assert stats.curated_count == 3
    reasons = {d.skipped_path: d.reason for d in stats.curated_duplicates}
    assert reasons == {
        "pic_HD_1_dup.png": "exact",
        "pic_HD_2_reenc.jpg": "lossy_reencode",
        "pic_small_1.png": "lower_res",
    }
    with PackngArchive(arc_curated) as arc:
        assert arc.verify_all() == 2

    # CLI --no-dedupe packs all 5 original files across 2 resolution scenes
    arc_raw = outputs_root / "curate_e2e_raw.packng"
    rc = cli_main(["pack", str(src), "-o", str(arc_raw), "--level", "3", "--no-dedupe"])
    assert rc == 0
    with PackngArchive(arc_raw) as arc:
        assert len(arc.manifest.scenes) == 2
        assert arc.manifest.total_variants == 5
        assert arc.verify_all() == 5


def test_byte_lru_eviction_replacement_and_bounded_dedupe_curation(
    outputs_root: Path,
) -> None:
    """ByteLRU enforces byte budgets strictly and dedupe succeeds under tight budget."""
    from packng.cache import ByteLRU

    lru: ByteLRU[str, bytes] = ByteLRU(max_bytes=120)
    lru.put("a", b"x" * 60, 60)
    lru.put("b", b"y" * 50, 50)
    assert lru.current_bytes == 110
    assert lru.get("a") == b"x" * 60  # Promote "a" to MRU
    lru.put("c", b"z" * 55, 55)  # Must evict "b", keep "a" (60 + 55 = 115 <= 120)
    assert "b" not in lru
    assert "a" in lru and "c" in lru
    assert lru.current_bytes == 115

    # Replacing an existing key updates byte tracking accurately
    lru.put("c", b"w" * 20, 20)
    assert lru.current_bytes == 80
    assert lru.pop("c") == b"w" * 20
    assert lru.pop("missing") is None
    lru.clear()
    assert len(lru) == 0 and lru.current_bytes == 0

    # Verify lossy dedupe produces identical results with a tiny 1 MiB RAM budget
    src = outputs_root / "curate_tiny_cache_src"
    src.mkdir(parents=True, exist_ok=True)
    art = _make_textured_art(256, 256, seed=91)
    Image.fromarray(art, mode="RGB").save(src / "master.png")
    Image.fromarray(art, mode="RGB").save(src / "copy_q75.jpg", format="JPEG", quality=75)
    Image.fromarray(art, mode="RGB").save(src / "copy_q90.jpg", format="JPEG", quality=90)
    discovered, _ = discover_images([src])
    _, curated = curate_and_partition_scenes(
        discovered, PackConfig(ram_budget_bytes=2 * 1024 * 1024)
    )
    assert {d.skipped_path for d in curated} == {"copy_q75.jpg", "copy_q90.jpg"}
