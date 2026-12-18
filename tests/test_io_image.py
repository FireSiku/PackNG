"""Unit tests for image discovery, metadata preservation, and 16-bit guardrails."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from packng.io_image import (
    compare_images,
    compute_pixel_sha256,
    convert_canvas_to_export_mode,
    deduplicate_metadata,
    discover_images,
    load_image,
    load_image_pixels_only,
    natural_sort_key,
    remap_output_path,
    save_variant_image,
)
from packng.models import UnpackConfig, VariantSpec


def test_natural_sort_orders_numeric_suffixes_correctly() -> None:
    names = ["p10.png", "p2.png", "p1.png", "p11.png", "p0.png"]
    ordered = sorted(names, key=natural_sort_key)
    assert ordered == ["p0.png", "p1.png", "p2.png", "p10.png", "p11.png"]

    # Base filename must sort before suffixed variants (stem compared before extension)
    variants = [
        "blue_square (red_bar).jpg",
        "blue_square Alt.jpg",
        "blue_square.jpg",
    ]
    assert sorted(variants, key=natural_sort_key) == [
        "blue_square.jpg",
        "blue_square (red_bar).jpg",
        "blue_square Alt.jpg",
    ]


def test_discover_images_skips_non_images(combinatorial_dataset: Path) -> None:
    discovered, skipped = discover_images([combinatorial_dataset])
    assert len(discovered) == 12
    assert skipped == 1


def test_rejects_16bit_png_explicitly(outputs_root: Path) -> None:
    path_16 = outputs_root / "test_16bit.png"
    arr16 = np.full((16, 16, 3), 30000, dtype=np.uint16)
    cv2.imwrite(str(path_16), arr16)

    with pytest.raises(ValueError, match="16-bit"):
        discover_images([path_16])


def test_metadata_roundtrip_and_blob_deduplication(outputs_root: Path) -> None:
    src_dir = outputs_root / "io_meta_test"
    src_dir.mkdir(parents=True, exist_ok=True)
    src_path = src_dir / "sample.png"

    pixels = np.full((16, 16, 4), (10, 20, 30, 255), dtype=np.uint8)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add(b"gAMA", (45455).to_bytes(4, "big"))
    pnginfo.add_text("Software", "PackNGUnit")
    pnginfo.add_itxt("Author", "ArtistName")
    fake_icc = b"FAKE_ICC_PROFILE_BYTES_12345"
    Image.fromarray(pixels, mode="RGBA").save(
        src_path,
        format="PNG",
        dpi=(300.0, 300.0),
        icc_profile=fake_icc,
        pnginfo=pnginfo,
    )

    discovered, _ = discover_images([src_path])
    loaded = load_image(discovered[0])
    blob_store: dict[str, bytes] = {}
    ref1 = deduplicate_metadata(loaded.raw_metadata, blob_store)
    ref2 = deduplicate_metadata(loaded.raw_metadata, blob_store)

    assert ref1.icc_blob is not None
    assert ref1.icc_blob == ref2.icc_blob
    assert ref1.gamma is not None and abs(ref1.gamma - 0.45455) < 1e-4
    assert len(blob_store) == 1

    variant = VariantSpec(
        variant_id=0,
        relative_path="sample.png",
        source_format="PNG",
        export_mode=loaded.export_mode,
        mtime_ns=loaded.mtime_ns,
        pixel_sha256=loaded.pixel_sha256,
        layer_ids=(),
        metadata=ref1,
    )
    out_path = src_dir / "restored.png"
    save_variant_image(loaded.pixels, variant, blob_store, out_path, UnpackConfig())

    with Image.open(out_path) as restored:
        assert restored.mode == "RGBA"
        assert restored.info.get("icc_profile") == fake_icc
        assert restored.info.get("gamma") is not None
        assert abs(float(restored.info["gamma"]) - 0.45455) < 1e-4
        assert round(restored.info["dpi"][0]) == 300
        assert restored.text.get("Software") == "PackNGUnit"
        assert restored.text.get("Author") == "ArtistName"
        assert compute_pixel_sha256(np.asarray(restored)) == loaded.pixel_sha256

    # Also verify standalone sRGB chunk round-trip (PNG spec forbids iCCP + sRGB together)
    srgb_src = src_dir / "sample_srgb.png"
    srgb_pi = PngImagePlugin.PngInfo()
    srgb_pi.add(b"sRGB", bytes([0]))
    Image.fromarray(pixels, mode="RGBA").save(srgb_src, format="PNG", pnginfo=srgb_pi)
    srgb_loaded = load_image(discover_images([srgb_src])[0][0])
    srgb_ref = deduplicate_metadata(srgb_loaded.raw_metadata, blob_store)
    assert srgb_ref.srgb == 0
    srgb_var = VariantSpec(
        variant_id=1,
        relative_path="sample_srgb.png",
        source_format="PNG",
        export_mode="RGBA",
        mtime_ns=srgb_loaded.mtime_ns,
        pixel_sha256=srgb_loaded.pixel_sha256,
        layer_ids=(),
        metadata=srgb_ref,
    )
    srgb_out = src_dir / "restored_srgb.png"
    save_variant_image(srgb_loaded.pixels, srgb_var, blob_store, srgb_out, UnpackConfig())
    with Image.open(srgb_out) as restored_srgb:
        assert restored_srgb.info.get("srgb") == 0


def test_convert_canvas_and_remap_output_path() -> None:
    rgb = np.full((8, 8, 3), (12, 34, 56), dtype=np.uint8)
    rgba = convert_canvas_to_export_mode(rgb, "RGBA")
    assert rgba.shape == (8, 8, 4)
    assert bool(np.all(rgba[:, :, 3] == 255))

    gray = convert_canvas_to_export_mode(rgb, "L")
    assert gray.shape == (8, 8)
    assert bool(np.all(gray == 12))

    assert remap_output_path("sub/photo.jpg", "png") == Path("sub/photo.png")
    assert remap_output_path("sub/photo.png", "jpg") == Path("sub/photo.jpg")


def test_compare_images_reports_identical_across_zlib_levels_and_detects_diff(
    outputs_root: Path,
) -> None:
    cmp_dir = outputs_root / "io_compare_test"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(55)
    arr = rng.integers(0, 256, size=(48, 48, 4), dtype=np.uint8)
    p_fast = cmp_dir / "fast_l1.png"
    p_tight = cmp_dir / "tight_l9.png"
    p_diff = cmp_dir / "modified.png"

    Image.fromarray(arr, mode="RGBA").save(p_fast, format="PNG", compress_level=1)
    Image.fromarray(arr, mode="RGBA").save(p_tight, format="PNG", compress_level=9)
    altered = arr.copy()
    altered[0, 0, 0] = np.uint8((int(altered[0, 0, 0]) + 5) % 256)
    Image.fromarray(altered, mode="RGBA").save(p_diff, format="PNG", compress_level=6)

    same = compare_images(p_fast, p_tight)
    assert same.pixels_identical is True
    assert same.differing_pixels == 0
    assert same.max_channel_delta == 0
    assert same.sha256_a == same.sha256_b

    diff = compare_images(p_fast, p_diff)
    assert diff.pixels_identical is False
    assert diff.differing_pixels == 1
    assert diff.max_channel_delta >= 1


def test_load_image_fast_png_and_pixels_only_match_pillow_across_modes(
    outputs_root: Path,
) -> None:
    """Fast OpenCV PNG path and load_image_pixels_only match Pillow bit-for-bit."""
    test_dir = outputs_root / "io_fast_png_test"
    test_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(321)

    rgb_arr = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
    rgba_arr = rng.integers(0, 256, size=(40, 48, 4), dtype=np.uint8)
    p_rgb = test_dir / "rgb_gamma.png"
    p_rgba = test_dir / "rgba_srgb.png"
    p_pal = test_dir / "palette_trns.png"

    pi_gamma = PngImagePlugin.PngInfo()
    pi_gamma.add(b"gAMA", (45455).to_bytes(4, "big"))
    Image.fromarray(rgb_arr, mode="RGB").save(p_rgb, format="PNG", pnginfo=pi_gamma)

    pi_srgb = PngImagePlugin.PngInfo()
    pi_srgb.add(b"sRGB", bytes([0]))
    Image.fromarray(rgba_arr, mode="RGBA").save(p_rgba, format="PNG", pnginfo=pi_srgb)

    pal_im = Image.fromarray(rgb_arr, mode="RGB").convert("P")
    pal_im.save(p_pal, format="PNG", transparency=0)

    discovered, _ = discover_images([p_rgb, p_rgba, p_pal])
    by_name = {d.abs_path.name: d for d in discovered}

    # RGB + gAMA uses fast_png_bgr and matches raw array identically
    l_rgb = load_image(by_name["rgb_gamma.png"])
    assert l_rgb.fast_png_bgr is True
    assert np.array_equal(l_rgb.pixels, rgb_arr)
    px_bgr, is_bgr = load_image_pixels_only(p_rgb, l_rgb.export_mode, fast_png_bgr=True)
    assert is_bgr is True
    assert np.array_equal(cv2.cvtColor(px_bgr, cv2.COLOR_BGR2RGB), rgb_arr)

    # RGBA + sRGB uses fast_png_bgr and matches raw array identically
    l_rgba = load_image(by_name["rgba_srgb.png"])
    assert l_rgba.fast_png_bgr is True
    assert np.array_equal(l_rgba.pixels, rgba_arr)
    px_bgra, is_bgra = load_image_pixels_only(p_rgba, l_rgba.export_mode, fast_png_bgr=True)
    assert is_bgra is True
    assert np.array_equal(cv2.cvtColor(px_bgra, cv2.COLOR_BGRA2RGBA), rgba_arr)

    # Palette PNG with tRNS falls back cleanly to Pillow (fast_png_bgr=False)
    l_pal = load_image(by_name["palette_trns.png"])
    assert l_pal.fast_png_bgr is False
    assert l_pal.export_mode == "RGBA"
    px_pal, is_pal_bgr = load_image_pixels_only(
        p_pal, l_pal.export_mode, fast_png_bgr=l_pal.fast_png_bgr
    )
    assert is_pal_bgr is False
    assert np.array_equal(px_pal, l_pal.pixels)
