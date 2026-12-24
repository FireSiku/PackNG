"""Unit tests for ZSTF and PNG lossless layer payload codecs."""

from __future__ import annotations

import numpy as np
import pytest

from packng.codecs import (
    PRED_NONE,
    PRED_SUB,
    PRED_UP,
    ZstfEncodeOptions,
    compact_pixels_to_rgba_layer,
    decode_jxl_layer,
    decode_png_layer,
    decode_zstf,
    decode_zstf_compact,
    encode_jxl_layer,
    encode_png_layer,
    encode_zstf,
    resolved_jxl_effort,
)


@pytest.mark.parametrize("shape", [(1, 1, 3), (7, 13, 4), (64, 97, 3), (129, 131, 4)])
@pytest.mark.parametrize("predictor", [PRED_NONE, PRED_SUB, PRED_UP])
@pytest.mark.parametrize("use_rct", [True, False])
def test_zstf_roundtrip_without_mask(
    shape: tuple[int, int, int], predictor: int, use_rct: bool
) -> None:
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
    opts = ZstfEncodeOptions(level=3, predictor=predictor, use_rct=use_rct)

    blob = encode_zstf(pixels, mask=None, options=opts)
    decoded, mask = decode_zstf(blob)

    assert mask is None
    assert np.array_equal(decoded, pixels)


@pytest.mark.parametrize("shape", [(1, 1, 3), (9, 15, 4), (73, 65, 3), (64, 64, 4)])
def test_zstf_roundtrip_with_mask_preserves_masked_pixels_including_alpha_zero(
    shape: tuple[int, int, int],
) -> None:
    rng = np.random.default_rng(123)
    pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
    mask = rng.random(shape[:2]) > 0.4
    mask[0, 0] = True
    if shape[2] == 4:
        pixels[0, 0] = (10, 20, 30, 0)

    blob = encode_zstf(pixels, mask=mask, options=ZstfEncodeOptions(level=3))
    decoded, decoded_mask = decode_zstf(blob)

    assert decoded_mask is not None
    assert np.array_equal(decoded_mask, mask)
    assert np.array_equal(decoded[mask], pixels[mask])


def test_zstf_rejects_corrupted_headers_and_streams() -> None:
    with pytest.raises(ValueError, match="shorter"):
        decode_zstf(b"short")

    with pytest.raises(ValueError, match="magic"):
        decode_zstf(b"NOPE" + b"\x00" * 20)

    valid = encode_zstf(np.zeros((8, 8, 3), dtype=np.uint8))
    corrupted = valid[:16] + b"\xff\xff\xff\xff"
    with pytest.raises(ValueError, match="Corrupt"):
        decode_zstf(corrupted)


def test_png_layer_alpha_key_fast_path_for_opaque_rgba() -> None:
    pixels = np.full((32, 32, 4), (100, 150, 200, 255), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:20, 6:25] = True

    img_bytes, mask_bytes, mode = encode_png_layer(pixels, mask=mask, compress_level=4)
    decoded, decoded_mask = decode_png_layer(img_bytes, mask_bytes, mode)

    assert mode == "alpha_key"
    assert mask_bytes is None
    assert decoded_mask is not None
    assert np.array_equal(decoded_mask, mask)
    assert np.array_equal(decoded[mask], pixels[mask])


def test_png_layer_masked_copy_preserves_alpha_254_and_erasing() -> None:
    pixels = np.full((24, 24, 4), (40, 80, 120, 254), dtype=np.uint8)
    pixels[10:15, 10:15] = (0, 0, 0, 0)
    mask = np.zeros((24, 24), dtype=bool)
    mask[8:18, 8:18] = True

    img_bytes, mask_bytes, mode = encode_png_layer(pixels, mask=mask, compress_level=4)
    decoded, decoded_mask = decode_png_layer(img_bytes, mask_bytes, mode)

    assert mode == "masked_copy"
    assert mask_bytes is not None
    assert decoded_mask is not None
    assert np.array_equal(decoded_mask, mask)
    assert np.array_equal(decoded[mask], pixels[mask])


def test_png_layer_masked_copy_for_rgb_channel_data() -> None:
    pixels = np.zeros((20, 20, 3), dtype=np.uint8)
    pixels[5:10, 5:10] = (0, 0, 0)  # Pure black active pixels
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:10, 5:10] = True

    img_bytes, mask_bytes, mode = encode_png_layer(pixels, mask=mask, compress_level=4)
    decoded, decoded_mask = decode_png_layer(img_bytes, mask_bytes, mode)

    assert mode == "masked_copy"
    assert mask_bytes is not None
    assert decoded_mask is not None
    assert np.array_equal(decoded_mask, mask)
    assert np.array_equal(decoded[mask], pixels[mask])


def test_decode_zstf_compact_sparse_and_dense_match_exact_rgba_pixels() -> None:
    rng = np.random.default_rng(7)
    # Sparse RGBA patch (5% active) with alpha=0, alpha=254, and alpha=255
    pixels = rng.integers(0, 256, size=(60, 80, 4), dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=bool)
    mask[10:18, 20:50] = True  # 240 / 4800 = 5% density -> sparse representation
    pixels[12:15, 25:35, 3] = 254
    pixels[15:17, 25:35, 3] = 0

    payload = encode_zstf(pixels, mask=mask, options=ZstfEncodeOptions(level=3))
    compact = decode_zstf_compact(
        payload, bbox_x=10, bbox_y=5, canvas_width=120, canvas_height=100
    )
    assert compact.flat_indices is not None
    assert compact.sparse_rgba_u32 is not None
    assert compact.rgba_pixels is None
    assert compact.nbytes < 60 * 80 * 5

    # Scatter onto a blank 100x120 RGBA canvas and verify exact pixel match
    canvas = np.zeros((100, 120, 4), dtype=np.uint8)
    canvas.view(np.uint32).ravel()[compact.flat_indices] = compact.sparse_rgba_u32
    expected = np.zeros((100, 120, 4), dtype=np.uint8)
    expected[5:65, 10:90][mask] = pixels[mask]
    assert np.array_equal(canvas, expected)

    # Dense RGB patch (>65% active) stays dense RGBA with alpha=255
    rgb = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    dense_mask = np.ones((30, 40), dtype=bool)
    dense_payload = encode_zstf(rgb, mask=dense_mask, options=ZstfEncodeOptions(level=3))
    dense_compact = decode_zstf_compact(
        dense_payload, bbox_x=0, bbox_y=0, canvas_width=40, canvas_height=30
    )
    assert dense_compact.rgba_pixels is not None
    assert dense_compact.flat_indices is None
    assert np.array_equal(dense_compact.rgba_pixels[:, :, :3], rgb)
    assert bool(np.all(dense_compact.rgba_pixels[:, :, 3] == 255))

    # compact_pixels_to_rgba_layer matches on sparse RGB PNG-decoded arrays too
    sparse_rgb_mask = np.zeros((30, 40), dtype=bool)
    sparse_rgb_mask[2:6, 4:10] = True
    png_compact = compact_pixels_to_rgba_layer(
        rgb, sparse_rgb_mask, bbox_x=3, bbox_y=2, canvas_dims=(60, 50)
    )
    assert png_compact.flat_indices is not None
    assert png_compact.sparse_rgba_u32 is not None
    assert len(png_compact.flat_indices) == 24


@pytest.mark.parametrize("predictor", [PRED_NONE, PRED_SUB, PRED_UP])
@pytest.mark.parametrize("use_rct", [True, False])
def test_decode_zstf_compact_sparse_row_skip_and_empty_mask_bit_exact(
    predictor: int, use_rct: bool
) -> None:
    rng = np.random.default_rng(99)
    pixels = rng.integers(0, 256, size=(48, 70, 4), dtype=np.uint8)
    # Sparse active pixels on only 3 non-contiguous rows and left half of width
    mask = np.zeros((48, 70), dtype=bool)
    mask[3, 5:18] = True
    mask[22, 0:9] = True
    mask[44, 10:25] = True

    opts = ZstfEncodeOptions(level=3, predictor=predictor, use_rct=use_rct)
    payload = encode_zstf(pixels, mask=mask, options=opts)
    compact = decode_zstf_compact(
        payload, bbox_x=7, bbox_y=11, canvas_width=100, canvas_height=80
    )
    assert compact.flat_indices is not None and compact.sparse_rgba_u32 is not None
    canvas = np.zeros((80, 100, 4), dtype=np.uint8)
    canvas.view(np.uint32).ravel()[compact.flat_indices] = compact.sparse_rgba_u32
    expected = np.zeros((80, 100, 4), dtype=np.uint8)
    expected[11:59, 7:77][mask] = pixels[mask]
    assert np.array_equal(canvas, expected)

    # Empty mask decodes cleanly to zero-element sparse entry
    empty_mask = np.zeros((16, 20), dtype=bool)
    empty_payload = encode_zstf(pixels[:16, :20], mask=empty_mask, options=opts)
    empty_compact = decode_zstf_compact(
        empty_payload, bbox_x=0, bbox_y=0, canvas_width=100, canvas_height=80
    )
    assert empty_compact.flat_indices is not None
    assert len(empty_compact.flat_indices) == 0
    assert empty_compact.nbytes == 0


def test_jxl_layer_roundtrip_opaque_alpha_key_and_masked_copy() -> None:
    """Lossless JXL roundtrips RGB/RGBA opaque, alpha_key, and masked_copy bit-exactly."""
    assert resolved_jxl_effort(12) == 7
    assert resolved_jxl_effort(9) == 9
    assert resolved_jxl_effort(0) == 1

    rng = np.random.default_rng(314)
    # 1. Opaque RGBA including non-zero RGB under alpha == 0
    rgba = rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8)
    rgba[0:8, 0:8, 3] = 0
    rgba[0:8, 0:8, :3] = (123, 45, 67)
    payload, mask_bytes, mode = encode_jxl_layer(rgba, mask=None, effort=5)
    decoded, decoded_mask = decode_jxl_layer(payload, mask_bytes, mode)
    assert mode == "opaque"
    assert mask_bytes is None
    assert decoded_mask is None
    assert np.array_equal(decoded, rgba)

    # 2. RGBA with all-opaque active mask -> single-file alpha_key
    rgba_opaque = rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8)
    rgba_opaque[:, :, 3] = 255
    mask = np.zeros((48, 64), dtype=bool)
    mask[10:30, 12:50] = True
    payload_ak, mask_ak, mode_ak = encode_jxl_layer(rgba_opaque, mask=mask, effort=5)
    dec_ak, dec_mask_ak = decode_jxl_layer(payload_ak, mask_ak, mode_ak)
    assert mode_ak == "alpha_key"
    assert mask_ak is None
    assert dec_mask_ak is not None
    assert np.array_equal(dec_mask_ak, mask)
    assert np.array_equal(dec_ak[mask], rgba_opaque[mask])

    # 3. RGB with mask (including pure black active pixels) -> masked_copy + 1-bit JXL mask
    rgb = rng.integers(0, 256, size=(40, 52, 3), dtype=np.uint8)
    rgb[5:12, 8:20] = (0, 0, 0)
    rgb_mask = np.zeros((40, 52), dtype=bool)
    rgb_mask[5:18, 8:28] = True
    payload_mc, mask_mc, mode_mc = encode_jxl_layer(rgb, mask=rgb_mask, effort=5)
    dec_mc, dec_mask_mc = decode_jxl_layer(payload_mc, mask_mc, mode_mc)
    assert mode_mc == "masked_copy"
    assert mask_mc is not None
    assert dec_mask_mc is not None
    assert np.array_equal(dec_mask_mc, rgb_mask)
    assert np.array_equal(dec_mc[rgb_mask], rgb[rgb_mask])

    # 4. Semi-transparent RGBA with alpha-decreasing active pixels -> masked_copy
    rgba_semi = rng.integers(0, 256, size=(32, 32, 4), dtype=np.uint8)
    rgba_semi[4:12, 4:12, 3] = 0
    semi_mask = np.zeros((32, 32), dtype=bool)
    semi_mask[4:16, 4:16] = True
    payload_sm, mask_sm, mode_sm = encode_jxl_layer(rgba_semi, mask=semi_mask, effort=5)
    dec_sm, dec_mask_sm = decode_jxl_layer(payload_sm, mask_sm, mode_sm)
    assert mode_sm == "masked_copy"
    assert mask_sm is not None
    assert dec_mask_sm is not None
    assert np.array_equal(dec_mask_sm, semi_mask)
    assert np.array_equal(dec_sm[semi_mask], rgba_semi[semi_mask])


def test_zstf_forward_fill_masked_predictors_roundtrip_and_compress_swiss_cheese() -> None:
    """Forward-fill masked PRED_SUB/PRED_UP stays bit-exact and eliminates gap spikes."""
    rng = np.random.default_rng(2026)
    height, width = 128, 128
    # Smooth bright RGB gradient where zeroing gaps would inject massive +/-200 deltas
    grad_x = np.linspace(140, 230, width, dtype=np.uint8)
    grad_y = np.linspace(120, 210, height, dtype=np.uint8)
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:, :, 0] = grad_x[None, :]
    pixels[:, :, 1] = grad_y[:, None]
    pixels[:, :, 2] = 180

    # Swiss-cheese 55% active mask with leading inactive columns/rows
    mask = rng.random((height, width)) < 0.55
    mask[:, :4] = False
    mask[:3, :] = False

    blob_sub = encode_zstf(
        pixels, mask=mask, options=ZstfEncodeOptions(level=6, predictor=PRED_SUB)
    )
    blob_up = encode_zstf(
        pixels, mask=mask, options=ZstfEncodeOptions(level=6, predictor=PRED_UP)
    )
    blob_none = encode_zstf(
        pixels, mask=mask, options=ZstfEncodeOptions(level=6, predictor=PRED_NONE)
    )

    for blob in (blob_sub, blob_up, blob_none):
        dec_px, dec_mask = decode_zstf(blob)
        assert dec_mask is not None
        assert np.array_equal(dec_mask, mask)
        assert np.array_equal(dec_px[mask], pixels[mask])

        compact = decode_zstf_compact(
            blob, bbox_x=0, bbox_y=0, canvas_width=width, canvas_height=height
        )
        canvas = np.zeros((height, width, 4), dtype=np.uint8)
        if compact.flat_indices is not None and compact.sparse_rgba_u32 is not None:
            canvas.view(np.uint32).ravel()[compact.flat_indices] = (
                compact.sparse_rgba_u32
            )
        else:
            assert compact.rgba_pixels is not None and compact.mask is not None
            canvas[compact.mask] = compact.rgba_pixels[compact.mask]
        assert np.array_equal(canvas[:, :, :3][mask], pixels[mask])

    # Leading inactive pixels before first active pixel remain 0; gaps carry forward
    dec_sub, _ = decode_zstf(blob_sub)
    assert bool(np.all(dec_sub[:, :4] == 0))
    dec_up, _ = decode_zstf(blob_up)
    assert bool(np.all(dec_up[:3, :] == 0))

    # Forward-fill predictors shrink Swiss-cheese gradient substantially vs zero-fill PRED_NONE
    assert len(blob_sub) < len(blob_none) * 0.75
    assert len(blob_up) < len(blob_none) * 0.75


def test_jxl_jpeg_transcode_reconstructs_exact_jpeg_bytes_and_pixels() -> None:
    """Lossless jxl-jpeg preserves original JPEG bytes, exact RGB pixels, and handles errors."""
    import io

    from PIL import Image

    from packng.codecs import (
        decode_jxl_jpeg_bytes,
        decode_jxl_jpeg_layer,
        decode_layer_compact,
        encode_jxl_jpeg,
        try_encode_jxl_jpeg,
    )
    from packng.models import BBox, LayerSpec

    rng = np.random.default_rng(13579)
    arr = rng.integers(30, 225, size=(128, 160, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    raw_jpg = buf.getvalue()

    jxl_bytes = encode_jxl_jpeg(raw_jpg)
    assert len(jxl_bytes) < len(raw_jpg)
    assert try_encode_jxl_jpeg(raw_jpg) == jxl_bytes
    assert decode_jxl_jpeg_bytes(jxl_bytes) == raw_jpg
    assert try_encode_jxl_jpeg(b"not-a-valid-jpeg") is None

    expected_rgb = np.asarray(Image.open(io.BytesIO(raw_jpg)).convert("RGB"))
    dec_rgb, dec_mask = decode_jxl_jpeg_layer(jxl_bytes, mode="opaque")
    assert dec_mask is None
    assert np.array_equal(dec_rgb, expected_rgb)

    spec = LayerSpec(
        layer_id="S000_base",
        layer_type="copy",
        role="base",
        codec="jxl-jpeg",
        mode="opaque",
        path="layers/S000_base.jxl",
        mask_path=None,
        bbox=BBox(0, 0, 160, 128),
        z_order=-1,
        pixel_count=160 * 128,
        compressed_bytes=len(jxl_bytes),
        support_variants=(0,),
    )
    compact = decode_layer_compact(spec, jxl_bytes, None, (160, 128))
    assert compact.rgba_pixels is not None
    assert np.array_equal(compact.rgba_pixels[:, :, :3], expected_rgb)

    with pytest.raises(ValueError, match="opaque"):
        decode_jxl_jpeg_layer(jxl_bytes, mode="masked_copy")


def test_jxl_gated_horizontal_forward_fill_fragmented_vs_solid_masks() -> None:
    """JXL applies horizontal forward-fill only on fragmented masks and stays bit-exact."""
    rng = np.random.default_rng(2027)
    height, width = 128, 128
    grad_x = np.linspace(130, 235, width, dtype=np.uint8)
    grad_y = np.linspace(110, 215, height, dtype=np.uint8)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = grad_x[None, :]
    rgb[:, :, 1] = grad_y[:, None]
    rgb[:, :, 2] = 175

    # 1. Fragmented Swiss-cheese RGB mask -> triggers horizontal forward-fill
    frag_mask = rng.random((height, width)) < 0.55
    frag_mask[:, :4] = False
    frag_payload, frag_mask_bytes, frag_mode = encode_jxl_layer(
        rgb, mask=frag_mask, effort=5
    )
    dec_frag, dec_frag_mask = decode_jxl_layer(
        frag_payload, frag_mask_bytes, frag_mode
    )
    assert frag_mode == "masked_copy"
    assert dec_frag_mask is not None
    assert np.array_equal(dec_frag_mask, frag_mask)
    assert np.array_equal(dec_frag[frag_mask], rgb[frag_mask])
    assert bool(np.all(dec_frag[:, :4] == 0))
    assert bool(np.any(dec_frag[~frag_mask] != 0))

    # 2. Fragmented opaque RGBA mask -> alpha_key keeps alpha=0 on inactive pixels
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = 255
    ak_payload, ak_mask_bytes, ak_mode = encode_jxl_layer(
        rgba, mask=frag_mask, effort=5
    )
    dec_ak, dec_ak_mask = decode_jxl_layer(ak_payload, ak_mask_bytes, ak_mode)
    assert ak_mode == "alpha_key"
    assert ak_mask_bytes is None
    assert dec_ak_mask is not None
    assert np.array_equal(dec_ak_mask, frag_mask)
    assert np.array_equal(dec_ak[frag_mask], rgba[frag_mask])
    assert bool(np.all(dec_ak[~frag_mask, 3] == 0))
    assert bool(np.any(dec_ak[~frag_mask, :3] != 0))

    # 3. Clean solid rectangle mask (low fragmentation) -> stays zero-filled
    solid_mask = np.zeros((height, width), dtype=bool)
    solid_mask[24:104, 24:104] = True
    solid_payload, solid_mask_bytes, solid_mode = encode_jxl_layer(
        rgb, mask=solid_mask, effort=5
    )
    dec_solid, dec_solid_mask = decode_jxl_layer(
        solid_payload, solid_mask_bytes, solid_mode
    )
    assert solid_mode == "masked_copy"
    assert dec_solid_mask is not None
    assert np.array_equal(dec_solid_mask, solid_mask)
    assert np.array_equal(dec_solid[solid_mask], rgb[solid_mask])
    assert bool(np.all(dec_solid[~solid_mask] == 0))
