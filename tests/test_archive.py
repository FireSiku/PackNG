"""End-to-end tests for packing, verification, unpacking, manifest edits, batch, and ORA."""

from __future__ import annotations

import ctypes
import io
import os
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from packng import archive as archive_mod
from packng.analyzer import (
    FactorizedScene,
    RawLayerPatch,
    ScannedVariantInfo,
    SceneInput,
)
from packng.archive import (
    _STREAM_ZIP_SCENE_WINDOW,
    PackngArchive,
    _build_thumbnail_bytes,
    _EncodedLayerResult,
    _EncodedSceneBundle,
    _StreamingArchiveWriter,
    encode_preview_thumbnail,
    export_ora,
    pack_batch,
    pack_inputs,
    resolve_split_package_names,
    unpack_archive,
    update_archive_thumbnail,
    update_manifest,
    verify_archive,
)
from packng.io_image import (
    DiscoveredImage,
    RawMetadata,
    compute_pixel_sha256,
    discover_images,
    load_image,
)
from packng.models import (
    BBox,
    CanvasSpec,
    ControlGroup,
    LayerSpec,
    PackConfig,
    PackProgress,
    ProgressMonitor,
    TraitOption,
    UnpackConfig,
)


@pytest.mark.parametrize("codec", ["zstd-filtered", "png"])
def test_pack_verify_unpack_combinatorial_preserves_pixels_tree_meta_and_mtime(
    combinatorial_dataset: Path, outputs_root: Path, codec: str
) -> None:
    archive_path = outputs_root / f"combinatorial_{codec}.packng"
    unpack_dir = outputs_root / f"unpacked_combinatorial_{codec}"

    cfg = PackConfig(
        codec=codec,  # type: ignore[arg-type]
        compression_level=6,
        min_shared_savings=64,
    )
    stats = pack_inputs([combinatorial_dataset], archive_path, config=cfg)

    assert stats.scene_count == 1
    assert stats.variant_count == 12
    assert stats.skipped_non_images == 1
    assert verify_archive(archive_path) == 12

    written = unpack_archive(archive_path, unpack_dir)
    assert len(written) == 12

    orig_entries, _ = discover_images([combinatorial_dataset])
    for orig in orig_entries:
        orig_loaded = load_image(orig)
        restored_path = unpack_dir / orig.relative_path
        assert restored_path.exists()
        with Image.open(restored_path) as im:
            assert im.mode == "RGBA"
            assert compute_pixel_sha256(np.asarray(im)) == orig_loaded.pixel_sha256
            assert im.text.get("Software") == "PackNGTest"
        # Check mtime restored within 1 second
        assert abs(restored_path.stat().st_mtime - orig.abs_path.stat().st_mtime) < 1.0


@pytest.mark.parametrize("codec", ["zstd-filtered", "png"])
def test_alpha_erasing_and_alpha_254_are_bit_exact(
    alpha_edge_dataset: Path, outputs_root: Path, codec: str
) -> None:
    archive_path = outputs_root / f"alpha_edge_{codec}.packng"
    cfg = PackConfig(codec=codec, compression_level=6)  # type: ignore[arg-type]
    pack_inputs([alpha_edge_dataset], archive_path, config=cfg)

    assert verify_archive(archive_path) == 3
    with PackngArchive(archive_path) as arc:
        assert arc.manifest.scenes[0].canvas.storage_channels == 4
        erased = arc.reconstruct_variant(0, 1)
        assert int(erased[25, 25, 3]) == 0
        assert int(erased[10, 10, 3]) == 120
        semi = arc.reconstruct_variant(0, 2)
        assert int(semi[35, 35, 3]) == 254


def test_overlapping_seam_and_story_sequence_verify_bit_exact(
    overlapping_seam_dataset: Path, story_sequence_dataset: Path, outputs_root: Path
) -> None:
    seam_arc = outputs_root / "seam.packng"
    story_arc = outputs_root / "story.packng"

    pack_inputs([overlapping_seam_dataset], seam_arc, PackConfig(min_shared_savings=32))
    pack_inputs([story_sequence_dataset], story_arc, PackConfig(min_shared_savings=32))

    assert verify_archive(seam_arc) == 5
    assert verify_archive(story_arc) == 6


def test_tampered_layer_bytes_fail_sha256_verification(
    overlapping_seam_dataset: Path, outputs_root: Path
) -> None:
    src_arc = outputs_root / "tamper_orig.packng"
    bad_arc = outputs_root / "tamper_corrupted.packng"
    pack_inputs([overlapping_seam_dataset], src_arc, PackConfig(compression_level=3))

    with (
        zipfile.ZipFile(src_arc, "r") as zin,
        zipfile.ZipFile(bad_arc, "w", compression=zipfile.ZIP_STORED) as zout,
    ):
        for info in zin.infolist():
            data = bytearray(zin.read(info.filename))
            if info.filename.startswith("layers/"):
                data[-1] ^= 0xFF
            zout.writestr(info.filename, bytes(data))

    with pytest.raises(ValueError):
        verify_archive(bad_arc)


def test_update_manifest_rewrites_labels_without_altering_layer_bytes(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    archive_path = outputs_root / "manifest_edit.packng"
    pack_inputs([combinatorial_dataset], archive_path, PackConfig(compression_level=3))

    with zipfile.ZipFile(archive_path, "r") as zf:
        layers_before = {
            name: zf.read(name)
            for name in zf.namelist()
            if name.startswith("layers/")
        }

    with PackngArchive(archive_path) as arc:
        scene0 = arc.manifest.scenes[0]
        renamed = replace(scene0, label="Custom Art Set")
        new_manifest = replace(arc.manifest, scenes=(renamed,))

    update_manifest(archive_path, new_manifest)

    with zipfile.ZipFile(archive_path, "r") as zf:
        layers_after = {
            name: zf.read(name)
            for name in zf.namelist()
            if name.startswith("layers/")
        }

    assert layers_before == layers_after
    with PackngArchive(archive_path) as arc:
        assert arc.manifest.scenes[0].label == "Custom Art Set"
        assert arc.verify_all() == 12


def test_jpg_input_unpacks_to_lossless_png_and_supports_explicit_jpg(
    outputs_root: Path,
) -> None:
    jpg_dir = outputs_root / "ds_jpg_unit"
    jpg_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)
    base = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(base, mode="RGB").save(jpg_dir / "photo_0.jpg", format="JPEG", quality=92)
    alt = base.copy()
    alt[10:30, 10:30] = (200, 40, 40)
    Image.fromarray(alt, mode="RGB").save(jpg_dir / "photo_1.jpg", format="JPEG", quality=92)

    arc_path = outputs_root / "jpg_unit.packng"
    stats = pack_inputs([jpg_dir], arc_path, PackConfig(compression_level=6))
    assert stats.variant_count == 2
    assert verify_archive(arc_path) == 2

    out_png = outputs_root / "jpg_unit_unpacked_png"
    written_png = unpack_archive(arc_path, out_png)
    assert all(p.suffix == ".png" for p in written_png)

    out_jpg = outputs_root / "jpg_unit_unpacked_jpg"
    written_jpg = unpack_archive(
        arc_path, out_jpg, UnpackConfig(output_format="jpg", jpeg_quality=95)
    )
    assert all(p.suffix == ".jpg" for p in written_jpg)


def test_export_ora_structure_and_alpha_warning(
    alpha_edge_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "ora_source.packng"
    ora_path = outputs_root / "ora_export.ora"
    pack_inputs([alpha_edge_dataset], arc_path, PackConfig(compression_level=3))

    warnings = export_ora(arc_path, ora_path, scene_index=0)
    assert len(warnings) >= 1

    with zipfile.ZipFile(ora_path, "r") as zf:
        names = zf.namelist()
        assert names[0] == "mimetype"
        assert zf.read("mimetype") == b"image/openraster"
        assert "stack.xml" in names
        assert "mergedimage.png" in names
        assert "Thumbnails/thumbnail.png" in names


def test_pack_batch_packs_multiple_subdirectories(
    outputs_root: Path, overlapping_seam_dataset: Path, alpha_edge_dataset: Path
) -> None:
    batch_root = outputs_root / "batch_root_src"
    set_a = batch_root / "SetA"
    set_b = batch_root / "SetB"
    set_a.mkdir(parents=True, exist_ok=True)
    set_b.mkdir(parents=True, exist_ok=True)

    for src in overlapping_seam_dataset.glob("*.png"):
        dst = set_a / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
    for src in alpha_edge_dataset.glob("*.png"):
        dst = set_b / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())

    batch_out = outputs_root / "batch_out"
    results = pack_batch(batch_root, batch_out, PackConfig(compression_level=3))

    assert len(results) == 2
    assert all(r.stats is not None and r.error is None for r in results)
    assert (batch_out / "SetA.packng").exists()
    assert (batch_out / "SetB.packng").exists()


def test_fail_on_regression_raises_when_archive_exceeds_source(
    outputs_root: Path,
) -> None:
    tiny_dir = outputs_root / "ds_regression_jpg"
    tiny_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(999)
    noise = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    Image.fromarray(noise, mode="RGB").save(
        tiny_dir / "noisy.jpg", format="JPEG", quality=50
    )

    arc_path = outputs_root / "regression_fail.packng"
    with pytest.raises(RuntimeError, match="Size regression"):
        pack_inputs(
            [tiny_dir],
            arc_path,
            PackConfig(compression_level=3, fail_on_regression=True),
        )


def test_golden_conformance_vectors_all_verify() -> None:
    vectors_dir = Path(__file__).resolve().parent.parent / "conformance" / "vectors"
    packng_files = sorted(vectors_dir.glob("*.packng"))
    assert len(packng_files) == 4
    for vec in packng_files:
        assert verify_archive(vec) >= 2


def test_parallel_verify_all_detects_single_pixel_digest_mismatch(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    """Parallel compact verify_all catches a manifest SHA-256 mismatch reliably."""
    arc_path = outputs_root / "verify_mismatch_test.packng"
    pack_inputs([combinatorial_dataset], arc_path, PackConfig(compression_level=3))

    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 12
        scene0 = arc.manifest.scenes[0]
        bad_v = replace(scene0.variants[5], pixel_sha256="0" * 64)
        bad_variants = scene0.variants[:5] + (bad_v,) + scene0.variants[6:]
        bad_manifest = replace(arc.manifest, scenes=(replace(scene0, variants=bad_variants),))

    update_manifest(arc_path, bad_manifest)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_archive(arc_path)


def test_many_small_scenes_parallel_pack_and_verify_is_deterministic(
    outputs_root: Path,
) -> None:
    """Packing and verifying many 1-2 variant scenes in parallel preserves order and hashes."""
    src_dir = outputs_root / "ds_many_small_scenes"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4242)

    # Create 8 distinct resolutions: 5 singleton scenes + 3 two-variant scenes (11 images total)
    for idx in range(8):
        w = 80 + idx * 8
        h = 72 + idx * 6
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        Image.fromarray(base, mode="RGB").save(src_dir / f"s{idx:02d}_a.png")
        if idx % 3 == 0:
            alt = base.copy()
            alt[8:28, 8:28] = (250, 30, 60)
            Image.fromarray(alt, mode="RGB").save(src_dir / f"s{idx:02d}_b.png")

    arc_path = outputs_root / "many_small_scenes.packng"
    stats = pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(compression_level=3, verify_after_pack=True),
    )
    assert stats.scene_count == 8
    assert stats.variant_count == 11
    with PackngArchive(arc_path) as arc:
        assert [sc.scene_id for sc in arc.manifest.scenes] == [
            f"S{i:03d}" for i in range(8)
        ]
        assert arc.verify_all() == 11


def test_streaming_archive_writer_evicts_oldest_scene_past_five_scene_window(
    outputs_root: Path,
) -> None:
    """Streaming writer buffers up to 5 scenes and flushes the oldest on scene 6+."""
    assert _STREAM_ZIP_SCENE_WINDOW == 5
    tmp_zip = outputs_root / "streaming_window_test.packng"

    def _make_bundle(idx: int) -> _EncodedSceneBundle:
        scene_id = f"S{idx:03d}"
        payload = f"payload_{idx}".encode("ascii")
        layer = LayerSpec(
            layer_id=f"{scene_id}_base",
            layer_type="copy",
            role="base",
            codec="zstd-filtered",
            mode="opaque",
            path=f"layers/{scene_id}_base.zstf",
            mask_path=None,
            bbox=BBox(0, 0, 8, 8),
            z_order=-1,
            pixel_count=64,
            compressed_bytes=len(payload),
            support_variants=(0,),
        )
        variant = ScannedVariantInfo(
            variant_id=0,
            relative_path=f"scene_{idx}.png",
            abs_path=outputs_root / f"scene_{idx}.png",
            source_format="PNG",
            export_mode="RGB",
            mtime_ns=0,
            file_size=64,
            pixel_sha256="a" * 64,
            raw_metadata=RawMetadata(
                dpi=None,
                srgb=None,
                gamma=None,
                text={},
                icc_bytes=None,
                exif_bytes=None,
            ),
        )
        return _EncodedSceneBundle(
            scene_id=scene_id,
            label=f"Scene {idx + 1}",
            canvas=CanvasSpec(width=8, height=8, storage_channels=3),
            encoded_base=_EncodedLayerResult(spec=layer, payload=payload, mask_payload=None),
            encoded_deltas=(),
            variants=(variant,),
            variant_layer_ids=((),),
            controls=(),
            thumb_bytes=None,
        )

    # Feed 7 scenes out of index order to also verify deterministic manifest sorting.
    arrival_order = [2, 0, 4, 1, 3, 6, 5]
    with _StreamingArchiveWriter(tmp_zip, scene_count=7) as writer:
        for step, s_idx in enumerate(arrival_order[:5], start=1):
            writer.add_scene(s_idx, _make_bundle(s_idx))
            assert len(writer.buffered_scene_indices) == step
            assert writer.flushed_scene_indices == ()
            assert writer.is_disk_open is False

        # 6th scene opens ZIP and flushes the oldest buffered scene (idx 2)
        writer.add_scene(arrival_order[5], _make_bundle(arrival_order[5]))
        assert writer.is_disk_open is True
        assert writer.flushed_scene_indices == (2,)
        assert writer.buffered_scene_indices == (0, 4, 1, 3, 6)

        # 7th scene flushes the next oldest buffered scene (idx 0)
        writer.add_scene(arrival_order[6], _make_bundle(arrival_order[6]))
        assert writer.flushed_scene_indices == (2, 0)
        assert writer.buffered_scene_indices == (4, 1, 3, 6, 5)

        manifest = writer.finalize()
        assert writer.is_disk_open is False

    assert [sc.scene_id for sc in manifest.scenes] == [f"S{i:03d}" for i in range(7)]
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        names = zf.namelist()
        assert names[0] == "PACKNG_FORMAT"
        assert "manifest.json" in names
        for idx in range(7):
            assert zf.read(f"layers/S{idx:03d}_base.zstf") == f"payload_{idx}".encode("ascii")


def test_pack_verify_compose_and_unpack_jxl_lossless_rgb_and_rgba(
    combinatorial_dataset: Path,
    alpha_edge_dataset: Path,
    outputs_root: Path,
) -> None:
    """jxl-lossless packs, verifies, composites, and unpacks RGB and RGBA bit-exactly."""
    from packng.viewer.compositor import ArchiveCompositor

    for name, src_dir, expected_vars in (
        ("jxl_combo_rgb", combinatorial_dataset, 12),
        ("jxl_alpha_rgba", alpha_edge_dataset, 3),
    ):
        arc_path = outputs_root / f"{name}.packng"
        stats = pack_inputs(
            [src_dir],
            arc_path,
            PackConfig(codec="jxl-lossless", compression_level=5, verify_after_pack=True),
        )
        assert stats.variant_count == expected_vars

        with PackngArchive(arc_path) as arc:
            assert arc.verify_all() == expected_vars
            scene = arc.manifest.scenes[0]
            assert scene.base_layer.codec == "jxl-lossless"
            assert scene.base_layer.path.endswith(".jxl")
            assert all(lyr.codec == "jxl-lossless" for lyr in scene.layers)

            comp = ArchiveCompositor(arc, composite_cache_mb=32)
            for v_idx in range(expected_vars):
                res = comp.render_variant(0, v_idx)
                assert res.rgba_pixels.shape[:2] == (scene.canvas.height, scene.canvas.width)

        unpack_dir = outputs_root / f"unpacked_{name}"
        written = unpack_archive(arc_path, unpack_dir)
        assert len(written) == expected_vars


def test_encode_preview_thumbnail_stacked_frame_aspect_and_alpha() -> None:
    landscape = np.full((500, 900, 3), (40, 120, 210), dtype=np.uint8)
    landscape[100:400, 200:700] = (230, 80, 60)
    png_land = encode_preview_thumbnail(landscape)
    assert png_land.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(png_land)) as im:
        assert im.mode == "P"
        assert im.width > im.height
        assert max(im.size) <= 384
        rgba = im.convert("RGBA")
        assert rgba.getpixel((0, 0))[3] == 0
        assert rgba.getpixel((rgba.width - 1, rgba.height - 1))[3] == 0
        assert rgba.getpixel((rgba.width - 6, 6))[3] == 255

    portrait = np.full((900, 500, 4), (30, 170, 90, 255), dtype=np.uint8)
    png_port = encode_preview_thumbnail(portrait)
    with Image.open(io.BytesIO(png_port)) as im:
        assert im.height > im.width
        assert max(im.size) <= 384
        rgba = im.convert("RGBA")
        assert rgba.getpixel((0, 0))[3] == 0
        assert rgba.getpixel((rgba.width - 1, rgba.height - 1))[3] == 0

    with pytest.raises(ValueError, match="max_size"):
        encode_preview_thumbnail(landscape, max_size=8)
    with pytest.raises(ValueError, match="pixel array"):
        encode_preview_thumbnail(np.zeros((32, 32), dtype=np.uint8))


def test_packed_archive_writes_stacked_png_preamble_and_no_inner_thumbnail(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "preamble_default.packng"
    pack_inputs(
        [combinatorial_dataset],
        arc_path,
        PackConfig(compression_level=3, include_thumbnail=True),
    )

    raw_head = arc_path.read_bytes()[:8]
    assert raw_head == b"\x89PNG\r\n\x1a\n"
    assert zipfile.is_zipfile(arc_path) is True

    with zipfile.ZipFile(arc_path, "r") as zf:
        assert zf.testzip() is None
        assert "thumbnail.png" not in zf.namelist()
        assert "thumbnail.jpg" not in zf.namelist()
        first_offset = min(info.header_offset for info in zf.infolist())
        assert first_offset > 0

    expected_preamble = arc_path.read_bytes()[:first_offset]
    with PackngArchive(arc_path) as arc:
        assert arc.read_thumbnail() == expected_preamble
        assert arc.verify_all() == 12

    no_thumb_path = outputs_root / "preamble_disabled.packng"
    pack_inputs(
        [combinatorial_dataset],
        no_thumb_path,
        PackConfig(compression_level=3, include_thumbnail=False),
    )
    assert no_thumb_path.read_bytes()[:4] == b"PK\x03\x04"
    with PackngArchive(no_thumb_path) as arc:
        assert arc.read_thumbnail() is None
        assert arc.verify_all() == 12


def test_build_thumbnail_bytes_anchors_to_inferred_default_variant(
    outputs_root: Path,
) -> None:
    base_px = np.full((64, 64, 3), (20, 40, 220), dtype=np.uint8)
    red_patch_px = np.full((48, 48, 3), (230, 30, 30), dtype=np.uint8)
    base_patch = RawLayerPatch(
        layer_id="S000_base",
        role="base",
        bbox=BBox(0, 0, 64, 64),
        z_order=-1,
        pixels=base_px,
        mask=None,
        support_variants=(0, 1),
        pixel_count=64 * 64,
    )
    red_patch = RawLayerPatch(
        layer_id="S000_L0001",
        role="shared",
        bbox=BBox(8, 8, 48, 48),
        z_order=0,
        pixels=red_patch_px,
        mask=None,
        support_variants=(1,),
        pixel_count=48 * 48,
    )
    empty_meta = RawMetadata(
        dpi=None, srgb=None, gamma=None, text={}, icc_bytes=None, exif_bytes=None
    )
    variants = tuple(
        ScannedVariantInfo(
            variant_id=idx,
            relative_path=f"rect_{idx}.png",
            abs_path=outputs_root / f"rect_{idx}.png",
            source_format="PNG",
            export_mode="RGB",
            mtime_ns=0,
            file_size=128,
            pixel_sha256="b" * 64,
            raw_metadata=empty_meta,
        )
        for idx in range(2)
    )
    controls = (
        ControlGroup(
            group_id="G00",
            label="Square Color",
            kind="radio",
            options=(
                TraitOption(
                    option_id="O00", label="Default", support_variants=(1,)
                ),
                TraitOption(
                    option_id="O01", label="Blue", support_variants=(0,)
                ),
            ),
        ),
    )
    scene = FactorizedScene(
        scene_id="S000",
        label="Geometric",
        canvas=CanvasSpec(width=64, height=64, storage_channels=3),
        base_patch=base_patch,
        delta_patches=(red_patch,),
        variants=variants,
        variant_layer_ids=((), ("S000_L0001",)),
        controls=controls,
    )

    thumb_bytes = _build_thumbnail_bytes(scene)
    with Image.open(io.BytesIO(thumb_bytes)) as im:
        rgba = im.convert("RGBA")
        r, g, b, a = rgba.getpixel((32, rgba.height - 32))
        assert a == 255
        assert r > 180 and b < 80


def test_streaming_writer_writes_preamble_when_scene0_arrives_after_flush(
    outputs_root: Path,
) -> None:
    tmp_zip = outputs_root / "streaming_late_preamble.packng"
    sample_thumb = encode_preview_thumbnail(
        np.full((64, 64, 3), (40, 160, 220), dtype=np.uint8)
    )

    def _make_bundle(idx: int) -> _EncodedSceneBundle:
        scene_id = f"S{idx:03d}"
        payload = f"scene_payload_{idx}".encode("ascii")
        layer = LayerSpec(
            layer_id=f"{scene_id}_base",
            layer_type="copy",
            role="base",
            codec="zstd-filtered",
            mode="opaque",
            path=f"layers/{scene_id}_base.zstf",
            mask_path=None,
            bbox=BBox(0, 0, 8, 8),
            z_order=-1,
            pixel_count=64,
            compressed_bytes=len(payload),
            support_variants=(0,),
        )
        variant = ScannedVariantInfo(
            variant_id=0,
            relative_path=f"s_{idx}.png",
            abs_path=outputs_root / f"s_{idx}.png",
            source_format="PNG",
            export_mode="RGB",
            mtime_ns=0,
            file_size=64,
            pixel_sha256="c" * 64,
            raw_metadata=RawMetadata(
                dpi=None, srgb=None, gamma=None, text={}, icc_bytes=None, exif_bytes=None
            ),
        )
        return _EncodedSceneBundle(
            scene_id=scene_id,
            label=f"Scene {idx + 1}",
            canvas=CanvasSpec(width=8, height=8, storage_channels=3),
            encoded_base=_EncodedLayerResult(
                spec=layer, payload=payload, mask_payload=None
            ),
            encoded_deltas=(),
            variants=(variant,),
            variant_layer_ids=((),),
            controls=(),
            thumb_bytes=sample_thumb if idx == 0 else None,
        )

    # Scenes 1..6 arrive first so disk ZIP opens before Scene 0 arrives.
    with _StreamingArchiveWriter(tmp_zip, scene_count=7) as writer:
        for idx in (1, 2, 3, 4, 5, 6):
            writer.add_scene(idx, _make_bundle(idx))
        assert writer.is_disk_open is True
        writer.add_scene(0, _make_bundle(0))
        writer.finalize()

    assert zipfile.is_zipfile(tmp_zip) is True
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        assert zf.testzip() is None
        assert zf.namelist()[0] == "PACKNG_FORMAT"
        assert "thumbnail.png" not in zf.namelist()
        first_offset = min(info.header_offset for info in zf.infolist())
    assert tmp_zip.read_bytes()[:first_offset] == sample_thumb


def test_update_manifest_preserves_preamble_byte_for_byte(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    arc_path = outputs_root / "manifest_keeps_preamble.packng"
    pack_inputs([combinatorial_dataset], arc_path, PackConfig(compression_level=3))

    with PackngArchive(arc_path) as arc:
        thumb_before = arc.read_thumbnail()
        assert thumb_before is not None
        renamed = replace(arc.manifest.scenes[0], label="Renamed Scene")
        new_manifest = replace(arc.manifest, scenes=(renamed,))

    update_manifest(arc_path, new_manifest)

    with PackngArchive(arc_path) as arc:
        assert arc.manifest.scenes[0].label == "Renamed Scene"
        assert arc.read_thumbnail() == thumb_before
        assert arc.verify_all() == 12


def test_update_archive_thumbnail_strips_legacy_entry_and_notifies(
    combinatorial_dataset: Path,
    outputs_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_arc = outputs_root / "legacy_thumb_src.packng"
    legacy_arc = outputs_root / "legacy_thumb_upgrade.packng"
    pack_inputs(
        [combinatorial_dataset],
        src_arc,
        PackConfig(compression_level=3, include_thumbnail=False),
    )

    legacy_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(legacy_buf, format="PNG")
    legacy_png = legacy_buf.getvalue()
    with (
        zipfile.ZipFile(src_arc, "r") as zin,
        zipfile.ZipFile(legacy_arc, "w", compression=zipfile.ZIP_STORED) as zout,
    ):
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("thumbnail.png", legacy_png)

    with PackngArchive(legacy_arc) as arc:
        assert arc.read_thumbnail() == legacy_png

    notified: list[Path] = []
    monkeypatch.setattr(archive_mod, "notify_file_updated", notified.append)

    green_pixels = np.full((128, 128, 3), (30, 200, 60), dtype=np.uint8)
    written_len = update_archive_thumbnail(legacy_arc, green_pixels)
    assert written_len > 0
    assert notified == [legacy_arc.resolve()]
    assert legacy_arc.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    with zipfile.ZipFile(legacy_arc, "r") as zf:
        assert zf.testzip() is None
        assert "thumbnail.png" not in zf.namelist()
        first_offset = min(info.header_offset for info in zf.infolist())
    assert first_offset == written_len

    with PackngArchive(legacy_arc) as arc:
        new_thumb = arc.read_thumbnail()
        assert new_thumb is not None
        assert len(new_thumb) == written_len
        assert new_thumb != legacy_png
        assert arc.verify_all() == 12


@pytest.mark.skipif(sys.platform != "win32", reason="Windows COM PhotoThumbnailProvider test")
def test_windows_photo_thumbnail_provider_decodes_packed_archive(
    combinatorial_dataset: Path, outputs_root: Path
) -> None:
    from ctypes import wintypes

    arc_path = outputs_root / "win_com_thumb_smoke.packng"
    pack_inputs([combinatorial_dataset], arc_path, PackConfig(compression_level=3))
    data = arc_path.read_bytes()

    ole32 = ctypes.windll.ole32  # type: ignore[attr-defined]
    shlwapi = ctypes.windll.shlwapi  # type: ignore[attr-defined]
    gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("D1", wintypes.DWORD),
            ("D2", wintypes.WORD),
            ("D3", wintypes.WORD),
            ("D4", ctypes.c_ubyte * 8),
        ]

    def _guid(text: str) -> _GUID:
        parsed = _GUID()
        assert ole32.CLSIDFromString(text, ctypes.byref(parsed)) == 0
        return parsed

    clsid_photo = _guid("{C7657C4A-9F68-40fa-A4DF-96BC08EB3551}")
    iid_iws = _guid("{B824B49D-22AC-4161-AC8A-9916E8FA3F7F}")
    iid_itp = _guid("{E357FCCD-A995-4576-B01F-234630154E96}")

    shlwapi.SHCreateMemStream.argtypes = [ctypes.c_char_p, wintypes.UINT]
    shlwapi.SHCreateMemStream.restype = ctypes.c_void_p

    ole32.CoInitializeEx(None, 2)
    p_iws = ctypes.c_void_p()
    p_itp = ctypes.c_void_p()
    stream: int | None = None
    hbmp = wintypes.HBITMAP()
    try:
        hr_create = ole32.CoCreateInstance(
            ctypes.byref(clsid_photo),
            None,
            1,
            ctypes.byref(iid_iws),
            ctypes.byref(p_iws),
        )
        assert hr_create == 0
        vtable_iws = ctypes.cast(
            ctypes.cast(p_iws, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        qi_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        )(vtable_iws[0])
        init_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD
        )(vtable_iws[3])

        stream = shlwapi.SHCreateMemStream(data, len(data))
        assert stream is not None
        assert init_fn(p_iws, stream, 0) == 0
        assert qi_fn(p_iws, ctypes.byref(iid_itp), ctypes.byref(p_itp)) == 0

        vtable_itp = ctypes.cast(
            ctypes.cast(p_itp, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        get_thumb_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.POINTER(wintypes.HBITMAP),
            ctypes.POINTER(ctypes.c_int),
        )(vtable_itp[3])
        alpha_type = ctypes.c_int()
        assert get_thumb_fn(p_itp, 256, ctypes.byref(hbmp), ctypes.byref(alpha_type)) == 0
        assert bool(hbmp.value) is True
        assert alpha_type.value == 2
    finally:
        if hbmp.value:
            gdi32.DeleteObject(hbmp)
        for ptr_val in (p_itp.value, p_iws.value, stream):
            if ptr_val:
                vt = ctypes.cast(
                    ctypes.cast(ctypes.c_void_p(ptr_val), ctypes.POINTER(ctypes.c_void_p))[0],
                    ctypes.POINTER(ctypes.c_void_p),
                )
                ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vt[2])(
                    ctypes.c_void_p(ptr_val)
                )


def test_resolve_split_package_names_subfolder_prefix_and_fallback_rules(
    outputs_root: Path,
) -> None:
    def _scene(idx: int, rel_paths: list[str]) -> SceneInput:
        imgs = tuple(
            DiscoveredImage(
                abs_path=outputs_root / rel,
                relative_path=rel,
                width=64,
                height=64,
                file_size=100,
                mtime_ns=0,
            )
            for rel in rel_paths
        )
        return SceneInput(
            scene_index=idx,
            label=f"Scene {idx + 1}",
            width=64,
            height=64,
            images=imgs,
        )

    scenes = [
        _scene(0, ["SubA/01.png", "SubA/02.png"]),
        _scene(1, ["Group/NestedSet/01.png", "Group/NestedSet/02.png"]),
        _scene(2, ["SubB/01.png", "SubB/02.png"]),
        _scene(3, ["SubB/03.png", "SubB/04.png"]),
        _scene(4, ["Mixed/maker_red_01.png", "Mixed/maker_red_02.png"]),
        _scene(5, ["Mixed/maker_blue_01.png", "Mixed/maker_blue_02.png"]),
        _scene(6, ["maker_green_p1.png", "maker_green_p2.png"]),
        _scene(7, ["maker_cyan_01.png", "maker_cyan_02.png"]),
        _scene(8, ["maker_square.png", "maker_stripe.png"]),
        _scene(9, ["GuN52KUXUAA9Y52.png", "GuN58udWwAAiiWH.png"]),
        _scene(10, ["01.png", "02.png"]),
        _scene(11, ["CON/01.png"]),
    ]

    names = resolve_split_package_names(scenes, "MySet")
    assert names == [
        "SubA",
        "Group - NestedSet",
        "SubB - 1",
        "SubB - 2",
        "maker_red",
        "maker_blue",
        "maker_green",
        "maker_cyan",
        "maker",
        "MySet - 1",
        "MySet - 2",
        "CON_pkg",
    ]


def test_pack_inputs_split_packages_writes_verified_archives_with_thumbnails(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive_mod, "notify_file_updated", lambda _p: None)

    src_dir = outputs_root / "ds_split_packages_src"
    out_dir = outputs_root / "split_packages_out"
    src_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    def _write_pair(rel_a: str, rel_b: str, size: tuple[int, int]) -> None:
        w, h = size
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        alt = base.copy()
        alt[8:28, 8:28] = (240, 40, 40)
        for rel, arr in ((rel_a, base), (rel_b, alt)):
            dst = src_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr, mode="RGB").save(dst)

    _write_pair("SubfolderA/01.png", "SubfolderA/02.png", (64, 64))
    _write_pair("SubfolderB/01.png", "SubfolderB/02.png", (72, 64))
    _write_pair("SubfolderB/03.png", "SubfolderB/04.png", (80, 64))
    _write_pair("alpha_rect_01.png", "alpha_rect_02.png", (88, 64))
    _write_pair("001.png", "002.png", (96, 64))
    _write_pair("003.png", "004.png", (104, 64))

    events: list[PackProgress] = []
    stats = pack_inputs(
        [src_dir],
        out_dir / "MyCollection.packng",
        PackConfig(
            compression_level=3,
            split_packages=True,
            verify_after_pack=True,
        ),
        monitor=ProgressMonitor(on_progress=events.append),
    )

    assert stats.scene_count == 6
    assert stats.variant_count == 12
    assert len(stats.output_paths) == 6

    created_names = sorted(Path(p).name for p in stats.output_paths)
    assert created_names == sorted(
        [
            "SubfolderA.packng",
            "SubfolderB - 1.packng",
            "SubfolderB - 2.packng",
            "alpha_rect.packng",
            "MyCollection - 1.packng",
            "MyCollection - 2.packng",
        ]
    )

    overall_vals = [ev.overall_done for ev in events]
    assert overall_vals == sorted(overall_vals)
    assert overall_vals[-1] == 1000

    for pkg_str in stats.output_paths:
        pkg = Path(pkg_str)
        assert pkg.is_file()
        assert pkg.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        with PackngArchive(pkg) as arc:
            assert len(arc.manifest.scenes) == 1
            assert arc.manifest.scenes[0].scene_id == "S000"
            assert arc.read_thumbnail() is not None
            assert arc.verify_all() == 2


def test_resolve_encode_worker_budget_distributes_codec_threads() -> None:
    """High-level Zstd and JXL cap concurrent tasks at 8 and distribute remaining cores."""
    from packng.archive import _resolve_encode_worker_budget

    # 16 CPU workers on 4 layers -> 4 concurrent tasks x 4 codec threads each
    assert _resolve_encode_worker_budget(
        PackConfig(codec="zstd-filtered", compression_level=16, max_workers=16), 4
    ) == (4, 4)
    # 16 CPU workers on 20 small scenes -> capped at 8 tasks x 2 codec threads each
    assert _resolve_encode_worker_budget(
        PackConfig(codec="zstd-filtered", compression_level=16, max_workers=16), 20
    ) == (8, 2)
    # Low-level Zstd (level < 10) uses all 16 tasks x 1 thread
    assert _resolve_encode_worker_budget(
        PackConfig(codec="zstd-filtered", compression_level=6, max_workers=16), 20
    ) == (16, 1)
    # Single worker config stays strictly single-threaded
    assert _resolve_encode_worker_budget(
        PackConfig(codec="jxl-lossless", compression_level=7, max_workers=1), 10
    ) == (1, 1)


def test_streaming_pack_prioritizes_large_scene_zero_to_skip_preamble_rewrite(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-scene packs with >5 scenes encode Scene 0 first so finalize never rewrites the ZIP."""
    from packng import archive as archive_mod

    src_dir = outputs_root / "ds_scene0_first_preamble"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31415)

    # Scene 0: large scene (3 variants, 64x64) -> sorts first by natural path
    base0 = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    for v_idx in range(3):
        arr = base0.copy()
        arr[8:24, 8 + v_idx * 10 : 18 + v_idx * 10] = (200, 40 * v_idx, 60)
        Image.fromarray(arr, mode="RGB").save(src_dir / f"00_scene0_v{v_idx}.png")

    # Scenes 1..7: 7 small singleton scenes (> _STREAM_ZIP_SCENE_WINDOW=5)
    for s_idx in range(1, 8):
        arr = rng.integers(0, 256, size=(64 + s_idx * 4, 64, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(src_dir / f"{s_idx:02d}_small.png")

    rewrite_calls: list[Path] = []
    orig_rewrite = archive_mod._rewrite_archive_zip

    def _spy_rewrite(*args: object, **kwargs: object) -> None:
        rewrite_calls.append(Path(str(args[0])))
        orig_rewrite(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(archive_mod, "_rewrite_archive_zip", _spy_rewrite)

    arc_path = outputs_root / "scene0_first_no_rewrite.packng"
    stats = pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(
            compression_level=3,
            include_thumbnail=True,
            verify_after_pack=True,
        ),
    )

    assert stats.scene_count == 8
    assert stats.variant_count == 10
    assert rewrite_calls == []
    assert arc_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with PackngArchive(arc_path) as arc:
        assert arc.read_thumbnail() is not None
        assert arc.verify_all() == 10


def test_jxl_jpeg_auto_transcodes_singleton_and_regressing_multivar_preserving_controls(
    outputs_root: Path,
) -> None:
    """JPEG singletons and regressing multi-variant JPEG scenes fall back to lossless jxl-jpeg."""
    from packng.viewer.compositor import ArchiveCompositor

    rng = np.random.default_rng(24680)

    # 1. Singleton JPEG: auto-transcodes to jxl-jpeg unless jpeg_transcode=False
    sing_dir = outputs_root / "ds_jxl_jpeg_singleton"
    sing_dir.mkdir(parents=True, exist_ok=True)
    photo = rng.integers(20, 235, size=(256, 256, 3), dtype=np.uint8)
    Image.fromarray(photo, mode="RGB").save(
        sing_dir / "single.jpg", format="JPEG", quality=80
    )

    arc_jxl = outputs_root / "jxl_jpeg_singleton.packng"
    arc_zst = outputs_root / "zstf_jpeg_singleton.packng"
    stats_jxl = pack_inputs(
        [sing_dir],
        arc_jxl,
        PackConfig(compression_level=6, include_thumbnail=False, verify_after_pack=True),
    )
    stats_zst = pack_inputs(
        [sing_dir],
        arc_zst,
        PackConfig(
            compression_level=6,
            include_thumbnail=False,
            jpeg_transcode=False,
            verify_after_pack=True,
        ),
    )
    assert stats_jxl.archive_bytes < stats_zst.archive_bytes
    with PackngArchive(arc_jxl) as arc:
        assert arc.manifest.scenes[0].base_layer.codec == "jxl-jpeg"
        assert arc.verify_all() == 1
    with PackngArchive(arc_zst) as arc:
        assert arc.manifest.scenes[0].base_layer.codec == "zstd-filtered"

    # 2. Multi-variant noisy low-bitrate JPEG scene: falls back to jxl-jpeg & keeps controls
    multi_dir = outputs_root / "ds_jxl_jpeg_regressing_multi"
    multi_dir.mkdir(parents=True, exist_ok=True)
    base_bg = rng.integers(40, 210, size=(240, 240, 3), dtype=np.uint8)
    for idx in range(4):
        frame = base_bg.copy()
        # Distinct corner square + independent subtle sensor noise so lossless ZSTF regresses
        frame[20:90, 20 + idx * 40 : 75 + idx * 40] = (220 - idx * 40, 60 + idx * 35, 180)
        noise = rng.integers(-6, 7, size=frame.shape, dtype=np.int16)
        noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        Image.fromarray(noisy, mode="RGB").save(
            multi_dir / f"frame_{idx + 1:02d}.jpg", format="JPEG", quality=72
        )

    arc_m_jxl = outputs_root / "jxl_jpeg_multi_fallback.packng"
    arc_m_zst = outputs_root / "zstf_jpeg_multi_nofallback.packng"
    stats_m_jxl = pack_inputs(
        [multi_dir],
        arc_m_jxl,
        PackConfig(
            compression_level=6,
            auto_split_scenes=False,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
    )
    stats_m_zst = pack_inputs(
        [multi_dir],
        arc_m_zst,
        PackConfig(
            compression_level=6,
            auto_split_scenes=False,
            include_thumbnail=False,
            jpeg_transcode=False,
            verify_after_pack=True,
        ),
    )
    assert stats_m_jxl.archive_bytes < stats_m_jxl.source_bytes
    assert stats_m_jxl.archive_bytes < stats_m_zst.archive_bytes * 0.5

    with PackngArchive(arc_m_jxl) as arc:
        sc = arc.manifest.scenes[0]
        assert sc.base_layer.codec == "jxl-jpeg"
        assert len(sc.layers) == 3
        assert all(lyr.codec == "jxl-jpeg" and lyr.mode == "opaque" for lyr in sc.layers)
        assert len(sc.controls) >= 1
        assert arc.verify_all() == 4

        comp = ArchiveCompositor(arc)
        ctrl0 = sc.controls[0]
        for opt in ctrl0.options:
            res_img, sel = comp.render_selection(
                0, {ctrl0.group_id: opt.option_id}, lock_to_originals=True
            )
            assert sel.is_exact is True
            assert res_img.rgba_pixels.shape == (240, 240, 4)


def test_jxl_jpeg_fastpath_skips_fullres_delta_extraction_and_preserves_controls(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """High-bloat multi-variant JPEG scenes infer controls via downsampled fast-path."""
    import packng.analyzer as analyzer_mod
    from packng.viewer.compositor import ArchiveCompositor

    src_dir = outputs_root / "ds_jxl_jpeg_fastpath_hi_res"
    src_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(91919)
    # 1280x960 noisy textured JPEGs (> 1024px) with 2x2 geometric toggles (red top, blue bottom)
    base_bg = rng.integers(35, 220, size=(960, 1280, 3), dtype=np.uint8)
    for top_on in (0, 1):
        for bot_on in (0, 1):
            frame = base_bg.copy()
            if top_on:
                frame[80:280, 180:520] = (230, 45, 45)
            if bot_on:
                frame[620:840, 700:1080] = (45, 90, 235)
            noise = rng.integers(-6, 7, size=frame.shape, dtype=np.int16)
            noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(noisy, mode="RGB").save(
                src_dir / f"v_t{top_on}_b{bot_on}.jpg", format="JPEG", quality=70
            )

    def _forbid_fullres_active(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Full-res build_active_matrix should be skipped on fast-path")

    monkeypatch.setattr(analyzer_mod, "build_active_matrix", _forbid_fullres_active)

    arc_path = outputs_root / "jxl_jpeg_fastpath_hi_res.packng"
    stats = pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(
            compression_level=6,
            auto_split_scenes=False,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
    )
    assert stats.archive_bytes < stats.source_bytes

    with PackngArchive(arc_path) as arc:
        assert arc.verify_all() == 4
        scene = arc.manifest.scenes[0]
        assert scene.base_layer.codec == "jxl-jpeg"
        assert len(scene.layers) == 3
        assert len(scene.controls) >= 1
        comp = ArchiveCompositor(arc)
        res = comp.resolve_selection(
            0,
            {g.group_id: g.options[-1].option_id for g in scene.controls},
            lock_to_originals=True,
        )
        assert res.is_exact is True
        assert res.matched_variant_index is not None


def test_pack_inputs_pipelines_large_scene_factorization_and_encoding(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-scene large_idxs prefetch-factorizes Scene i+1 in background while encoding Scene i."""
    import threading

    import packng.analyzer as analyzer_mod
    from packng.models import PackProgress, ProgressMonitor

    src_dir = outputs_root / "ds_pipeline_large_scenes"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(51515)

    # 3 distinct-resolution scenes, each with 4 variants (>2 -> all in large_idxs)
    for s_idx, (w, h) in enumerate(((120, 120), (132, 120), (144, 120))):
        sub = src_dir / f"scene_{s_idx + 1}"
        sub.mkdir(parents=True, exist_ok=True)
        bg = rng.integers(50, 200, size=(h, w, 3), dtype=np.uint8)
        for v_idx in range(4):
            frame = bg.copy()
            if v_idx & 1:
                frame[10:40, 10:40] = (220, 40, 40)
            if v_idx & 2:
                frame[60:95, 50:90] = (40, 120, 230)
            Image.fromarray(frame, mode="RGB").save(sub / f"var_{v_idx + 1}.png")

    orig_factorize = analyzer_mod.factorize_scene
    main_tid = threading.get_ident()
    factorize_tids: dict[str, int] = {}

    def _tracking_factorize(
        scene_input: object,
        scene_id: str,
        config: PackConfig,
        pre_scan: object = None,
        on_progress: object = None,
    ) -> object:
        factorize_tids[scene_id] = threading.get_ident()
        return orig_factorize(
            scene_input,  # type: ignore[arg-type]
            scene_id,
            config,
            pre_scan=pre_scan,  # type: ignore[arg-type]
            on_progress=on_progress,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(analyzer_mod, "factorize_scene", _tracking_factorize)

    events: list[PackProgress] = []
    monitor = ProgressMonitor(on_progress=events.append)
    arc_pipelined = outputs_root / "pipeline_large_scenes_mt.packng"
    stats_mt = pack_inputs(
        [src_dir],
        arc_pipelined,
        PackConfig(
            compression_level=3,
            max_workers=4,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
        monitor=monitor,
    )
    assert stats_mt.scene_count == 3
    assert stats_mt.variant_count == 12
    assert factorize_tids["S000"] == main_tid
    assert factorize_tids["S001"] != main_tid
    assert factorize_tids["S002"] != main_tid
    assert any("Encoding layer" in e.message for e in events)

    # Verify byte-identical manifest/scene structure vs single-threaded path
    arc_single = outputs_root / "pipeline_large_scenes_st.packng"
    stats_st = pack_inputs(
        [src_dir],
        arc_single,
        PackConfig(
            compression_level=3,
            max_workers=1,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
    )
    assert stats_mt.layer_count == stats_st.layer_count
    with PackngArchive(arc_pipelined) as a_mt, PackngArchive(arc_single) as a_st:
        assert a_mt.verify_all() == 12
        assert [s.scene_id for s in a_mt.manifest.scenes] == [
            s.scene_id for s in a_st.manifest.scenes
        ]
        assert [len(s.controls) for s in a_mt.manifest.scenes] == [
            len(s.controls) for s in a_st.manifest.scenes
        ]


def test_verify_all_parallelizes_jxl_jpeg_layers_with_single_jxl_thread_and_detects_mismatch(
    outputs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify_all() decodes jxl-jpeg variants in parallel with jxl_threads=1 and checks SHA-256."""
    import threading
    from dataclasses import replace

    import packng.archive as archive_mod

    src_dir = outputs_root / "ds_verify_jxl_jpeg_parallel"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(70707)

    # 2 distinct-resolution regressing multi-variant JPEG scenes (4 variants each = 8 total)
    for s_idx, (w, h) in enumerate(((256, 256), (272, 256))):
        sub = src_dir / f"set_{s_idx + 1}"
        sub.mkdir(parents=True, exist_ok=True)
        bg = rng.integers(35, 220, size=(h, w, 3), dtype=np.uint8)
        for v_idx in range(4):
            frame = bg.copy()
            frame[20:80, 20 + v_idx * 45 : 60 + v_idx * 45] = (
                220 - v_idx * 40,
                70 + v_idx * 30,
                190,
            )
            noise = rng.integers(-6, 7, size=frame.shape, dtype=np.int16)
            noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(noisy, mode="RGB").save(
                sub / f"v_{v_idx + 1}.jpg", format="JPEG", quality=70
            )

    arc_path = outputs_root / "verify_jxl_jpeg_parallel.packng"
    pack_inputs(
        [src_dir],
        arc_path,
        PackConfig(
            compression_level=6,
            auto_split_scenes=False,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
    )

    orig_decode = archive_mod.decode_layer_pixels
    recorded_threads: list[int] = []
    recorded_tids: set[int] = set()
    main_tid = threading.get_ident()

    def _spy_decode(
        layer: object,
        payload: bytes,
        mask_bytes: bytes | None = None,
        jxl_threads: int = 0,
    ) -> object:
        recorded_threads.append(jxl_threads)
        recorded_tids.add(threading.get_ident())
        return orig_decode(layer, payload, mask_bytes, jxl_threads=jxl_threads)  # type: ignore[arg-type]

    monkeypatch.setattr(archive_mod, "decode_layer_pixels", _spy_decode)

    with PackngArchive(arc_path) as arc:
        assert all(s.base_layer.codec == "jxl-jpeg" for s in arc.manifest.scenes)
        assert arc.verify_all() == 8
        assert len(recorded_threads) == 8
        assert all(t == 1 for t in recorded_threads)
        assert any(tid != main_tid for tid in recorded_tids)

        # Tamper one variant's expected digest and confirm SHA-256 mismatch is raised
        s0 = arc.manifest.scenes[0]
        bad_v0 = replace(s0.variants[0], pixel_sha256="0" * 64)
        bad_s0 = replace(s0, variants=(bad_v0, *s0.variants[1:]))
        arc.manifest = replace(
            arc.manifest, scenes=(bad_s0, *arc.manifest.scenes[1:])
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            arc.verify_all()


def test_pack_inputs_split_subfolders_groups_only_top_level_subfolders_into_packages(
    outputs_root: Path,
) -> None:
    """split_subfolders=True packs each top-level subfolder (with nested children) into its own package."""
    src_root = outputs_root / "ds_top_level_subfolder_pkgs"
    alpha_root = src_root / "Alpha"
    alpha_nested = alpha_root / "Alt"
    beta_root = src_root / "Beta"
    alpha_nested.mkdir(parents=True, exist_ok=True)
    beta_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(62626)
    base_a = rng.integers(40, 210, size=(96, 96, 3), dtype=np.uint8)
    alt_a = base_a.copy()
    alt_a[16:48, 16:48] = (220, 50, 50)
    Image.fromarray(base_a, mode="RGB").save(alpha_root / "base.png")
    Image.fromarray(alt_a, mode="RGB").save(alpha_nested / "red_square.png")

    base_b = rng.integers(40, 210, size=(96, 96, 3), dtype=np.uint8)
    alt_b = base_b.copy()
    alt_b[40:80, 40:80] = (40, 120, 230)
    Image.fromarray(base_b, mode="RGB").save(beta_root / "base.png")
    Image.fromarray(alt_b, mode="RGB").save(beta_root / "blue_square.png")

    out_dir = outputs_root / "top_level_subfolder_pkgs_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = pack_inputs(
        [src_root],
        out_dir / "collection.packng",
        PackConfig(
            compression_level=3,
            split_subfolders=True,
            include_thumbnail=False,
            verify_after_pack=True,
        ),
    )

    out_paths = [Path(p) for p in stats.output_paths]
    assert sorted(p.name for p in out_paths) == ["Alpha.packng", "Beta.packng"]
    assert stats.variant_count == 4

    with PackngArchive(out_dir / "Alpha.packng") as arc_a:
        assert arc_a.verify_all() == 2
        assert len(arc_a.manifest.scenes) == 1
        rels_a = sorted(v.relative_path for v in arc_a.manifest.scenes[0].variants)
        assert rels_a == ["Alt/red_square.png", "base.png"]

    with PackngArchive(out_dir / "Beta.packng") as arc_b:
        assert arc_b.verify_all() == 2
        assert len(arc_b.manifest.scenes) == 1
        rels_b = sorted(v.relative_path for v in arc_b.manifest.scenes[0].variants)
        assert rels_b == ["base.png", "blue_square.png"]
