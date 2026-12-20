"""End-to-end tests for packing, verification, unpacking, manifest edits, batch, and ORA."""

from __future__ import annotations

import os
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from packng.analyzer import ScannedVariantInfo
from packng.archive import (
    _STREAM_ZIP_SCENE_WINDOW,
    PackngArchive,
    _EncodedLayerResult,
    _EncodedSceneBundle,
    _StreamingArchiveWriter,
    export_ora,
    pack_batch,
    pack_inputs,
    unpack_archive,
    update_manifest,
    verify_archive,
)
from packng.io_image import (
    RawMetadata,
    compute_pixel_sha256,
    discover_images,
    load_image,
)
from packng.models import BBox, CanvasSpec, LayerSpec, PackConfig, UnpackConfig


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
