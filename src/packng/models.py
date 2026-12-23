"""Typed data models and JSON manifest serialization for PackNG."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import orjson

FORMAT_MAGIC: bytes = b"PACKNG/1\n"
FORMAT_VERSION: int = 1

CodecName = Literal["zstd-filtered", "png", "jxl-lossless", "jxl-jpeg"]
SUPPORTED_CODECS: tuple[CodecName, ...] = (
    "zstd-filtered",
    "png",
    "jxl-lossless",
    "jxl-jpeg",
)
PRIMARY_PIXEL_CODECS: tuple[CodecName, ...] = (
    "zstd-filtered",
    "png",
    "jxl-lossless",
)
LayerType = Literal["copy"]
LayerRole = Literal["base", "shared", "residual", "fixup"]
LayerMode = Literal["opaque", "masked_copy", "alpha_key"]
ControlKind = Literal["radio", "toggle"]
ExportMode = Literal["RGB", "RGBA", "L", "LA"]
DedupeReason = Literal["exact", "lower_res", "lossy_reencode"]

JsonScalar = str | int | float | bool | None
JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonDict = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class BBox:
    """Axis-aligned pixel bounding box inside a scene canvas."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"Invalid bounding box: x={self.x}, y={self.y}, "
                f"width={self.width}, height={self.height}"
            )

    @property
    def area(self) -> int:
        """Return total pixel area of the bounding box."""
        return self.width * self.height

    def to_dict(self) -> JsonDict:
        """Serialize bounding box to a JSON-compatible dictionary."""
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> BBox:
        """Deserialize a bounding box from a JSON dictionary.

        Args:
            data: Dictionary containing integer x, y, width, and height keys.

        Returns:
            Validated BBox instance.
        """
        return cls(
            x=_as_int(data["x"], "bbox.x"),
            y=_as_int(data["y"], "bbox.y"),
            width=_as_int(data["width"], "bbox.width"),
            height=_as_int(data["height"], "bbox.height"),
        )


@dataclass(frozen=True, slots=True)
class CanvasSpec:
    """Dimensions and internal storage channel layout for a scene."""

    width: int
    height: int
    storage_channels: int
    bit_depth: int = 8

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid canvas size: {self.width}x{self.height}")
        if self.storage_channels not in (3, 4):
            raise ValueError(
                f"storage_channels must be 3 or 4, got {self.storage_channels}"
            )
        if self.bit_depth != 8:
            raise ValueError(f"Only 8-bit depth is supported in v1, got {self.bit_depth}")

    def to_dict(self) -> JsonDict:
        """Serialize canvas specification to a dictionary."""
        return {
            "width": self.width,
            "height": self.height,
            "storage_channels": self.storage_channels,
            "bit_depth": self.bit_depth,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> CanvasSpec:
        """Deserialize a canvas specification from a dictionary."""
        return cls(
            width=_as_int(data["width"], "canvas.width"),
            height=_as_int(data["height"], "canvas.height"),
            storage_channels=_as_int(
                data["storage_channels"], "canvas.storage_channels"
            ),
            bit_depth=_as_int(data.get("bit_depth", 8), "canvas.bit_depth"),
        )


@dataclass(frozen=True, slots=True)
class MetadataRef:
    """Preserved per-variant image metadata with deduplicated binary blob hashes."""

    dpi: tuple[float, float] | None = None
    srgb: int | None = None
    gamma: float | None = None
    text: dict[str, str] = field(default_factory=dict)
    icc_blob: str | None = None
    exif_blob: str | None = None

    def to_dict(self) -> JsonDict:
        """Serialize metadata reference to a dictionary."""
        dpi_val: JsonValue = [self.dpi[0], self.dpi[1]] if self.dpi is not None else None
        text_val: JsonDict = {k: v for k, v in self.text.items()}
        return {
            "dpi": dpi_val,
            "srgb": self.srgb,
            "gamma": self.gamma,
            "text": text_val,
            "icc_blob": self.icc_blob,
            "exif_blob": self.exif_blob,
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> MetadataRef:
        """Deserialize metadata reference from a dictionary."""
        raw_dpi = data.get("dpi")
        dpi: tuple[float, float] | None = None
        if isinstance(raw_dpi, list) and len(raw_dpi) == 2:
            dpi = (_as_float(raw_dpi[0], "dpi[0]"), _as_float(raw_dpi[1], "dpi[1]"))
        raw_srgb = data.get("srgb")
        srgb = _as_int(raw_srgb, "srgb") if raw_srgb is not None else None
        raw_gamma = data.get("gamma")
        gamma = _as_float(raw_gamma, "gamma") if raw_gamma is not None else None
        raw_text = data.get("text")
        text: dict[str, str] = {}
        if isinstance(raw_text, dict):
            text = {str(k): str(v) for k, v in raw_text.items()}
        raw_icc = data.get("icc_blob")
        raw_exif = data.get("exif_blob")
        return cls(
            dpi=dpi,
            srgb=srgb,
            gamma=gamma,
            text=text,
            icc_blob=str(raw_icc) if raw_icc is not None else None,
            exif_blob=str(raw_exif) if raw_exif is not None else None,
        )


@dataclass(frozen=True, slots=True)
class LayerSpec:
    """Physical storage layer descriptor inside a scene."""

    layer_id: str
    layer_type: LayerType
    role: LayerRole
    codec: CodecName
    mode: LayerMode
    path: str
    mask_path: str | None
    bbox: BBox
    z_order: int
    pixel_count: int
    compressed_bytes: int
    support_variants: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.layer_type != "copy":
            raise ValueError(f"Unsupported layer_type in v1: {self.layer_type!r}")
        if self.codec not in SUPPORTED_CODECS:
            raise ValueError(f"Unsupported codec: {self.codec!r}")
        if self.mode not in ("opaque", "masked_copy", "alpha_key"):
            raise ValueError(f"Unsupported layer mode: {self.mode!r}")

    def to_dict(self) -> JsonDict:
        """Serialize layer specification to a dictionary."""
        return {
            "layer_id": self.layer_id,
            "layer_type": self.layer_type,
            "role": self.role,
            "codec": self.codec,
            "mode": self.mode,
            "path": self.path,
            "mask_path": self.mask_path,
            "bbox": self.bbox.to_dict(),
            "z_order": self.z_order,
            "pixel_count": self.pixel_count,
            "compressed_bytes": self.compressed_bytes,
            "support_variants": list(self.support_variants),
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> LayerSpec:
        """Deserialize layer specification from a dictionary."""
        layer_type = _as_str(data.get("layer_type", "copy"), "layer.layer_type")
        if layer_type != "copy":
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")
        role = _as_str(data["role"], "layer.role")
        if role not in ("base", "shared", "residual", "fixup"):
            raise ValueError(f"Unsupported layer role: {role!r}")
        codec = _as_str(data["codec"], "layer.codec")
        if codec not in SUPPORTED_CODECS:
            raise ValueError(f"Unsupported codec: {codec!r}")
        mode = _as_str(data["mode"], "layer.mode")
        if mode not in ("opaque", "masked_copy", "alpha_key"):
            raise ValueError(f"Unsupported layer mode: {mode!r}")
        raw_mask = data.get("mask_path")
        bbox_dict = _as_dict(data["bbox"], "layer.bbox")
        raw_support = _as_list(data["support_variants"], "layer.support_variants")
        return cls(
            layer_id=_as_str(data["layer_id"], "layer.layer_id"),
            layer_type="copy",
            role=role,  # type: ignore[arg-type]
            codec=codec,  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            path=_as_str(data["path"], "layer.path"),
            mask_path=str(raw_mask) if raw_mask is not None else None,
            bbox=BBox.from_dict(bbox_dict),
            z_order=_as_int(data["z_order"], "layer.z_order"),
            pixel_count=_as_int(data["pixel_count"], "layer.pixel_count"),
            compressed_bytes=_as_int(
                data["compressed_bytes"], "layer.compressed_bytes"
            ),
            support_variants=tuple(
                _as_int(v, "layer.support_variants[]") for v in raw_support
            ),
        )


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """Single original variant image reconstructed from base plus ordered layers."""

    variant_id: int
    relative_path: str
    source_format: str
    export_mode: ExportMode
    mtime_ns: int | None
    pixel_sha256: str
    layer_ids: tuple[str, ...]
    metadata: MetadataRef
    source_bytes: int | None = None

    def to_dict(self) -> JsonDict:
        """Serialize variant specification to a dictionary."""
        out: JsonDict = {
            "variant_id": self.variant_id,
            "relative_path": self.relative_path,
            "source_format": self.source_format,
            "export_mode": self.export_mode,
            "mtime_ns": self.mtime_ns,
            "pixel_sha256": self.pixel_sha256,
            "layer_ids": list(self.layer_ids),
            "metadata": self.metadata.to_dict(),
        }
        if self.source_bytes is not None:
            out["source_bytes"] = self.source_bytes
        return out

    @classmethod
    def from_dict(cls, data: JsonDict) -> VariantSpec:
        """Deserialize variant specification from a dictionary."""
        export_mode = _as_str(data["export_mode"], "variant.export_mode")
        if export_mode not in ("RGB", "RGBA", "L", "LA"):
            raise ValueError(f"Unsupported export_mode: {export_mode!r}")
        raw_mtime = data.get("mtime_ns")
        raw_layers = _as_list(data["layer_ids"], "variant.layer_ids")
        meta_dict = _as_dict(data.get("metadata", {}), "variant.metadata")
        raw_src_bytes = data.get("source_bytes")
        return cls(
            variant_id=_as_int(data["variant_id"], "variant.variant_id"),
            relative_path=_as_str(data["relative_path"], "variant.relative_path"),
            source_format=_as_str(data["source_format"], "variant.source_format"),
            export_mode=export_mode,  # type: ignore[arg-type]
            mtime_ns=_as_int(raw_mtime, "variant.mtime_ns")
            if raw_mtime is not None
            else None,
            pixel_sha256=_as_str(data["pixel_sha256"], "variant.pixel_sha256"),
            layer_ids=tuple(_as_str(v, "variant.layer_ids[]") for v in raw_layers),
            metadata=MetadataRef.from_dict(meta_dict),
            source_bytes=_as_int(raw_src_bytes, "variant.source_bytes")
            if raw_src_bytes is not None
            else None,
        )


@dataclass(frozen=True, slots=True)
class TraitOption:
    """Selectable option inside a logical UI control group."""

    option_id: str
    label: str
    support_variants: tuple[int, ...]
    preview_bbox: BBox | None = None

    def to_dict(self) -> JsonDict:
        """Serialize trait option to a dictionary."""
        return {
            "option_id": self.option_id,
            "label": self.label,
            "support_variants": list(self.support_variants),
            "preview_bbox": (
                self.preview_bbox.to_dict() if self.preview_bbox is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> TraitOption:
        """Deserialize trait option from a dictionary."""
        raw_support = _as_list(data["support_variants"], "option.support_variants")
        raw_bbox = data.get("preview_bbox")
        bbox = (
            BBox.from_dict(_as_dict(raw_bbox, "option.preview_bbox"))
            if raw_bbox is not None
            else None
        )
        return cls(
            option_id=_as_str(data["option_id"], "option.option_id"),
            label=_as_str(data["label"], "option.label"),
            support_variants=tuple(
                _as_int(v, "option.support_variants[]") for v in raw_support
            ),
            preview_bbox=bbox,
        )


@dataclass(frozen=True, slots=True)
class ControlGroup:
    """Inferred logical UI control (mutually exclusive radio group or toggle)."""

    group_id: str
    label: str
    kind: ControlKind
    options: tuple[TraitOption, ...]

    def to_dict(self) -> JsonDict:
        """Serialize control group to a dictionary."""
        return {
            "group_id": self.group_id,
            "label": self.label,
            "kind": self.kind,
            "options": [opt.to_dict() for opt in self.options],
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> ControlGroup:
        """Deserialize control group from a dictionary."""
        kind = _as_str(data["kind"], "control.kind")
        if kind not in ("radio", "toggle"):
            raise ValueError(f"Unsupported control kind: {kind!r}")
        raw_opts = _as_list(data["options"], "control.options")
        return cls(
            group_id=_as_str(data["group_id"], "control.group_id"),
            label=_as_str(data["label"], "control.label"),
            kind=kind,  # type: ignore[arg-type]
            options=tuple(
                TraitOption.from_dict(_as_dict(o, "control.options[]"))
                for o in raw_opts
            ),
        )


@dataclass(frozen=True, slots=True)
class SceneSpec:
    """Root scene owning an isolated canvas, layer stack, variants, and UI controls."""

    scene_id: str
    label: str
    canvas: CanvasSpec
    base_layer: LayerSpec
    layers: tuple[LayerSpec, ...]
    variants: tuple[VariantSpec, ...]
    controls: tuple[ControlGroup, ...]

    def layer_map(self) -> dict[str, LayerSpec]:
        """Return mapping from layer_id to LayerSpec including base_layer."""
        mapping = {self.base_layer.layer_id: self.base_layer}
        for layer in self.layers:
            mapping[layer.layer_id] = layer
        return mapping

    @property
    def packed_bytes(self) -> int:
        """Return combined compressed payload bytes of base and all delta layers."""
        return self.base_layer.compressed_bytes + sum(
            layer.compressed_bytes for layer in self.layers
        )

    @property
    def source_bytes(self) -> int | None:
        """Return combined original file bytes for variants in this scene, if recorded."""
        if not self.variants or any(v.source_bytes is None for v in self.variants):
            return None
        return sum(v.source_bytes for v in self.variants if v.source_bytes is not None)

    def to_dict(self) -> JsonDict:
        """Serialize scene specification to a dictionary."""
        return {
            "scene_id": self.scene_id,
            "label": self.label,
            "canvas": self.canvas.to_dict(),
            "base_layer": self.base_layer.to_dict(),
            "layers": [layer.to_dict() for layer in self.layers],
            "variants": [variant.to_dict() for variant in self.variants],
            "controls": [ctrl.to_dict() for ctrl in self.controls],
        }

    @classmethod
    def from_dict(cls, data: JsonDict) -> SceneSpec:
        """Deserialize scene specification from a dictionary."""
        raw_layers = _as_list(data["layers"], "scene.layers")
        raw_variants = _as_list(data["variants"], "scene.variants")
        raw_controls = _as_list(data.get("controls", []), "scene.controls")
        return cls(
            scene_id=_as_str(data["scene_id"], "scene.scene_id"),
            label=_as_str(data["label"], "scene.label"),
            canvas=CanvasSpec.from_dict(_as_dict(data["canvas"], "scene.canvas")),
            base_layer=LayerSpec.from_dict(
                _as_dict(data["base_layer"], "scene.base_layer")
            ),
            layers=tuple(
                LayerSpec.from_dict(_as_dict(item, "scene.layers[]"))
                for item in raw_layers
            ),
            variants=tuple(
                VariantSpec.from_dict(_as_dict(item, "scene.variants[]"))
                for item in raw_variants
            ),
            controls=tuple(
                ControlGroup.from_dict(_as_dict(item, "scene.controls[]"))
                for item in raw_controls
            ),
        )


@dataclass(frozen=True, slots=True)
class ArchiveManifest:
    """Root manifest stored in manifest.json inside every .packng archive."""

    format_version: int
    created_utc: str
    generator: str
    scenes: tuple[SceneSpec, ...]
    metadata_blobs: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.format_version != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported PackNG format version {self.format_version}; "
                f"expected {FORMAT_VERSION}"
            )
        if not self.scenes:
            raise ValueError("ArchiveManifest must contain at least one scene")

    @property
    def total_variants(self) -> int:
        """Return total number of variants across all scenes."""
        return sum(len(scene.variants) for scene in self.scenes)

    @property
    def total_layers(self) -> int:
        """Return total number of physical layers (base + deltas) across all scenes."""
        return sum(1 + len(scene.layers) for scene in self.scenes)

    def to_json_bytes(self) -> bytes:
        """Serialize manifest to canonical UTF-8 JSON bytes."""
        payload: JsonDict = {
            "format_version": self.format_version,
            "created_utc": self.created_utc,
            "generator": self.generator,
            "metadata_blobs": {k: v for k, v in sorted(self.metadata_blobs.items())},
            "scenes": [scene.to_dict() for scene in self.scenes],
        }
        return orjson.dumps(payload, option=orjson.OPT_INDENT_2)

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> ArchiveManifest:
        """Parse and validate an ArchiveManifest from UTF-8 JSON bytes.

        Args:
            raw: UTF-8 JSON bytes read from manifest.json.

        Returns:
            Validated ArchiveManifest instance.

        Raises:
            ValueError: If JSON is malformed or violates format invariants.
        """
        try:
            loaded = orjson.loads(raw)
        except orjson.JSONDecodeError as exc:
            raise ValueError(f"Malformed manifest.json: {exc}") from exc
        data = _as_dict(loaded, "manifest")
        raw_blobs = _as_dict(data.get("metadata_blobs", {}), "manifest.metadata_blobs")
        raw_scenes = _as_list(data["scenes"], "manifest.scenes")
        return cls(
            format_version=_as_int(data["format_version"], "manifest.format_version"),
            created_utc=_as_str(data["created_utc"], "manifest.created_utc"),
            generator=_as_str(data["generator"], "manifest.generator"),
            scenes=tuple(
                SceneSpec.from_dict(_as_dict(s, "manifest.scenes[]"))
                for s in raw_scenes
            ),
            metadata_blobs={str(k): str(v) for k, v in raw_blobs.items()},
        )


@dataclass(frozen=True, slots=True)
class PackConfig:
    """Configuration options controlling scene splitting, factorization, and codecs."""

    codec: CodecName = "zstd-filtered"
    compression_level: int = 16
    zstd_workers: int = 0
    auto_split_scenes: bool = True
    split_subfolders: bool = False
    split_packages: bool = False
    scene_diff_threshold: float = 0.95
    scene_edge_threshold: float = 0.45
    min_shared_savings: int = 1024
    ram_budget_bytes: int = 4096 * 1024 * 1024
    include_thumbnail: bool = True
    verify_after_pack: bool = True
    fail_on_regression: bool = False
    jpeg_transcode: bool = True
    dedupe_exact: bool = True
    dedupe_lower_res: bool = True
    dedupe_lossy_reencodes: bool = True
    max_workers: int | None = None
    temp_dir: str | None = None

    def __post_init__(self) -> None:
        if self.codec not in PRIMARY_PIXEL_CODECS:
            raise ValueError(f"Unsupported pack pixel codec: {self.codec!r}")
        if not 0.0 <= self.scene_diff_threshold <= 1.0:
            raise ValueError("scene_diff_threshold must be between 0.0 and 1.0")
        if not -1.0 <= self.scene_edge_threshold <= 1.0:
            raise ValueError("scene_edge_threshold must be between -1.0 and 1.0")
        if self.min_shared_savings < 1:
            raise ValueError("min_shared_savings must be >= 1")
        if self.ram_budget_bytes < 1024 * 1024:
            raise ValueError("ram_budget_bytes must be >= 1 MiB")


@dataclass(frozen=True, slots=True)
class UnpackConfig:
    """Configuration options for unpacking variants from a .packng archive."""

    output_format: Literal["png", "jpg"] = "png"
    jpeg_quality: int = 95
    png_compress_level: int = 6
    scene_filter: tuple[str, ...] | None = None
    variant_filter: tuple[str, ...] | None = None
    verify: bool = True
    restore_mtime: bool = True


@dataclass(frozen=True, slots=True)
class CuratedDuplicate:
    """Input image omitted during packing because an identical or higher-quality copy was kept."""

    skipped_path: str
    kept_path: str
    reason: DedupeReason
    skipped_size: tuple[int, int]
    kept_size: tuple[int, int]
    skipped_bytes: int = 0


@dataclass(frozen=True, slots=True)
class PackStats:
    """Summary metrics produced by packing a .packng archive."""

    scene_count: int
    variant_count: int
    layer_count: int
    skipped_non_images: int
    source_bytes: int
    archive_bytes: int
    elapsed_seconds: float
    size_regression: bool
    warning_message: str | None = None
    curated_duplicates: tuple[CuratedDuplicate, ...] = ()
    output_paths: tuple[str, ...] = ()

    @property
    def curated_count(self) -> int:
        """Return total number of curated duplicate input images."""
        return len(self.curated_duplicates)

    @property
    def compression_ratio(self) -> float:
        """Return source_bytes / archive_bytes compression factor."""
        if self.archive_bytes <= 0:
            return 0.0
        return self.source_bytes / self.archive_bytes

    @property
    def space_saved_percent(self) -> float:
        """Return percentage of original disk space saved."""
        if self.source_bytes <= 0:
            return 0.0
        return (1.0 - self.archive_bytes / self.source_bytes) * 100.0


@dataclass(frozen=True, slots=True)
class BatchItemResult:
    """Outcome of packing one directory inside packng batch."""

    source_dir: str
    output_path: str
    stats: PackStats | None
    error: str | None = None


class PackCancelledError(RuntimeError):
    """Raised when an in-progress pack operation is cancelled by the caller."""


@dataclass(frozen=True, slots=True)
class PackProgress:
    """Dual-bar progress snapshot emitted during packing and verification."""

    overall_done: int
    overall_total: int
    step_done: int
    step_total: int
    phase: str
    message: str
    step_is_percent: bool = False


@dataclass(frozen=True, slots=True)
class ProgressMonitor:
    """Optional progress reporter and cooperative cancellation handle for packing."""

    on_progress: Callable[[PackProgress], None] | None = None
    cancel_event: threading.Event | None = None

    def check_cancelled(self) -> None:
        """Raise PackCancelledError if cooperative cancellation was requested."""
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise PackCancelledError("Packing cancelled by user.")

    def emit(self, progress: PackProgress) -> None:
        """Emit a progress update after checking for cancellation."""
        self.check_cancelled()
        if self.on_progress is not None:
            self.on_progress(progress)


_GENERIC_OPTION_RE = re.compile(r"^Option\s+\d+$")


def reorder_control_options(
    group: ControlGroup,
    new_order: list[int] | tuple[int, ...],
) -> ControlGroup:
    """Reorder options within a ControlGroup and renumber option IDs O00..O0N.

    Preserves all custom or filename-derived option labels. When a radio group's
    generic ``Default`` / ``Option N`` placeholders change slots, refreshes only
    those placeholder names so index 0 stays ``Default`` and generic entries keep
    sequential numbering.

    Args:
        group: ControlGroup whose options are being reordered.
        new_order: Permutation of ``range(len(group.options))``.

    Returns:
        Updated ControlGroup with reordered options and sequential ``option_id``s.

    Raises:
        ValueError: If ``new_order`` is not a valid permutation of option indices.
    """
    n = len(group.options)
    if len(new_order) != n or set(new_order) != set(range(n)):
        raise ValueError(
            f"new_order must be a permutation of 0..{n - 1}, got {list(new_order)}"
        )

    old_opts = group.options
    reordered = [old_opts[idx] for idx in new_order]

    updated: list[TraitOption] = []
    for new_pos, opt in enumerate(reordered):
        label = opt.label
        if group.kind == "radio":
            if new_pos == 0 and _GENERIC_OPTION_RE.match(label):
                label = "Default"
            elif new_pos > 0 and (
                label == "Default" or _GENERIC_OPTION_RE.match(label)
            ):
                label = f"Option {new_pos + 1}"
        updated.append(replace(opt, option_id=f"O{new_pos:02d}", label=label))
    return replace(group, options=tuple(updated))


@dataclass(frozen=True, slots=True)
class ControlSection:
    """Visual control section: either one radio group or the combined On/Off Toggles block."""

    kind: Literal["radio", "toggles"]
    groups: tuple[ControlGroup, ...]


def is_binary_toggle(group: ControlGroup) -> bool:
    """Return True when ``group`` is a 2-state ON/OFF toggle control."""
    return group.kind == "toggle" and len(group.options) == 2


def group_essential_controls(
    essential: tuple[ControlGroup, ...],
) -> tuple[ControlSection, ...]:
    """Consolidate all 2-state essential toggles into one On/Off Toggles section.

    Preserves the position of the first toggle relative to radio groups so
    top-down priority ordering matches the displayed UI sections.

    Args:
        essential: Ordered tuple of essential scene ControlGroup objects.

    Returns:
        Ordered tuple of ControlSection objects.
    """
    toggles = tuple(ctrl for ctrl in essential if is_binary_toggle(ctrl))
    sections: list[ControlSection] = []
    toggles_inserted = False
    for ctrl in essential:
        if is_binary_toggle(ctrl):
            if not toggles_inserted:
                sections.append(ControlSection(kind="toggles", groups=toggles))
                toggles_inserted = True
        else:
            sections.append(ControlSection(kind="radio", groups=(ctrl,)))
    return tuple(sections)


def flatten_control_sections(
    sections: tuple[ControlSection, ...] | list[ControlSection],
) -> tuple[ControlGroup, ...]:
    """Flatten visual control sections back into an ordered tuple of ControlGroups.

    Args:
        sections: Sequence of ControlSection objects.

    Returns:
        Flattened tuple of ControlGroup objects.
    """
    return tuple(group for sec in sections for group in sec.groups)


def invert_toggle_group(group: ControlGroup) -> ControlGroup:
    """Swap OFF (O00) and ON (O01) states of a 2-state toggle group.

    When the OFF option uses the generic ``Default`` label and the ON option
    carries a distinct label, keeps ``Default`` on slot 0 (OFF) and preserves
    the active toggle label on slot 1 (ON).

    Args:
        group: 2-state toggle ControlGroup to invert.

    Returns:
        Updated ControlGroup with swapped option support and preserved IDs.

    Raises:
        ValueError: If ``group`` does not have exactly 2 options.
    """
    if len(group.options) != 2:
        raise ValueError(
            f"invert_toggle_group requires exactly 2 options, got {len(group.options)}"
        )
    opt_off, opt_on = group.options
    if opt_off.label == "Default" and opt_on.label != "Default":
        new_off = replace(opt_on, option_id="O00", label="Default")
        new_on = replace(opt_off, option_id="O01", label=opt_on.label)
    else:
        new_off = replace(opt_on, option_id="O00")
        new_on = replace(opt_off, option_id="O01")
    return replace(group, options=(new_off, new_on))


def move_control_section(
    essential: tuple[ControlGroup, ...],
    section_idx: int,
    delta: int,
) -> tuple[ControlGroup, ...]:
    """Move a radio group or the entire On/Off Toggles section by ``delta`` slots.

    Args:
        essential: Current essential controls tuple.
        section_idx: Zero-based index into ``group_essential_controls(essential)``.
        delta: Relative slot offset (e.g., ``-1`` for up, ``+1`` for down).

    Returns:
        Reordered essential controls tuple (unchanged if target is out of range).
    """
    sections = list(group_essential_controls(essential))
    target = section_idx + delta
    if not (0 <= section_idx < len(sections) and 0 <= target < len(sections)):
        return essential
    sections[section_idx], sections[target] = sections[target], sections[section_idx]
    return flatten_control_sections(sections)


def move_toggle_within_section(
    essential: tuple[ControlGroup, ...],
    group_id: str,
    delta: int,
) -> tuple[ControlGroup, ...]:
    """Move one toggle up or down inside the consolidated On/Off Toggles section.

    Args:
        essential: Current essential controls tuple.
        group_id: Identifier of the toggle group to move.
        delta: Relative offset within the toggles section (``-1`` or ``+1``).

    Returns:
        Updated essential controls tuple (unchanged if move is out of bounds).
    """
    sections = list(group_essential_controls(essential))
    for sec_idx, sec in enumerate(sections):
        if sec.kind != "toggles":
            continue
        toggles = list(sec.groups)
        pos = next((i for i, g in enumerate(toggles) if g.group_id == group_id), -1)
        target = pos + delta
        if pos < 0 or not (0 <= target < len(toggles)):
            return essential
        toggles[pos], toggles[target] = toggles[target], toggles[pos]
        sections[sec_idx] = ControlSection(kind="toggles", groups=tuple(toggles))
        return flatten_control_sections(sections)
    return essential


def apply_default_variant_to_controls(
    controls: tuple[ControlGroup, ...],
    variant_idx: int,
) -> tuple[ControlGroup, ...]:
    """Anchor every control group so ``variant_idx`` is option 0 (Default / OFF).

    Moves ``variant_idx``'s active option to slot 0 in every radio group and
    orients every 2-state toggle so ``variant_idx`` is the OFF (``O00``) state,
    requiring zero pixel re-encoding.

    Args:
        controls: Scene control groups to re-anchor.
        variant_idx: Zero-based variant index chosen as the default/starting image.

    Returns:
        Updated tuple of ControlGroup objects anchored on ``variant_idx``.
    """
    updated: list[ControlGroup] = []
    for group in controls:
        match_pos = next(
            (
                idx
                for idx, opt in enumerate(group.options)
                if variant_idx in opt.support_variants
            ),
            -1,
        )
        if match_pos <= 0:
            updated.append(group)
            continue
        new_order = [match_pos] + [
            idx for idx in range(len(group.options)) if idx != match_pos
        ]
        updated.append(reorder_control_options(group, new_order))
    return tuple(updated)


def _natural_path_key(text: str) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r"(\d+)", text.casefold())
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part) for part in parts if part
    )


def suggest_moved_option_label(relative_path: str) -> str:
    """Derive a concise default option label from a moved variant's filename.

    Args:
        relative_path: Variant relative path stored in the manifest.

    Returns:
        Clean display label suitable for a radio option or toggle.
    """
    stem = Path(relative_path).stem.strip()
    if not stem:
        return "Moved Variant"
    tokens = [tok for tok in re.split(r"[\s_\-]+", stem) if tok]
    if len(tokens) == 2 and tokens[0].isdigit() and not tokens[1].isdigit():
        return tokens[1]
    return stem


def _next_unique_group_id(controls: tuple[ControlGroup, ...]) -> str:
    existing = {ctrl.group_id for ctrl in controls}
    idx = len(controls)
    while f"G{idx:02d}" in existing:
        idx += 1
    return f"G{idx:02d}"


def _next_unique_layer_id(scene: SceneSpec, existing: set[str]) -> str:
    idx = len(scene.layers) + 1
    while f"{scene.scene_id}_M{idx:04d}" in existing:
        idx += 1
    lid = f"{scene.scene_id}_M{idx:04d}"
    existing.add(lid)
    return lid


def merge_singleton_scene_into_manifest(
    manifest: ArchiveManifest,
    source_scene_idx: int,
    target_scene_idx: int,
    target_group_id: str | None = None,
    option_label: str | None = None,
) -> tuple[ArchiveManifest, int, int]:
    """Merge a single-variant scene into a same-resolution target scene without re-encoding.

    Reuses the source scene's compressed opaque base layer directly as a full-canvas
    layer inside the target scene so bit-exact SHA-256 verification is preserved with
    zero pixel recompression.

    Args:
        manifest: Current ArchiveManifest.
        source_scene_idx: Index of the 1-variant scene to move and remove.
        target_scene_idx: Index of the destination scene (must match canvas dimensions).
        target_group_id: Existing radio group_id in the target scene to join, or None
            to create a new top-level On/Off toggle that overrides the scene when enabled.
        option_label: Optional display label for the new option or toggle.

    Returns:
        Tuple of (updated ArchiveManifest, updated target_scene_idx, new variant_idx).

    Raises:
        ValueError: If scene indices are invalid, source has != 1 variant, canvas
            dimensions differ, or target_group_id is not a valid radio group.
    """
    num_scenes = len(manifest.scenes)
    if not (0 <= source_scene_idx < num_scenes) or not (
        0 <= target_scene_idx < num_scenes
    ):
        raise ValueError("Source or target scene index is out of range")
    if source_scene_idx == target_scene_idx:
        raise ValueError("Source and target scene must be different")

    src = manifest.scenes[source_scene_idx]
    dst = manifest.scenes[target_scene_idx]
    if len(src.variants) != 1:
        raise ValueError(
            f"Only 1-variant scenes can be merged without re-encoding, "
            f"got {len(src.variants)} variants"
        )
    if (src.canvas.width, src.canvas.height) != (dst.canvas.width, dst.canvas.height):
        raise ValueError(
            f"Canvas dimensions must match ({src.canvas.width}x{src.canvas.height} "
            f"!= {dst.canvas.width}x{dst.canvas.height})"
        )

    if target_group_id is not None:
        tgt_grp = next(
            (c for c in dst.controls if c.group_id == target_group_id), None
        )
        if tgt_grp is None:
            raise ValueError(
                f"Target group {target_group_id!r} not found in scene {dst.scene_id}"
            )
        if tgt_grp.kind != "radio":
            raise ValueError(
                f"Target group {target_group_id!r} must be a radio group, got {tgt_grp.kind!r}"
            )

    src_var = src.variants[0]
    n_old = len(dst.variants)
    v_new = n_old
    clean_label = (
        option_label.strip()
        if option_label is not None and option_label.strip()
        else suggest_moved_option_label(src_var.relative_path)
    )

    existing_lids = {dst.base_layer.layer_id, *(lyr.layer_id for lyr in dst.layers)}
    max_z = max((lyr.z_order for lyr in dst.layers), default=-1)

    moved_layers: list[LayerSpec] = []
    moved_base_id = _next_unique_layer_id(dst, existing_lids)
    max_z += 1
    moved_base = replace(
        src.base_layer,
        layer_id=moved_base_id,
        role="residual",
        z_order=max_z,
        support_variants=(v_new,),
    )
    moved_layers.append(moved_base)

    src_lmap = src.layer_map()
    for orig_lid in src_var.layer_ids:
        orig_lyr = src_lmap[orig_lid]
        max_z += 1
        moved_layers.append(
            replace(
                orig_lyr,
                layer_id=_next_unique_layer_id(dst, existing_lids),
                role="residual",
                z_order=max_z,
                support_variants=(v_new,),
            )
        )

    new_var = replace(
        src_var,
        variant_id=v_new,
        layer_ids=tuple(lyr.layer_id for lyr in moved_layers),
    )
    new_variants = (*dst.variants, new_var)
    new_layers = (*dst.layers, *moved_layers)
    new_canvas = replace(
        dst.canvas,
        storage_channels=max(dst.canvas.storage_channels, src.canvas.storage_channels),
    )

    new_controls = _integrate_moved_variant_controls(
        dst,
        v_new=v_new,
        src_relative_path=src_var.relative_path,
        preview_bbox=moved_base.bbox,
        target_group_id=target_group_id,
        option_label=clean_label,
    )

    updated_dst = replace(
        dst,
        canvas=new_canvas,
        layers=new_layers,
        variants=new_variants,
        controls=new_controls,
    )
    new_scenes = [
        updated_dst if idx == target_scene_idx else sc
        for idx, sc in enumerate(manifest.scenes)
        if idx != source_scene_idx
    ]
    new_target_idx = (
        target_scene_idx - 1 if source_scene_idx < target_scene_idx else target_scene_idx
    )
    return replace(manifest, scenes=tuple(new_scenes)), new_target_idx, v_new


def _integrate_moved_variant_controls(
    dst: SceneSpec,
    *,
    v_new: int,
    src_relative_path: str,
    preview_bbox: BBox,
    target_group_id: str | None,
    option_label: str,
) -> tuple[ControlGroup, ...]:
    n_old = len(dst.variants)
    updated_existing: list[ControlGroup] = []
    for grp in dst.controls:
        if grp.group_id == target_group_id:
            opts = list(grp.options)
            new_opt = TraitOption(
                option_id=f"O{len(opts):02d}",
                label=option_label,
                support_variants=(v_new,),
                preview_bbox=preview_bbox,
            )
            single_positions = [
                i for i, o in enumerate(opts) if len(o.support_variants) == 1
            ]
            if single_positions:
                src_key = _natural_path_key(src_relative_path)
                insert_at = single_positions[-1] + 1
                for pos in single_positions:
                    v_ref = opts[pos].support_variants[0]
                    ref_key = _natural_path_key(dst.variants[v_ref].relative_path)
                    if src_key < ref_key:
                        insert_at = pos
                        break
                opts.insert(insert_at, new_opt)
            else:
                opts.append(new_opt)
            renumbered = tuple(
                replace(opt, option_id=f"O{i:02d}") for i, opt in enumerate(opts)
            )
            updated_existing.append(replace(grp, options=renumbered))
        elif grp.options:
            opt0 = grp.options[0]
            new_opt0 = replace(opt0, support_variants=(*opt0.support_variants, v_new))
            updated_existing.append(replace(grp, options=(new_opt0, *grp.options[1:])))
        else:
            updated_existing.append(grp)

    if target_group_id is None:
        new_gid = _next_unique_group_id(dst.controls)
        new_toggle = ControlGroup(
            group_id=new_gid,
            label=option_label,
            kind="toggle",
            options=(
                TraitOption(
                    option_id="O00",
                    label="Default",
                    support_variants=tuple(range(n_old)),
                    preview_bbox=None,
                ),
                TraitOption(
                    option_id="O01",
                    label=option_label,
                    support_variants=(v_new,),
                    preview_bbox=preview_bbox,
                ),
            ),
        )
        return (new_toggle, *updated_existing)

    return tuple(updated_existing)


def infer_default_variant_index(
    controls: tuple[ControlGroup, ...],
    num_variants: int,
) -> int | None:
    """Return the variant index matched when all essential groups select option 0.

    Args:
        controls: Scene control groups.
        num_variants: Total number of variants in the scene.

    Returns:
        Matching variant index, or None if no single variant matches all option-0s.
    """
    if num_variants <= 0:
        return None
    dep_ids = find_dependent_group_ids(num_variants, controls)
    candidates = set(range(num_variants))
    for group in controls:
        if group.group_id in dep_ids or not group.options:
            continue
        candidates &= set(group.options[0].support_variants)
        if not candidates:
            return None
    return min(candidates)


def find_dependent_group_ids(
    num_variants: int, controls: tuple[ControlGroup, ...] | list[ControlGroup]
) -> frozenset[str]:
    """Identify groups whose option is uniquely determined by the remaining groups.

    Args:
        num_variants: Total number of variants in the scene.
        controls: Sequence of ControlGroup objects.

    Returns:
        Frozenset of group_ids representing redundant overlap/auto-correction groups.
    """
    if num_variants <= 1 or len(controls) <= 1:
        return frozenset()

    essential = list(controls)
    full_distinct = _count_distinct_variant_tuples(num_variants, essential)
    dependent_ids: list[str] = []

    changed = True
    while changed and len(essential) > 1:
        changed = False
        order = sorted(
            range(len(essential)),
            key=lambda i: (
                len(essential[i].options),
                _count_distinct_variant_tuples(num_variants, [essential[i]]),
                -i,
            ),
        )
        for idx in order:
            without = essential[:idx] + essential[idx + 1 :]
            if _count_distinct_variant_tuples(num_variants, without) == full_distinct:
                dependent_ids.append(essential.pop(idx).group_id)
                changed = True
                break

    return frozenset(dependent_ids)


def _count_distinct_variant_tuples(
    num_variants: int, groups: list[ControlGroup]
) -> int:
    sigs: list[tuple[int, ...]] = [() for _ in range(num_variants)]
    for grp in groups:
        opt_for_v = [-1] * num_variants
        for opt_idx, opt in enumerate(grp.options):
            for v_idx in opt.support_variants:
                if 0 <= v_idx < num_variants:
                    opt_for_v[v_idx] = opt_idx
        sigs = [sig + (opt_for_v[i],) for i, sig in enumerate(sigs)]
    return len(set(sigs))


def _as_int(value: JsonValue, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer for {field_name}, got {type(value).__name__}")
    return value


def _as_float(value: JsonValue, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected float for {field_name}, got {type(value).__name__}")
    return float(value)


def _as_str(value: JsonValue, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Expected string for {field_name}, got {type(value).__name__}")
    return value


def _as_dict(value: JsonValue, field_name: str) -> JsonDict:
    if not isinstance(value, dict):
        raise ValueError(f"Expected object for {field_name}, got {type(value).__name__}")
    return value


def _as_list(value: JsonValue, field_name: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError(f"Expected array for {field_name}, got {type(value).__name__}")
    return value
