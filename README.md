# PackNG

**PackNG** is a lossless multi-scene layered image archiver, open container format (`.packng`), and interactive desktop viewer built for combinatorial artwork variants, visual novel CG sets, and sequential story progressions.

## Highlights

- **100% Bit-Exact Lossless Reconstruction**: Every packed variant is verified against its canonical SHA-256 pixel digest on pack, verify, and unpack, while preserving original filenames, relative folder structure, `mtime` timestamps, and PNG metadata (`DPI`, `ICC`, `EXIF`, `sRGB`, `gamma`, `tEXt`/`iTXt`).
- **Exact Pixel-Partition Factorization**: Uses vectorized multi-word support bitmasks and Z-order occlusion merging to factorize combinatorial traits (e.g., Outfits x Expressions x Accessories) and sequential story progressions (reconstructing clean modal backgrounds) without filename heuristics.
- **Multi-Scene Portable Format (`SPEC.md`)**: Standard `ZIP_STORED` archive with a root `scenes[]` JSON manifest, strictly masked-copy layers (`layer_type = "copy"`), and selectable `zstd-filtered` (`.zstf`) or `png` codecs. See [SPEC.md](SPEC.md) and `conformance/` for cross-language implementation details.
- **Interactive `PySide6` Viewer**: Smooth pan/zoom, `Page Up`/`Page Down` preset navigation, auto-inferred radio/toggle groups with in-memory visual preview swatches, default **Lock to Original Variants** snapping with optional **Unlock Custom Mix** (strictly per-scene), and fast manifest-only group/option renaming without pixel re-encoding.

## Installation

```powershell
# Core library and CLI (no GUI dependency)
pip install -e .

# With PySide6 desktop viewer and development tools
pip install -e ".[viewer,dev]"
```

## CLI Usage

```powershell
# Pack a folder (automatically handles subfolders, mismatched resolutions, and scene splitting)
packng pack ./my_art_set -o my_art_set.packng

# Pack with standard PNG payloads instead of ZSTF
packng pack ./my_art_set -o my_art_set.packng --codec png

# Batch-pack a directory containing multiple art-set subfolders
packng batch ./art_sets_root -o ./packed_archives

# Inspect archive scenes, compression ratio, and inferred controls
packng info my_art_set.packng --layers

# Verify 100% SHA-256 pixel integrity across all scenes and variants
packng verify my_art_set.packng

# Unpack losslessly to PNG (restoring relative subfolder paths and original mtime)
packng unpack my_art_set.packng -o ./restored

# Export a scene to OpenRaster (.ora) for Krita/GIMP
packng export-ora my_art_set.packng -o my_art_set.ora --scene 0

# Launch the interactive desktop viewer
packng view my_art_set.packng
```

## Viewer Shortcuts

- `Page Up` / `Page Down` or `Left` / `Right`: Step through original variants across scenes
- Mouse wheel: Cursor-anchored zoom (automatically switches to nearest-neighbor past 200%)
- Click + drag: Pan canvas
- `F` or `0`: Fit image to window
- `1`: Actual pixels (1:1)
- `Ctrl+O`: Open `.packng` archive
- `Ctrl+S`: Export current view as lossless PNG
- `Ctrl+Shift+S`: Batch unpack all variants
