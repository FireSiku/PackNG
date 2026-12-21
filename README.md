# PackNG

**PackNG** is a lossless multi-scene layered image archiver, open container format (`.packng`), and interactive desktop viewer built for combinatorial artwork variants, visual novel CG sets, and sequential story progressions.

## Highlights

- **100% Bit-Exact Lossless Reconstruction**: Every packed variant is verified against its canonical SHA-256 pixel digest on pack, verify, and unpack, while preserving original filenames, relative folder structure, `mtime` timestamps, and PNG metadata (`DPI`, `ICC`, `EXIF`, `sRGB`, `gamma`, `tEXt`/`iTXt`).
- **Exact Pixel-Partition Factorization**: Uses vectorized multi-word support bitmasks and Z-order occlusion merging to factorize combinatorial traits (e.g., Outfits x Expressions x Accessories) and sequential story progressions (reconstructing clean modal backgrounds) without filename heuristics.
- **Multi-Scene Portable Format (`SPEC.md`)**: Standard `ZIP_STORED` archive with a root `scenes[]` JSON manifest, strictly masked-copy layers (`layer_type = "copy"`), and selectable `zstd-filtered` (`.zstf`), `jxl-lossless` (`.jxl`), or `png` codecs. See [SPEC.md](SPEC.md) and `conformance/` for cross-language implementation details.
- **Interactive `PySide6` Viewer & In-Viewer Packager**: Smooth pan/zoom, `Page Up`/`Page Down` preset navigation, auto-inferred radio/toggle groups with visual preview swatches and region highlights, built-in folder packager and Naming Review Wizard, Windows `.packng` file association, default **Lock to Original Variants** snapping with optional **Unlock Custom Mix** (strictly per-scene), and fast manifest-only label editing without pixel re-encoding.

## Installation

### Windows Standalone Bundle (No Python Required)

Download `PackNG-<version>-win64.zip` from GitHub Releases and extract it anywhere:

- Run **`PackNGViewer.exe`** for the desktop viewer and built-in packager (you can associate `.packng` files from the startup prompt or **Settings** menu).
- Run **`packng.exe`** from PowerShell or Command Prompt for the CLI.

### From Source with Python (`>= 3.11`)

```powershell
# Desktop viewer + CLI (recommended)
pip install ".[viewer]"

# Equivalent using requirements.txt
pip install -r requirements.txt

# Core library and CLI only (no PySide6 GUI dependency)
pip install .

# Editable install with viewer and development tools
pip install -e ".[viewer,dev]"
```

### Building the Windows Portable Bundle Locally

```powershell
pip install ".[viewer,build]"
python tools/build_windows.py
```

This creates a self-contained `--onedir` bundle in `dist/PackNG/` (sharing one `_internal/` runtime between `PackNGViewer.exe` and `packng.exe`) and packages it into `dist/PackNG-<version>-win64.zip`.

## CLI Usage

```powershell
# Pack a folder (automatically handles subfolders, mismatched resolutions, and scene splitting)
packng pack ./my_art_set -o my_art_set.packng

# Pack with lossless JPEG XL payloads for smallest archive size
packng pack ./my_art_set -o my_art_set.packng --codec jxl-lossless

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

# Launch the interactive desktop viewer (or run `packng-view my_art_set.packng`)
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
