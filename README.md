# PackNG

**PackNG** is a lossless image archiver and desktop viewer built for art sets with lots of variants — like illustrations with multiple outfits, expressions, and accessories, visual novel CG sets, or multi-page story progressions.

Instead of storing dozens of nearly identical full-size images, PackNG stores the shared artwork once and saves only the exact pixels that change between variants. You get dramatically smaller files with **zero quality loss**, plus an interactive viewer that automatically turns those variants into clickable radio buttons and On/Off toggles.

---

## How Much Space Does It Save?

Standard archivers like ZIP or 7-Zip barely shrink folders of PNGs or JPEGs because each image is already compressed on its own, hiding the fact that 90%+ of the pixels are identical from file to file. PackNG inspects the actual pixels, factors out every shared region, and compresses only the differences.

Below are real-world results comparing raw folders, **7-Zip (Ultra, `-mx=9`)**, **PackNG Default** (`zstd-filtered`, fast viewing), and **PackNG Max Density** (`jxl-lossless`, smallest size):

| Example Art Set | Raw Folder | 7-Zip (Ultra) | PackNG (Default) | PackNG (Max Density) | Space Saved vs. Raw |
|---|---:|---:|---:|---:|---:|
| **Large 4K PNG set** — 128 PNGs at 3899x3488 (1 scene: 4 outfits x 4 expressions x 8 accessories) | 2,591 MiB | 2,597 MiB | **28.2 MiB** | **22.6 MiB** | **98.9% - 99.1%** |
| **Multi-scene PNG collection** — 720 PNGs across 45 scenes (~1200-1500 x 2700-3200) | 791.5 MiB | 550.5 MiB | **52.2 MiB** | **33.3 MiB** | **93.4% - 95.8%** |
| **High-res JPEG variant set** — 48 JPEGs at 2364x4092 (1 scene: combinatorial traits) | 185.1 MiB | 70.3 MiB | **14.2 MiB** | **11.4 MiB** | **92.3% - 93.8%** |
| **Small high-res PNG set** — 12 PNGs at 3579x4659 (1 scene: 4 x 3 variants) | 135.5 MiB | 93.0 MiB | **11.8 MiB** | **7.2 MiB** | **91.3% - 94.7%** |
| **Unrelated JPEG gallery** — 249 JPEGs across 214 scenes *(worst-case test)* | 51.6 MiB | 48.5 MiB | **42.0 MiB** | **39.9 MiB** | **18.6% - 22.7%** |

- **100% lossless:** Every packed image is checked against its original SHA-256 pixel hash during packing, verification, and unpacking. You can unpack any `.packng` back to exact PNGs with original filenames, subfolder paths, timestamps, and metadata (`DPI`, `ICC`, `EXIF`, `sRGB`, `gamma`, text chunks) intact.
- **No JPEG bloat on unrelated galleries:** When a scene consists of unrelated JPEGs (or heavy JPEG compression noise where pixel diffing would be larger than the source files), PackNG automatically falls back to lossless JPEG-to-JXL transcoding (`jxl-jpeg`), shrinking the original JPEGs by ~15-25% while keeping them reconstructible byte-for-byte.

---

## What It Does

- **100% Local & Zero AI:** PackNG runs completely offline on your machine and never uploads your files anywhere. No AI, neural networks, or machine learning models are used at any step — all scene grouping, layer splitting, and toggle detection are done purely through deterministic pixel math and heuristics.
- **Automatic Interactive Controls:** PackNG analyzes which pixels change together across a set and builds radio groups (e.g., Outfits, Expressions, Accessories), a unified On/Off Toggles panel, and a top-level `Story / Overlay` selector when text or overlay pages are present. Grouping is driven purely by pixel differences, while filenames and subfolder names are optionally used to suggest initial labels and preserve page order (and everything can be renamed freely in the viewer).
- **Interactive Desktop Viewer (`PackNGViewer`):**
  - Smooth cursor-anchored zoom and click-and-drag panning.
  - Visual thumbnail swatches and optional region highlights showing exactly what each toggle changes.
  - Collapsible control groups with live selection summaries and sticky toggle preferences when switching options.
  - **Lock to Original Variants** by default (snaps to real source images) with an optional **Unlock Custom Mix** mode to combine layers into new combinations on the fly.
  - Built-in **Folder Packager**, **Control Review & Naming Wizard**, and in-viewer **Move / Merge Scene** tool — label and scene edits rewrite only the manifest in milliseconds without re-encoding any pixels.
  - Dedicated manga / multi-scene page minimap and `Previous Page` / `Next Page` navigation for collections without toggles.
  - Optional Windows `.packng` file association and Windows Explorer stacked-preview thumbnails.
- **Smart Folder Handling:** Drop in a messy folder with mixed resolutions, subfolders, or multiple sets. PackNG automatically splits unrelated artwork into separate scenes, optionally saves each scene as its own `.packng` file, and deduplicates exact or lower-resolution copies.
- **Open, Portable Format:** Every `.packng` archive is a standard uncompressed ZIP container holding a human-readable `manifest.json` and compressed layer payloads. See [SPEC.md](SPEC.md) and `conformance/` for the format specification, or export any scene to OpenRaster (`.ora`) for Krita and GIMP.

---

## Choosing a Compression Mode

| Mode | CLI Flag | Best For |
|---|---|---|
| **Default (Zstd)** | *(default)* | Best all-around choice: huge space savings, fast packing, and instant layer switching in the viewer. |
| **Max Density (JXL)** | `--codec jxl-lossless` | Archival storage where smallest possible file size matters most (slower packing and decoding than Zstd). |
| **PNG** | `--codec png` | Standard PNG layer payloads for maximum compatibility with external tools. |

---

## Installation

### Windows Standalone Bundle (No Python Required)

Download `PackNG-<version>-win64.zip` from GitHub Releases and extract it anywhere:

- Run **`PackNGViewer.exe`** to open the desktop viewer and built-in folder packager (you can enable `.packng` file association and Explorer preview thumbnails from the startup prompt or **Settings** menu).
- Run **`packng.exe`** from PowerShell or Command Prompt to use the CLI.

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

---

## CLI Usage

```powershell
# Pack a folder (handles subfolders, mixed resolutions, and scene splitting automatically)
packng pack ./my_art_set -o my_art_set.packng

# Pack with Max Density lossless JPEG XL payloads for smallest file size
packng pack ./my_art_set -o my_art_set.packng --codec jxl-lossless

# Pack with standard PNG payloads
packng pack ./my_art_set -o my_art_set.packng --codec png

# Disable automatic lossless jxl-jpeg fallback on unrelated/noisy JPEGs
packng pack ./my_art_set -o my_art_set.packng --no-jpeg-transcode

# Batch-pack a directory containing multiple art-set subfolders
packng batch ./art_sets_root -o ./packed_archives

# Inspect archive scenes, compression ratio, and inferred controls
packng info my_art_set.packng --layers

# Verify 100% SHA-256 pixel integrity across all scenes and variants
packng verify my_art_set.packng

# Unpack losslessly back to PNG (restoring subfolder paths and original timestamps)
packng unpack my_art_set.packng -o ./restored

# Export a scene to OpenRaster (.ora) for Krita/GIMP
packng export-ora my_art_set.packng -o my_art_set.ora --scene 0

# Launch the interactive desktop viewer (or run `packng-view my_art_set.packng`)
packng view my_art_set.packng
```

---

## Viewer Shortcuts

- `Page Up` / `Page Down` or `Left` / `Right`: Step through original variants or pages
- Mouse wheel: Cursor-anchored zoom (switches to nearest-neighbor past 200%)
- Click + drag: Pan canvas
- `F` or `0`: Fit image to window
- `1`: Actual pixels (1:1)
- `Ctrl+O`: Open `.packng` archive
- `Ctrl+S`: Export current view as lossless PNG
- `Ctrl+Shift+S`: Batch unpack all variants
