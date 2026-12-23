# PackNG Archive Format Specification (Version 1.0)

This document defines the portable, language-neutral **PackNG** (`.packng`) archive format and the **ZSTF** (`.zstf`) lossless pixel layer payload format. Any compliant decoder (Python, C#, Rust, C++, Go) can reconstruct every archived variant bit-for-bit identically and verify integrity independently using SHA-256 pixel digests.

---

## 1. Container Format (`.packng`)

A `.packng` file is a standard **ZIP** archive (PKWARE APPNOTE, ZIP64 permitted for archives exceeding 4 GiB), optionally preceded by a standard image preamble at byte 0.

- **Optional Preview Preamble:** A `.packng` file **MAY** start with a self-contained PNG (or JPEG) preview image immediately before the first ZIP local file header (standard ZIP APPNOTE preamble). Standard ZIP readers locate the archive via the End of Central Directory (EOCD) record at the end of the file, while OS thumbnail providers (such as Windows' built-in `PhotoThumbnailProvider`) decode the preview directly from byte 0. Default archives embed a 384px max-edge 256-color `PNG-8` (`tRNS` alpha) stacked-pages preview of Scene 0's default variant.
- **Backward Compatibility:** Readers **SHOULD** inspect the file preamble first and fall back to a legacy inner `thumbnail.jpg` or `thumbnail.png` ZIP entry when no preamble is present.
- All ZIP entries **MUST** be stored with compression method `0` (`ZIP_STORED`, uncompressed at the ZIP layer) to avoid double compression and enable instant random-access reads and memory mapping.
- The **first ZIP entry** in the archive **MUST** be named `PACKNG_FORMAT` containing the exact UTF-8 bytes:

```text
PACKNG/1\n
```

### Standard Archive Layout

```text
archive.packng ([optional PNG/JPEG preview preamble] + ZIP_STORED)
├── [preamble]                 # Optional 384px stacked-pages PNG-8 preview at byte 0
├── PACKNG_FORMAT              # UTF-8 magic/version marker: "PACKNG/1\n"
├── manifest.json              # UTF-8 JSON manifest (Section 2)
├── meta/
│   └── <sha256>.bin           # Deduplicated binary metadata blobs (ICC profiles, EXIF)
└── layers/
    ├── S000_base.zstf         # Base canvas for Scene 0 (or .jxl / .png)
    ├── S000_L0001.zstf        # Tightly cropped delta layer for Scene 0
    ├── S000_L0001.mask.png    # Optional 1-bit mask (only for codec="png"/"jxl-lossless", mode="masked_copy")
    └── S001_base.zstf         # Base canvas for Scene 1 (multi-scene archives)
```

---

## 2. Manifest Schema (`manifest.json`)

`manifest.json` is UTF-8 encoded JSON with the following root object:

```json
{
  "format_version": 1,
  "created_utc": "2026-12-13T12:00:00Z",
  "generator": "packng/0.1.0",
  "metadata_blobs": {
    "<sha256_hex>": "meta/<sha256_hex>.bin"
  },
  "scenes": [
    {
      "scene_id": "S000",
      "label": "Scene 1",
      "canvas": {
        "width": 3579,
        "height": 4659,
        "storage_channels": 4,
        "bit_depth": 8
      },
      "base_layer": {
        "layer_id": "S000_base",
        "layer_type": "copy",
        "role": "base",
        "codec": "zstd-filtered",
        "mode": "opaque",
        "path": "layers/S000_base.zstf",
        "mask_path": null,
        "bbox": { "x": 0, "y": 0, "width": 3579, "height": 4659 },
        "z_order": -1,
        "pixel_count": 16674561,
        "compressed_bytes": 7960000,
        "support_variants": [0, 1, 2]
      },
      "layers": [
        {
          "layer_id": "S000_L0001",
          "layer_type": "copy",
          "role": "shared",
          "codec": "zstd-filtered",
          "mode": "masked_copy",
          "path": "layers/S000_L0001.zstf",
          "mask_path": null,
          "bbox": { "x": 420, "y": 900, "width": 1200, "height": 1800 },
          "z_order": 0,
          "pixel_count": 640021,
          "compressed_bytes": 412000,
          "support_variants": [1, 2]
        }
      ],
      "variants": [
        {
          "variant_id": 0,
          "relative_path": "variant_01.png",
          "source_format": "PNG",
          "export_mode": "RGBA",
          "mtime_ns": 1734000000000000000,
          "pixel_sha256": "<64-char lowercase hex>",
          "layer_ids": [],
          "metadata": {
            "dpi": [72.0, 72.0],
            "srgb": 0,
            "gamma": null,
            "text": { "Software": "Clip Studio Paint" },
            "icc_blob": null,
            "exif_blob": "<sha256_hex>"
          }
        }
      ],
      "controls": [
        {
          "group_id": "G00",
          "label": "Group 1",
          "kind": "radio",
          "options": [
            {
              "option_id": "O00",
              "label": "Default",
              "support_variants": [0],
              "preview_bbox": { "x": 420, "y": 900, "width": 1200, "height": 1800 }
            }
          ]
        }
      ]
    }
  ]
}
```

### Field Invariants

- **`format_version`**: Integer `1`. Decoders MUST reject unknown major versions.
- **`scenes`**: Ordered non-empty array of independent scenes. Each scene has its own canvas, base layer, delta layers, variants, and UI controls. Interactive viewers MUST NOT composite layers from one scene onto another scene.
- **`canvas.storage_channels`**: `3` (RGB) or `4` (RGBA). When an input RGBA set has `alpha == 255` for every pixel of every variant, encoders may store `storage_channels = 3` while retaining `export_mode = "RGBA"` on each variant; decoders expand RGB to RGBA by appending `alpha = 255`.
- **`canvas.bit_depth`**: `8` in Format v1 (`uint8` per channel).
- **`layer.layer_type`**: `"copy"` in Format v1. Reserved for future additive/residual layer types in v1.1+. Decoders MUST fail cleanly if they encounter an unrecognized `layer_type`.
- **`layer.z_order`**: Strictly increasing composite order for delta layers (`>= 0`; base layer uses `-1`).

---

## 3. Compositing Semantics (100% Bit-Exact)

To reconstruct variant `v` in scene `S`:

1. Decode `S.base_layer` into a contiguous `uint8` array `canvas` of shape `(H, W, C)` where `C = S.canvas.storage_channels`.
2. Collect all layers referenced by `v.layer_ids`, sorted by ascending `layer.z_order`.
3. For each layer `L`:
   - Decode `(patch, mask)` of shape `(L.bbox.height, L.bbox.width, C)` and optional boolean mask `(L.bbox.height, L.bbox.width)`.
   - Let `region = canvas[y : y + h, x : x + w]` where `x, y, w, h = L.bbox`.
   - If `L.mode == "opaque"`: `region[:, :, :] = patch`.
   - If `L.mode == "masked_copy"`: `region[mask] = patch[mask]` (direct pixel replacement, preserving arbitrary alpha `0..255` including alpha-decreasing edits).
   - If `L.mode == "alpha_key"` (`C == 4` only): `active = patch[:, :, 3] != 0`; `region[active] = patch[active]`.
4. Convert `canvas` to `v.export_mode`:
   - If `C == 3` and `v.export_mode == "RGBA"`: append a constant `255` alpha plane.
   - If `v.export_mode == "L"` or `"LA"`: take channel 0 (and channel 3 for `"LA"`).
5. Compute **SHA-256** over the C-contiguous row-major `uint8` bytes of the final `export_mode` pixel array (in standard channel order: `RGB`, `RGBA`, `L`, or `LA`) and verify equality with `v.pixel_sha256`.

---

## 4. ZSTF Layer Payload Format (`.zstf`)

`.zstf` is a minimal, vectorizable, lossless pixel payload backed by **RFC 8878 Zstandard**.

### 4.1 Fixed 16-Byte Little-Endian Header (`<4sBBBBII`)

| Offset | Size | Type | Field | Description |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 4 | `char[4]` | `magic` | ASCII `b"ZSTF"` (`0x5A 0x53 0x54 0x46`) |
| 4 | 1 | `uint8` | `version` | Must be `1` |
| 5 | 1 | `uint8` | `channels` | `3` (RGB) or `4` (RGBA) |
| 6 | 1 | `uint8` | `bit_depth` | Must be `8` |
| 7 | 1 | `uint8` | `flags` | Bitfield (see below) |
| 8 | 4 | `uint32` | `width` | Patch width in pixels (`>= 1`) |
| 12 | 4 | `uint32` | `height` | Patch height in pixels (`>= 1`) |

#### `flags` Bitfield

- Bit 0 (`0x01`): `HAS_MASK` — a row-packed 1-bit validity mask follows the channel planes in the uncompressed stream.
- Bit 1 (`0x02`): `RCT_SUB_GREEN` — reversible Green-Subtract color transform is applied to RGB channels.
- Bits 2..3 (`0x0C`): `PREDICTOR`:
  - `0x00`: `PRED_NONE` (no spatial delta)
  - `0x04`: `PRED_SUB` (horizontal delta: `f[y, 0] = p[y, 0]`, `f[y, x] = (p[y, x] - p[y, x - 1]) mod 256`)
  - `0x08`: `PRED_UP` (vertical delta: `f[0, x] = p[0, x]`, `f[y, x] = (p[y, x] - p[y - 1, x]) mod 256`)
- Bits 4..7 (`0xF0`): Reserved (must be `0` in v1).

### 4.2 Uncompressed Stream Layout (Bytes 16..EOF are a single Zstd Frame)

After Zstandard decompression, the byte buffer consists of:

1. **Planar Filtered Channel Data**: `channels * height * width` bytes in exact plane order:
   - If `RCT_SUB_GREEN` is set:
     - Plane 0: `G`
     - Plane 1: `R_delta = (R - G) mod 256`
     - Plane 2: `B_delta = (B - G) mod 256`
     - Plane 3 (if `channels == 4`): `A`
   - If `RCT_SUB_GREEN` is clear:
     - Planes `0..channels-1` in channel order `R, G, B[, A]`.
   - Each plane of shape `(height, width)` has the header's `PREDICTOR` applied independently.
2. **Optional 1-Bit Packed Mask** (present iff `HAS_MASK` is set):
   - `height * ceil(width / 8)` bytes.
   - Each row is bit-packed MSB-first (`bit 7 = x % 8 == 0`, matching `numpy.packbits(mask, axis=1, bitorder="big")`), padded with `0` bits at the end of each row to the next byte boundary.

### 4.3 Decoding Algorithm

1. Parse the 16-byte header and validate `magic == b"ZSTF"`, `version == 1`, `channels in (3, 4)`, `bit_depth == 8`, and `width, height >= 1`.
2. Decompress `payload[16:]` with Zstandard and verify exact expected byte length `channels * width * height + (height * ((width + 7) // 8) if HAS_MASK else 0)`.
3. Reshape the first `channels * width * height` bytes into `(channels, height, width)` `uint8`.
4. Invert `PREDICTOR` on every plane modulo 256:
   - `PRED_NONE`: identity.
   - `PRED_SUB`: prefix sum along `width` (`axis=1`) modulo 256.
   - `PRED_UP`: prefix sum along `height` (`axis=0`) modulo 256.
5. Invert color transform into interleaved `(height, width, channels)`:
   - If `RCT_SUB_GREEN`: `G = plane[0]`, `R = (plane[1] + G) mod 256`, `B = (plane[2] + G) mod 256`, `A = plane[3]` (if 4 channels).
   - Else: stack planes directly.
6. If `HAS_MASK`: unpack the remaining `height * ceil(width / 8)` bytes MSB-first per row and slice to `width` columns to produce boolean `mask[height, width]`.

---

## 5. PNG Layer Payload Format (`codec = "png"`)

When `codec == "png"`, each layer references a standard lossless 8-bit PNG at `layer.path`:

- `mode == "opaque"`: Full RGB/RGBA PNG (used for `base_layer`).
- `mode == "alpha_key"`: RGBA PNG where every active pixel has `alpha == 255` and inactive pixels have `(0, 0, 0, 0)`.
- `mode == "masked_copy"`: RGB or RGBA PNG paired with a 1-bit grayscale PNG (`mode = "1"`) at `layer.mask_path` where non-zero mask pixels indicate replacement.

---

## 6. Lossless JPEG XL Layer Payload Format (`codec = "jxl-lossless"`)

When `codec == "jxl-lossless"`, each layer references a standard lossless 8-bit JPEG XL (ISO/IEC 18181) codestream at `layer.path` (`layers/<layer_id>.jxl`):

- `mode == "opaque"`: Full lossless 8-bit RGB or RGBA JPEG XL codestream (used for `base_layer`).
- `mode == "alpha_key"`: Lossless 8-bit RGBA JPEG XL codestream where every active pixel has `alpha == 255` and inactive pixels are zeroed `(0, 0, 0, 0)`.
- `mode == "masked_copy"`: Lossless 8-bit RGB or RGBA JPEG XL codestream paired with a 1-bit lossless JPEG XL mask at `layer.mask_path` (`layers/<layer_id>.mask.jxl`) where non-zero mask pixels indicate replacement.

---

## 7. Lossless JPEG-to-JXL Transcoded Layer Format (`codec = "jxl-jpeg"`)

When `codec == "jxl-jpeg"`, each layer references a lossless JPEG XL container (`layers/<layer_id>.jxl`) containing a bit-exact JPEG reconstruction box (`jbrd`) transcoded directly from the original JPEG file's DCT coefficients without decoding to raw pixels:

- `mode == "opaque"` only (`mask_path == null`), covering the full scene canvas (`bbox = (0, 0, width, height)`).
- Decoding reconstructs the exact original JPEG bytes via JPEG XL JPEG-reconstruction (`jpegxl_decode_jpeg`) and decodes those bytes to canonical 8-bit RGB pixels, preserving bit-exact SHA-256 verification and exact original `.jpg` bitstream fidelity.
- Used automatically (when `jpeg_transcode` is enabled) for 1-variant JPEG singletons and multi-variant all-JPEG scenes where pixel-level layering would regress in size, while retaining all inferred `controls` metadata.
