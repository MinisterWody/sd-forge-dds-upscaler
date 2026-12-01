# DDS Upscaler for Stable Diffusion WebUI Forge

Batch-upscale game textures (`.dds`) with the upscaler models you already use in Forge, and get back
DDS files in **the same compression format and header style as the originals**. It was made for
Fallout 4 and works for any game that uses Bethesda-style texture suffixes (`_d`, `_n`, `_s`).

It adds a **DDS Upscaler** tab, laid out like *Extras → Batch from Directory*: choose a folder, press
**Scan** to see what's in it, then press **Upscale**.

## What it does

- Reads every `.dds` file in a folder (and its subfolders) and writes the upscaled copies to an output
  folder with **the same folder structure**, ready to package as a mod.
- **Keeps each texture's format.** BC1/DXT1, BC3/DXT5, BC5/ATI2, BC7, BC4 and uncompressed formats are
  written back as they came in, including sRGB, the legacy-vs-DX10 header, and whether the file had mipmaps.
  New mipmaps are generated.
- **Handles each texture type properly:**

  | Type | Detected by | What happens |
  |---|---|---|
  | Diffuse | `_d` | Upscaled with your chosen model. Alpha is upscaled separately, so cut-outs keep working. |
  | Normal | `_n`, `_msn` | For BC5, the blue (Z) channel is rebuilt so the model sees a real normal map. Normals are renormalized afterwards, so lighting stays correct. |
  | Specular | `_s` | Fallout 4 stores specular in red and gloss in green (BC5). Each channel is upscaled on its own, so they don't bleed into each other. |
  | Other | anything else | Treated like diffuse. |

- Each type can use a **different upscaler model**.
- **Keeps the original colours.** Many models (4x-UltraSharp, for example) shift the tint or brightness a
  little. That's wrong for diffuse maps and worse for normal and specular maps, because the colours are
  data. With **Keep original colors** ticked (on by default), every texture comes out with the original's
  tint. The extension measures the shift against the original and removes it, keeping the detail the
  model added. It's the last step for every texture type, in every channel that gets saved, including
  alpha. Untick it to get the raw model output.
- **No seams on tiling textures.** Edges wrap around while upscaling.
- **Max texture size.** For example, 2048 → 4096, while files that are already 4096 are skipped.
- **Resumable.** Files that already exist in the output folder are skipped, so you can stop and continue later.
- **Stop** never leaves a half-written file behind.
- Cubemaps, HDR/float and signed formats are skipped and listed as skipped.

## Installation

1. In Forge, open **Extensions → Install from URL**.
2. Paste `https://github.com/MinisterWody/sd-forge-dds-upscaler` and click **Install**.
3. Go to **Installed** and click **Apply and restart UI**. Restarting Forge completely also works.

Forge downloads **texconv.exe** (Microsoft's DirectXTex converter, MIT license) into the extension
folder the first time it starts. The file is pinned to a specific release and its checksum is verified.
To use your own copy instead, put `texconv.exe` in `extensions/sd-forge-dds-upscaler/`, or set its path
under **Advanced**.

### Upscaler models

Use any upscaler Forge's Extras tab can use. For textures, ESRGAN-type models such as **4x-UltraSharp**
work well, and [OpenModelDB](https://openmodeldb.info/) has many more. Put `.pth` or `.safetensors`
files in `models/ESRGAN`, then press 🔄 next to the upscaler lists.

## Usage

1. On the **Batch from Directory** tab, fill in **Input directory**, e.g. `D:\Mods\MyMod\Textures`.
   If you leave **Output directory** blank, the output goes to `D:\Mods\MyMod\Textures_upscaled`.
2. In **Upscale**, pick the scale and the max texture size.
3. Each texture type has its own section: **Diffuse maps**, **Normal maps**, **Specular maps** and
   **Other textures**. Each has its own upscaler. Untick a section's checkbox to skip that type.
4. Press **Scan** to list every texture's type, format, size and mip count, plus what will happen to it.
   Nothing is changed.
5. Press **Upscale**. Progress and an estimate of the time left appear on the right. While it runs, the
   button turns into **Stop**.

### Tips

- With a 4x model and **Scale by 2x**, the model runs at 4x and the result is downsampled to 2x, the
  same way the Extras tab does it.
- Fallout 4 textures above 4K cost a lot of VRAM in-game. **Max texture size 4096** is a sensible limit.
- texconv compresses BC7 on the GPU. Without a DirectX 11 GPU, BC7 compression is slow.
- Alpha is upscaled with Lanczos by default, which keeps cut-out edges clean. To use the model
  instead, change **Upscale → Alpha channel**.
- **Advanced** holds the seam padding and the texconv path.

## Requirements

- Stable Diffusion WebUI Forge. It should also work in AUTOMATIC1111 1.6+ (not tested there).
- Windows, because texconv is a Windows program. On other systems, point **Advanced → texconv path** to a
  working texconv. This is untested.

## Development

The core logic lives in `lib_dds_upscaler/` and has no Forge dependencies. Run the tests with:

```
python -m pytest tests
```

The tests use a stand-in for texconv, so they run anywhere.

## License

MIT. texconv is part of [DirectXTex](https://github.com/microsoft/DirectXTex) by Microsoft (MIT license).
