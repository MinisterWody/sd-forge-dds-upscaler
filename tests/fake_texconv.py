"""Stand-in for texconv used by the tests (the real one is Windows-only).

It understands the subset of texconv's command line the extension uses. Test
"DDS" files have a real DDS header followed by raw RGBA8 pixels instead of
block-compressed data; the fake mimics what decoding/encoding each format does
to the channels (BC5 keeps R and G, BC4 keeps R, X8 formats drop alpha, ...).
Every call is appended to $FAKE_TEXCONV_LOG as JSON.
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lib_dds_upscaler.dds import read_dds_info  # noqa: E402

LEGACY_FOURCC = {"BC1_UNORM": b"DXT1", "BC2_UNORM": b"DXT3", "BC3_UNORM": b"DXT5",
                 "BC4_UNORM": b"ATI1", "BC5_UNORM": b"ATI2"}
DXGI = {"R8G8B8A8_UNORM": 28, "R8G8B8A8_UNORM_SRGB": 29, "BC1_UNORM": 71, "BC1_UNORM_SRGB": 72,
        "BC2_UNORM": 74, "BC3_UNORM": 77, "BC3_UNORM_SRGB": 78, "BC4_UNORM": 80, "BC5_UNORM": 83,
        "B8G8R8A8_UNORM": 87, "B8G8R8X8_UNORM": 88, "BC7_UNORM": 98, "BC7_UNORM_SRGB": 99,
        "A8_UNORM": 65, "R8_UNORM": 61, "R8G8_UNORM": 49}


def write_dds(path, rgba, fmt, dx10, mips=1):
    h, w = rgba.shape[:2]
    hdr = bytearray(128)
    hdr[:4] = b"DDS "
    struct.pack_into("<IIIII", hdr, 4, 124, 0x1007 | (0x20000 if mips > 1 else 0), h, w, 0)
    struct.pack_into("<I", hdr, 28, mips)
    struct.pack_into("<I", hdr, 76, 32)
    extra = b""
    if dx10:
        struct.pack_into("<I", hdr, 80, 0x4)
        hdr[84:88] = b"DX10"
        extra = struct.pack("<IIIII", DXGI[fmt], 3, 0, 1, 0)
    elif fmt in LEGACY_FOURCC:
        struct.pack_into("<I", hdr, 80, 0x4)
        hdr[84:88] = LEGACY_FOURCC[fmt]
    elif fmt == "B8G8R8A8_UNORM":
        struct.pack_into("<I", hdr, 80, 0x41)
        struct.pack_into("<IIIII", hdr, 88, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    elif fmt == "B8G8R8X8_UNORM":
        struct.pack_into("<I", hdr, 80, 0x40)
        struct.pack_into("<IIIII", hdr, 88, 32, 0xFF0000, 0xFF00, 0xFF, 0)
    elif fmt == "A8_UNORM":
        struct.pack_into("<I", hdr, 80, 0x2)
        struct.pack_into("<IIIII", hdr, 88, 8, 0, 0, 0, 0xFF)
    else:
        raise SystemExit(f"fake texconv: no legacy header for {fmt}")
    Path(path).write_bytes(bytes(hdr) + extra + np.ascontiguousarray(rgba, np.uint8).tobytes())


def read_dds_pixels(path):
    info = read_dds_info(path)
    raw = Path(path).read_bytes()[148 if info.dx10 else 128:]
    rgba = np.frombuffer(raw, np.uint8)[: info.width * info.height * 4].reshape(info.height, info.width, 4).copy()
    return info, rgba


def apply_format(rgba, fmt):
    """What storing in `fmt` does to the channels."""
    out = rgba.copy()
    if fmt.startswith(("BC4", "R8_")):
        out[..., 1:3] = 0
        out[..., 3] = 255
    elif fmt.startswith(("BC5", "R8G8_")):
        out[..., 2] = 0
        out[..., 3] = 255
    elif fmt.startswith("A8_"):
        out[..., :3] = 0
    elif "X8" in fmt:
        out[..., 3] = 255
    elif fmt.startswith("BC1"):
        out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
    return out


def main(argv):
    args = {"flags": [], "inputs": []}
    it = iter(argv)
    for a in it:
        if a in ("-ft", "-f", "-m", "-o", "-bc"):
            args[a] = next(it)
        elif a.startswith("-"):
            args["flags"].append(a)
        else:
            args["inputs"].append(a)
    with open(os.environ["FAKE_TEXCONV_LOG"], "a") as f:
        f.write(json.dumps(args) + "\n")

    src = Path(args["inputs"][0])
    out_dir = Path(args["-o"])
    if not out_dir.is_dir():
        print("FAILED: output directory does not exist")
        return 1
    fmt = args["-f"]
    if args.get("-ft") == "png":
        info, rgba = read_dds_pixels(src)
        rgba = apply_format(rgba, info.format)
        Image.fromarray(rgba, "RGBA").save(out_dir / (src.stem + ".png"))
        return 0
    with Image.open(src) as im:
        assert im.mode == "RGBA", im.mode
        rgba = np.array(im)
    h, w = rgba.shape[:2]
    mips = 1 if args["-m"] == "1" else max(w, h).bit_length()
    write_dds(out_dir / (src.stem + ".dds"), apply_format(rgba, fmt), fmt, "-dx10" in args["flags"], mips)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
