"""Read just enough of a DDS header to know how the texture was stored.

The format names returned here are the names texconv accepts after `-f`
(DXGI format names without the `DXGI_FORMAT_` prefix), plus texconv's special
`RGB24` for legacy 24-bit files, so a texture can be written back exactly as it
came in.
"""
import struct
from dataclasses import dataclass
from pathlib import Path

# DXGI format codes found in DX10 headers -> texconv names.
# Only 8-bit-per-channel and block-compressed formats are listed as supported,
# because the pipeline goes through 8-bit PNG.
_DXGI_SUPPORTED = {
    28: "R8G8B8A8_UNORM", 29: "R8G8B8A8_UNORM_SRGB",
    49: "R8G8_UNORM",
    61: "R8_UNORM",
    65: "A8_UNORM",
    71: "BC1_UNORM", 72: "BC1_UNORM_SRGB",
    74: "BC2_UNORM", 75: "BC2_UNORM_SRGB",
    77: "BC3_UNORM", 78: "BC3_UNORM_SRGB",
    80: "BC4_UNORM",
    83: "BC5_UNORM",
    85: "B5G6R5_UNORM",
    86: "B5G5R5A1_UNORM",
    87: "B8G8R8A8_UNORM", 88: "B8G8R8X8_UNORM",
    91: "B8G8R8A8_UNORM_SRGB", 93: "B8G8R8X8_UNORM_SRGB",
    98: "BC7_UNORM", 99: "BC7_UNORM_SRGB",
    115: "B4G4R4A4_UNORM",
}
# Recognised but not handled (HDR, signed or high-precision data would be
# damaged by an 8-bit round trip).
_DXGI_UNSUPPORTED = {
    2: "R32G32B32A32_FLOAT", 10: "R16G16B16A16_FLOAT", 11: "R16G16B16A16_UNORM",
    24: "R10G10B10A2_UNORM", 26: "R11G11B10_FLOAT", 81: "BC4_SNORM", 84: "BC5_SNORM",
    95: "BC6H_UF16", 96: "BC6H_SF16",
}

_FOURCC = {
    b"DXT1": "BC1_UNORM",
    b"DXT3": "BC2_UNORM",
    b"DXT5": "BC3_UNORM",
    b"ATI1": "BC4_UNORM", b"BC4U": "BC4_UNORM",
    b"ATI2": "BC5_UNORM", b"BC5U": "BC5_UNORM",
}
_FOURCC_UNSUPPORTED = {
    b"DXT2": "DXT2 (premultiplied alpha)",
    b"DXT4": "DXT4 (premultiplied alpha)",
    b"BC4S": "BC4_SNORM",
    b"BC5S": "BC5_SNORM",
}

DDPF_ALPHAPIXELS = 0x1
DDPF_ALPHA = 0x2
DDPF_FOURCC = 0x4
DDPF_RGB = 0x40
DDPF_LUMINANCE = 0x20000
DDSCAPS2_CUBEMAP = 0x200
DDSCAPS2_VOLUME = 0x200000
DDS_MISC_TEXTURECUBE = 0x4
DDS_DIMENSION_TEXTURE3D = 4


@dataclass
class DDSInfo:
    width: int
    height: int
    mips: int
    format: str           # texconv `-f` name, or a description when unsupported
    supported: bool
    dx10: bool            # file used the DX10 extended header
    cubemap: bool = False
    volume: bool = False
    array_size: int = 1

    @property
    def is_srgb(self) -> bool:
        return self.format.endswith("_SRGB")


def _legacy_uncompressed(flags, bits, r, g, b, a):
    has_alpha = bool(flags & DDPF_ALPHAPIXELS) and a != 0
    if flags & DDPF_LUMINANCE:
        return "legacy luminance format", False
    if flags & DDPF_ALPHA and bits == 8:
        return "A8_UNORM", True
    if bits == 32:
        if (r, g, b) == (0x00FF0000, 0x0000FF00, 0x000000FF):
            return ("B8G8R8A8_UNORM" if has_alpha else "B8G8R8X8_UNORM"), True
        if (r, g, b) == (0x000000FF, 0x0000FF00, 0x00FF0000):
            return "R8G8B8A8_UNORM", True
    if bits == 24 and (r, g, b) == (0x00FF0000, 0x0000FF00, 0x000000FF):
        return "RGB24", True
    if bits == 16:
        if (r, g, b) == (0xF800, 0x07E0, 0x001F):
            return "B5G6R5_UNORM", True
        if (r, g, b, a) == (0x7C00, 0x03E0, 0x001F, 0x8000):
            return "B5G5R5A1_UNORM", True
        if (r, g, b, a) == (0x0F00, 0x00F0, 0x000F, 0xF000):
            return "B4G4R4A4_UNORM", True
    if bits == 8 and r == 0xFF:
        return "R8_UNORM", True
    return f"uncompressed {bits}-bit (masks {r:#x}/{g:#x}/{b:#x}/{a:#x})", False


def read_dds_info(path) -> DDSInfo:
    with open(path, "rb") as f:
        data = f.read(148)
    if len(data) < 128 or data[:4] != b"DDS ":
        raise ValueError("not a DDS file")

    height, width = struct.unpack_from("<II", data, 12)
    depth, mip_count = struct.unpack_from("<II", data, 24)
    pf_flags = struct.unpack_from("<I", data, 80)[0]
    fourcc = data[84:88]
    bits, rmask, gmask, bmask, amask = struct.unpack_from("<IIIII", data, 88)
    caps2 = struct.unpack_from("<I", data, 112)[0]

    info = DDSInfo(
        width=width, height=height, mips=max(mip_count, 1),
        format="", supported=False, dx10=False,
        cubemap=bool(caps2 & DDSCAPS2_CUBEMAP),
        volume=bool(caps2 & DDSCAPS2_VOLUME) and depth > 1,
    )

    if pf_flags & DDPF_FOURCC and fourcc == b"DX10":
        if len(data) < 148:
            raise ValueError("truncated DX10 header")
        code, dimension, misc, array_size = struct.unpack_from("<IIII", data, 128)
        info.dx10 = True
        info.array_size = max(array_size, 1)
        info.cubemap = info.cubemap or bool(misc & DDS_MISC_TEXTURECUBE)
        info.volume = dimension == DDS_DIMENSION_TEXTURE3D
        if code in _DXGI_SUPPORTED:
            info.format, info.supported = _DXGI_SUPPORTED[code], True
        else:
            info.format = _DXGI_UNSUPPORTED.get(code, f"DXGI format {code}")
    elif pf_flags & DDPF_FOURCC:
        if fourcc in _FOURCC:
            info.format, info.supported = _FOURCC[fourcc], True
        elif fourcc in _FOURCC_UNSUPPORTED:
            info.format = _FOURCC_UNSUPPORTED[fourcc]
        else:
            code = struct.unpack("<I", fourcc)[0]
            printable = all(32 <= c < 127 for c in fourcc)
            info.format = f"FourCC {fourcc.decode('ascii')}" if printable else f"D3DFMT {code}"
    else:
        info.format, info.supported = _legacy_uncompressed(pf_flags, bits, rmask, gmask, bmask, amask)

    return info


def texture_kind(path) -> str:
    """Classify a texture by its Bethesda-style filename suffix."""
    stem = Path(path).stem.lower()
    if stem.endswith(("_n", "_msn")):
        return "normal"
    if stem.endswith("_s"):
        return "specular"
    if stem.endswith("_d"):
        return "diffuse"
    return "other"
