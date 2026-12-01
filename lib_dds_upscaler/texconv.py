"""Thin wrapper around Microsoft's texconv (DirectXTex)."""
import os
import shutil
import subprocess
from pathlib import Path

from .dds import DDSInfo


class TexconvError(RuntimeError):
    pass


def find_texconv(extension_root, override: str = ""):
    """Return the path of texconv, or None if it can't be found.

    Looks at an explicit path first, then the extension folder, then PATH.
    """
    candidates = []
    override = (override or "").strip().strip('"')
    if override:
        candidates.append(Path(override))
    root = Path(extension_root)
    candidates += [root / "texconv.exe", root / "bin" / "texconv.exe"]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    for name in ("texconv.exe", "texconv"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _run(cmd, expected_output: Path):
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", **kwargs,
    )
    if proc.returncode != 0 or not expected_output.is_file():
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        detail = " | ".join(lines[-3:]) or f"exit code {proc.returncode}"
        raise TexconvError(f"texconv failed: {detail}")
    return proc.stdout


def decode_to_png(texconv: str, src: Path, out_dir: Path, info: DDSInfo) -> Path:
    """Write the top mip of `src` as an 8-bit RGBA PNG, without any colour conversion."""
    intermediate = "R8G8B8A8_UNORM_SRGB" if info.is_srgb else "R8G8B8A8_UNORM"
    out = out_dir / (src.stem + ".png")
    _run([texconv, "-nologo", "-y", "-ft", "png", "-f", intermediate, "-m", "1",
          "-o", out_dir, src], out)
    return out


def encode_to_dds(texconv: str, src_png: Path, out_dir: Path, info: DDSInfo,
                  has_alpha: bool, data_texture: bool) -> Path:
    """Compress `src_png` into `out_dir/<stem>.dds` using the original file's format."""
    cmd = [texconv, "-nologo", "-y", "-f", info.format,
           "-m", "1" if info.mips <= 1 else "0",
           # keep the original header style (legacy FourCC such as ATI2, or DX10)
           "-dx10" if info.dx10 else "-dx9"]
    if info.is_srgb:
        cmd.append("-srgbi")       # PNG holds sRGB values already: no gamma conversion
    if has_alpha:
        cmd.append("-sepalpha")    # filter alpha separately when building mips
    if data_texture and info.format.startswith(("BC1", "BC2", "BC3")):
        cmd += ["-bc", "u"]        # uniform weighting for non-colour data
    cmd += ["-o", out_dir, src_png]
    out = out_dir / (src_png.stem + ".dds")
    _run(cmd, out)
    return out
