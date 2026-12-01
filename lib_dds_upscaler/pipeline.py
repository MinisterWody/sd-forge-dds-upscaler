"""DDS -> PNG -> upscale -> DDS for one texture.

Nothing here imports Forge: the actual upscaling is passed in as a function,
`upscale_fn(image: PIL.Image (RGB), upscaler_name: str, factor: int) -> PIL.Image`.
"""
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from . import texconv
from .dds import DDSInfo, read_dds_info, texture_kind

_RESAMPLE = Image.Resampling if hasattr(Image, "Resampling") else Image
LANCZOS, BICUBIC, BOX = _RESAMPLE.LANCZOS, _RESAMPLE.BICUBIC, _RESAMPLE.BOX
COLOR_FIX_SCALE = 0.125   # reference size for the colour fix, as a fraction of the source

KINDS = ("diffuse", "normal", "specular", "other")
PREVIEW_SIZE = 512

UpscaleFn = Callable[[Image.Image, str, int], Image.Image]


class Cancelled(Exception):
    pass


@dataclass
class Settings:
    out_root: Path
    scale: int = 2
    max_size: int = 4096
    upscaler_color: str = "Lanczos"            # diffuse (_d)
    upscaler_normal: str = "Lanczos"
    upscaler_specular: str = "Lanczos"
    upscaler_other: Optional[str] = None       # textures without a known suffix; None = same as diffuse
    kinds: frozenset = frozenset(KINDS)
    alpha_mode: str = "lanczos"        # "lanczos" or "model"
    color_fix: bool = True             # undo the model's tint/brightness drift
    separate_channels: bool = True     # upscale 1-2 channel data maps channel by channel
    renormalize: bool = True
    pad: int = 32
    skip_existing: bool = True

    def upscaler_for(self, kind: str) -> str:
        if kind == "normal":
            return self.upscaler_normal
        if kind == "specular":
            return self.upscaler_specular
        if kind == "other" and self.upscaler_other:
            return self.upscaler_other
        return self.upscaler_color


@dataclass
class Plan:
    path: Path
    rel: Path
    kind: str
    info: Optional[DDSInfo]
    factor: int
    out_path: Path
    skip_reason: Optional[str] = None


@dataclass
class Result:
    status: str                      # "done", "skipped", "failed", "stopped"
    message: str
    plan: Optional[Plan] = None
    preview: Optional[Image.Image] = field(default=None, repr=False)


# --------------------------------------------------------------------------- planning

def effective_factor(width: int, height: int, scale: int, max_size: int) -> int:
    factor = scale
    while factor > 1 and max(width, height) * factor > max_size:
        factor //= 2
    return factor


def find_textures(in_root: Path, out_root: Optional[Path] = None):
    """All .dds files under in_root, excluding anything inside out_root."""
    out_root = out_root.resolve() if out_root else None
    files = []
    for p in sorted(in_root.rglob("*")):
        if p.suffix.lower() != ".dds" or not p.is_file():
            continue
        if out_root is not None and out_root in p.resolve().parents:
            continue
        files.append(p)
    return files


def plan_file(path: Path, in_root: Path, s: Settings, check_output: bool = True) -> Plan:
    rel = path.relative_to(in_root)
    plan = Plan(path=path, rel=rel, kind=texture_kind(path), info=None, factor=0,
                out_path=(s.out_root / rel).with_suffix(".dds"))
    try:
        info = read_dds_info(path)
    except Exception as e:
        plan.skip_reason = f"unreadable ({e})"
        return plan
    plan.info = info

    if info.cubemap:
        plan.skip_reason = "cubemap (not supported)"
    elif info.volume or info.array_size > 1:
        plan.skip_reason = "volume/array texture (not supported)"
    elif not info.supported:
        plan.skip_reason = f"unsupported format: {info.format}"
    elif plan.kind not in s.kinds:
        plan.skip_reason = f"{plan.kind} maps not selected"
    else:
        plan.factor = effective_factor(info.width, info.height, s.scale, s.max_size)
        if plan.factor < 2:
            plan.skip_reason = f"already {info.width}x{info.height} (max size {s.max_size})"
        elif check_output and s.skip_existing and plan.out_path.exists():
            plan.skip_reason = "already in output folder"
    return plan


# --------------------------------------------------------------------------- pixel helpers

def _channel_layout(fmt: str) -> str:
    if fmt.startswith(("BC4", "R8_")):
        return "r"
    if fmt.startswith("A8_"):
        return "a"
    if fmt.startswith(("BC5", "R8G8_")):
        return "rg"
    return "rgb"


STORED_CHANNELS = {"rgb": [0, 1, 2], "rg": [0, 1], "r": [0], "a": [3]}   # what each layout keeps in the DDS


def _can_hold_alpha(fmt: str) -> bool:
    return fmt.startswith(("BC1", "BC2", "BC3", "BC7", "R8G8B8A8", "B8G8R8A8",
                           "A8_", "B5G5R5A1", "B4G4R4A4"))


def _resize_float(channel: np.ndarray, size, resample) -> np.ndarray:
    return np.asarray(Image.fromarray(channel.astype(np.float32), "F").resize(size, resample))


def color_fix(upscaled: np.ndarray, source: np.ndarray, reference_scale: float = COLOR_FIX_SCALE) -> np.ndarray:
    """Undo an upscaling model's colour/brightness drift.

    Both images are shrunk to a small reference size; the difference between them is the model's
    low-frequency shift, which gets scaled back up and subtracted. The fine detail the model added
    is left alone. (The same idea as chaiNNer's "Average Color Fix" node.)
    """
    sh, sw = source.shape[:2]
    uh, uw = upscaled.shape[:2]
    small = (max(1, ceil(sw * reference_scale)), max(1, ceil(sh * reference_scale)))
    out = upscaled.astype(np.float32)
    for c in range(upscaled.shape[2]):
        # back to the source size first (an exact whole-pixel average), so both images are then
        # shrunk identically and a model that doesn't drift gets no correction at all
        at_source_size = _resize_float(upscaled[..., c], (sw, sh), BOX)
        drift = _resize_float(source[..., c], small, BOX) - _resize_float(at_source_size, small, BOX)
        out[..., c] += _resize_float(drift, (uw, uh), BICUBIC)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def color_fix_tileable(upscaled: np.ndarray, source: np.ndarray, factor: int, wrap: bool = True) -> np.ndarray:
    """color_fix() for a whole texture. With wrap=True the edges are corrected as if the texture
    repeats, the same way the upscaling itself is padded, so tiling textures stay seamless."""
    sh, sw = source.shape[:2]
    p = min(ceil(2 / COLOR_FIX_SCALE), sh // 2, sw // 2) if wrap else 0   # two reference pixels of context
    if p == 0:
        return color_fix(upscaled, source)
    q = p * factor
    fixed = color_fix(np.pad(upscaled, ((q, q), (q, q), (0, 0)), mode="wrap"),
                      np.pad(source, ((p, p), (p, p), (0, 0)), mode="wrap"))
    return np.ascontiguousarray(fixed[q:q + sh * factor, q:q + sw * factor])


def upscale_tileable(rgb: np.ndarray, upscale_fn: UpscaleFn, name: str, factor: int, pad: int) -> np.ndarray:
    """Upscale with wrap-around padding so tiling textures get no seams at the edges."""
    h, w = rgb.shape[:2]
    p = max(0, min(pad, h // 2, w // 2))
    src = np.pad(rgb, ((p, p), (p, p), (0, 0)), mode="wrap") if p else rgb
    out = upscale_fn(Image.fromarray(np.ascontiguousarray(src), "RGB"), name, factor).convert("RGB")
    full = ((w + 2 * p) * factor, (h + 2 * p) * factor)
    if out.size != full:
        out = out.resize(full, LANCZOS)
    q = p * factor
    return np.ascontiguousarray(np.asarray(out)[q:q + h * factor, q:q + w * factor])


def upscale_gray(channel: np.ndarray, upscale_fn: UpscaleFn, name: str, factor: int, pad: int) -> np.ndarray:
    rgb = np.repeat(channel[..., None], 3, axis=2)
    up = upscale_tileable(rgb, upscale_fn, name, factor, pad)
    return np.round(up.astype(np.float32).mean(axis=2)).astype(np.uint8)


def rebuild_z(rgb: np.ndarray) -> np.ndarray:
    """Fill blue from red/green for two-channel (BC5) normal maps."""
    v = rgb.astype(np.float32) / 127.5 - 1.0
    z = np.sqrt(np.clip(1.0 - v[..., 0] ** 2 - v[..., 1] ** 2, 0.0, 1.0))
    out = rgb.copy()
    out[..., 2] = np.clip(np.round((z + 1.0) * 127.5), 0, 255).astype(np.uint8)
    return out


def renormalize(rgb: np.ndarray, model_space: bool = False) -> np.ndarray:
    """Make every normal unit length again after resampling.

    Tangent-space normals always point outwards (z >= 0); model-space ones (_msn) may not.
    """
    v = rgb.astype(np.float32) / 127.5 - 1.0
    if not model_space:
        v[..., 2] = np.maximum(v[..., 2], 0.0)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    flat = length[..., 0] < 1e-6
    v = v / np.maximum(length, 1e-6)
    v[flat] = (0.0, 0.0, 1.0)
    return np.clip(np.round((v + 1.0) * 127.5), 0, 255).astype(np.uint8)


def clamp_xy(rgb: np.ndarray) -> np.ndarray:
    """Two-channel (BC5) normal maps store only x and y: pull any (x, y) outside the unit circle back
    onto it, leave everything else exactly as it is, and rebuild z (blue) from them."""
    v = rgb.astype(np.float32) / 127.5 - 1.0
    xy = v[..., :2]
    length = np.sqrt((xy ** 2).sum(-1, keepdims=True))
    xy = np.where(length > 1.0, xy / np.maximum(length, 1e-6), xy)
    z = np.sqrt(np.clip(1.0 - (xy ** 2).sum(-1), 0.0, 1.0))[..., None]
    return np.clip(np.round((np.concatenate([xy, z], -1) + 1.0) * 127.5), 0, 255).astype(np.uint8)


def _preview(rgba: np.ndarray) -> Image.Image:
    img = Image.fromarray(np.ascontiguousarray(rgba[..., :3]), "RGB")
    img.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE), LANCZOS)
    return img


# --------------------------------------------------------------------------- main entry

def upscale_pixels(rgba: np.ndarray, plan: Plan, s: Settings, upscale_fn: UpscaleFn):
    """Upscale decoded RGBA pixels according to texture type and format. Returns (rgba, has_alpha)."""
    fmt = plan.info.format
    layout = _channel_layout(fmt)
    factor = plan.factor
    name = s.upscaler_for(plan.kind)
    rgb, alpha = rgba[..., :3], rgba[..., 3]
    h, w = rgb.shape[:2]
    H, W = h * factor, w * factor
    has_alpha = layout == "a" or (_can_hold_alpha(fmt) and int(alpha.min()) < 255)
    normal = plan.kind == "normal" and layout in ("rgb", "rg")

    if layout == "a":
        color = np.zeros((H, W, 3), np.uint8)
    elif normal:
        src = rebuild_z(rgb) if layout == "rg" else rgb
        color = upscale_tileable(src, upscale_fn, name, factor, s.pad)
        if s.renormalize and layout == "rgb":
            color = renormalize(color, model_space=plan.path.stem.lower().endswith("_msn"))
    elif layout == "r":
        r = upscale_gray(rgb[..., 0], upscale_fn, name, factor, s.pad)
        color = np.dstack([r, np.zeros_like(r), np.zeros_like(r)])
    elif layout == "rg" and s.separate_channels:
        r = upscale_gray(rgb[..., 0], upscale_fn, name, factor, s.pad)
        g = upscale_gray(rgb[..., 1], upscale_fn, name, factor, s.pad)
        color = np.dstack([r, g, np.zeros_like(r)])
    else:
        color = upscale_tileable(rgb, upscale_fn, name, factor, s.pad)

    if has_alpha:
        if s.alpha_mode == "model":
            a = upscale_gray(alpha, upscale_fn, name, factor, s.pad)
        else:
            a = np.asarray(Image.fromarray(np.ascontiguousarray(alpha), "L").resize((W, H), LANCZOS))
    else:
        a = np.full((H, W), 255, np.uint8)

    out = np.dstack([color, a]).astype(np.uint8)

    # Last step for every texture: match the original's colours in every channel that gets stored,
    # so nothing done above (model, renormalizing, alpha) can leave a tint behind.
    if s.color_fix:
        stored = STORED_CHANNELS[layout] + ([3] if has_alpha and layout != "a" else [])
        out[..., stored] = color_fix_tileable(out[..., stored], rgba[..., stored], factor, wrap=s.pad > 0)

    if normal and layout == "rg" and s.renormalize:
        out[..., :3] = clamp_xy(out[..., :3])
    return out, has_alpha


def process_file(plan: Plan, s: Settings, texconv_path: str, upscale_fn: UpscaleFn,
                 should_cancel: Callable[[], bool] = lambda: False) -> Result:
    if plan.skip_reason:
        return Result("skipped", plan.skip_reason, plan)

    info = plan.info
    try:
        with tempfile.TemporaryDirectory(prefix="dds_upscale_") as tmp:
            tmp = Path(tmp)
            png = texconv.decode_to_png(texconv_path, plan.path, tmp, info)
            with Image.open(png) as im:
                rgba = np.array(im.convert("RGBA"))

            out, has_alpha = upscale_pixels(rgba, plan, s, upscale_fn)
            if should_cancel():
                raise Cancelled()

            up_dir = tmp / "up"
            up_dir.mkdir()
            up_png = up_dir / (plan.path.stem + ".png")
            Image.fromarray(out, "RGBA").save(up_png, compress_level=1)

            enc_dir = tmp / "dds"
            enc_dir.mkdir()
            dds = texconv.encode_to_dds(texconv_path, up_png, enc_dir, info, has_alpha,
                                        data_texture=plan.kind in ("normal", "specular"))
            # copy next to the destination, then swap it in, so an interrupted
            # run never leaves a half-written .dds behind
            plan.out_path.parent.mkdir(parents=True, exist_ok=True)
            part = plan.out_path.with_name(plan.out_path.name + ".part")
            shutil.copyfile(dds, part)
            os.replace(part, plan.out_path)
            preview = _preview(out)
    except Cancelled:
        return Result("stopped", "stopped before finishing (nothing written)", plan)
    except Exception as e:
        return Result("failed", str(e) or type(e).__name__, plan)

    h, w = out.shape[:2]
    return Result("done", f"{info.width}x{info.height} → {w}x{h} ({info.format})", plan, preview)
