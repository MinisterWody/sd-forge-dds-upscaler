"""Run with:  python -m pytest tests   (no Forge or texconv needed)."""
import json
import os
import stat
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib_dds_upscaler import pipeline  # noqa: E402
from lib_dds_upscaler.dds import read_dds_info, texture_kind  # noqa: E402
from fake_texconv import read_dds_pixels, write_dds  # noqa: E402


# --------------------------------------------------------------------------- fixtures

@pytest.fixture
def texconv(tmp_path, monkeypatch):
    """An executable fake texconv; returns (path, function returning logged calls)."""
    log = tmp_path / "texconv_calls.jsonl"
    log.write_text("")
    monkeypatch.setenv("FAKE_TEXCONV_LOG", str(log))
    script = tmp_path / "texconv"
    script.write_text(f"#!{sys.executable}\nimport runpy, sys\nsys.argv[0] = {str(ROOT / 'tests' / 'fake_texconv.py')!r}\n"
                      f"runpy.run_path(sys.argv[0], run_name='__main__')\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script), lambda: [json.loads(line) for line in log.read_text().splitlines()]


class FakeUpscaler:
    def __init__(self):
        self.calls = []

    def __call__(self, img, name, factor):
        self.calls.append((name, img.size, factor))
        return img.resize((img.width * factor, img.height * factor), Image.NEAREST)


def noise(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 4), dtype=np.uint8)


def normal_map(h, w):
    y, x = np.mgrid[0:h, 0:w]
    nx = 0.5 * np.sin(x / 5.0)
    ny = 0.5 * np.cos(y / 7.0)
    nz = np.sqrt(1 - nx ** 2 - ny ** 2)
    rgb = np.stack([nx, ny, nz], -1)
    rgba = np.full((h, w, 4), 255, np.uint8)
    rgba[..., :3] = np.round((rgb + 1) * 127.5)
    return rgba


def make_tree(root):
    tex = root / "Textures"
    (tex / "actors").mkdir(parents=True)
    (tex / "arch").mkdir()
    opaque = noise(64, 64, 1)
    opaque[..., 3] = 255
    write_dds(tex / "actors" / "body_d.dds", opaque, "BC1_UNORM", dx10=False, mips=7)
    write_dds(tex / "actors" / "body_n.dds", normal_map(64, 64), "BC5_UNORM", dx10=False, mips=7)
    write_dds(tex / "actors" / "body_s.dds", noise(64, 64, 2), "BC5_UNORM", dx10=False, mips=7)
    write_dds(tex / "arch" / "wall_d.dds", noise(32, 32, 3), "BC7_UNORM_SRGB", dx10=True, mips=1)
    write_dds(tex / "arch" / "wall_n.dds", normal_map(32, 32), "BC3_UNORM", dx10=False, mips=6)
    write_dds(tex / "arch" / "huge_d.dds", opaque, "BC1_UNORM", dx10=False)
    # pretend huge_d is 4096x4096 by patching the header only
    data = bytearray((tex / "arch" / "huge_d.dds").read_bytes())
    struct.pack_into("<II", data, 12, 4096, 4096)
    (tex / "arch" / "huge_d.dds").write_bytes(bytes(data))
    cube = bytearray((tex / "actors" / "body_d.dds").read_bytes())
    struct.pack_into("<I", cube, 112, 0x200 | 0xFC00)
    (tex / "arch" / "sky_e.dds").write_bytes(bytes(cube))
    (tex / "arch" / "readme.txt").write_text("not a texture")
    return tex


# --------------------------------------------------------------------------- header parsing

def test_headers(tmp_path):
    rgba = noise(8, 8)
    cases = [
        ("BC1_UNORM", False), ("BC3_UNORM", False), ("BC5_UNORM", False), ("BC4_UNORM", False),
        ("BC7_UNORM_SRGB", True), ("BC5_UNORM", True), ("B8G8R8X8_UNORM", False),
        ("B8G8R8A8_UNORM", False), ("A8_UNORM", False),
    ]
    for fmt, dx10 in cases:
        p = tmp_path / f"t_{fmt}_{dx10}.dds"
        write_dds(p, rgba, fmt, dx10, mips=4)
        info = read_dds_info(p)
        assert (info.format, info.dx10, info.supported, info.mips) == (fmt, dx10, True, 4), (fmt, dx10, info)

    p = tmp_path / "hdr.dds"
    write_dds(p, rgba, "BC7_UNORM", dx10=True)
    data = bytearray(p.read_bytes())
    struct.pack_into("<I", data, 128, 95)  # BC6H_UF16
    p.write_bytes(bytes(data))
    info = read_dds_info(p)
    assert not info.supported and info.format == "BC6H_UF16"

    p.write_bytes(b"not a dds file at all" * 10)
    with pytest.raises(ValueError):
        read_dds_info(p)


def test_kind_and_factor():
    assert texture_kind("a/b/Body_N.dds") == "normal"
    assert texture_kind("x_msn.dds") == "normal"
    assert texture_kind("x_s.DDS") == "specular"
    assert texture_kind("x_d.dds") == "diffuse"
    assert texture_kind("x_g.dds") == "other"
    assert pipeline.effective_factor(1024, 1024, 4, 4096) == 4
    assert pipeline.effective_factor(2048, 1024, 4, 4096) == 2
    assert pipeline.effective_factor(4096, 4096, 2, 4096) == 1
    assert pipeline.effective_factor(512, 2048, 2, 2048) == 1


# --------------------------------------------------------------------------- pixel maths

def test_normals_unit_length():
    rgb = normal_map(16, 16)[..., :3].copy()
    rg = rgb.copy()
    rg[..., 2] = 0
    rebuilt = pipeline.rebuild_z(rg)
    assert np.abs(rebuilt.astype(int) - rgb.astype(int)).max() <= 2
    messy = np.random.default_rng(5).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    v = pipeline.renormalize(messy).astype(np.float32) / 127.5 - 1
    assert np.allclose(np.linalg.norm(v, axis=-1), 1.0, atol=0.02)
    assert (v[..., 2] >= -0.01).all()
    # model-space normals keep their direction, including negative z
    ms = pipeline.renormalize(messy, model_space=True).astype(np.float32) / 127.5 - 1
    assert np.allclose(np.linalg.norm(ms, axis=-1), 1.0, atol=0.02)
    assert (ms[..., 2] < -0.1).any()


def test_wrap_padding_is_used_and_cropped():
    up = FakeUpscaler()
    rgb = noise(20, 30)[..., :3]
    out = pipeline.upscale_tileable(rgb, up, "m", 2, pad=8)
    assert up.calls == [("m", (30 + 16, 20 + 16), 2)]
    assert out.shape == (40, 60, 3)
    # nearest-neighbour fake: every source pixel becomes a 2x2 block of itself
    assert (out[::2, ::2] == rgb).all()


def tinting_model(img, name, factor):
    """A sharp upscaler that also shifts colour and contrast, like some GAN models do."""
    up = np.asarray(img.resize((img.width * factor, img.height * factor), Image.NEAREST)).astype(np.float32)
    return Image.fromarray(np.clip(up * (0.92, 1.0, 1.05) + (22, 6, -14), 0, 255).astype(np.uint8), "RGB")


def test_color_fix_removes_model_tint_but_keeps_detail():
    y, x = np.mgrid[0:64, 0:64]
    src = np.stack([60 + 40 * np.sin(x / 3.0), 120 + 50 * np.cos(y / 4.0), 140 + 30 * np.sin((x + y) / 5.0)], -1)
    src = np.round(src).astype(np.uint8)
    plain = pipeline.upscale_tileable(src, tinting_model, "m", 2, pad=8)
    fixed = pipeline.color_fix_tileable(plain, src, 2)
    mean = lambda im: im.reshape(-1, 3).astype(np.float64).mean(0)  # noqa: E731
    assert (np.abs(mean(plain) - mean(src)) > 5).any()                     # the fake model really tints
    assert np.abs(mean(fixed) - mean(src)).max() < 0.5, mean(fixed) - mean(src)
    # detail kept: the fixed result still follows the model's pixel-level structure
    a = fixed.astype(np.float32) - fixed.mean((0, 1))
    b = plain.astype(np.float32) - plain.mean((0, 1))
    assert (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()) > 0.97
    # a model that doesn't drift is left exactly as it is
    nearest = np.repeat(np.repeat(src, 2, 0), 2, 1)
    assert np.abs(pipeline.color_fix_tileable(nearest, src, 2).astype(int) - nearest.astype(int)).max() <= 1


def test_clamp_xy_only_touches_out_of_range_normals():
    inside = np.array([[[128, 200, 0], [60, 128, 0]]], np.uint8)
    out = pipeline.clamp_xy(inside)
    assert (out[..., :2] == inside[..., :2]).all()                       # stored x/y unchanged
    outside = pipeline.clamp_xy(np.array([[[250, 250, 0]]], np.uint8)).astype(np.float32) / 127.5 - 1
    assert abs(np.hypot(outside[0, 0, 0], outside[0, 0, 1]) - 1) < 0.02  # pulled back onto the circle


def test_every_texture_keeps_its_original_tint(tmp_path, texconv):
    """With a tinting model, every texture type and format must still come out with the original colours."""
    tc, _ = texconv
    tex = make_tree(tmp_path)

    def channel_means(path):
        info, px = read_dds_pixels(path)
        keep = {"rg": [0, 1]}.get("rg" if info.format.startswith("BC5") else "", [0, 1, 2, 3])
        return px[..., keep].reshape(-1, len(keep)).astype(np.float64).mean(0)

    for fix in (True, False):
        out_root = tmp_path / f"out_{fix}"
        s = pipeline.Settings(out_root=out_root, color_fix=fix, upscaler_color="m", upscaler_normal="m",
                              upscaler_specular="m")
        plans = [pipeline.plan_file(f, tex, s) for f in pipeline.find_textures(tex, out_root)]
        worst = {}
        for plan in plans:
            if plan.skip_reason:
                continue
            assert pipeline.process_file(plan, s, tc, tinting_model).status == "done"
            worst[plan.rel.as_posix()] = np.abs(channel_means(plan.out_path) - channel_means(plan.path)).max()
        assert len(worst) == 5
        if fix:
            assert max(worst.values()) < 1.5, worst          # all five: diffuse, normal x2, specular, alpha
        else:
            assert max(worst.values()) > 5, worst            # without the fix the tint is really there


# --------------------------------------------------------------------------- end to end

def test_batch_end_to_end(tmp_path, texconv):
    tc, calls = texconv
    tex = make_tree(tmp_path)
    out_root = tmp_path / "Textures_upscaled"
    s = pipeline.Settings(out_root=out_root, scale=2, max_size=4096,
                          upscaler_color="color-model", upscaler_normal="normal-model",
                          upscaler_specular="spec-model")
    files = pipeline.find_textures(tex, out_root)
    assert [f.name for f in files] == ["body_d.dds", "body_n.dds", "body_s.dds", "huge_d.dds", "sky_e.dds",
                                       "wall_d.dds", "wall_n.dds"]
    plans = {p.path.name: p for p in (pipeline.plan_file(f, tex, s) for f in files)}
    assert plans["huge_d.dds"].skip_reason.startswith("already 4096x4096")
    assert plans["sky_e.dds"].skip_reason.startswith("cubemap")

    up = FakeUpscaler()
    results = {name: pipeline.process_file(p, s, tc, up) for name, p in plans.items()}
    for name in ("body_d.dds", "body_n.dds", "body_s.dds", "wall_d.dds", "wall_n.dds"):
        assert results[name].status == "done", (name, results[name].message)
    assert results["huge_d.dds"].status == "skipped"

    # folder structure mirrored, format/header/mip style kept, size doubled
    for rel, fmt, dx10, mips in [("actors/body_d.dds", "BC1_UNORM", False, 8),
                                 ("actors/body_n.dds", "BC5_UNORM", False, 8),
                                 ("actors/body_s.dds", "BC5_UNORM", False, 8),
                                 ("arch/wall_d.dds", "BC7_UNORM_SRGB", True, 1),
                                 ("arch/wall_n.dds", "BC3_UNORM", False, 7)]:
        src = read_dds_info(tex / rel)
        info = read_dds_info(out_root / rel)
        assert (info.format, info.dx10, info.mips) == (fmt, dx10, mips), rel
        assert (info.width, info.height) == (src.width * 2, src.height * 2), rel
    assert not (out_root / "arch" / "huge_d.dds").exists()
    assert not list(out_root.rglob("*.part"))

    # the right model for each texture type; spec map done one channel at a time
    names = [c[0] for c in up.calls]
    assert names.count("spec-model") == 2
    assert names.count("normal-model") == 2
    assert names.count("color-model") == 2

    # texconv flags
    enc = {Path(c["inputs"][0]).stem: c for c in calls() if c.get("-ft") != "png"}
    assert "-dx9" in enc["body_d"]["flags"] and "-dx10" not in enc["body_d"]["flags"]
    assert "-dx10" in enc["wall_d"]["flags"] and "-srgbi" in enc["wall_d"]["flags"]
    assert "-sepalpha" in enc["wall_d"]["flags"] and "-sepalpha" not in enc["body_d"]["flags"]
    assert enc["wall_d"]["-m"] == "1" and enc["body_d"]["-m"] == "0"
    assert enc["wall_n"]["-bc"] == "u" and "-bc" not in enc["body_d"]
    dec = {Path(c["inputs"][0]).stem: c for c in calls() if c.get("-ft") == "png"}
    assert dec["wall_d"]["-f"] == "R8G8B8A8_UNORM_SRGB" and dec["body_d"]["-f"] == "R8G8B8A8_UNORM"

    # normal map really is a normal map: BC5 stores RG, Z must be reconstructible
    _, n = read_dds_pixels(out_root / "actors" / "body_n.dds")
    v = n[..., :2].astype(np.float32) / 127.5 - 1
    assert (np.sum(v ** 2, -1) <= 1.03).all()
    _, n3 = read_dds_pixels(out_root / "arch" / "wall_n.dds")
    v3 = n3[..., :3].astype(np.float32) / 127.5 - 1
    assert np.allclose(np.linalg.norm(v3, axis=-1), 1.0, atol=0.02)

    # alpha survives on the texture that had it
    _, wall = read_dds_pixels(out_root / "arch" / "wall_d.dds")
    assert wall[..., 3].min() < 255

    # second run: everything is already there
    again = [pipeline.plan_file(f, tex, s) for f in pipeline.find_textures(tex, out_root)]
    assert all(p.skip_reason for p in again)
    assert sum(p.skip_reason == "already in output folder" for p in again) == 5


def test_output_inside_input_is_ignored(tmp_path):
    tex = make_tree(tmp_path)
    inside = tex / "upscaled"
    inside.mkdir()
    write_dds(inside / "x_d.dds", noise(8, 8), "BC1_UNORM", dx10=False)
    names = [f.name for f in pipeline.find_textures(tex, inside)]
    assert "x_d.dds" not in names and "body_d.dds" in names


def test_stop_writes_nothing(tmp_path, texconv):
    tc, _ = texconv
    tex = make_tree(tmp_path)
    s = pipeline.Settings(out_root=tmp_path / "out")
    plan = pipeline.plan_file(tex / "actors" / "body_d.dds", tex, s)
    result = pipeline.process_file(plan, s, tc, FakeUpscaler(), should_cancel=lambda: True)
    assert result.status == "stopped"
    assert not plan.out_path.exists()


def test_texconv_failure_is_reported(tmp_path, texconv):
    _, _ = texconv
    tex = make_tree(tmp_path)
    s = pipeline.Settings(out_root=tmp_path / "out")
    plan = pipeline.plan_file(tex / "actors" / "body_d.dds", tex, s)
    result = pipeline.process_file(plan, s, str(tmp_path / "missing-texconv"), FakeUpscaler())
    assert result.status == "failed"
    assert not plan.out_path.exists()


def test_upscaler_per_type():
    s = pipeline.Settings(out_root=Path("out"), upscaler_color="d", upscaler_normal="n", upscaler_specular="s")
    assert [s.upscaler_for(k) for k in pipeline.KINDS] == ["d", "n", "s", "d"]
    s.upscaler_other = "o"
    assert s.upscaler_for("other") == "o"


def test_type_filter_and_texconv_lookup(tmp_path):
    from lib_dds_upscaler.texconv import find_texconv
    tex = make_tree(tmp_path)
    s = pipeline.Settings(out_root=tmp_path / "out", kinds=frozenset({"normal"}))
    plan = pipeline.plan_file(tex / "actors" / "body_d.dds", tex, s)
    assert plan.skip_reason == "diffuse maps not selected"

    (tmp_path / "texconv.exe").write_bytes(b"")
    assert find_texconv(tmp_path) == str(tmp_path / "texconv.exe")
    assert find_texconv(tmp_path / "nowhere", override=f'"{tmp_path / "texconv.exe"}"') == str(tmp_path / "texconv.exe")
    old_path = os.environ.get("PATH", "")
    try:
        os.environ["PATH"] = ""
        assert find_texconv(tmp_path / "nowhere") is None
    finally:
        os.environ["PATH"] = old_path
