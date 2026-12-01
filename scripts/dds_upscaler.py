"""DDS Upscaler tab for Stable Diffusion WebUI Forge (also works in AUTOMATIC1111)."""
import html
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import gradio as gr

from modules import devices, modelloader, script_callbacks, shared, ui_common
from modules.call_queue import queue_lock
from modules.ui_components import ToolButton

EXT_ROOT = Path(__file__).resolve().parent.parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from lib_dds_upscaler import pipeline  # noqa: E402
from lib_dds_upscaler.texconv import find_texconv  # noqa: E402

TAB_ID = "dds_upscaler"
JOB = "dds_upscaler"
MAX_GALLERY = 100
MAX_LOG_LINES = 300
MAX_SCAN_ROWS = 1000
PREFERRED_UPSCALERS = ("4x-UltraSharp", "4x_foolhardy_Remacri", "R-ESRGAN 4x+", "ESRGAN_4x")
KIND_LABELS = {
    "Diffuse (_d)": "diffuse",
    "Normal (_n)": "normal",
    "Specular (_s)": "specular",
    "Other": "other",
}

_stop = threading.Event()
_state_guard = threading.Lock()
_owns_state = False


# --------------------------------------------------------------------------- helpers

def upscaler_names():
    return [x.name for x in shared.sd_upscalers]


def default_upscaler(names):
    for name in PREFERRED_UPSCALERS:
        if name in names:
            return name
    for name in names:
        if name not in ("None", "Lanczos", "Nearest"):
            return name
    return names[0] if names else None


def run_upscaler(image, name, factor):
    for upscaler in shared.sd_upscalers:
        if upscaler.name == name:
            return upscaler.scaler.upscale(image, factor, upscaler.data_path)
    raise ValueError(f"upscaler '{name}' not found; press the refresh button next to the upscaler lists")


def log(msg):
    print(f"[DDS Upscaler] {msg}")


def esc(value):
    return html.escape(str(value))


def resolve_dirs(input_dir, output_dir):
    if shared.cmd_opts.hide_ui_dir_config:
        raise ValueError("Directory access is disabled on this server (--hide-ui-dir-config).")
    input_dir = (input_dir or "").strip().strip('"')
    if not input_dir:
        raise ValueError("Enter an input directory.")
    in_root = Path(input_dir).expanduser()
    if not in_root.is_dir():
        raise ValueError(f"Input directory not found: {in_root}")
    in_root = in_root.resolve()
    output_dir = (output_dir or "").strip().strip('"')
    if output_dir:
        out_root = Path(output_dir).expanduser().resolve()
    elif in_root.name:
        out_root = in_root.with_name(in_root.name + "_upscaled")
    else:
        raise ValueError("Set an output directory (the input is a drive root, so there's no default).")
    if out_root == in_root:
        raise ValueError("The output directory must be different from the input directory, or your original files would be overwritten.")
    return in_root, out_root


def build_settings(out_root, skip_existing, scale, max_size, up_color, up_normal, up_spec,
                   kinds, alpha_mode, separate, renorm, pad):
    selected = frozenset(KIND_LABELS[k] for k in (kinds or []) if k in KIND_LABELS)
    if not selected:
        raise ValueError("Select at least one texture type.")
    return pipeline.Settings(
        out_root=out_root,
        scale=int(str(scale).rstrip("x")),
        max_size=int(max_size),
        upscaler_color=up_color,
        upscaler_normal=up_normal,
        upscaler_specular=up_spec,
        kinds=selected,
        alpha_mode="model" if alpha_mode == "Upscaler model" else "lanczos",
        separate_channels=bool(separate),
        renormalize=bool(renorm),
        pad=int(pad),
        skip_existing=bool(skip_existing),
    )


def message_html(text, error=False):
    color = "var(--error-text-color, #e5484d)" if error else "var(--body-text-color)"
    return f"<div style='padding:8px;color:{color}'>{esc(text)}</div>"


def table_html(headers, rows):
    head = "".join(f"<th style='text-align:left;padding:2px 8px'>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td style='padding:2px 8px;white-space:nowrap'>{esc(c)}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return (f"<div style='overflow-x:auto;max-width:100%'><table style='border-collapse:collapse;font-size:90%;margin:6px 0'>"
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def skip_summary(plans):
    reasons = Counter()
    for p in plans:
        if p.skip_reason:
            reason = p.skip_reason
            if reason.startswith("already ") and "max size" in reason:
                reason = "already at or above max size"
            reasons[reason] += 1
    return reasons


def fmt_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}" if seconds >= 3600 else f"{seconds // 60}:{seconds % 60:02d}"


def plan_all(in_root, settings):
    files = pipeline.find_textures(in_root, settings.out_root)
    return [pipeline.plan_file(p, in_root, settings) for p in files]


# --------------------------------------------------------------------------- actions

def scan(input_dir, output_dir, skip_existing, scale, max_size, up_color, up_normal, up_spec,
         kinds, alpha_mode, separate, renorm, pad):
    try:
        in_root, out_root = resolve_dirs(input_dir, output_dir)
        settings = build_settings(out_root, skip_existing, scale, max_size, up_color, up_normal, up_spec,
                                  kinds, alpha_mode, separate, renorm, pad)
    except ValueError as e:
        return message_html(e, error=True)

    plans = plan_all(in_root, settings)
    if not plans:
        return message_html(f"No .dds files found in {in_root}", error=True)

    todo = [p for p in plans if not p.skip_reason]
    groups = Counter()
    for p in plans:
        if p.info:
            header = "DX10" if p.info.dx10 else "legacy"
            groups[(p.kind, p.info.format, header)] += 1
        else:
            groups[(p.kind, "unreadable", "")] += 1

    parts = [
        f"<div style='padding:4px 8px'><b>{len(plans)}</b> textures in <code>{esc(in_root)}</code> — "
        f"<b>{len(todo)}</b> would be upscaled into <code>{esc(out_root)}</code></div>",
        table_html(["Type", "Format", "Header", "Files"],
                   [(k, f, h, n) for (k, f, h), n in sorted(groups.items())]),
    ]
    reasons = skip_summary(plans)
    if reasons:
        parts.append(table_html(["Skipped because", "Files"], reasons.most_common()))

    rows = []
    for p in plans[:MAX_SCAN_ROWS]:
        info = p.info
        size = f"{info.width}x{info.height}" if info else ""
        target = f"{info.width * p.factor}x{info.height * p.factor}" if info and not p.skip_reason else ""
        rows.append((p.rel.as_posix(), p.kind, info.format if info else "", size,
                     info.mips if info else "", target or f"skip: {p.skip_reason}"))
    parts.append(table_html(["File", "Type", "Format", "Size", "Mips", "Result"], rows))
    if len(plans) > MAX_SCAN_ROWS:
        parts.append(f"<div style='padding:4px 8px'>… and {len(plans) - MAX_SCAN_ROWS} more</div>")
    return "".join(parts)


def run(input_dir, output_dir, show_results, skip_existing, scale, max_size, up_color, up_normal, up_spec,
        kinds, alpha_mode, separate, renorm, pad, texconv_override):
    global _owns_state
    _stop.clear()
    try:
        in_root, out_root = resolve_dirs(input_dir, output_dir)
        settings = build_settings(out_root, skip_existing, scale, max_size, up_color, up_normal, up_spec,
                                  kinds, alpha_mode, separate, renorm, pad)
        texconv = find_texconv(EXT_ROOT, texconv_override)
        if not texconv:
            raise ValueError(f"texconv.exe not found. Put it in {EXT_ROOT} (download it from "
                             "https://github.com/microsoft/DirectXTex/releases), or set its path under Advanced.")
    except ValueError as e:
        yield [], message_html(e, error=True)
        return

    plans = plan_all(in_root, settings)
    todo = [p for p in plans if not p.skip_reason]
    reasons = skip_summary(plans)
    header = (f"<div style='padding:4px 8px'>Found <b>{len(plans)}</b> textures in <code>{esc(in_root)}</code>: "
              f"<b>{len(todo)}</b> to upscale → <code>{esc(out_root)}</code></div>")
    if reasons:
        header += table_html(["Skipped because", "Files"], reasons.most_common())
    if not todo:
        yield [], header
        return

    log(f"upscaling {len(todo)} textures from {in_root} into {out_root} (texconv: {texconv})")
    counts = Counter()
    lines = []
    gallery = []
    started = time.time()
    last_yield = 0.0

    def render(current=None):
        processed = counts["done"] + counts["failed"]
        elapsed = time.time() - started
        eta = elapsed / processed * (len(todo) - processed) if processed else 0
        status = (f"<div style='padding:4px 8px'><b>{processed} / {len(todo)}</b> — done {counts['done']}, "
                  f"failed {counts['failed']} — elapsed {fmt_time(elapsed)}"
                  + (f", about {fmt_time(eta)} left" if processed and processed < len(todo) else "") + "</div>")
        if current:
            status += f"<div style='padding:0 8px;opacity:.75'>Working on <code>{esc(current)}</code>…</div>"
        log_html = "".join(lines[:MAX_LOG_LINES])
        return (header + status +
                f"<div style='padding:4px 8px;font-family:monospace;font-size:85%;max-height:45vh;overflow-y:auto'>{log_html}</div>")

    yield [], render(todo[0].rel.as_posix())

    for i, plan in enumerate(todo, 1):
        if _stop.is_set():
            lines.insert(0, "<div>Stopped.</div>")
            break

        name = plan.rel.as_posix()
        with queue_lock:
            with _state_guard:
                shared.state.begin(job=JOB)
                shared.state.textinfo = f"DDS upscale {i}/{len(todo)}: {name}"
                _owns_state = True
            try:
                result = pipeline.process_file(plan, settings, texconv, run_upscaler,
                                               should_cancel=lambda: shared.state.interrupted)
            except Exception as e:  # never let one file kill the batch
                result = pipeline.Result("failed", str(e), plan)
            finally:
                with _state_guard:
                    _owns_state = False
                    shared.state.end()

        counts[result.status] += 1
        color = {"done": "inherit", "failed": "var(--error-text-color, #e5484d)"}.get(result.status, "inherit")
        lines.insert(0, f"<div style='color:{color}'>[{i}/{len(todo)}] {esc(name)}: {esc(result.status)} — {esc(result.message)}</div>")
        log(f"[{i}/{len(todo)}] {name}: {result.status} - {result.message}")

        if result.status == "done" and show_results and result.preview is not None:
            gallery.append((result.preview, name))
            gallery = gallery[-MAX_GALLERY:]

        if result.status == "stopped":
            lines.insert(0, "<div>Stopped.</div>")
            break

        now = time.time()
        if now - last_yield > 0.3 or i == len(todo):
            last_yield = now
            nxt = todo[i].rel.as_posix() if i < len(todo) else None
            yield (gallery if show_results else gr.update()), render(nxt)

    devices.torch_gc()
    log(f"finished: {dict(counts)}")
    yield (gallery if show_results else []), render()


def stop():
    _stop.set()
    with _state_guard:
        if _owns_state:
            shared.state.interrupt()


def open_output(input_dir, output_dir):
    try:
        _, out_root = resolve_dirs(input_dir, output_dir)
    except ValueError as e:
        gr.Warning(str(e))
        return
    if not out_root.is_dir():
        gr.Warning(f"Output folder doesn't exist yet: {out_root}")
        return
    try:
        from modules.util import open_folder
    except ImportError:  # older AUTOMATIC1111 versions
        import os
        open_folder = os.startfile if hasattr(os, "startfile") else (lambda p: None)
    open_folder(str(out_root))


# --------------------------------------------------------------------------- UI

def on_ui_tabs():
    names = upscaler_names()
    default = default_upscaler(names)

    with gr.Blocks(analytics_enabled=False) as tab:
        with gr.Row(equal_height=False):
            with gr.Column(variant="compact"):
                input_dir = gr.Textbox(label="Input directory", elem_id=f"{TAB_ID}_input_dir", **shared.hide_dirs,
                                       placeholder="Folder with .dds files, searched recursively, e.g. D:\\Mods\\MyMod\\Textures")
                output_dir = gr.Textbox(label="Output directory", elem_id=f"{TAB_ID}_output_dir", **shared.hide_dirs,
                                        placeholder="Leave blank to use '<input directory>_upscaled'. The folder structure is kept.")
                with gr.Row():
                    show_results = gr.Checkbox(label="Show result images", value=True, elem_id=f"{TAB_ID}_show_results")
                    skip_existing = gr.Checkbox(label="Skip textures already in the output folder", value=True,
                                                elem_id=f"{TAB_ID}_skip_existing")

                with gr.Row():
                    scale = gr.Radio(label="Scale by", choices=["2x", "4x"], value="2x", elem_id=f"{TAB_ID}_scale")
                    max_size = gr.Dropdown(label="Max texture size", choices=["1024", "2048", "4096", "8192"],
                                           value="4096", elem_id=f"{TAB_ID}_max_size")

                with gr.Row():
                    up_color = gr.Dropdown(label="Upscaler: diffuse & other", choices=names, value=default,
                                           elem_id=f"{TAB_ID}_upscaler_color")
                    up_normal = gr.Dropdown(label="Upscaler: normal maps (_n)", choices=names, value=default,
                                            elem_id=f"{TAB_ID}_upscaler_normal")
                    up_spec = gr.Dropdown(label="Upscaler: specular maps (_s)", choices=names, value=default,
                                          elem_id=f"{TAB_ID}_upscaler_specular")
                    ui_common.create_refresh_button([up_color, up_normal, up_spec], modelloader.load_upscalers,
                                                    lambda: {"choices": upscaler_names()}, f"{TAB_ID}_refresh_upscalers")

                kinds = gr.CheckboxGroup(label="Texture types", choices=list(KIND_LABELS), value=list(KIND_LABELS),
                                         elem_id=f"{TAB_ID}_kinds")

                with gr.Accordion("Advanced", open=False):
                    alpha_mode = gr.Radio(label="Alpha channel", choices=["Lanczos", "Upscaler model"], value="Lanczos",
                                          elem_id=f"{TAB_ID}_alpha_mode")
                    separate = gr.Checkbox(label="Upscale one/two-channel data maps (BC4, BC5 specular) one channel at a time",
                                           value=True, elem_id=f"{TAB_ID}_separate_channels")
                    renorm = gr.Checkbox(label="Renormalize normal maps after upscaling", value=True,
                                         elem_id=f"{TAB_ID}_renormalize")
                    pad = gr.Slider(label="Seam padding in pixels (wraps around, keeps tiling textures seamless)",
                                    minimum=0, maximum=128, step=8, value=32, elem_id=f"{TAB_ID}_pad")
                    texconv_path = gr.Textbox(label="texconv path", elem_id=f"{TAB_ID}_texconv",
                                              placeholder=f"Leave blank to use texconv.exe from {EXT_ROOT} or PATH")

            with gr.Column():
                with gr.Row():
                    scan_button = gr.Button("Scan", elem_id=f"{TAB_ID}_scan")
                    run_button = gr.Button("Upscale", variant="primary", elem_id=f"{TAB_ID}_run")
                    stop_button = gr.Button("Stop", variant="stop", elem_id=f"{TAB_ID}_stop")
                    open_button = ToolButton(ui_common.folder_symbol, elem_id=f"{TAB_ID}_open_folder",
                                             visible=not shared.cmd_opts.hide_ui_dir_config,
                                             tooltip="Open output directory")
                gallery = gr.Gallery(label="Results", show_label=False, elem_id=f"{TAB_ID}_gallery",
                                     columns=4, height=480, object_fit="contain")
                status = gr.HTML(elem_id=f"{TAB_ID}_status",
                                 value=message_html("Press Scan to see what's in a folder, or Upscale to start."))

        common = [skip_existing, scale, max_size, up_color, up_normal, up_spec, kinds, alpha_mode, separate, renorm, pad]
        scan_button.click(fn=scan, inputs=[input_dir, output_dir, *common], outputs=[status])
        run_button.click(fn=run, inputs=[input_dir, output_dir, show_results, *common, texconv_path],
                         outputs=[gallery, status], show_progress="minimal")
        stop_button.click(fn=stop, inputs=[], outputs=[], queue=False)
        open_button.click(fn=open_output, inputs=[input_dir, output_dir], outputs=[])

    return [(tab, "DDS Upscaler", TAB_ID)]


script_callbacks.on_ui_tabs(on_ui_tabs)
