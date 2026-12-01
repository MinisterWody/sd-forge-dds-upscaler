"""DDS Upscaler tab for Stable Diffusion WebUI Forge (also works in AUTOMATIC1111).

The layout follows Extras > Batch from Directory: the folders sit in a tab on the left with the
settings in collapsible sections below them, and the Generate-style button, results gallery and
log are on the right.
"""
import html
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import gradio as gr

from modules import devices, modelloader, script_callbacks, shared, ui_common
from modules.call_queue import queue_lock
from modules.ui_components import FormRow, InputAccordion, ToolButton

try:
    from modules.ui_components import ResizeHandleRow
except ImportError:  # older AUTOMATIC1111
    ResizeHandleRow = gr.Row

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
TEXTURE_TYPES = (  # kind, section title
    ("diffuse", "Diffuse maps (_d)"),
    ("normal", "Normal maps (_n)"),
    ("specular", "Specular maps (_s)"),
    ("other", "Other textures"),
)
# order of the settings inputs passed to scan() and run()
SETTING_NAMES = (
    "skip_existing", "scale", "max_size", "alpha_mode", "color_fix",
    "diffuse_on", "normal_on", "specular_on", "other_on",
    "up_diffuse", "up_normal", "up_specular", "up_other",
    "renormalize", "separate_channels", "pad",
)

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
    raise ValueError(f"upscaler '{name}' not found; press 🔄 next to the upscaler lists")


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


def build_settings(out_root, values):
    v = dict(zip(SETTING_NAMES, values))
    kinds = frozenset(kind for kind, _ in TEXTURE_TYPES if v[f"{kind}_on"])
    if not kinds:
        raise ValueError("Tick at least one texture type.")
    return pipeline.Settings(
        out_root=out_root,
        scale=int(str(v["scale"]).rstrip("x")),
        max_size=int(v["max_size"]),
        upscaler_color=v["up_diffuse"],
        upscaler_normal=v["up_normal"],
        upscaler_specular=v["up_specular"],
        upscaler_other=v["up_other"],
        kinds=kinds,
        alpha_mode="model" if v["alpha_mode"] == "Upscaler model" else "lanczos",
        color_fix=bool(v["color_fix"]),
        separate_channels=bool(v["separate_channels"]),
        renormalize=bool(v["renormalize"]),
        pad=int(v["pad"]),
        skip_existing=bool(v["skip_existing"]),
    )


def message_html(text, error=False):
    cls = "dds-upscaler-msg dds-upscaler-error" if error else "dds-upscaler-msg"
    return f"<div class='{cls}'>{esc(text)}</div>"


def table_html(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    return (f"<div class='dds-upscaler-table-wrap'><table class='dds-upscaler-table'>"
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

def scan(input_dir, output_dir, *values):
    try:
        in_root, out_root = resolve_dirs(input_dir, output_dir)
        settings = build_settings(out_root, values)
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
        f"<div class='dds-upscaler-msg'><b>{len(plans)}</b> textures in <code>{esc(in_root)}</code> — "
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
        parts.append(f"<div class='dds-upscaler-msg'>… and {len(plans) - MAX_SCAN_ROWS} more</div>")
    return "".join(parts)


def run(input_dir, output_dir, show_results, texconv_override, *values):
    global _owns_state
    _stop.clear()
    try:
        in_root, out_root = resolve_dirs(input_dir, output_dir)
        settings = build_settings(out_root, values)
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
    header = (f"<div class='dds-upscaler-msg'>Found <b>{len(plans)}</b> textures in <code>{esc(in_root)}</code>: "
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
        status = (f"<div class='dds-upscaler-msg'><b>{processed} / {len(todo)}</b> — done {counts['done']}, "
                  f"failed {counts['failed']} — elapsed {fmt_time(elapsed)}"
                  + (f", about {fmt_time(eta)} left" if processed and processed < len(todo) else "") + "</div>")
        if current:
            status += f"<div class='dds-upscaler-msg dds-upscaler-current'>Working on <code>{esc(current)}</code>…</div>"
        return header + status + f"<div class='dds-upscaler-log'>{''.join(lines[:MAX_LOG_LINES])}</div>"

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
        cls = " class='dds-upscaler-error'" if result.status == "failed" else ""
        lines.insert(0, f"<div{cls}>[{i}/{len(todo)}] {esc(name)}: {esc(result.status)} — {esc(result.message)}</div>")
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


def refresh_upscalers():
    modelloader.load_upscalers()
    names = upscaler_names()
    return [gr.update(choices=names) for _ in TEXTURE_TYPES]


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
    upscalers = {}
    enabled = {}
    refresh_buttons = []

    with gr.Blocks(analytics_enabled=False) as tab:
        with ResizeHandleRow(equal_height=False, variant="compact"):
            with gr.Column(variant="compact"):
                with gr.Tabs(elem_id=f"mode_{TAB_ID}"):
                    with gr.TabItem("Batch from Directory", id="batch_from_directory", elem_id=f"{TAB_ID}_batch_directory_tab"):
                        input_dir = gr.Textbox(label="Input directory", **shared.hide_dirs, elem_id=f"{TAB_ID}_input_dir",
                                               placeholder="A folder of .dds textures (subfolders included), e.g. D:\\Mods\\MyMod\\Textures")
                        output_dir = gr.Textbox(label="Output directory", **shared.hide_dirs, elem_id=f"{TAB_ID}_output_dir",
                                                placeholder="Leave blank to save to '<input directory>_upscaled'. Subfolders are kept.")
                        with FormRow():
                            show_results = gr.Checkbox(label="Show result images", value=True, elem_id=f"{TAB_ID}_show_results")
                            skip_existing = gr.Checkbox(label="Skip already upscaled", value=True,
                                                        elem_id=f"{TAB_ID}_skip_existing",
                                                        tooltip="Textures that already exist in the output directory are left alone, "
                                                                "so a stopped batch can carry on where it left off.")
                            color_fix = gr.Checkbox(label="Keep original colors", value=True, elem_id=f"{TAB_ID}_color_fix",
                                                    tooltip="Every texture comes out with the original's tint and brightness, "
                                                            "whatever the upscaler does to colors (e.g. 4x-UltraSharp). "
                                                            "Applies to all texture types and channels; the model's detail is kept.")

                with gr.Row():
                    with gr.Accordion("Upscale", open=True, elem_id=f"{TAB_ID}_upscale"):
                        with FormRow():
                            scale = gr.Radio(label="Scale by", choices=["2x", "4x"], value="2x", elem_id=f"{TAB_ID}_scale")
                            max_size = gr.Dropdown(label="Max texture size", choices=["1024", "2048", "4096", "8192"],
                                                   value="4096", elem_id=f"{TAB_ID}_max_size")
                        with FormRow():
                            alpha_mode = gr.Radio(label="Alpha channel", choices=["Lanczos", "Upscaler model"], value="Lanczos",
                                                  elem_id=f"{TAB_ID}_alpha_mode")

                for kind, title in TEXTURE_TYPES:
                    with gr.Row():
                        with InputAccordion(True, label=title, elem_id=f"{TAB_ID}_{kind}") as enabled[kind]:
                            with FormRow():
                                upscalers[kind] = gr.Dropdown(label="Upscaler", choices=names, value=default,
                                                              elem_id=f"{TAB_ID}_{kind}_upscaler")
                                refresh_buttons.append(ToolButton(ui_common.refresh_symbol, elem_id=f"{TAB_ID}_{kind}_refresh",
                                                                  tooltip="Refresh the upscaler list"))
                            if kind == "normal":
                                renormalize = gr.Checkbox(label="Renormalize after upscaling", value=True,
                                                          elem_id=f"{TAB_ID}_renormalize")
                            elif kind == "specular":
                                separate = gr.Checkbox(label="Upscale specular (red) and gloss (green) separately", value=True,
                                                       elem_id=f"{TAB_ID}_separate_channels")

                with gr.Row():
                    with gr.Accordion("Advanced", open=False, elem_id=f"{TAB_ID}_advanced"):
                        pad = gr.Slider(label="Seam padding (px)", minimum=0, maximum=128, step=8, value=32, elem_id=f"{TAB_ID}_pad")
                        texconv_path = gr.Textbox(label="texconv path", elem_id=f"{TAB_ID}_texconv",
                                                  placeholder=f"Leave blank to use texconv.exe from {EXT_ROOT}")

            with gr.Column():
                with gr.Row(elem_id=f"{TAB_ID}_generate_box", elem_classes=["generate-box", "generate-box-compact"]):
                    scan_button = gr.Button("Scan", elem_id=f"{TAB_ID}_scan", scale=1,
                                            tooltip="List the textures in the input directory and what will happen to each. Changes nothing.")
                    run_button = gr.Button("Upscale", variant="primary", elem_id=f"{TAB_ID}_generate", scale=4)
                    stop_button = gr.Button("Stop", elem_id=f"{TAB_ID}_stop", scale=4, visible=False,
                                            tooltip="Stop after discarding the texture in progress")

                with gr.Column(elem_id=f"{TAB_ID}_results"):
                    with gr.Column(variant="panel", elem_id=f"{TAB_ID}_results_panel"):
                        with gr.Group(elem_id=f"{TAB_ID}_gallery_container"):
                            gallery = gr.Gallery(label="Output", show_label=False, elem_id=f"{TAB_ID}_gallery", columns=4,
                                                 preview=True, height=getattr(shared.opts, "gallery_height", None) or None,
                                                 interactive=False, object_fit="contain")
                        with gr.Row(elem_id=f"image_buttons_{TAB_ID}", elem_classes="image-buttons"):
                            open_button = ToolButton(ui_common.folder_symbol, elem_id=f"{TAB_ID}_open_folder",
                                                     visible=not shared.cmd_opts.hide_ui_dir_config,
                                                     tooltip="Open the output directory.")
                        status = gr.HTML(elem_id=f"html_log_{TAB_ID}",
                                         value=message_html("Press Scan to see what's in a folder, or Upscale to start."))

        settings_inputs = [
            skip_existing, scale, max_size, alpha_mode, color_fix,
            *(enabled[kind] for kind, _ in TEXTURE_TYPES),
            *(upscalers[kind] for kind, _ in TEXTURE_TYPES),
            renormalize, separate, pad,
        ]
        assert len(settings_inputs) == len(SETTING_NAMES)

        scan_button.click(fn=scan, inputs=[input_dir, output_dir, *settings_inputs], outputs=[status])

        run_button.click(
            fn=lambda: (gr.update(visible=False), gr.update(visible=True)),
            inputs=[], outputs=[run_button, stop_button], queue=False, show_progress="hidden",
        ).then(
            fn=run, inputs=[input_dir, output_dir, show_results, texconv_path, *settings_inputs],
            outputs=[gallery, status], show_progress="minimal",
        ).then(
            fn=lambda: (gr.update(visible=True), gr.update(visible=False)),
            inputs=[], outputs=[run_button, stop_button], queue=False, show_progress="hidden",
        )
        stop_button.click(fn=stop, inputs=[], outputs=[], queue=False)
        upscaler_dropdowns = [upscalers[kind] for kind, _ in TEXTURE_TYPES]
        for button in refresh_buttons:
            button.click(fn=refresh_upscalers, inputs=[], outputs=upscaler_dropdowns, show_progress="hidden")
        open_button.click(fn=open_output, inputs=[input_dir, output_dir], outputs=[])

    return [(tab, "DDS Upscaler", TAB_ID)]


script_callbacks.on_ui_tabs(on_ui_tabs)
