import streamlit as st
import pandas as pd
import zipfile
import os
import time
import html
import re
import base64

from extractor import (
    IMAGE_EXTS,
    BuildResult,
    classify_file,
    group_files_by_color,
    is_leftover,
    is_overview_filename,
    is_valid_spectra_image,
    is_valid_overview_image,
    plan_queue,
    scan_upload,
    extract_data_from_image,
    extract_overview,
    extract_overview_table,
    merge_overview_pages,
    build_color_workbooks,
    make_zip,
)

import numpy as np
from jb5 import read_jb5
from icolor_weights import WAVELENGTHS as JB5_WL, WEIGHTS as JB5_WEIGHTS

APP_DIR = os.path.dirname(os.path.abspath(__file__))

_XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])


@st.cache_data(show_spinner=False, max_entries=500)
def swatch_hex(job_bytes):
    """The job's standard as an sRGB hex (D65, 10°), or None: the measured color, shown next to its name."""
    try:
        std = read_jb5(job_bytes).standard
        if std is None:
            return None
        xyz = (std.at(JB5_WL) / 100.0) @ np.array(JB5_WEIGHTS['D65']) / 100.0
        rgb = np.clip(_XYZ_TO_SRGB @ xyz, 0, 1)
        rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        return '#%02X%02X%02X' % tuple(int(round(c * 255)) for c in rgb)
    except Exception:
        return None


def swatch(hex_, color, why="No job file, so there is no measured color to show"):
    if hex_:
        return f'<span class="sw" style="background:{hex_}" title="{esc(color)}, measured standard (job file, D65)"></span>'
    return f'<span class="sw none" title="{esc(why)}"></span>'

# --- Session State Management ---
if "batches" not in st.session_state:
    st.session_state.batches = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "batch_counter" not in st.session_state:
    st.session_state.batch_counter = 1
if "is_processed" not in st.session_state:
    st.session_state.is_processed = False
if "excel_data" not in st.session_state:
    st.session_state.excel_data = None      # legacy combined workbook (spectra only)
if "zip_data" not in st.session_state:
    st.session_state.zip_data = None        # one workbook per color
if "workbooks" not in st.session_state:
    st.session_state.workbooks = None       # color -> xlsx bytes (per-color downloads)
if "run_summary" not in st.session_state:
    st.session_state.run_summary = None
if "results_stale" not in st.session_state:
    st.session_state.results_stale = False  # options changed after the last run
if "notices" not in st.session_state:
    st.session_state.notices = []           # upload problems, shown above the queue until dismissed


def add_notice(kind, files):
    """Records an upload problem with the files it concerns; a second one of the same kind joins the first."""
    for n in st.session_state.notices:
        if n['kind'] == kind:
            n['files'] += [f for f in files if f not in n['files']]
            return
    st.session_state.notices.append({'kind': kind, 'files': list(files)})


def reset_processing_state():
    """Clears the generated output files if the queue is modified."""
    st.session_state.is_processed = False
    st.session_state.excel_data = None
    st.session_state.zip_data = None
    st.session_state.workbooks = None
    st.session_state.run_summary = None
    st.session_state.results_stale = False


def options_changed():
    """An option changed: results stay (and stay downloadable) but are marked as made with the old options."""
    if st.session_state.get("is_processed"):
        st.session_state.results_stale = True


def get_base64_of_bin_file(filename):
    """Loads a file into base64 for CSS injection."""
    path = filename if os.path.isabs(filename) else os.path.join(APP_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    return None


def search_flags():
    """The active-search options, as keyword arguments for the extractor."""
    return {
        'search_fmd': st.session_state.get("search_fmd", True),
        'search_spectra': st.session_state.get("search_spectra", False),
        'search_overview': st.session_state.get("search_overview", False),
    }


def queued_names():
    return [f['name'] for b in st.session_state.batches for f in b['files']]


def queue_entry(filename, file_bytes, known_names=()):
    """Queue entry for an upload, or None to screen it out (see `extractor.scan_upload`)."""
    return scan_upload(filename, file_bytes, known_names, **search_flags())


def screen_uploaded_file(filename, file_bytes):
    return queue_entry(filename, file_bytes) is not None


# Backward compatible name
screen_uploaded_image = screen_uploaded_file


@st.cache_data(show_spinner=False, max_entries=4000)
def cached_screen(filename, file_bytes, known_names, search_fmd, search_spectra, search_overview):
    """`scan_upload` without the bytes in the answer: (keep, extra entry fields). Pure over its inputs,
    so a re-upload of the same file (or an undo + re-drop) is instant."""
    entry = scan_upload(filename, file_bytes, known_names, search_fmd=search_fmd,
                        search_spectra=search_spectra, search_overview=search_overview)
    if entry is None:
        return False, {}
    return True, {k: v for k, v in entry.items() if k not in ('name', 'bytes')}


def handle_upload():
    """Queues uploads at once (so they list immediately); their screening runs after the page renders."""
    upload_key = f"uploader_{st.session_state.uploader_key}"
    uploaded_files = st.session_state.get(upload_key)

    if not uploaded_files:
        return

    incoming = []
    for f in uploaded_files:
        if f.name.lower().endswith('.zip'):
            try:
                with zipfile.ZipFile(f, 'r') as zip_ref:
                    for zip_info in zip_ref.infolist():
                        if zip_info.is_dir() or zip_info.filename.startswith('__MACOSX') or os.path.basename(zip_info.filename).startswith('.'):
                            continue
                        if zip_info.filename.lower().endswith(IMAGE_EXTS + ('.xlsx', '.jb5')):
                            incoming.append((os.path.basename(zip_info.filename), zip_ref.read(zip_info.filename)))
            except Exception:
                add_notice('bad_zip', [f.name])
        else:
            incoming.append((f.name, f.getvalue()))

    if incoming:
        # names already queued plus this upload: a color with a named FMD is not searched for another
        st.session_state.batches.append({
            'batch_id': st.session_state.batch_counter,
            'files': [{'name': n, 'bytes': b, 'pending': True} for n, b in incoming],
            'known': tuple(queued_names() + [n for n, _ in incoming]),
            'flags': search_flags(),
        })
        st.session_state.batch_counter += 1
        reset_processing_state()
        st.session_state.view = None          # on to the queue

    st.session_state.uploader_key += 1


def pending_files():
    return [(b, f) for b in st.session_state.batches for f in b['files'] if f.get('pending')]


def prune_queue():
    """Drops files screened out (and batches left empty)."""
    for b in st.session_state.batches:
        b['files'] = [f for f in b['files'] if not f.get('screened_out')]
    st.session_state.batches = [b for b in st.session_state.batches if b['files']]


def screen_pending(report=None):
    """Screens the files queued by `handle_upload` (`extractor.scan_upload`): keeps the ones with data
    tables, with what a content search found. Returns how many were screened out."""
    todo = pending_files()
    out, aside, kept_unchecked = 0, [], []
    for k, (b, f) in enumerate(todo):
        if report:
            report(k, len(todo), f['name'])
        name = f['name']
        known = b.get('known', ()) if is_leftover(name) else ()
        for attempt in (1, 2):
            try:
                keep, extra = cached_screen(name, f['bytes'], known, **b.get('flags', search_flags()))
                break
            except Exception as e:   # an OCR hiccup must not lose the file: keep it; the build reports it
                keep, extra = True, {}
                if attempt == 2:
                    kept_unchecked.append(name)
        f.pop('pending', None)
        if keep:
            f.update(extra)
        else:
            f['screened_out'] = True
            out += 1
            aside.append(name)
    if aside:
        add_notice('aside', aside)
    if kept_unchecked:
        add_notice('unchecked', kept_unchecked)
    prune_queue()
    return out


def undo_last_upload():
    if st.session_state.batches:
        st.session_state.batches.pop()
        if not st.session_state.batches:
            st.session_state.batch_counter = 1
        reset_processing_state()


def clear_all_uploads():
    st.session_state.batches.clear()
    st.session_state.notices = []
    st.session_state.batch_counter = 1
    reset_processing_state()


def esc(s):
    return html.escape(str(s))


def plural(n, word, many=None):
    return f"{n} {word if n == 1 else (many or word + 's')}"


# --- Streamlit UI ---

st.set_page_config(page_title="Color Data Extractor", layout="wide", initial_sidebar_state="collapsed")

INK, MUTED, HAIR, PAPER = "#111111", "rgba(17,17,17,0.62)", "rgba(17,17,17,0.16)", "#F2F2F2"
PASS, FAIL, WARN = "#2E8B3E", "#D33A2C", "#C8680E"


def font_css():
    neue = get_base64_of_bin_file("NeueHaasDisplayMediu.ttf")
    if not neue:
        return ""
    return (f"@font-face {{ font-family: 'NeueHaas'; src: url(data:font/truetype;base64,{neue}) format('truetype'); "
            "font-weight: normal; font-style: normal; }")


CSS = """
<style>
%FONTS%
html, body, p, span, div, h1, h2, h3, h4, h5, h6, label, input, textarea, button,
.stApp, .stMarkdown, [data-testid="stPopoverBody"] {
    font-family: 'NeueHaas', 'Helvetica Neue', Arial, sans-serif !important; font-weight: normal !important;
}
.material-symbols-rounded, .material-symbols-outlined, .material-icons, [data-testid="stIconMaterial"] {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
}
header, [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
[data-stale="true"], [data-stale="true"] * { opacity: 1 !important; transition: none !important; }

/* Tokens: the viewer's (Spectral-Graph-Viewer-v3 Graph.py), on :root so portaled popovers get them */
:root {
    --paper: #F2F2F2; --ink: #111111; --muted: rgba(17,17,17,0.62); --hair: rgba(17,17,17,0.16); --hair-soft: rgba(17,17,17,0.08);
    --ground: #E6E6E6; --pass: #2E8B3E; --fail: #D33A2C; --warn: #C8680E;
    --ratio: 1.5;
    --fs-label: 13px; --fs-0: 14px;
    --fs-1: calc(var(--fs-0) * var(--ratio)); --fs-2: calc(var(--fs-1) * var(--ratio));
    --fs-3: calc(var(--fs-2) * var(--ratio)); --fs-4: calc(var(--fs-3) * var(--ratio));
    --fs-5: calc(var(--fs-4) * var(--ratio)); --fs-6: calc(var(--fs-5) * var(--ratio));
    --sp-1: 8px; --sp-2: 12px; --sp-3: 18px; --sp-4: 27px; --sp-5: 40px; --sp-6: 60px; --sp-7: 90px;
    --gutter: clamp(16px, 1.389vw, 26px); --margin: calc(var(--gutter) * 2);
    --ease: 120ms ease;
}
.stApp { background: var(--paper) !important; color: var(--ink); }
.block-container { padding: var(--sp-4) var(--margin) var(--sp-7) var(--margin) !important; max-width: none !important; }
[data-testid="stHorizontalBlock"] { gap: var(--gutter) !important; }
@media (min-width: 640px) { [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; } }
[data-testid="stVerticalBlock"] { gap: var(--sp-2); }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea { font-size: var(--fs-0); }
.stApp [data-testid="stMarkdownContainer"] p { color: var(--ink); }
.stApp, [data-testid="stPopoverBody"] { word-spacing: 0.14em; }
.stApp button, [data-testid="stPopoverBody"] button { word-spacing: inherit; }
.stApp code { font-family: 'NeueHaas', 'Helvetica Neue', Arial, sans-serif !important; background: var(--ground) !important;
              color: var(--ink) !important; border-radius: 6px; padding: 1px 6px; font-size: 0.92em; }
html, body, .stApp, [data-testid="stMain"] { overflow-x: hidden; }

/* Buttons (duten): every button is a pill; the step's one main action is filled ink */
.stButton button, .stDownloadButton button, [data-testid="stPopoverButton"] {
    background: transparent !important; border: 1px solid var(--ink) !important; border-radius: 999px !important;
    color: var(--ink) !important; padding: 0 20px !important; min-height: 40px !important; box-shadow: none !important;
    transition: background-color var(--ease), color var(--ease), border-color var(--ease) !important;
}
.stDownloadButton button { height: auto !important; padding-top: 6px !important; padding-bottom: 6px !important; }
.stDownloadButton button * { white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere; }
.stButton button:hover, .stDownloadButton button:hover, [data-testid="stPopoverButton"]:hover { background: var(--ink) !important; color: var(--paper) !important; }
.stButton button:hover *, .stDownloadButton button:hover *, [data-testid="stPopoverButton"]:hover * { color: var(--paper) !important; }
.stButton button p, .stDownloadButton button p, [data-testid="stPopoverButton"] p { font-size: var(--fs-0) !important; line-height: 1.2 !important; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background: var(--ink) !important; border-color: var(--ink) !important; min-height: 40px !important; padding: 0 22px !important; }
.stButton button[kind="primary"] *, .stDownloadButton button[kind="primary"] * { color: var(--paper) !important; }
.stButton button[kind="primary"] p, .stDownloadButton button[kind="primary"] p { font-size: var(--fs-0) !important; }
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover { background: #333 !important; border-color: #333 !important; }
.stButton button:disabled, .stDownloadButton button:disabled { border-color: var(--hair) !important; background: transparent !important; }
.stButton button:disabled *, .stDownloadButton button:disabled * { color: var(--muted) !important; }
.stButton button[kind="tertiary"] { border: none !important; border-radius: 0 !important; padding: 0 !important; min-height: 32px !important; background: transparent !important; }
.stButton button[kind="tertiary"] p { color: var(--ink) !important; text-decoration: underline; text-underline-offset: 4px; text-decoration-thickness: 1px; }
.stButton button[kind="tertiary"]:hover { background: transparent !important; }
.stButton button[kind="tertiary"]:hover p { color: var(--muted) !important; }

/* Popovers: soft sheets on a shadow (viewer) */
[data-baseweb="popover"] { z-index: 1000 !important; }
[data-baseweb="popover"] > div { border-radius: 20px !important; }
[data-testid="stPopoverBody"] {
    background: var(--paper) !important; border: none !important; border-radius: 20px !important;
    box-shadow: 0 16px 48px rgba(17,17,17,0.14), 0 1px 4px rgba(17,17,17,0.06) !important;
    padding: var(--sp-4) !important; min-width: 320px !important; max-width: min(560px, 92vw) !important;
}
[data-testid="stPopoverBody"] > div, [data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] { background: var(--paper); }
/* A color's file list: the viewer's centred sheet (its FMD popup) over a faint scrim */
[data-testid="stPopoverBody"]:has(.qsheet) {
    left: 50% !important; top: clamp(12px, 6vh, 64px) !important; transform: translateX(-50%) !important;
    width: min(880px, calc(100vw - 24px)) !important; min-width: 0 !important; max-width: none !important;
    max-height: calc(100dvh - 2 * clamp(12px, 6vh, 64px)) !important; overflow-y: auto !important;
    padding: var(--sp-5) var(--sp-5) var(--sp-4) !important;
    box-shadow: 0 0 0 100vmax rgba(17,17,17,0.10), 0 24px 64px rgba(17,17,17,0.18) !important;
}
@media (max-width: 639px) { [data-testid="stPopoverBody"]:has(.qsheet) { padding: var(--sp-4) var(--sp-3) !important; } }
[data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] [role="tooltip"] { background: var(--ink) !important; color: var(--paper) !important; border-radius: 8px !important; }

/* Inputs: underline only; inside panels, soft white pills */
[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"], [data-baseweb="input"] {
    background: transparent !important; border: none !important; border-bottom: 1px solid var(--ink) !important; border-radius: 0 !important;
}
[data-testid="stTextInputRootElement"] { background: transparent !important; border: none !important; border-bottom: 1px solid var(--ink) !important; border-radius: 0 !important; }
[data-testid="stTextInputField"] { padding-left: 0 !important; font-size: var(--fs-1) !important; }
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink); background: transparent !important; }
[data-testid="stNumberInput"] button { background: transparent !important; color: var(--ink) !important; border: none !important; }
[data-testid="stNumberInput"] button:hover { background: var(--ink) !important; color: var(--paper) !important; }
[data-testid="stPopoverBody"] [data-testid="stNumberInputContainer"] { background: #FFFFFF !important; border: none !important; border-radius: 999px !important; padding-left: 6px !important; min-height: 40px; }
[data-testid="stPopoverBody"] [data-testid="stNumberInput"] button { border-radius: 50% !important; width: 28px !important; height: 28px !important; margin-right: 4px; align-self: center; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { font-size: var(--fs-label) !important; color: var(--muted) !important; }
[data-testid="stCheckbox"] [data-testid="stWidgetLabel"] p, [data-testid="stCheckbox"] label p { font-size: var(--fs-0) !important; text-transform: none; letter-spacing: 0; color: var(--ink) !important; }
/* Toggles: off = hairline track, white knob; on = ink track, paper knob */
[data-testid="stCheckbox"] label > div:not([data-testid]) { background: rgba(17,17,17,0.12) !important; border: 1px solid rgba(17,17,17,0.45) !important; box-sizing: border-box; }
[data-testid="stCheckbox"] label > div:not([data-testid]) > div { background: #FFFFFF !important; box-shadow: 0 0 0 1px rgba(17,17,17,0.35) !important; }
[data-testid="stCheckbox"] label[data-selected="true"] > div:not([data-testid]) { background: var(--ink) !important; border-color: var(--ink) !important; }
[data-testid="stCheckbox"] label[data-selected="true"] > div:not([data-testid]) > div { background: var(--paper) !important; box-shadow: none !important; }
/* Expanders: hairline top rule, no box */
[data-testid="stExpander"] details { border: none !important; border-top: 1px solid var(--hair) !important; border-radius: 0 !important; background: transparent !important; }
[data-testid="stExpander"] summary { padding-left: 0 !important; padding-right: 0 !important; }
[data-testid="stExpander"] summary p { font-size: var(--fs-0) !important; }
[data-testid="stExpander"] summary:hover p, [data-testid="stExpander"] summary:hover svg { color: var(--muted) !important; }
/* Uploader: one big white drop box in the middle of the page (file-upload sites: icon, "drag & drop",
   a filled "Select files" button, the accepted types underneath) */
[data-testid="stFileUploader"] label { display: none !important; }
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF !important; border: 2px dashed rgba(17,17,17,0.22) !important; border-radius: 24px !important;
    padding: var(--sp-5) var(--sp-4) !important; gap: 0 !important; min-height: clamp(280px, 40vh, 360px);
    display: flex !important; flex-direction: column !important; align-items: center !important; justify-content: center !important;
    box-shadow: none !important; cursor: pointer;
    transition: border-color var(--ease), background-color var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"]:hover, [data-testid="stFileUploaderDropzone"]:focus-within {
    border-color: var(--ink) !important; background: #FAFAFA !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }
/* the icon: an ink disc with an up arrow */
[data-testid="stFileUploaderDropzone"]::before {
    content: ""; order: 0; width: 72px; height: 72px; border-radius: 50%; margin-bottom: var(--sp-3); flex: none;
    background: var(--ink) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F2F2F2' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 16V4M6.5 9.5 12 4l5.5 5.5M4 20h16'/%3E%3C/svg%3E") center / 30px no-repeat;
}
[data-testid="stFileUploaderDropzoneInstructions"] { order: 1; flex: none !important; margin: 0 !important; display: flex; flex-direction: column; align-items: center; text-align: center; }
[data-testid="stFileUploaderDropzoneInstructions"] > div::before {
    content: "Drag & drop files here"; display: block; font-size: var(--fs-2); line-height: 1.1; letter-spacing: -0.01em;
    color: var(--ink); text-transform: none;
}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after {
    content: "or"; display: block; font-size: var(--fs-0); color: var(--muted);
    margin: var(--sp-1) 0 var(--sp-3) 0;
}
[data-testid="stFileUploaderDropzoneInstructions"] span { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"] svg, [data-testid="stFileUploaderDropzone"] button svg,
[data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"] { display: none !important; }
[data-testid="stFileUploaderDropzone"] > span { order: 2; }
[data-testid="stFileUploaderDropzone"] button {
    background: var(--ink) !important; border: 1px solid var(--ink) !important; border-radius: 999px !important;
    min-height: 52px !important; padding: 0 32px !important; transition: background-color var(--ease) !important;
}
[data-testid="stFileUploaderDropzone"] button * { color: var(--paper) !important; }
[data-testid="stFileUploaderDropzone"] button p { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button span:has(> [data-testid="stIconMaterial"]) { display: none !important; }
[data-testid="stFileUploaderDropzone"] button p::after { content: "Select files"; font-size: 17px; line-height: 1.2; }
[data-testid="stFileUploaderDropzone"] button:hover { background: #333 !important; border-color: #333 !important; }
/* accepted types, under the button */
[data-testid="stFileUploaderDropzone"]::after {
    content: "PNG, JPG, XLSX, JB5, ZIP or a folder"; white-space: normal; text-align: center; order: 3; margin-top: var(--sp-3);
    font-size: var(--fs-label); color: var(--muted);
}
/* the upload page: everything centred in one column */
.st-key-hero { max-width: 720px; margin: 0 auto; padding-top: clamp(var(--sp-4), 11vh, var(--sp-7)); gap: 0 !important; }
.st-key-hero [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.st-key-hero [data-testid="stFileUploader"] { margin-top: var(--sp-5); }
.st-key-hero_opts { margin-top: var(--sp-3); }
.hero-title { font-size: var(--fs-4); line-height: 1.02; letter-spacing: -0.02em; color: var(--ink); text-align: center; }
.hero-sub { font-size: var(--fs-1); line-height: 1.4; color: var(--muted); text-align: center; max-width: 40ch; margin: var(--sp-2) auto 0; }
.st-key-hero_back { justify-content: center; }
.st-key-hero_opts { gap: var(--sp-1) !important; }
.st-key-hero_opts [data-testid="stPopoverButton"] { min-height: 36px !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: var(--fs-0) !important; }
[data-testid="stProgress"] div[role="progressbar"] > div > div { background: var(--ink) !important; }
/* Alerts: quiet tinted callouts; errors red */
[data-testid="stAlertContainer"] { border-radius: 12px !important; color: var(--ink) !important; background: var(--ground) !important; }
[data-testid="stAlertContainer"] p { color: var(--ink) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) { background: rgba(211,58,44,0.10) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) [data-testid="stIconMaterial"] { color: var(--fail) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) { background: rgba(200,104,14,0.09) !important; }
[data-testid="stToast"] { background: var(--ink) !important; border-radius: 14px !important; }
[data-testid="stToast"] * { color: var(--paper) !important; }
[data-testid="stDataFrame"] { border-top: 1px solid var(--ink); }

.eyebrow { font-size: var(--fs-label); color: var(--muted); line-height: 1.4; }
.eyebrow b { font-weight: normal; color: var(--ink); }
.rule { border-top: 1px solid var(--ink); margin: 0; }

/* Top bar: product name, a way back; same height with or without the button */
.st-key-topbar { border-bottom: 1px solid var(--ink); padding-bottom: var(--sp-1); margin-bottom: var(--sp-3); min-height: 44px; }
.brand { font-size: var(--fs-label); color: var(--ink); }
.st-key-topbar .stButton, .st-key-topbar [data-testid="stElementContainer"] { width: auto !important; }
.st-key-home button p { text-decoration: none !important; font-size: var(--fs-0) !important; color: var(--ink) !important; }
.st-key-home button:hover p { color: var(--muted) !important; }
/* Upload notices: a tinted callout that names the files and says what to do; stays until dismissed */
[class*="st-key-notice_"] { background: rgba(200,104,14,0.09); border-radius: 12px; padding: var(--sp-2) var(--sp-3);
                            margin: var(--sp-1) 0; }
[class*="st-key-notice_"] [data-testid="stElementContainer"]:first-child { flex: 1 1 0; min-width: 0; }
[class*="st-key-notice_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.ntc-h { font-size: var(--fs-0); color: var(--ink); }
.ntc-h b { font-weight: normal; color: var(--warn); }
.ntc-files { display: flex; flex-wrap: wrap; gap: 4px 6px; margin: 6px 0; }
.ntc-files span { background: #FFFFFF; border-radius: 999px; padding: 2px 10px; font-size: 13px; color: var(--ink); overflow-wrap: anywhere; }
.ntc-files .more { background: transparent; color: var(--muted); }
.ntc-todo { font-size: 13px; color: var(--muted); line-height: 1.45; }
/* View head: what this is, then what to do */
.vtitle { font-size: var(--fs-2); line-height: 1.1; letter-spacing: -0.01em; color: var(--ink); }
.vtitle .sep { color: var(--hair); } .vtitle .bad { color: var(--fail); } .vtitle .warn { color: var(--warn); }
.vsub { font-size: var(--fs-0); line-height: 1.5; color: var(--muted); margin: 4px 0 var(--sp-3) 0; max-width: 70ch; }
.vsub .wait { color: var(--ink); } .vsub .bad { color: var(--fail); }
.st-key-topbar [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.st-key-topbar { padding-bottom: var(--sp-2) !important; }
.st-key-vhead { margin-bottom: var(--sp-2); }
.st-key-vhead .vsub { margin-bottom: 0; }
/* small tools that act on the list, grouped right above it */
.st-key-toolbar { padding: var(--sp-1) 0; gap: var(--sp-1) !important; flex-wrap: wrap; }
.st-key-toolbar .stButton button, .st-key-toolbar [data-testid="stPopoverButton"] { min-height: 32px !important; padding: 0 14px !important; }
.st-key-toolbar .stButton button p, .st-key-toolbar [data-testid="stPopoverButton"] p { font-size: 13px !important; }

/* Naming rules: key / value list */
.kv { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--sp-2); }
.kv > div { border-top: 1px solid var(--hair); padding-top: var(--sp-1); }
.kv .k { font-size: var(--fs-label); color: var(--muted); margin-bottom: 4px; }
.kv .v { font-size: var(--fs-0); line-height: 1.45; color: var(--ink); overflow-wrap: anywhere; }
.kv .v small { color: var(--muted); font-size: 13px; }

/* Meta line (viewer .st-key-meta): label over a value */
.meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: var(--sp-3) var(--gutter); padding: var(--sp-4) 0 var(--sp-2) 0; }
.meta .k { font-size: var(--fs-label); color: var(--muted); margin-bottom: var(--sp-1); }
.meta .v { font-size: var(--fs-1); line-height: 26px; color: var(--ink); }
.status { font-size: var(--fs-0); color: var(--ink); padding: var(--sp-1) 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.status b { font-weight: normal; }
.status span { color: var(--muted); }

.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--ink); border-radius: 999px; padding: 3px 10px;
        font-size: 13px; line-height: 1.3; color: var(--ink); white-space: nowrap; cursor: default; }
.chip.off { border: 1px dashed rgba(17,17,17,0.35); color: var(--muted); }
.chip.ink { background: var(--ink); color: var(--paper); }
.chip.err { background: var(--fail); border-color: var(--fail); color: #FFFFFF; }
.chip.warn { border-color: var(--warn); color: var(--warn); background: rgba(200,104,14,0.08); }
.chip.ok { border-color: var(--pass); color: var(--pass); }
.chip.wait { border-style: dashed; color: var(--muted); }
.state { font-size: var(--fs-label); color: var(--muted); white-space: nowrap; }
.state.err { color: var(--fail); } .state.warn { color: var(--warn); } .state.ok { color: var(--pass); }
/* The queue: a list, one row per color, columns aligned; a row opens to show its files */
.qlist { border-top: 1px solid var(--ink); margin-top: var(--sp-1); }
.lgrid { display: grid; grid-template-columns: 36px minmax(160px, 2.4fr) repeat(4, minmax(0, 1fr)) minmax(110px, 1.3fr) 96px;
         column-gap: var(--sp-3); align-items: center; padding: 12px var(--sp-1); }
.lhead { padding-top: var(--sp-1); padding-bottom: var(--sp-1); border-bottom: 1px solid var(--hair); }
.lhead span { font-size: var(--fs-label); color: var(--muted); }
details.lrow { border-bottom: 1px solid var(--hair-soft); }
details.lrow > summary { list-style: none; cursor: pointer; transition: background-color var(--ease); border-radius: 8px; }
details.lrow > summary::-webkit-details-marker { display: none; }
details.lrow > summary:hover { background: #FFFFFF; }
details.lrow[open] > summary { background: #FFFFFF; border-radius: 8px 8px 0 0; }
.lidx { font-size: var(--fs-label); color: var(--muted); font-variant-numeric: tabular-nums; }
.lname { min-width: 0; }
.lname b { font-weight: normal; font-size: 17px; color: var(--ink); overflow-wrap: anywhere; }
.lsub { display: block; font-size: 12px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lc { font-size: var(--fs-0); color: var(--ink); font-variant-numeric: tabular-nums; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lc .none { color: rgba(17,17,17,0.3); }
.lc .warnc { color: var(--warn); }
.lstate { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.lstate .chip { padding: 1px 8px; font-size: 12px; }
.lfiles-n { text-align: right; font-size: 13px; color: var(--muted); white-space: nowrap; }
.chev { display: inline-block; width: 7px; height: 7px; margin-left: 8px; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor;
        transform: translateY(-3px) rotate(45deg); transition: transform var(--ease); }
details.lrow[open] .chev { transform: translateY(0) rotate(-135deg); }
.ldetail { background: #FFFFFF; border-radius: 0 0 8px 8px; padding: 0 var(--sp-3) var(--sp-3) calc(36px + var(--sp-3) + var(--sp-1)); margin-bottom: var(--sp-1); }
.ldetail .qgroup:first-child { margin-top: 0; padding-top: var(--sp-1); }
.lhint { font-size: 12px; color: var(--muted); margin-top: var(--sp-1); }
.lfacts { display: contents; }
@media (max-width: 899px) {   /* phone / narrow tablet: name and file count, then the facts on one wrapped line */
    .lgrid { grid-template-columns: 26px minmax(0, 1fr) auto; grid-template-areas: "i n f" ". a a" ". s s"; row-gap: 4px; column-gap: var(--sp-2); }
    .lgrid.lhead { display: none; }
    .lgrid > .lidx { grid-area: i; } .lgrid > .lname { grid-area: n; } .lgrid > .lfiles-n { grid-area: f; }
    .lgrid > .lfacts { grid-area: a; display: flex; flex-wrap: wrap; gap: 2px 14px; }
    .lgrid > .lstate { grid-area: s; }
    .lfacts .lc { font-size: 13px; }
    .lfacts .lc::before { content: attr(data-k) " "; color: var(--muted); }
    .ldetail { padding-left: var(--sp-3); }
    .rgrid.rhead { display: none; }
}

/* The measured color: the one bold thing on the page */
.sw { display: inline-block; width: 30px; height: 30px; border-radius: 8px; flex: none; vertical-align: middle;
      box-shadow: inset 0 0 0 1px rgba(17,17,17,0.10); }
.sw.none { background: transparent; box-shadow: inset 0 0 0 1px var(--hair); background-image: linear-gradient(135deg, transparent 47%, var(--hair) 47%, var(--hair) 53%, transparent 53%); }
.rname { display: flex; gap: var(--sp-2); align-items: center; margin-bottom: 4px; }
.rname b { font-weight: normal; font-size: 17px; color: var(--ink); overflow-wrap: anywhere; }
.rflags { font-size: 13px; color: var(--muted); padding-left: calc(30px + var(--sp-2)); }
.rflags .bad, .vsub .bad { color: var(--fail); } .rflags .warn, .vsub .warn { color: var(--warn); }
.live .rflags { padding-left: 0; }
/* "Show 8 warnings": the orange count is the toggle; the list opens right under it */
details.iw { display: inline; }
details.iw > summary { display: inline; list-style: none; cursor: pointer; color: var(--warn); text-decoration: underline;
                       text-underline-offset: 3px; text-decoration-thickness: 1px; }
details.iw > summary::-webkit-details-marker { display: none; }
details.iw > summary:hover { text-decoration-thickness: 2px; }
details.iw .h, details.iw[open] .s { display: none; } details.iw[open] .h { display: inline; }
details.iw > ul { display: block; margin: var(--sp-1) 0 var(--sp-1) 0; padding-left: 18px; color: var(--ink); line-height: 1.45; font-size: 13px; }
details.iw li { margin-bottom: 4px; overflow-wrap: anywhere; }
.rsrc { font-size: 13px; color: var(--muted); padding-left: calc(30px + var(--sp-2)); margin-top: 2px; overflow-wrap: anywhere; }

/* File list (inside a row) */
.qhead { display: flex; justify-content: space-between; align-items: flex-end; gap: var(--sp-3); flex-wrap: wrap; padding-bottom: var(--sp-3); }
.qtitle { font-size: var(--fs-2); line-height: 1.05; letter-spacing: -0.01em; color: var(--ink); margin-top: 4px; }
.qgroup { margin-top: var(--sp-3); }
.qgroup .eyebrow { border-bottom: 1px solid var(--ink); padding-bottom: var(--sp-1); }
.qrow { display: flex; justify-content: space-between; gap: var(--sp-2); padding: 10px 0; border-bottom: 1px solid var(--hair-soft);
        font-size: var(--fs-0); color: var(--ink); overflow-wrap: anywhere; }
.qrow span:last-child { color: var(--muted); text-align: right; flex: none; max-width: 45%; }
.qrow .was { color: var(--muted); }
.qbatch { font-size: 13px; color: var(--muted); padding: 6px 0; overflow-wrap: anywhere; }
details.qbatch summary { cursor: pointer; color: var(--ink); font-size: var(--fs-0); padding: 4px 0; transition: color var(--ease); }
details.qbatch summary:hover { color: var(--muted); }

/* Results */
.summary-line { font-size: var(--fs-2); line-height: 1.15; letter-spacing: -0.01em; color: var(--ink); padding: var(--sp-4) 0 var(--sp-2) 0; }
.summary-line .bad { color: var(--fail); } .summary-line .warn { color: var(--warn); } .summary-line span.sep { color: var(--hair); }
.err-head { font-size: var(--fs-label); color: var(--fail); margin: var(--sp-3) 0 var(--sp-1) 0; }
.dl-title { font-size: var(--fs-2); line-height: 1.05; letter-spacing: -0.01em; color: var(--ink); }
.rgrid { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 6fr) minmax(0, 2fr); column-gap: var(--gutter);
         border-bottom: 1px solid var(--hair); padding: var(--sp-1) 0; margin-top: var(--sp-3); }
.rgrid span { font-size: var(--fs-label); color: var(--muted); }
.rgrid .rdl { text-align: right; }
.res-meta { font-size: 12px; color: var(--muted); margin-top: 2px; }
[class*="st-key-res_"] [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] { align-items: flex-end; }
[class*="st-key-res_"] .stDownloadButton button { min-height: 32px !important; padding: 0 14px !important; }
[class*="st-key-res_"] .stDownloadButton button p { font-size: 13px !important; }
.st-key-downloads { margin: var(--sp-2) 0 var(--sp-2) 0; }
.st-key-dlbar { flex-wrap: wrap; }
.st-key-dlbar [data-testid="stTextInput"] { flex: 1 1 260px; max-width: 420px; }
.st-key-dlbar [data-testid="stTextInputField"], .st-key-dlbar [data-testid="stTextInput"] input { font-size: var(--fs-0) !important; }
.res-row { display: grid; grid-template-columns: repeat(12, minmax(0, 1fr)); column-gap: var(--gutter); border-top: 1px solid var(--hair); padding: var(--sp-3) 0 var(--sp-2) 0; }
[class*="st-key-res_"] { border-bottom: 1px solid var(--hair-soft); padding: var(--sp-2) 0; gap: var(--sp-1) !important; }
[class*="st-key-res_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover { background: transparent !important; }
.res-name { font-size: var(--fs-1); line-height: 1.2; color: var(--ink); margin: 2px 0 var(--sp-1) 0; overflow-wrap: anywhere; }
.res-src { font-size: var(--fs-0); line-height: 1.5; color: var(--ink); overflow-wrap: anywhere; }
.res-src .k { display: block; font-size: var(--fs-label); color: var(--muted); margin-bottom: 2px; }
.res-src + .res-src { margin-top: var(--sp-1); }
.live { border-top: 1px solid var(--hair); padding: var(--sp-2) 0; display: grid; grid-template-columns: minmax(0, 4fr) minmax(0, 8fr); column-gap: var(--gutter); align-items: start; }
.status .pct { float: right; font-variant-numeric: tabular-nums; }
@media (max-width: 639px) { .live { grid-template-columns: minmax(0, 1fr); row-gap: var(--sp-1); } }

/* Phone: full-width buttons, 44 px targets, compact track */
@media (max-width: 639px) {
    .stButton button, .stDownloadButton button, [data-testid="stPopoverButton"] { min-height: 40px !important; }
    .st-key-vhead_actions, .st-key-vhead_actions .stButton, .st-key-vhead_actions button { width: 100% !important; }
    .st-key-vhead_actions .stButton { flex: 1 1 0 !important; }
    .st-key-dlbar [data-testid="stTextInput"] { max-width: none; flex-basis: 100%; }
    .stButton button[kind="tertiary"] { min-height: 44px !important; width: auto !important; }
    .vtitle { font-size: var(--fs-1); }
    [data-testid="stFileUploaderDropzone"] { min-height: 280px; padding: var(--sp-4) var(--sp-3) !important; border-radius: 20px !important; }
    [data-testid="stFileUploaderDropzone"]::before { width: 60px; height: 60px; background-size: 26px; }
    [data-testid="stFileUploaderDropzoneInstructions"] > div::before { font-size: var(--fs-1); }
    [data-testid="stFileUploaderDropzone"] button { width: auto !important; }
    .hero-title { font-size: var(--fs-3); }
    .st-key-hero_opts [data-testid="stPopover"], .st-key-hero_opts .stButton { width: auto !important; }
    .st-key-hero_opts [data-testid="stPopoverButton"] { width: auto !important; }
    .summary-line { font-size: var(--fs-1); }
}

/* Focus, never motion */
.stApp button:focus-visible, .stApp summary:focus-visible, .stApp input:focus-visible, .stApp a:focus-visible,
[data-testid="stPopoverBody"] button:focus-visible { outline: 2px solid var(--ink) !important; outline-offset: 2px !important; box-shadow: none !important; }
.stDownloadButton button:focus:not(:focus-visible) p::after { content: " ✓"; }
[data-testid="stSpinner"] i, [data-testid="stSpinnerIcon"] { border-color: var(--hair) !important; border-top-color: var(--ink) !important; }
@media (prefers-reduced-motion: reduce) { .stApp *, [data-testid="stPopoverBody"] { transition: none !important; } }
</style>
"""

st.markdown(CSS.replace("%FONTS%", font_css()), unsafe_allow_html=True)

prune_queue()
st.session_state._page_done = False

KIND_WORD = {'material': 'spectra screenshot', 'overview': 'overview', 'fmd': 'FMD', 'jb5': 'job file'}


def chip(text, tip, cls=""):
    return f'<span class="chip {cls}" title="{esc(tip)}">{esc(text)}</span>'


# ---------- the queue, grouped per color ----------

def queue_view():
    """Per color: its queued files by kind, original names of files found by content, upload batches."""
    batches = st.session_state.batches
    if not batches:
        return {}, 0
    file_batches = {}
    for batch in batches:
        for f in batch['files']:
            file_batches.setdefault(f['name'], []).append(batch['batch_id'])
    batch_files = {b['batch_id']: [f['name'] for f in b['files']] for b in batches}
    by_name = {f['name']: f['bytes'] for b in batches for f in b['files'] if f['name'].lower().endswith('.jb5')}
    # files found by content are shown under the name they will be used as
    ready = [f for b in batches for f in b['files'] if not f.get('pending') or classify_file(f['name']) is not None]
    plan = plan_queue(ready, scan=False, **search_flags())
    original_names = {q: n for q, n in plan.names.items() if q != n}
    pending = {f['name'] for b in batches for f in b['files'] if f.get('pending')}
    groups = {}
    for color, g in plan.groups().items():
        names = list(g['materials']) + list(g['overviews']) + list(g['fmd']) + list(g['jb5'])
        instances = {}
        for n in names:
            for b_id in file_batches.get(plan.names[n], []):
                instances[b_id] = batch_files[b_id]
        groups[color] = {
            'relevant': set(g['materials']),
            'overviews': sorted(g['overviews'], key=lambda n: (g['overviews'][n], n)),
            'fmd': sorted(g['fmd']),
            'fmd_info': {n: (g['fmd'][n], g.get('fmd_suppliers', {}).get(n, '')) for n in g['fmd']},
            'jb5': sorted(g['jb5']),
            'instances': dict(sorted(instances.items())),
            'original': {n: original_names[n] for n in names if n in original_names},
            'pending': sum(1 for n in names if plan.names[n] in pending),
            'swatch': next((swatch_hex(by_name[plan.names[n]]) for n in g['jb5'] if plan.names[n] in by_name), None),
        }
    return groups, sum(len(b['files']) for b in batches)


def cell(text, tip, cls=""):
    return f'<span class="{cls}" title="{esc(tip)}">{esc(text)}</span>'


LIST_HEAD = ('<div class="lgrid lhead"><span></span><span>Color</span><span>Spectra</span><span>Overview</span>'
             '<span>Job file</span><span>FMD</span><span>%STATUS%</span><span class="lfiles-n">Files</span></div>')


def queue_cells(color, data, summary=None):
    """The row's facts, each with a tooltip saying what it means."""
    n_spec, n_ov = len(data['relevant']), len(data['overviews'])
    if n_spec:
        spec = cell(str(n_spec), f"Spectral graph screenshots: {', '.join(sorted(data['relevant']))}"
                    + (". Samples the job file has are read from it instead." if data['jb5'] else ""))
    else:
        spec = cell("—", "No spectral graph screenshots: spectra come only from a job file, if any.", "none")
    if n_ov:
        ov = cell(f"{n_ov} page{'s' if n_ov > 1 else ''}", f"Overview screenshots (LAB, ΔE): {', '.join(data['overviews'])}")
    else:
        ov = cell("—", "No overview screenshot: LAB and ΔE come only from a job file, if any.", "none")
    if data['jb5'] and not data.get('swatch'):
        job = cell("Empty", f"{', '.join(data['jb5'])} has no measured samples, so spectra come from the screenshots "
                            "and LAB / ΔE from the overview.", "warnc")
    elif data['jb5']:
        job = cell("Yes", f"Job file: spectra read from {', '.join(data['jb5'])}; it also fills LAB / ΔE values "
                          "the overview lacks.")
    else:
        job = cell("—", "No iColor job file (.jb5): spectra are read from the screenshots by OCR.", "none")
    if data['fmd']:
        mats = sorted({m for m, _ in data['fmd_info'].values() if m})
        fmd = cell(", ".join(mats) if mats else str(len(data['fmd'])), "Material declarations: " + ", ".join(data['fmd']))
    else:
        fmd = cell("—", "No material declaration (FMD) for this color.", "none")
    return spec, ov, job, fmd


def files_detail(color, data):
    """A color's queued files, grouped by kind (opened from its row)."""
    def row(n, what):
        shown = (f'{esc(n)} <span class="was">← {esc(data["original"][n])}</span>' if n in data['original'] else esc(n))
        return f'<div class="qrow"><span>{shown}</span><span>{esc(what)}</span></div>'
    parts = []
    groups = [
        ("Spectral graph screenshots", [(n, "spectra") for n in sorted(data['relevant'])]),
        ("Overview screenshots", [(n, "LAB, ΔE") for n in data['overviews']]),
        ("iColor job file", [(n, "spectra, LAB / ΔE backup") for n in data['jb5']]),
        ("Material declarations (FMD)", [(n, ", ".join(x for x in (
            data['fmd_info'][n][0], data['fmd_info'][n][1],
            "picture, read by OCR" if n.lower().endswith(IMAGE_EXTS) else "") if x)) for n in data['fmd']]),
    ]
    for title, rows in groups:
        if rows:
            parts.append(f'<div class="qgroup"><div class="eyebrow">{title} ({len(rows)})</div>'
                         + "".join(row(n, w) for n, w in rows) + "</div>")
    if data['original']:
        parts.append('<div class="qbatch">← the file\'s own name: it was found by its contents and is used under the new name.</div>')
    own = {data['original'].get(n, n) for n in list(data['relevant']) + data['overviews'] + data['jb5'] + data['fmd']}
    hist = []
    for b_id, all_files in data['instances'].items():
        mine = sum(1 for f in all_files if f in own)
        hist.append(f'<details class="qbatch"><summary>Upload {b_id}: {mine} of its {plural(len(all_files), "file")} '
                    f'are for {esc(color)}</summary>{esc(", ".join(all_files))}</details>')
    if hist:
        parts.append('<div class="qgroup"><div class="eyebrow">Upload history</div>' + "".join(hist) + "</div>")
    return "".join(parts)


def queue_row(idx, n, color, data, summary):
    spec, ov, job, fmd = queue_cells(color, data, summary)
    n_files = len(data['relevant']) + len(data['overviews']) + len(data['jb5']) + len(data['fmd'])
    renames = list(data['original'].items())
    sub = ""
    if renames:
        sub = ('<span class="lsub">' + ", ".join(f'{esc(o)} → {esc(nn)}' for nn, o in renames[:2])
               + (f" +{len(renames) - 2}" if len(renames) > 2 else "") + "</span>")
    extra = ""
    if summary:
        errs = summary.get('color_errors', {}).get(color, [])
        warns = summary.get('color_warnings', {}).get(color, [])
        if errs:
            extra += chip(plural(len(errs), "error"), " ".join(errs), "err")
        if warns:
            extra += chip(plural(len(warns), "warning"), f"{len(warns)} things to check; see Results.", "warn")
    return (f'<details class="lrow"><summary class="lgrid">'
            f'<span class="lidx">{swatch(data.get("swatch"), color, *([data["jb5"][0] + " has no measured samples"] if data["jb5"] else []))}</span>'
            f'<span class="lname"><b>{esc(color)}</b>{sub}</span>'
            f'<span class="lfacts"><span class="lc" data-k="Spectra">{spec}</span><span class="lc" data-k="Overview">{ov}</span>'
            f'<span class="lc" data-k="Job file">{job}</span><span class="lc" data-k="FMD">{fmd}</span></span>'
            f'<span class="lstate">{card_state(color, data, summary)}{extra}</span>'
            f'<span class="lfiles-n">{plural(n_files, "file")}<i class="chev"></i></span>'
            f'</summary><div class="ldetail">{files_detail(color, data)}</div></details>')


def card_state(color, data, summary):
    if data['pending']:
        return '<span class="state">Checking…</span>'
    if summary:
        if summary.get('color_errors', {}).get(color):
            return '<span class="state err">Error</span>'
        if color in summary.get('colors', []):
            return '<span class="state ok">Done</span>'
    return ''




# ---------- options (one control; its state as text) ----------

@st.fragment
def options_panel():
    options_popover(width="content")
    # a fragment-only rerun (the page finished drawing) that made the results stale: redraw the page for the note
    if (st.session_state.results_stale and not st.session_state.get("_stale_shown")
            and st.session_state.get("_page_done")):
        st.rerun(scope="app")


def options_popover(width="stretch"):
    with st.popover("Options", width=width):
        st.markdown('<div class="eyebrow">Find misnamed files</div>', unsafe_allow_html=True)
        st.caption("Files whose names don't follow the naming rules can be found by their contents. "
                   "A search applies to files dropped while it is on; a color with a named FMD is not searched for one.")
        st.toggle(
            "Actively search for FMD files",
            value=True,
            key="search_fmd",
            on_change=options_changed,
            help="Workbooks and pictures without 'FMD' in their name (e.g. `sky blue.xlsx`, `rust.png`) are checked "
                 "for an FMD table with CAS numbers. Off: FMDs come only from file names (faster uploads).",
        )
        st.toggle(
            "Actively search for spectral graph screenshots",
            value=False,
            key="search_spectra",
            on_change=options_changed,
            help="Misnamed pictures (e.g. `remeasure2.png`) are checked for an iColor %R table and named from the "
                 "sample shown in the screenshot.",
        )
        st.toggle(
            "Actively search for overview screenshots",
            value=False,
            key="search_overview",
            on_change=options_changed,
            help="Misnamed pictures are checked for the iColor overview tables and added as extra overview pages.",
        )
        st.markdown('<div class="eyebrow" style="margin-top:var(--sp-3)">Processing</div>', unsafe_allow_html=True)
        st.toggle(
            "Look up unknown CAS numbers online (PubChem)",
            value=True,
            key="online_cas",
            on_change=options_changed,
            help="FMD sheets get a 'CAS Name' column. Names come from a built-in list first; when this is on, "
                 "unknown numbers are looked up on PubChem. Only the CAS numbers themselves are sent.",
        )
        st.caption("Wavelength range read from the spectral graph screenshots.")
        w1, w2, w3 = st.columns(3)
        with w1:
            st.number_input("Start (nm)", value=360, step=10, key="start_wl", on_change=options_changed)
        with w2:
            st.number_input("End (nm)", value=750, step=10, key="end_wl", on_change=options_changed)
        with w3:
            st.number_input("Step (nm)", value=10, step=5, key="interval_wl", on_change=options_changed)



# ---------- processing ----------

def md_inline(text):
    """Escapes a warning and keeps its `code` and **bold** marks."""
    t = esc(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", t)


def warn_toggle(warns):
    """'Show 8 warnings' in orange, underlined; clicking it opens the list right there."""
    if not warns:
        return ""
    return (f'<details class="iw"><summary><span class="s">Show</span><span class="h">Hide</span> '
            f'{plural(len(warns), "warning")}</summary><ul>'
            + "".join(f"<li>{md_inline(w)}</li>" for w in warns) + "</ul></details>")


def live_row(i, n, color, cr):
    """A color just finished: its swatch and name, then what was built and what to check."""
    errs = len(cr.errors)
    built = "Workbook built" if cr.sheets or cr.spectra is not None else "Nothing could be read"
    notes = [built] + [f'<span class="bad" title="{esc(" ".join(cr.errors))}">{plural(errs, "error")}</span>'] * bool(errs)
    if cr.warnings:
        notes.append(warn_toggle(cr.warnings))
    return (f'<div class="live"><div class="rname">{swatch(ui_groups.get(color, {}).get("swatch"), color)}<b>{esc(color)}</b></div>'
            f'<div><div class="rflags">{", ".join(notes)}</div>'
            f'<div class="res-meta">{esc(cr.source_text.replace(" · ", "; "))}</div></div></div>')


def run_processing(status_box, bar, live_box):
    t0 = time.time()
    if pending_files():
        def rep(k, n, name):
            status_box.markdown(f'<div class="status"><b>Checking upload {k + 1} of {n}</b> <span>{esc(name)}</span></div>',
                                unsafe_allow_html=True)
            bar.progress(min(1.0, (k + 1) / max(n, 1)))
        screen_pending(rep)
    all_files = [file for batch in st.session_state.batches for file in batch['files']]
    plan = plan_queue(all_files, scan=False, **search_flags())
    groups = plan.groups()
    colors = list(groups)
    name_color, name_kind = {}, {}
    for c, g in groups.items():
        for k in ('materials', 'overviews', 'fmd', 'jb5'):
            for n in g[k]:
                name_color[n] = c
                name_kind[n] = {'materials': 'material', 'overviews': 'overview'}.get(k, k)
    state = {'cur': None, 'done': []}

    def finish(color, cr):
        state['done'].append(color)
        i = colors.index(color) + 1 if color in colors else len(state['done'])
        live_box.markdown(live_row(i, len(colors), color, cr), unsafe_allow_html=True)

    def _progress(fraction, label):
        color = name_color.get(label, state['cur'])
        state['cur'] = color
        i = colors.index(color) + 1 if color in colors else 0
        what = KIND_WORD.get(name_kind.get(label), "file")
        status_box.markdown(f'<div class="status"><b>{esc(color)}</b>, color {i} of {len(colors)}: reading the {what} '
                            f'<span>{esc(label)}</span> <span class="pct">{int(fraction * 100)}%</span></div>', unsafe_allow_html=True)
        bar.progress(min(1.0, fraction))

    status_box.markdown(f'<div class="status"><b>{esc(colors[0]) if colors else ""}</b>, color 1 of {len(colors)}: starting</div>',
                        unsafe_allow_html=True)
    bar.progress(0.0)
    result = build_color_workbooks(
        all_files,
        start_wl=st.session_state.get("start_wl", 360),
        end_wl=st.session_state.get("end_wl", 750),
        interval=st.session_state.get("interval_wl", 10),
        online_cas=st.session_state.get("online_cas", True),
        progress=_progress,
        on_color=finish,
        **search_flags(),
    )
    seconds = time.time() - t0
    if not result.workbooks:
        st.session_state.run_summary = None
        return "No spectra, overview or FMD data could be read from the queue. Check the file names and contents."
    summary_rows = []
    warnings, color_warnings, color_errors = [], {}, {}
    for color, cr in result.colors.items():
        summary_rows.append({
            'Color': color,
            'Trials': len(cr.trials),
            'DeltaE rows': sum(len(t['rows']) for t in cr.trials),
            'LAB': '✅' if cr.lab else '—',
            'Overview pages': cr.overview_pages,
            'Sheets': ", ".join(cr.sheets),
            'Sources': cr.source_text,
            'Errors': len(cr.errors),
            'Warnings': len(cr.warnings),
        })
        warnings.extend(f"**{color}** · {w}" for w in cr.warnings)
        if cr.warnings:
            color_warnings[color] = list(cr.warnings)
        if cr.errors:
            color_errors[color] = list(cr.errors)
    warnings.extend(result.warnings)
    st.session_state.run_summary = {
        'processed': result.processed,
        'skipped': result.skipped,
        'rows': summary_rows,
        'warnings': warnings,
        'errors': list(result.errors),
        'color_warnings': color_warnings,
        'color_errors': color_errors,
        'general_warnings': list(result.warnings),
        'colors': list(result.colors),
        'seconds': round(seconds, 1),
    }
    st.session_state.workbooks = dict(result.workbooks)
    st.session_state.zip_data = make_zip(result.workbooks)
    st.session_state.excel_data = result.combined_xlsx
    st.session_state.is_processed = True
    st.session_state.results_stale = False
    return None



# ---------- downloads ----------

def download_name():
    name = st.session_state.get("zip_name", "").strip()
    for ext in (".zip", ".xlsx"):
        if name.lower().endswith(ext):
            name = name[:-len(ext)]
    return name or "Spectra"


@st.fragment
def downloads_panel(n_books):
    """One bar: the file name, the .zip (main action) and the combined workbook."""
    with st.container(key="downloads"):
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small", key="dlbar"):
            st.text_input("File name", value=default_download_name(), key="zip_name")
            final_filename = download_name()
            st.download_button(
                label=f"Download {plural(n_books, 'workbook')} (.zip)",
                data=st.session_state.zip_data,
                file_name=f"{final_filename}.zip",
                mime="application/zip",
                type="primary",
                on_click="ignore",
                key="dl_zip",
            )
            if st.session_state.excel_data:
                st.download_button(
                    label="Combined .xlsx",
                    data=st.session_state.excel_data,
                    file_name=f"{final_filename}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    on_click="ignore",
                    key="dl_combined",
                    help="All spectra in one workbook (spectra only, no LAB / ΔE / FMD).",
                )
        st.caption("The .zip holds one `<Color>.xlsx` per color, with sheets `<Color>` (spectra), `LAB`, `DeltaE` and "
                   "`FMD_<Material>`.")


def default_download_name():
    """The colors' names when there are a few, else a short dated name."""
    names = list(ui_groups.keys())
    if len(names) <= 3:
        return ", ".join(names) or "Spectra"
    return f"Color data {len(names)} colors {time.strftime('%Y-%m-%d')}"



# ---------- views: one step at a time ----------

def current_view():
    """'upload' (nothing queued, or adding more), 'queue', or 'results' (after processing)."""
    if not st.session_state.batches:
        return 'upload'
    v = st.session_state.get('view')
    if v in ('upload', 'queue'):
        return v
    return 'results' if st.session_state.is_processed else 'queue'


def go(view):
    st.session_state.view = view


def start_over():
    clear_all_uploads()
    st.session_state.view = None


ui_groups, total_files = queue_view()
n_pending = len(pending_files())
summary = st.session_state.run_summary if st.session_state.is_processed else None
view = current_view()
n_colors = len(ui_groups)

# top bar: product name on the left, a way out on the right (each view says itself where you are)
with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    st.button("Color data extractor", on_click=go, args=('upload',), type="tertiary", key="home",
              help="Back to the upload page. The queue is kept; Start over empties it.")
    if st.session_state.batches:
        st.button("Start over", on_click=start_over, type="tertiary", key="start_over",
                  help="Empties the queue and the results.")


NOTICE_TEXT = {
    'aside': ("not in the queue: no data table found",
              "These don't look like iColor screenshots, overviews, job files or FMDs. If one should be in, rename it "
              "to the naming rules, or turn on a search in Options, then drop it again."),
    'bad_zip': ("couldn't be opened", "The .zip looks damaged. Unzip it and drop the folder instead."),
    'unchecked': ("kept, but couldn't be checked", "Reading them failed twice; they stay in the queue and any problem "
                  "shows up in the results."),
}


def dismiss_notice(i):
    if 0 <= i < len(st.session_state.notices):
        st.session_state.notices.pop(i)


def notices_box():
    """Upload problems: what happened, to which files, what to do. They stay until dismissed."""
    for i, n in enumerate(st.session_state.notices):
        what, todo = NOTICE_TEXT[n['kind']]
        files = n['files']
        shown = "".join(f'<span>{esc(f)}</span>' for f in files[:12])
        more = f'<span class="more">+{len(files) - 12} more</span>' if len(files) > 12 else ""
        with st.container(key=f"notice_{i}", horizontal=True, vertical_alignment="top", gap="small"):
            st.markdown(f'<div class="ntc"><div class="ntc-h"><b>{plural(len(files), "file")}</b> {what}</div>'
                        f'<div class="ntc-files">{shown}{more}</div><div class="ntc-todo">{todo}</div></div>',
                        unsafe_allow_html=True)
            st.button("Dismiss", key=f"dismiss_{i}", on_click=dismiss_notice, args=(i,), type="tertiary")


def head(title, sub=""):
    st.markdown(f'<div class="vtitle">{title}</div>' + (f'<div class="vsub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


RULES_HTML = (
    '<div class="kv">'
    '<div><div class="k">Spectral graph screenshot</div><div class="v"><code>&lt;Color&gt; &lt;Material&gt;.png</code> '
    '<small>e.g. OliveDrab XE.png</small></div></div>'
    '<div><div class="k">Overview screenshot</div><div class="v"><code>&lt;Color&gt; Overview.png</code> '
    '<small>or Overview 1, Overview 2… for scrolled views</small></div></div>'
    '<div><div class="k">iColor job file</div><div class="v"><code>&lt;Color&gt;.jb5</code> '
    '<small>exact spectra of its samples (their screenshots are then not read); fills LAB / ΔE the overview lacks</small></div></div>'
    '<div><div class="k">FMD</div><div class="v"><code>&lt;Color&gt; &lt;Material&gt; [SUPPLIER]_FMD.xlsx</code> '
    '<small>or .png / .jpg, read by OCR; e.g. OliveDrab XE GARMIN_FMD.png. An ALL-CAPS word after the material is the '
    'supplier. With FMD search on, an FMD without “FMD” in its name (sky blue.xlsx) is found by its contents.</small></div></div>'
    '</div>')

screen_status = None

# ---------- 1 · Upload ----------

@st.fragment
def hero_options():
    """Options and the naming rules as two small buttons under the drop box (the toggles show the options' state)."""
    with st.container(key="hero_opts"):
        with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
            options_popover(width="content")
            with st.popover("Naming rules", width="content"):
                st.markdown('<div class="eyebrow" style="margin-bottom:var(--sp-1)">Name files like this</div>'
                            + RULES_HTML, unsafe_allow_html=True)
    if (st.session_state.results_stale and not st.session_state.get("_stale_shown")
            and st.session_state.get("_page_done")):
        st.rerun(scope="app")


if view == 'upload':
    adding = bool(st.session_state.batches)
    with st.container(key="hero"):
        if adding:
            with st.container(key="hero_back", horizontal=True, horizontal_alignment="center"):
                st.button(f"Back to the queue ({plural(n_colors, 'color')})", on_click=go, args=('queue',),
                          key="back_to_queue", type="tertiary")
        st.markdown(
            f'<div class="hero-title">{"Add more files" if adding else "Extract color data"}</div>'
            '<div class="hero-sub">One workbook per color from your iColor screenshots, job files and FMDs.</div>',
            unsafe_allow_html=True)
        st.file_uploader(
            "Upload Screenshots (Images, Folders, ZIP, iColor .jb5 job files or FMD .xlsx / image files)",
            type=["png", "jpg", "jpeg", "zip", "xlsx", "jb5"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            on_change=handle_upload,
            label_visibility="collapsed"
        )
        hero_options()
        notices_box()

# ---------- 2 · Queue (and processing) ----------
elif view == 'queue':
    n_fmd = sum(len(d['fmd']) for d in ui_groups.values())
    n_job = sum(len(d['jb5']) for d in ui_groups.values())
    if n_pending:
        what_next = f' <span class="wait">Checking {plural(n_pending, "new file")}…</span>'
    elif n_colors:
        what_next = ""
    else:
        what_next = ' <span class="bad">None of the files match the naming rules.</span>'
    # header: what is queued on the left, the one main action on the right
    with st.container(key="vhead"):
        h1, h2 = st.columns([8, 4], vertical_alignment="bottom")
        with h1:
            head(f"{plural(n_colors, 'color')} in the queue",
                 f"{plural(total_files, 'file')} from {plural(len(st.session_state.batches), 'upload')}, "
                 f"with {plural(n_job, 'job file')} and {plural(n_fmd, 'FMD')}.{what_next}")
        with h2:
            with st.container(horizontal=True, horizontal_alignment="right", gap="small", key="vhead_actions"):
                if summary:      # results exist: going back to them is the main action, processing again the second
                    clicked = st.button("Process again", key="process")
                    st.button("View results", on_click=go, args=(None,), key="view_results", type="primary")
                else:
                    label = f"Process {plural(n_colors, 'color')}" if n_colors else "Process batch queue"
                    clicked = st.button(label, type="primary", key="process", disabled=not n_colors and not n_pending)
    # list tools: small, together, right above the list they act on
    with st.container(key="toolbar", horizontal=True, vertical_alignment="center", gap="small"):
        st.button("+ Add files", on_click=go, args=('upload',), key="add_more")
        st.button("Undo last upload", on_click=undo_last_upload, key="undo",
                  help="Removes the files of the most recent drop.")
        options_panel()
    notices_box()
    status_box, bar_box, live_box = st.empty(), st.empty(), st.container()
    screen_status = status_box
    if clicked:
        bar = bar_box.progress(0.0)
        err = run_processing(status_box, bar, live_box)
        bar_box.empty()
        status_box.empty()
        if err:
            st.error(err)
        else:
            st.session_state.view = None      # on to the results
            st.rerun()
    if ui_groups:
        any_state = bool(summary or n_pending)
        st.markdown('<div class="qlist">' + LIST_HEAD.replace('%STATUS%', 'Status' if any_state else '') + "".join(
            queue_row(idx + 1, n_colors, color, data, summary) for idx, (color, data) in enumerate(ui_groups.items()))
            + '</div><div class="lhint">Click a color to see its files.</div>', unsafe_allow_html=True)
    elif not n_pending:
        st.info("None of the queued files match the naming rules (<Color> <Material>.png and so on). "
                "Check the names, or turn on a search in Options and drop the files again.")

# ---------- 3 · Results ----------
else:
    rows = summary.get('rows', [])
    errors = summary.get('errors', [])
    n_warn = len(summary.get('warnings', []))
    n_fmd_sheets = sum(1 for r in rows for s in r['Sheets'].split(", ") if s.startswith("FMD_"))
    sep = '<span class="sep"> · </span>'
    secs = summary.get('seconds')
    with st.container(key="vhead"):
        st.button("Back to the queue", on_click=go, args=('queue',), key="change", type="tertiary",
                  help="Add or remove files, change options, process again.")
        problems = []
        if errors:
            problems.append(f'<span class="bad">{plural(len(errors), "error")}</span>')
        if n_warn:
            problems.append(f'<span class="warn">{plural(n_warn, "warning")}</span>')
        check = (" Check the " + " and ".join(problems) + " below." if problems else " 0 errors, nothing to check.")
        st.markdown(
            f'<div class="vtitle">{plural(len(rows), "workbook")} ready</div>'
            f'<div class="vsub">Read {summary.get("processed", 0)} of {plural(total_files, "file")}'
            + (f' in {secs:.0f} s' if secs else '') + f', with {plural(n_fmd_sheets, "FMD")}.{check}</div>',
            unsafe_allow_html=True)
    if st.session_state.results_stale:
        st.warning("Options changed after this run. Process again to apply them; the downloads below still use the earlier options.")
    downloads_panel(len(st.session_state.workbooks or {}) or len(rows))
    # errors first, in red, each naming its color and the fix
    err_color = {e: c for c, es in summary.get('color_errors', {}).items() for e in es}
    for err in errors:
        st.markdown(f'<div class="err-head">Error in {esc(err_color.get(err, "the queue"))}: this file was left out of the workbook</div>',
                    unsafe_allow_html=True)
        st.error(err)
    general = summary.get('general_warnings', [])
    if general:
        with st.expander(f"{plural(len(general), 'note')} on the whole queue"):
            for w in general:
                st.markdown(f"- {w}")
    books = st.session_state.workbooks or {}
    sw_of = {c: d.get('swatch') for c, d in ui_groups.items()}
    for i, r in enumerate(rows):
        color = r['Color']
        errs = summary.get('color_errors', {}).get(color, [])
        warns = summary.get('color_warnings', {}).get(color, [])
        fmds = [s_.removeprefix("FMD_") for s_ in r['Sheets'].split(", ") if s_.startswith("FMD_")]
        flags = ["FMD " + ", ".join(fmds) if fmds else "No FMD"]
        if errs:
            flags.append(f'<span class="bad" title="{esc(" ".join(errs))}">{plural(len(errs), "error")}</span>')
        if warns:
            flags.append(warn_toggle(warns))
        with st.container(key=f"res_{i}"):
            c1, c2 = st.columns([11, 2], vertical_alignment="top")
            with c1:
                st.markdown(
                    f'<div class="rname">{swatch(sw_of.get(color), color)}<b>{esc(color)}</b></div>'
                    f'<div class="rflags">{", ".join(flags)}</div>'
                    f'<div class="rsrc" title="Sheets: {esc(r["Sheets"])}">'
                    f'{esc(r["Sources"].replace(" · ", "; ")) or "Nothing could be read"}; '
                    f'{plural(r["Trials"], "trial")}, {r["DeltaE rows"]} ΔE rows, '
                    f'{"LAB" if r["LAB"] == "✅" else "no LAB"}, '
                    f'{plural(len([x for x in r["Sheets"].split(", ") if x]), "sheet")}</div>',
                    unsafe_allow_html=True)
            with c2:
                if color in books:
                    st.download_button("Download", data=books[color], file_name=f"{color}.xlsx",
                                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                       on_click="ignore", key=f"dl_{i}", help=f"{color}.xlsx")
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.session_state._stale_shown = bool(summary) and st.session_state.results_stale
st.session_state._page_done = True

# ---------- screening of new uploads, after the page has been drawn ----------
if n_pending:
    def _report(k, n, name):
        if screen_status is not None:
            screen_status.markdown(f'<div class="status"><b>Checking new file {k + 1} of {n}</b> <span>{esc(name)}</span></div>',
                                   unsafe_allow_html=True)
    screen_pending(_report)
    st.rerun()
