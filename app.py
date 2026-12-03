import streamlit as st
import pandas as pd
import io
import zipfile
import os
import base64

from extractor import (
    IMAGE_EXTS,
    classify_file,
    group_files_by_color,
    is_overview_filename,
    is_valid_spectra_image,
    is_valid_overview_image,
    is_valid_fmd_image,
    extract_data_from_image,
    extract_overview,
    extract_overview_table,
    merge_overview_pages,
    build_color_workbooks,
    make_zip,
)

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
if "run_summary" not in st.session_state:
    st.session_state.run_summary = None

def reset_processing_state():
    """Clears the generated output files if the queue or options are modified."""
    st.session_state.is_processed = False
    st.session_state.excel_data = None
    st.session_state.zip_data = None
    st.session_state.run_summary = None

def get_base64_of_bin_file(filename):
    """Loads a file into base64 for CSS injection."""
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    return None

def is_valid_fmd_workbook(file_bytes):
    """Screens an FMD upload: it must be a readable .xlsx workbook."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True)
        ok = len(wb.worksheets) > 0
        wb.close()
        return ok
    except Exception:
        return False

def screen_uploaded_file(filename, file_bytes):
    """Routes validation based on whether it is an FMD (workbook or picture of the table),
    an Overview or a Material screenshot."""
    kind = classify_file(filename)
    if kind == 'fmd':
        if filename.lower().endswith(IMAGE_EXTS):
            return is_valid_fmd_image(file_bytes)
        return is_valid_fmd_workbook(file_bytes)
    if not filename.lower().endswith(IMAGE_EXTS):
        return False
    if kind == 'overview':
        return is_valid_overview_image(file_bytes)
    return is_valid_spectra_image(file_bytes)

# Backward compatible name
screen_uploaded_image = screen_uploaded_file

def handle_upload():
    """Callback to process, screen, and queue files immediately when uploaded."""
    upload_key = f"uploader_{st.session_state.uploader_key}"
    uploaded_files = st.session_state.get(upload_key)
    
    if not uploaded_files:
        return
        
    current_batch = []
    skipped_count = 0
    
    for f in uploaded_files:
        if f.name.lower().endswith('.zip'):
            try:
                with zipfile.ZipFile(f, 'r') as zip_ref:
                    for zip_info in zip_ref.infolist():
                        if zip_info.is_dir() or zip_info.filename.startswith('__MACOSX') or os.path.basename(zip_info.filename).startswith('.'):
                            continue
                        if zip_info.filename.lower().endswith(IMAGE_EXTS + ('.xlsx',)):
                            base_name = os.path.basename(zip_info.filename)
                            file_bytes = zip_ref.read(zip_info.filename)
                            if screen_uploaded_file(base_name, file_bytes):
                                current_batch.append({
                                    'name': base_name,
                                    'bytes': file_bytes
                                })
                            else:
                                skipped_count += 1
            except Exception as e:
                st.error(f"Failed to read ZIP file {f.name}: {e}")
        else:
            file_bytes = f.getvalue()
            if screen_uploaded_file(f.name, file_bytes):
                current_batch.append({
                    'name': f.name,
                    'bytes': file_bytes
                })
            else:
                skipped_count += 1
    
    if current_batch:
        st.session_state.batches.append({
            'batch_id': st.session_state.batch_counter,
            'files': current_batch
        })
        st.session_state.batch_counter += 1
        reset_processing_state()
        
    st.session_state.uploader_key += 1
    
    if skipped_count > 0:
        st.toast(f"Screened out {skipped_count} irrelevant files missing data tables.", icon="🗑️")

def undo_last_upload():
    if st.session_state.batches:
        st.session_state.batches.pop()
        if not st.session_state.batches:
            st.session_state.batch_counter = 1
        reset_processing_state()

def clear_all_uploads():
    st.session_state.batches.clear()
    st.session_state.batch_counter = 1
    reset_processing_state()


# --- Streamlit UI ---

st.set_page_config(page_title="Spectra Batch Extractor", layout="wide")

# Load Custom Font
font_medium_b64 = get_base64_of_bin_file("NeueHaasDisplayMediu.ttf")
font_css = ""
if font_medium_b64:
    font_css = f"""
    @font-face {{
        font-family: 'NeueHaas';
        src: url(data:font/truetype;base64,{font_medium_b64}) format('truetype');
        font-weight: normal;
        font-style: normal;
    }}

    html, body, p, span, div, h1, h2, h3, h4, h5, h6,
    .stApp, .stButton, .stSelectbox, .stMarkdown, 
    .stExpander, .stSlider, .stTextInput, .stMultiSelect,
    .stMetric, .stRadio, .stMarkdown h1, .stMarkdown h2, 
    .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {{
        font-family: 'NeueHaas', sans-serif !important;
        font-weight: normal !important;
    }}

    .material-symbols-rounded, 
    .material-symbols-outlined, 
    .material-icons, 
    [data-testid="stIconMaterial"] {{
        font-family: "Material Symbols Rounded", "Material Icons" !important;
    }}
    """

st.markdown(f"""
    <style>
    {font_css}
    
    /* --- 1. Scoped Card Styling for Queued Colors --- */
    .color-cards-row + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
        background-color: rgba(128, 128, 128, 0.08) !important;
        padding: 12px !important;
        border-radius: 8px !important;
        text-align: center !important;
        min-width: 150px !important;
    }}

    .color-cards-row + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"],
    .color-cards-row + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"] button {{
        width: 100% !important;
    }}

    /* --- 2. Uploader Centering with Emoji --- */
    [data-testid="stFileUploader"] label {{
        display: none !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] {{
        height: 216px !important; 
        min-height: 216px !important; 
        padding: 0 !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] > div {{
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] svg,
    [data-testid="stFileUploaderDropzone"] > div > span {{
        display: none !important;
    }}

    [data-testid="stFileUploaderDropzone"] > div::before {{
        content: "📤 Upload";
        font-weight: 600;
        font-size: 1.25rem;
        margin-bottom: 8px;
    }}

    [data-testid="stFileUploaderDropzone"] small {{
        margin: 0 !important;
        text-align: center !important;
    }}

    /* --- 3. Undo/Clear Buttons Alignment --- */
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(2) div[data-testid="stButton"] button {{
        height: 100px !important; 
        min-height: 100px !important; 
        justify-content: flex-start !important; 
        padding-left: 24px !important; 
        width: 100% !important;
        margin: 0 !important;
    }}
    </style>
""", unsafe_allow_html=True)

st.title("Spectra Batch Extractor")
st.write("""
**Instructions:** Drag and drop **folders, images, .zip files or FMD files (.xlsx or a picture of the table)** into the uploader below. The box will immediately capture the files and clear itself so you can upload more.
""")
st.caption("Screenshots: `<Color> <Material>.png` and `<Color> Overview.png` (or `Overview 1`, `Overview 2`, … for scrolled views). "
           "FMD files: `<Color> <Material> [<SUPPLIER>]_FMD.xlsx` or `.png`/`.jpg` (a picture of the table, read by OCR), "
           "e.g. `OliveDrab XE_FMD.xlsx`, `OliveDrab XE GARMIN_FMD.png`. An ALL-CAPS word after the material is the supplier.")

with st.expander("⚙️ Optical Text Search Parameters (Advanced)"):
    st.write("Adjust the expected wavelength range and interval if it differs from the defaults.")
    w_col1, w_col2, w_col3 = st.columns(3)
    with w_col1:
        start_wl = st.number_input("Start WL (nm)", value=360, step=10)
    with w_col2:
        end_wl = st.number_input("End WL (nm)", value=750, step=10)
    with w_col3:
        interval_wl = st.number_input("Interval (nm)", value=10, step=5)
    st.toggle(
        "🌐 Look up unknown CAS numbers online (PubChem)",
        value=True,
        key="online_cas",
        on_change=reset_processing_state,
        help="FMD sheets get a 'CAS Name' column. Names come from a built-in list first; when this is on, "
             "unknown numbers are looked up on PubChem. Only the CAS numbers themselves are sent.",
    )

# --- Upload & Queue Management Row ---
col_upload, col_buttons = st.columns([3, 1])

with col_upload:
    st.file_uploader(
        "Upload Screenshots (Images, Folders, ZIP or FMD .xlsx / image files)", 
        type=["png", "jpg", "jpeg", "zip", "xlsx"], 
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        on_change=handle_upload,
        label_visibility="collapsed"
    )

with col_buttons:
    st.button("↩️ Undo Last Upload", on_click=undo_last_upload, width="stretch")
    st.button("🗑️ Clear All", on_click=clear_all_uploads, width="stretch")


# --- Permanent Queued Colors Section ---
st.write("---")
st.subheader("🎨 Queued Colors")

ui_groups = {}
total_files = 0

if st.session_state.batches:
    file_batches = {}
    for batch in st.session_state.batches:
        total_files += len(batch['files'])
        for f in batch['files']:
            file_batches.setdefault(f['name'], []).append(batch['batch_id'])
    batch_files = {b['batch_id']: [f['name'] for f in b['files']] for b in st.session_state.batches}

    for color, g in group_files_by_color(list(file_batches)).items():
        names = list(g['materials']) + list(g['overviews']) + list(g['fmd'])
        instances = {}
        for n in names:
            for b_id in file_batches[n]:
                instances[b_id] = batch_files[b_id]
        ui_groups[color] = {
            'relevant': set(g['materials']),
            'overviews': sorted(g['overviews'], key=lambda n: (g['overviews'][n], n)),
            'fmd': sorted(g['fmd']),
            'fmd_info': {n: (g['fmd'][n], g.get('fmd_suppliers', {}).get(n, '')) for n in g['fmd']},
            'instances': dict(sorted(instances.items())),
        }

    st.markdown('<div class="color-cards-row"></div>', unsafe_allow_html=True)
    
    if ui_groups:
        cols = st.columns(len(ui_groups), wrap=False)
        for idx, (color, data) in enumerate(ui_groups.items()):
            with cols[idx]:
                st.markdown(f"**{color}**")
                
                label = f"{len(data['relevant'])} Materials"
                if data['fmd']:
                    label += f" · {len(data['fmd'])} FMD"
                with st.popover(label):
                    st.write(f"**Relevant '{color}' Files:**")
                    for rf in sorted(data['relevant']):
                        st.write(f"- `{rf}`")
                    for ov in data['overviews']:
                        st.write(f"- 📊 `{ov}` *(Overview)*")
                    for fm in data['fmd']:
                        fm_mat, fm_sup = data['fmd_info'][fm]
                        detail = ", ".join(x for x in [
                            f"material {fm_mat}" if fm_mat else "",
                            f"supplier {fm_sup}" if fm_sup else "",
                            "image, read by OCR" if fm.lower().endswith(IMAGE_EXTS) else "",
                        ] if x)
                        st.write(f"- 🧾 `{fm}` *(FMD{': ' + detail if detail else ''})*")
                    
                    st.divider()
                    st.caption("📦 **Full Instance Upload History:**")
                    
                    for b_id, all_files in data['instances'].items():
                        with st.expander(f"Instance {b_id} ({len(all_files)} files)"):
                            files_str = ", ".join([f"`{f}`" for f in all_files])
                            st.caption(files_str)
    else:
        st.info("Files uploaded, but none match the required 'Color Material' naming format.")
else:
    st.info("The queue is currently empty. Upload files to begin.")


# --- Processing Execution & Download ---
if st.session_state.batches:
    st.write("---")
    st.write(f"📁 **Total Queue Size:** {total_files} files queued across {len(st.session_state.batches)} upload event(s).")
    
    if st.button("🚀 Process Batch Queue", width="stretch"):
        with st.spinner("Processing queue and extracting data..."):
            all_files = [file for batch in st.session_state.batches for file in batch['files']]
            progress_bar = st.progress(0)

            def _progress(fraction, label):
                progress_bar.progress(min(1.0, fraction), text=f"Processing `{label}`")

            result = build_color_workbooks(
                all_files,
                start_wl=start_wl,
                end_wl=end_wl,
                interval=interval_wl,
                online_cas=st.session_state.get("online_cas", True),
                progress=_progress,
            )
            progress_bar.empty()

            if not result.workbooks:
                st.error("No valid spectra, overview or FMD data could be extracted from the queue.")
            else:
                summary_rows = []
                warnings = []
                for color, cr in result.colors.items():
                    summary_rows.append({
                        'Color': color,
                        'Trials': len(cr.trials),
                        'DeltaE rows': sum(len(t['rows']) for t in cr.trials),
                        'LAB': '✅' if cr.lab else '—',
                        'Overview pages': cr.overview_pages,
                        'Sheets': ", ".join(cr.sheets),
                        'Warnings': len(cr.warnings),
                    })
                    warnings.extend(f"**{color}** · {w}" for w in cr.warnings)
                st.session_state.run_summary = {
                    'processed': result.processed,
                    'skipped': result.skipped,
                    'rows': summary_rows,
                    'warnings': warnings,
                }
                st.session_state.zip_data = make_zip(result.workbooks)
                st.session_state.excel_data = result.combined_xlsx
                st.session_state.is_processed = True

    # Reveal results, filename input and download buttons AFTER processing is complete
    if st.session_state.is_processed and st.session_state.zip_data:
        summary = st.session_state.run_summary or {}
        st.success(f"Successfully extracted data from {summary.get('processed', 0)} files. "
                   f"Ignored {summary.get('skipped', 0)} irrelevant files.")
        if summary.get('rows'):
            st.dataframe(pd.DataFrame(summary['rows']), hide_index=True, width="stretch")
        if summary.get('warnings'):
            with st.expander(f"⚠️ Review {len(summary['warnings'])} warning(s)"):
                for w in summary['warnings']:
                    st.markdown(f"- {w}")

        st.write("---")
        default_filename = ", ".join(ui_groups.keys())
        
        user_filename = st.text_input("📝 Enter a name for your compiled .zip file:", value=default_filename)
        
        final_filename = user_filename.strip()
        for ext in (".zip", ".xlsx"):
            if final_filename.lower().endswith(ext):
                final_filename = final_filename[:-len(ext)]
        final_filename = final_filename or "Spectra"
            
        st.download_button(
            label="📥 Download Color Workbooks (.zip)",
            data=st.session_state.zip_data,
            file_name=f"{final_filename}.zip",
            mime="application/zip",
            width="stretch"
        )
        st.caption("One `<Color>.xlsx` per color with sheets `<Color>` (spectra), `LAB`, `DeltaE` and `FMD_<Material>`.")

        if st.session_state.excel_data:
            st.download_button(
                label="📄 Download Legacy Combined Excel File (spectra only)",
                data=st.session_state.excel_data,
                file_name=f"{final_filename}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="secondary",
                width="stretch"
            )
