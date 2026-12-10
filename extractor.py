"""
Pure (UI-free) extraction logic for the Spectra Batch Extractor.

Everything in here works on raw bytes and returns plain Python / pandas /
openpyxl objects so it can be shared by the Streamlit UI (app.py) and the
headless tests (tests/test_extract.py).

Main entry points
-----------------
- ``classify_file(name)``              -> what kind of upload a filename is
- ``extract_data_from_image(...)``     -> WL / %R table from a material screenshot
- ``extract_overview(image_bytes)``    -> LAB table + DeltaE trials from an Overview page
- ``merge_overview_pages(pages)``      -> merged / de-duplicated trials + LAB
- ``scan_upload`` / ``plan_queue``     -> upload screening; files found by content (FMDs, misnamed
                                         screenshots) and the names they are used under
- ``build_color_workbooks(files, ...)``-> one .xlsx per color (+ legacy combined workbook)

iColor job files ('<Color>.jb5', read by jb5.py) are the default source of the spectra; screenshots
are read only for samples the job lacks. LAB / ΔE / MI stay with the Overview screenshots; values
recomputed from the job fill what the Overview lacks and cross-check what it shows
(``job_spectral_columns``, ``reconcile_with_job``).
"""

from __future__ import annotations

import io
import math
import os
import re
import zipfile
from collections import Counter, OrderedDict
from copy import copy
from dataclasses import dataclass, field
from itertools import product

import cv2
import numpy as np
import pandas as pd
import pytesseract

import jb5 as jb5mod

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGE_EXTS = ('.png', '.jpg', '.jpeg')

ILLUMINANTS = ['D65', 'TL84-10', 'F02-10 (CWF)', 'LEDB2-10']
LAB_ROW_LABELS = ['D65', 'TL84-10', 'CWF', 'LEDB2-10']
LAB_COLUMNS = ['L*', 'a*', 'b*', 'C*', 'h*']

DELTA_COLS = ['DL*', 'Da*', 'Db*', 'DC*', 'DH*']
MI_COLS = ['MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)']
DELTAE_COLUMNS = ['Trial Name', 'Illuminance'] + DELTA_COLS + ['DE*'] + MI_COLS

# Direction letter implied by the sign of a delta (DH* depends on hue angle,
# so it cannot be derived from the sign and must be read from the image).
_SIGN_LETTERS = {
    'DL*': ('L', 'D'),
    'Da*': ('R', 'G'),
    'Db*': ('Y', 'B'),
    'DC*': ('B', 'D'),
}
_VALID_LETTERS = {
    'DL*': set('LD'),
    'Da*': set('RG'),
    'Db*': set('YB'),
    'DC*': set('BD'),
    'DH*': set('RGBY'),
}
# Common OCR confusions for the single direction letter after a value.
_LETTER_FIXES = {
    'L': 'L', 'l': 'L', 'I': 'L', '|': 'L', '1': 'L', 'i': 'L',
    'D': 'D', 'O': 'D', '0': 'D', 'Q': 'D', 'o': 'D',
    'R': 'R', 'K': 'R', 'r': 'R', 'A': 'R', 'P': 'R',
    'G': 'G', '6': 'G', 'C': 'G', 'g': 'G', 'c': 'G',
    'B': 'B', '8': 'B', '3': 'B', 'b': 'B', 'E': 'B',
    'Y': 'Y', '¥': 'Y', 'V': 'Y', 'y': 'Y', 'v': 'Y', 'X': 'Y', 'T': 'Y',
}

# Tolerances for the arithmetic self-checks (values are shown with 2 decimals).
_CHECK_TOL = 0.016


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

_OVERVIEW_RE = re.compile(r'^overview(?:[\s_\-#]*\(?(\d+)\)?)?$', re.IGNORECASE)


def _stem(filename):
    base = os.path.basename(filename)
    return base.rsplit('.', 1)[0] if '.' in base else base


def _color_key(color):
    """'Sky Blue' / 'skyblue' / 'Sky_Blue' -> 'skyblue' (color names compare case- and space-insensitively)."""
    return re.sub(r'[\s_\-]+', '', color).lower()


def _osa_distance(a, b):
    """Edit distance counting an adjacent transposition as one edit ('prup' -> 'purp' is 1)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def is_color_typo(a, b):
    """'PrupleMauve' vs 'PurpleMauve': one edit (a swap counts as one) for names of 5+ letters, two
    for 8+. Names that differ in their digits ('RoseMauveT2') or are equal are not typos, and
    short names need an exact match ('Melon' / 'Lemon' are two colors)."""
    ka, kb = _color_key(a), _color_key(b)
    if ka == kb or re.sub(r'\D', '', ka) != re.sub(r'\D', '', kb):
        return False
    n = min(len(ka), len(kb))
    d = _osa_distance(ka, kb)
    return (d == 1 and n >= 5) or (d == 2 and n >= 8)


def match_color_name(name, known):
    """
    The batch color (one of `known`) that a file name or sample name refers to. Returns
    (color, how) or (None, None); `how` is

        'exact'   'sky blue', 'SKYBLUE' -> SkyBlue (case, spaces, '_' and '-' ignored)
        'prefix'  'DuskBlue_Study', 'DuskBlue_GVX_R3_T2' -> DuskBlue (longest color it starts with)
        'typo'    'PrupleMauve' -> PurpleMauve (see `is_color_typo`)
    """
    key = _color_key(name)
    by_key = {}
    for c in known:
        by_key.setdefault(_color_key(c), c)
    if key in by_key:
        return by_key[key], 'exact'
    pre = [k for k in by_key if len(k) >= 3 and key.startswith(k)]
    if pre:
        return by_key[max(pre, key=len)], 'prefix'
    typos = [c for k, c in by_key.items() if is_color_typo(key, k)]
    if len(typos) == 1:
        return typos[0], 'typo'
    return None, None


def _after_color(text, color):
    """Rest of `text` after its leading `color` (matched as in `_color_key`): 'DuskBlue_GVX_R3_T2'
    -> 'GVX R3 T2'."""
    n, i = len(_color_key(color)), 0
    while n and i < len(text):
        if not re.match(r'[\s_\-]', text[i]):
            n -= 1
        i += 1
    return re.sub(r'[\s_]+', ' ', text[i:]).strip(' -')


def split_color_material(filename):
    """'OliveDrab XE.png' -> ('OliveDrab', 'XE'); returns None if there is no space."""
    parts = _stem(filename).strip().split(' ', 1)
    if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
        return None
    return parts[0].strip(), parts[1].strip()


def overview_page_number(filename):
    """Returns the page number for '<Color> Overview[ N]' files (0 when unnumbered), else None."""
    if not filename.lower().endswith(IMAGE_EXTS):
        return None
    cm = split_color_material(filename)
    if cm is None:
        return None
    m = _OVERVIEW_RE.match(cm[1])
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else 0


def is_overview_filename(filename):
    """Checks for the '<Color> Overview[ N].<ext>' pattern."""
    return overview_page_number(filename) is not None


# 'FMD' as its own token: '..._FMD', '... FMD', '...-FMD', 'FMD_...'
_FMD_TOKEN_RE = re.compile(r'(?i)(?:^|[\s_\-])FMD(?=$|[\s_\-])')
# A trailing supplier token: ALL-CAPS letters only, at least 4 long ('GARMIN', 'AVIENT').
# Material codes are short ('XE', 'GVX') or mixed case / contain digits ('Band', 'R1 T2 GVX',
# 'T2 GVX GT11005'), so they never match.
_SUPPLIER_RE = re.compile(r'^[A-Z][A-Z&]{3,}$')


def is_fmd_image_filename(filename):
    """'<Color> <Material> [<Supplier>]_FMD.png|jpg|jpeg': an FMD table supplied as a picture."""
    base = os.path.basename(filename)
    return base.lower().endswith(IMAGE_EXTS) and _FMD_TOKEN_RE.search(_stem(base)) is not None


def is_fmd_filename(filename):
    """FMD (Full Material Declaration) files: an .xlsx with 'FMD' in its name, or an image whose
    name has an 'FMD' token (e.g. 'OliveDrab XE GARMIN_FMD.png')."""
    base = os.path.basename(filename)
    if base.startswith('~$'):
        return False
    if base.lower().endswith('.xlsx'):
        return 'FMD' in base.upper()
    return is_fmd_image_filename(base)


def fmd_filename_parts(filename):
    """
    '<Color> <Material> [<Supplier>]_FMD.<ext>' -> (color, material, supplier)

    'OliveDrab XE GARMIN_FMD.png'  -> ('OliveDrab', 'XE', 'GARMIN')
    'DuskBlue GVX GARMIN_FMD.xlsx' -> ('DuskBlue', 'GVX', 'GARMIN')
    'OliveDrab XE_FMD.xlsx'        -> ('OliveDrab', 'XE', '')
    'DuskBlue R1 T2 GVX_FMD.xlsx'  -> ('DuskBlue', 'R1 T2 GVX', '')
    'OliveDrab band_FMD.xlsx'      -> ('OliveDrab', 'Band', '')

    The last token is the supplier when there are at least two tokens after the color and it
    is ALL-CAPS letters, 4 or more long (see `_SUPPLIER_RE`).
    """
    stem = _stem(filename).strip()
    s = _FMD_TOKEN_RE.sub(' ', stem)
    if s == stem:                                     # glued: 'OliveDrabFMD'
        s = re.sub(r'(?i)fmd', ' ', stem)
    tokens = [t for t in re.split(r'[\s_]+', s) if t]
    if not tokens:
        return None, None, ''
    color, rest = tokens[0], tokens[1:]
    supplier = ''
    if len(rest) >= 2 and _SUPPLIER_RE.match(rest[-1]):
        supplier = rest.pop()
    material = ' '.join(rest)
    if material.lower() == 'band':
        material = 'Band'
    return color, material, supplier


def parse_fmd_filename(filename):
    """
    'DuskBlue GVX GARMIN_FMD.xlsx' -> ('DuskBlue', 'GVX')
    'OliveDrab XE_FMD.xlsx'        -> ('OliveDrab', 'XE')
    'OliveDrab Band_FMD.xlsx'      -> ('OliveDrab', 'Band')
    """
    color, material, _ = fmd_filename_parts(filename)
    return color, material


def fmd_sheet_name(material):
    name = f"FMD_{material}" if material else "FMD"
    name = re.sub(r'[\[\]:*?/\\]', '_', name)
    return name[:31]


def fmd_sheet_title(material, supplier='', taken=()):
    """Unique sheet name for an FMD: 'FMD_XE'; a second FMD for the same material becomes
    'FMD_XE_GARMIN' when it names a supplier, else 'FMD_XE_2'."""
    base = fmd_sheet_name(material)
    low = {t.lower() for t in taken}
    if base.lower() in low and supplier:
        base = fmd_sheet_name(f"{material}_{supplier}" if material else supplier)
    return safe_sheet_name(base, taken)


def classify_file(filename):
    """Returns 'overview', 'fmd', 'material', 'jb5' (an iColor job file) or None for a queued filename."""
    if jb5mod.is_jb5_filename(filename):
        return 'jb5'
    if is_fmd_filename(filename):
        return 'fmd'
    if not filename.lower().endswith(IMAGE_EXTS):
        return None
    if is_overview_filename(filename):
        return 'overview'
    if split_color_material(filename) is not None:
        return 'material'
    return None


def group_files_by_color(names, typos=None):
    """
    Groups queued filenames per color. Typo'd color names are filed under the color they nearly
    match (`is_color_typo`, the one with more files); pass a list as `typos` to collect
    (file, typed color, color) for each such file.

    Returns ``OrderedDict[color] -> {'materials': {name: material}, 'overviews': {name: page},
    'fmd': {name: material}, 'fmd_suppliers': {name: supplier}, 'jb5': {name: ''}}``.

    A job file '<Color>.jb5' goes to the color its name gives (`match_color_name`: exact, prefix as
    in 'DuskBlue_Study.jb5', or a typo as in 'PrupleMauve.jb5', reported in `typos`). A job whose
    name matches no other file's color forms its own color here; `plan_queue` then files it by
    its samples' names.

    FMD names follow `fmd_filename_parts`. When that finds no ALL-CAPS supplier but the FMD's
    material is '<known material> <Word>' for a screenshot material of the same color (e.g.
    'OliveDrab XE Garmin_FMD.xlsx' next to 'OliveDrab XE.png'), the extra word is the supplier.

    Material screenshots whose first token is a known color plus a short trial
    suffix (e.g. 'RoseMauveT2 GVX GT11005.png' next to 'RoseMauve Overview 1.png')
    are filed under that color with the suffix kept in the material name
    ('T2 GVX GT11005') instead of creating a separate 'RoseMauveT2' color.

    FMD colors take the batch's spelling, ignoring case and spaces: 'skyblue_FMD.xlsx' and
    'sky blue XE_FMD.xlsx' go to 'SkyBlue' when screenshots name that color.
    """
    infos = []
    suppliers = {}
    for n in names:
        kind = classify_file(n)
        if kind is None:
            continue
        if kind == 'fmd':
            color, material, supplier = fmd_filename_parts(n)
            if not color:
                continue
            infos.append((n, kind, color, material))
            suppliers[n] = supplier
        elif kind == 'jb5':
            infos.append((n, kind, _stem(n).strip(), ''))
        else:
            color, material = split_color_material(n)
            infos.append((n, kind, color, material))

    # a color name one letter off a color with more files is a typo of it ('PrupleMauve')
    counts = Counter(c for (_, _, c, _) in infos)
    typo_of = {}
    for c in counts:
        near = [k for k in counts if counts[k] > counts[c] and is_color_typo(c, k)]
        if len(near) == 1:
            typo_of[c] = near[0]
    if typo_of:
        if typos is not None:
            typos.extend((n, c, typo_of[c]) for (n, _, c, _) in infos if c in typo_of)
        infos = [(n, k, typo_of.get(c, c), m) for (n, k, c, m) in infos]

    spelled = {}
    for kind_is_fmd in (False, True):
        for (_, k, c, _) in infos:
            if (k == 'fmd') == kind_is_fmd:
                spelled.setdefault(_color_key(c), c)

    def respell(color, material):
        words = [color] + material.split()
        for i in range(len(words), 0, -1):
            hit = spelled.get(_color_key(''.join(words[:i])))
            if hit:
                rest = ' '.join(words[i:])
                return hit, ('Band' if rest.lower() == 'band' else rest)
        return color, material

    infos = [(n, k, *respell(c, m)) if k == 'fmd' else (n, k, c, m) for (n, k, c, m) in infos]

    anchored = {c for (_, k, c, _) in infos if k in ('overview', 'fmd', 'jb5')}
    known = {c for (_, _, c, _) in infos}

    def resolve(color, material):
        if color in anchored:
            return color, material
        best = None
        for k in known:
            if k != color and color.startswith(k) and len(k) >= 3:
                rest = color[len(k):]
                if re.fullmatch(r'[A-Za-z]?\d+[A-Za-z]?', rest) and (best is None or len(k) > len(best)):
                    best = k
        if best is None:
            return color, material
        return best, f"{color[len(best):]} {material}".strip()

    groups = OrderedDict()
    for (n, kind, color, material) in infos:
        if kind == 'material':
            color, material = resolve(color, material)
        g = groups.setdefault(color, {'materials': {}, 'overviews': {}, 'fmd': {}, 'fmd_suppliers': {},
                                      'jb5': {}})
        if kind == 'overview':
            g['overviews'][n] = overview_page_number(n)
        elif kind == 'jb5':
            g['jb5'][n] = ''
        elif kind == 'fmd':
            g['fmd'][n] = material
            g['fmd_suppliers'][n] = suppliers.get(n, '')
        else:
            g['materials'][n] = material

    # '<Color> <known material> <Supplier>_FMD' with a supplier that is not ALL-CAPS
    for g in groups.values():
        known = {m.lower(): m for m in g['materials'].values()}
        for n, material in g['fmd'].items():
            head, _, last = material.rpartition(' ')
            if not g['fmd_suppliers'][n] and head and head.lower() in known and last.isalpha():
                g['fmd'][n], g['fmd_suppliers'][n] = known[head.lower()], last

    # a job file whose name is not exactly a color of the other files: prefix / typo match
    others = [c for c, g in groups.items() if _has_files(g)]
    for c in [c for c, g in groups.items() if c not in others]:
        hit, how = match_color_name(c, others)
        if hit:
            moved = groups.pop(c)['jb5']
            groups[hit]['jb5'].update(moved)
            if how == 'typo' and typos is not None:
                typos.extend((n, c, hit) for n in moved)
    return groups


def _has_files(g):
    """A color group with screenshots or FMDs (not only a job file)."""
    return bool(g['materials'] or g['overviews'] or g['fmd'])


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _decode(image_bytes):
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def _lift(gray, cut=200):
    """Turns light backgrounds (green/grey row highlights) pure white, keeps dark text."""
    out = gray.copy()
    out[out > cut] = 255
    return out


def _prep(gray, scale, mode='gray', pad=12):
    """Upscales a (lifted) grayscale crop for tesseract."""
    up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if mode == 'otsu':
        _, up = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif mode == 'thr':
        _, up = cv2.threshold(up, 170, 255, cv2.THRESH_BINARY)
    return cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _ocr_words(gray, scale=4, mode='gray', psm=6, whitelist=None, x_off=0, y_off=0):
    """Runs tesseract on a crop and returns word boxes in original image coordinates."""
    pad = 12
    img = _prep(gray, scale, mode, pad)
    cfg = f'--oem 1 --psm {psm}'
    if whitelist:
        cfg += f' -c tessedit_char_whitelist="{whitelist}"'
    data = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
    words = []
    for i in range(len(data['text'])):
        txt = data['text'][i].strip()
        if not txt:
            continue
        x0 = (data['left'][i] - pad) / scale + x_off
        y0 = (data['top'][i] - pad) / scale + y_off
        ww = data['width'][i] / scale
        hh = data['height'][i] / scale
        words.append({'text': txt, 'x0': x0, 'x1': x0 + ww, 'xc': x0 + ww / 2.0,
                      'y0': y0, 'y1': y0 + hh, 'yc': y0 + hh / 2.0,
                      'line': (data['block_num'][i], data['par_num'][i], data['line_num'][i])})
    return words


def _ocr_text(gray, scale=4, mode='gray', psm=7, whitelist=None):
    img = _prep(gray, scale, mode)
    cfg = f'--oem 1 --psm {psm}'
    if whitelist:
        cfg += f' -c tessedit_char_whitelist="{whitelist}"'
    return pytesseract.image_to_string(img, config=cfg).strip()


def _remove_lines(gray):
    """Paints long horizontal / vertical rules (box borders, focus rectangles) white."""
    dark = (gray < 200).astype(np.uint8) * 255
    horiz = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
    vert = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 22)))
    out = gray.copy()
    out[(horiz > 0) | (vert > 0)] = 255
    return out


def _runs(mask_1d, min_gap=1):
    """Returns [start, end) runs of True values, merging runs separated by < min_gap."""
    runs = []
    start = None
    for i, v in enumerate(mask_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(mask_1d)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


# ---------------------------------------------------------------------------
# Material screenshots (WL / %R table) -- unchanged behaviour
# ---------------------------------------------------------------------------

def _left_panel_text(image_bytes):
    img = _decode(image_bytes)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    left_panel = gray[:, :int(width * 0.10)]
    left_panel = cv2.resize(left_panel, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, left_panel = cv2.threshold(left_panel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return pytesseract.image_to_string(left_panel, config=r'--oem 3 --psm 6')


def is_valid_spectra_image(image_bytes):
    """Screens a material screenshot during upload for WL and % headers."""
    text = _left_panel_text(image_bytes)
    return bool(text) and 'WL' in text.upper() and '%' in text


# Full-panel OCR passes (scale, mode) used to bootstrap the table layout and to cross-check
# the glyph reader; single cells the two can't agree on are re-read with _SPEC_CELL_PASSES.
_SPEC_PASSES = ((3, 'otsu'), (4, 'gray'), (4, 'otsu'), (5, 'thr'))
_SPEC_CELL_PASSES = ((3, 'gray'), (4, 'otsu'), (5, 'gray'), (6, 'otsu'), (4, 'thr'))


def _spectral_value(text):
    """Parses a %R cell. Returns (value, strong): strong when the decimal point was read."""
    t = re.sub(r'[^\d.,]', '', text or '').replace(',', '.').strip('.')
    if re.fullmatch(r'\d{1,3}\.\d{2}', t):
        return float(t), True
    if re.fullmatch(r'\d{1,3}\.\d', t):
        return float(t), False
    if re.fullmatch(r'\d{3,5}', t):            # decimal point dropped: 747 -> 7.47
        return int(t) / 100.0, False
    return None, False


def _spectral_ocr_rows(words, x_limit):
    """Groups OCR words into rows: {wl: (y_center, value_text, wl_x0, wl_x1, value_x0, value_x1)}."""
    lines = {}
    for w in words:
        lines.setdefault(w['line'], []).append(w)
    rows = {}
    for ws in lines.values():
        ws.sort(key=lambda w: w['x0'])
        head = re.sub(r'\D', '', ws[0]['text'])
        if not re.fullmatch(r'\d{3}', head) or not 300 <= int(head) <= 800 or ws[0]['x0'] > x_limit:
            continue
        rest = [w for w in ws[1:] if w['x0'] > ws[0]['x1']][:2]
        val = ''.join(w['text'] for w in rest)
        rows[int(head)] = (ws[0]['yc'], val, ws[0]['x0'], ws[0]['x1'],
                           rest[0]['x0'] if rest else None, rest[-1]['x1'] if rest else None)
    return rows


def _segments(gray_band, x0, x1):
    """Glyph patches (left to right) in gray_band[:, x0:x1], as normalised darkness arrays."""
    cell = gray_band[:, max(0, x0):x1].astype(np.float32)
    d = 255.0 - cell
    m = float(d.max()) if d.size else 0.0
    if m < 60:
        return []
    d /= m
    ink = d > 0.45
    return [(s, e, d[:, s:e]) for s, e in _runs(ink.any(axis=0))]


def _is_dot(seg, h):
    s, e, patch = seg
    ys = np.nonzero((patch > 0.45).any(axis=1))[0]
    return e - s <= 3 and len(ys) and ys[0] >= h * 0.6


def _split_pair(bank, patch):
    """Reads a blob of two touching glyphs by fitting every pair of templates side by side
    (overlapping pixels combined with max). Returns (text, distance, runner_up_distance)."""
    h, W = patch.shape
    singles = [(ch, t) for ch, lst in bank.patches.items() for t in lst if t.shape[0] == h]
    best = {}
    for c1, t1 in singles:
        w1 = t1.shape[1]
        for c2, t2 in singles:
            w2 = t2.shape[1]
            off = W - w2
            if not (w1 - 2 <= off <= w1 + 1) or off < 1:
                continue
            comp = np.zeros((h, W), np.float32)
            comp[:, :min(w1, W)] = t1[:, :min(w1, W)]
            comp[:, off:] = np.maximum(comp[:, off:], t2)
            d = float(np.abs(comp - patch).mean())
            key = c1 + c2
            if d < best.get(key, 9.0):
                best[key] = d
    if not best:
        return None, 9.0, 9.0
    ranked = sorted(best.items(), key=lambda kv: kv[1])
    return ranked[0][0], ranked[0][1], ranked[1][1] if len(ranked) > 1 else 9.0


def _glyph_read(bank, segs, h, pattern):
    """Reads a run of glyphs with the template bank. Returns (text, worst_distance) or (None, _)."""
    text, worst = '', 0.0
    max_w = max((t.shape[1] for lst in bank.patches.values() for t in lst), default=0)
    for seg in segs:
        if _is_dot(seg, h):
            text += '.'
            continue
        if seg[1] - seg[0] > max_w + 1:            # two digits touching
            ch, d1, d2 = _split_pair(bank, seg[2])
        else:
            ch, d1, d2 = bank.classify(seg[2])
        if ch is None or d1 > _GLYPH_MAX_DIST or d2 - d1 < _GLYPH_MIN_MARGIN:
            return None, 9.0
        text += ch
        worst = max(worst, d1)
    return (text, worst) if re.fullmatch(pattern, text) else (None, 9.0)


def read_spectral_table(image_bytes, log=None):
    """
    Reads the WL / %R table in the left panel of a material screenshot.

    Returns ({wl: value}, [uncertain wl]) or (None, []) when the image has no such table.

    Rows are located from the pixels of the WL column. The WL column counts up in a fixed step
    (360, 370, ... 750), so once a few labels are known from OCR it gives labelled templates of
    every digit in the table's own font. Each %R cell is then read by template matching and
    cross-checked against several OCR passes; rows where the two disagree, or where either is
    unsure, are re-read cell by cell and reported as uncertain if still unresolved.
    """
    img = _decode(image_bytes)
    if img is None:
        return None, []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    panel = _remove_lines(gray[:, :int(gray.shape[1] * 0.10)])
    ph, pw = panel.shape

    # 1. OCR passes: votes per WL + where the two columns are.
    votes, ocr_y, wl_x, val_x = {}, {}, [], []
    for scale, mode in _SPEC_PASSES:
        for wl, (yc, val, wx0, wx1, vx0, vx1) in _spectral_ocr_rows(
                _ocr_words(panel, scale, mode, psm=6), pw * 0.5).items():
            ocr_y.setdefault(wl, []).append(yc)
            wl_x.append((wx0, wx1))
            v, strong = _spectral_value(val)
            if v is not None:
                votes.setdefault(wl, []).append((round(v, 2), strong))
                val_x.append((vx0, vx1))
    if len(ocr_y) < 3 or not val_x:
        return None, []
    wx0 = int(np.median([a for a, _ in wl_x])) - 3
    wx1 = int(np.median([b for _, b in wl_x])) + 3
    vx0 = max(wx1 + 2, int(np.median([a for a, _ in val_x])) - 6)
    vx1 = min(pw, int(max(b for _, b in val_x)) + 12)

    # 2. Text rows from the pixels of the WL column.
    strip = panel[:, max(0, wx0):wx1]
    bands = [(a, b) for a, b in _runs((strip < 150).any(axis=1)) if b - a >= 5]
    if len(bands) < 3:
        return None, []
    H = int(np.median([b - a for a, b in bands]))
    bands = [(a, a + H) for a, b in bands if abs((b - a) - H) <= 2]

    # 3. Label the bands: match OCR rows by y, then fit wl = w0 + step * band_index.
    centers = np.array([(a + b) / 2 for a, b in bands])
    matched = []
    for wl, ys in ocr_y.items():
        if len(ys) >= 2:
            i = int(np.argmin(np.abs(centers - np.median(ys))))
            if abs(centers[i] - np.median(ys)) < H:
                matched.append((i, wl))
    if len(matched) < 3:
        return None, []
    pairs = sorted(matched)
    steps = [(w2 - w1) / (i2 - i1) for (i1, w1), (i2, w2) in zip(pairs, pairs[1:]) if i2 != i1]
    step = int(round(float(np.median(steps)))) if steps else 10
    w0 = Counter(w - step * i for i, w in matched).most_common(1)[0][0]
    fitted = {i: w0 + step * i for i in range(len(bands))}

    # 4. Digit templates from the WL column (labels known from the fit, kept only where the OCR agreed).
    bank = _GlyphBank()
    agree = {i for i, w in matched if fitted[i] == w}
    for i in agree:
        a, b = bands[i]
        segs = _segments(panel[a:b], wx0, wx1)
        text = str(fitted[i])
        if len(segs) == len(text):
            for ch, (_, _, patch) in zip(text, segs):
                lst = bank.patches.setdefault(ch, [])
                if len(lst) < 8 and not any(p.shape == patch.shape and np.abs(p - patch).mean() < 0.01 for p in lst):
                    lst.append(patch)

    # Learn digits the bank still lacks from WL labels whose other digits match their templates
    # exactly (e.g. no 420/520/620/720 row was confirmed by OCR, so '2' is missing). Touching digit
    # pairs ("42") are split by peeling off the known digit's template width.
    def exact(ch, patch):
        c, d, _ = bank.classify(patch)
        return c == ch and d <= 0.02

    def trim(patch):
        cols = np.nonzero((patch > 0.45).any(axis=0))[0]
        return patch[:, cols[0]:cols[-1] + 1] if len(cols) else None

    for _ in range(3):
        for i, (a, b) in enumerate(bands):
            segs = _segments(panel[a:b], wx0, wx1)
            text = str(fitted[i])
            if not any(ch not in bank.patches for ch in text):
                continue
            if len(segs) == len(text):
                pieces = [(ch, sg[2]) for ch, sg in zip(text, segs)]
            elif len(segs) == len(text) - 1:
                widths = [sg[1] - sg[0] for sg in segs]
                j = int(np.argmax(widths))
                c1, c2 = text[j], text[j + 1]
                blob = segs[j][2]
                if c1 in bank.patches and c2 not in bank.patches:
                    w1 = bank.patches[c1][0].shape[1]
                    if not exact(c1, blob[:, :w1]):
                        continue
                    tail = trim(blob[:, w1:])
                    split = [(c1, blob[:, :w1]), (c2, tail)]
                elif c2 in bank.patches and c1 not in bank.patches:
                    w2 = bank.patches[c2][0].shape[1]
                    if not exact(c2, blob[:, -w2:]):
                        continue
                    split = [(c1, trim(blob[:, :-w2])), (c2, blob[:, -w2:])]
                else:
                    continue
                if any(p is None for _, p in split):
                    continue
                pieces = [(ch, sg[2]) for ch, sg in zip(text[:j], segs[:j])] + split + \
                         [(ch, sg[2]) for ch, sg in zip(text[j + 2:], segs[j + 1:])]
            else:
                continue
            known = [(ch, p) for ch, p in pieces if ch in bank.patches]
            if not known or not all(exact(ch, p) for ch, p in known):
                continue
            for ch, p in pieces:
                if ch not in bank.patches and 3 <= p.shape[1] <= 8:
                    bank.patches[ch] = [p]

    # Table rows: from the first to the last band whose WL label confirms the fit (read back by
    # the templates or agreed by OCR); every band in between is a row of the evenly spaced table.
    confirmed = set(agree)
    for i, (a, b) in enumerate(bands):
        t, _ = _glyph_read(bank, _segments(panel[a:b], wx0, wx1), H, r'\d{3}')
        if t is not None and int(t) == fitted[i]:
            confirmed.add(i)
    if not confirmed:
        return None, []
    table = [(fitted[i], *bands[i]) for i in range(min(confirmed), max(confirmed) + 1)]

    # Add value-column glyphs from cells every OCR pass read identically (the value column can sit at
    # a different sub-pixel offset from the WL column, so its digits render slightly differently).
    for wl, a, b in table:
        strong = [v for v, s in votes.get(wl, []) if s]
        if len(strong) >= 3 and len(set(strong)) == 1 and len(strong) == len(votes[wl]):
            text = f"{strong[0]:.2f}"
            segs = _segments(panel[a:b], vx0, vx1)
            if len(segs) != len(text) or any(_is_dot(sg, H) != (ch == '.') for ch, sg in zip(text, segs)):
                continue
            for ch, (_, _, patch) in zip(text, segs):
                if ch == '.':
                    continue
                lst = bank.patches.setdefault(ch, [])
                if len(lst) < 16 and not any(p.shape == patch.shape and np.abs(p - patch).mean() < 0.01 for p in lst):
                    lst.append(patch)

    def settled(cands, need=2):
        strong = [v for v, s in cands if s]
        if len(strong) < need:
            return None
        top, n = Counter(strong).most_common(1)[0]
        return top if n >= need and n >= 0.75 * len(strong) else None

    # 5. Read every %R cell with templates + OCR.
    values, uncertain = {}, []
    for wl, a, b in table:
        segs = _segments(panel[a:b], vx0, vx1)
        g, gdist = _glyph_read(bank, segs, H, r'\d{1,3}\.\d{2}')
        g = float(g) if g is not None else None
        cands = list(votes.get(wl, []))
        o = settled(cands)
        if g is not None and (o is None or o == g):
            values[wl] = g
            continue
        # disagreement or no template read: re-read this one cell
        if g is None and log is not None:
            log.append(f"{wl} nm: no template read")
        cell = panel[max(0, a - 3):min(ph, b + 3), vx0:vx1]
        for scale, mode in _SPEC_CELL_PASSES:
            cv, strong = _spectral_value(_ocr_text(cell, scale, mode, psm=7, whitelist='0123456789.'))
            if cv is not None:
                cands.append((round(cv, 2), strong))
        o = settled(cands, need=3)
        if g is not None and o is not None and o != g and log is not None:
            log.append(f"{wl} nm: templates read {g:.2f}, OCR read {o:.2f}")
        v = g if g is not None and (o is None or o == g) else o
        if v is None:
            pool = [c for c, s in cands if s] or [c for c, _ in cands]
            v = g if g is not None else (Counter(pool).most_common(1)[0][0] if pool else None)
            uncertain.append(wl)
        elif g is not None and o is not None and o != g:
            uncertain.append(wl)
        if v is not None:
            values[wl] = v
    return values, uncertain


def extract_data_from_image(image_bytes, start_wl, end_wl, interval, warnings=None):
    """Decodes a material screenshot and extracts the WL vs %R/%T table."""
    text = _left_panel_text(image_bytes)
    if not text or 'WL' not in text.upper() or '%' not in text:
        return pd.DataFrame(), False
    values, uncertain = read_spectral_table(image_bytes)
    if not values:
        return pd.DataFrame(), False

    expected_wls = list(range(int(start_wl), int(end_wl) + 1, int(interval)))
    missing = [k for k in expected_wls if k not in values and min(values) <= k <= max(values)]
    if warnings is not None:
        if missing:
            warnings.append(f"no %R value read at {', '.join(map(str, missing))} nm")
        if uncertain:
            warnings.append(f"check %R at {', '.join(map(str, uncertain))} nm (could not confirm the reading)")
    df = pd.DataFrame([{'WL (nm)': k, 'Value': values[k]} for k in expected_wls if k in values])
    return df, True


# ---------------------------------------------------------------------------
# Overview screenshots: table location
# ---------------------------------------------------------------------------

def _find_headers(gray):
    """Finds the 'Standard Name' and 'Trial Name' header words. Returns dict name -> (x, y, h)."""
    h, w = gray.shape
    x0, x1, y1 = int(0.10 * w), int(0.75 * w), int(0.90 * h)
    region = _lift(gray[:y1, x0:x1])
    words = _ocr_words(region, scale=2, psm=11, x_off=x0)
    found = {}
    for i, wd in enumerate(words):
        t = wd['text'].strip(':').lower()
        if t not in ('trial', 'standard'):
            continue
        # must be followed by 'Name' on the same visual line
        for wn in words:
            if wn is wd:
                continue
            if wn['text'].lower().startswith('nam') and abs(wn['yc'] - wd['yc']) < 6 and 0 < wn['x0'] - wd['x1'] < 20:
                found.setdefault(t, (wd['x0'], wd['y0'], wd['y1'] - wd['y0']))
                break
    return found


def _table_box(gray, hx, hy, hh):
    """Finds the bordered box around a table whose header word starts at (hx, hy)."""
    h, w = gray.shape
    dark = gray < 150
    yc = int(hy + hh / 2)
    xi = int(hx)
    # left border: first long vertical dark run left of the header word
    box_left = None
    for x in range(xi - 2, max(0, xi - 60), -1):
        col = dark[max(0, yc - 15):min(h, yc + 15), x]
        if col.mean() > 0.9:
            box_left = x
            break
    if box_left is None:
        box_left = max(0, xi - 8)
    # top border: first long horizontal dark run above the header word
    box_top = None
    for y in range(int(hy) - 1, max(0, int(hy) - 40), -1):
        seg = dark[y, xi:min(w, xi + 200)]
        if seg.mean() > 0.9:
            box_top = y
            break
    if box_top is None:
        box_top = max(0, int(hy) - 8)
    # horizontal extent of the top border
    row = dark[box_top]
    x_right = xi
    while x_right + 1 < w and (row[x_right + 1] or (x_right + 3 < w and row[x_right + 3])):
        x_right += 1
    box_right = max(x_right, min(w - 1, xi + 600))
    # bottom border: first row below the header that is dark across the box width
    box_bottom = h
    xa, xb = box_left + 3, box_right - 3
    for y in range(int(hy + hh) + 4, h):
        if dark[y, xa:xb].mean() > 0.85:
            box_bottom = y
            break
    return box_left, box_top, box_right, box_bottom


def _row_bands(clean, x_a, x_b, y_a, y_b):
    """Text row bands (absolute y) inside [y_a, y_b) using a dark-pixel projection."""
    sub = clean[y_a:y_b, x_a:x_b]
    proj = (sub < 170).sum(axis=1)
    bands = _runs(proj > 0, min_gap=2)
    return [(y_a + s, y_a + e) for s, e in bands]


def _column_clusters(clean, y0, y1, x_a, x_b, gap=10):
    """Horizontal word clusters (absolute x) of the header row."""
    sub = clean[y0:y1, x_a:x_b]
    proj = (sub < 170).sum(axis=0)
    return [(x_a + s, x_a + e) for s, e in _runs(proj > 0, min_gap=gap)]


@dataclass
class _Table:
    columns: list          # canonical column names (or raw header text when unknown)
    col_edges: list        # [(x_start, x_end)] per column
    header_text: list      # OCR'd header text per column
    rows: list             # [(y0, y1)] fully visible body rows
    cut_rows: int          # rows dropped because they were clipped
    indents: list          # x of first dark pixel in the name column, per row
    clean: np.ndarray      # line-free grayscale image
    body: tuple            # (x0, y0, x1, y1) OCR region


def _canonical_header(text, kind):
    t = text.upper().replace(' ', '').replace('—', '-')
    if kind == 'trial':
        if t.startswith('TRIAL') or 'NAME' in t:
            return 'Trial Name'
        for key, col in (('DL', 'DL*'), ('DA', 'Da*'), ('DB', 'Db*'), ('DC', 'DC*'),
                         ('DH', 'DH*'), ('DE', 'DE*')):
            if t.startswith(key):
                return col
        m = re.search(r'([234])\s*[\)\]\}]?$', t)
        if m and (t.startswith('M') or '(1' in t or '{1' in t):
            return f"MI-(1,{m.group(1)})"
        return None
    # LAB table
    if t.startswith('STANDARD') or 'NAME' in t:
        return 'Standard Name'
    if t.startswith(('DL', 'DA', 'DB', 'DE', 'DC', 'DH')) or 'MI' in t or 'N/A' in t \
            or (t.startswith('M') and re.search(r'[\(\{\[]1', t)):
        return 'INVALID'
    for key, col in (('L', 'L*'), ('A', 'a*'), ('B', 'b*'), ('C', 'C*'), ('H', 'h*')):
        if t.startswith(key):
            return col
    return None


_TRIAL_SEQ = ['Trial Name'] + DELTA_COLS + ['DE*'] + MI_COLS
_LAB_SEQ = ['Standard Name'] + LAB_COLUMNS


def _fill_header_gaps(columns, expected):
    """
    Fills header cells OCR could not read using the fixed iControl column order:
    positionally when the column count matches, else from recognised neighbours.
    """
    cols = list(columns)
    if 'INVALID' in cols:
        return cols
    known = [(i, c) for i, c in enumerate(cols) if c in expected]
    if len(cols) == len(expected) and all(expected[i] == c for i, c in known):
        return list(expected)
    for i, c in enumerate(cols):
        if c is not None or i == 0 or i + 1 >= len(cols):
            continue
        prev_c, next_c = cols[i - 1], cols[i + 1]
        if prev_c in expected and next_c in expected:
            k = expected.index(prev_c)
            if k + 2 < len(expected) and expected[k + 2] == next_c and expected[k + 1] not in cols:
                cols[i] = expected[k + 1]
    return cols


def _locate_table(gray, header, kind):
    hx, hy, hh = header
    box_left, box_top, box_right, box_bottom = _table_box(gray, hx, hy, hh)
    clean = _remove_lines(_lift(gray))
    x_a, x_b = box_left + 2, box_right - 2
    bands = _row_bands(clean, x_a, x_b, box_top + 2, box_bottom)
    if not bands:
        return None
    # header band = the band containing the header word
    hb_idx = None
    for i, (b0, b1) in enumerate(bands):
        if b0 - 3 <= hy + hh / 2 <= b1 + 3:
            hb_idx = i
            break
    if hb_idx is None:
        return None
    hb0, hb1 = bands[hb_idx]
    clusters = _column_clusters(clean, hb0, hb1, x_a, x_b)
    if not clusters:
        return None

    # OCR the header row once and map words onto the clusters
    hwords = _ocr_words(clean[max(0, hb0 - 3):hb1 + 3, x_a:x_b], scale=4, psm=7,
                        x_off=x_a, y_off=max(0, hb0 - 3))
    header_text = []
    for (c0, c1) in clusters:
        ws = [wd['text'] for wd in hwords if c0 - 4 <= wd['xc'] <= c1 + 4]
        header_text.append(' '.join(ws))
    columns = [_canonical_header(t, kind) for t in header_text]
    # the first cluster is always the name column
    columns[0] = 'Trial Name' if kind == 'trial' else 'Standard Name'
    columns = _fill_header_gaps(columns, _TRIAL_SEQ if kind == 'trial' else _LAB_SEQ)

    # column edges: each column starts a few pixels before its header text
    starts = [c0 - 7 for (c0, _) in clusters]
    col_edges = []
    for i in range(len(clusters)):
        end = starts[i + 1] if i + 1 < len(clusters) else min(box_right - 2, clusters[i][1] + 70)
        col_edges.append((max(x_a, starts[i]) if i else x_a, end))

    body_bands = bands[hb_idx + 1:]
    heights = [b1 - b0 for b0, b1 in body_bands]
    typical = float(np.median(heights)) if heights else 0.0
    if body_bands:
        typical = max(typical, float(hb1 - hb0) * 0.8)
    rows, cut = [], 0
    for (b0, b1) in body_bands:
        touches_bottom = b1 >= box_bottom - 1
        if touches_bottom:
            cut += 1          # a row clipped by the bottom edge of a scrolled view
            continue
        if (b1 - b0) < 0.7 * typical:
            if (b1 - b0) >= 0.4 * typical:
                cut += 1      # partially visible row
            continue          # thinner leftovers are rules/selection-box remnants, not text
        rows.append((b0, b1))

    name_x0, name_x1 = col_edges[0]
    indents = []
    for (b0, b1) in rows:
        seg = (clean[b0:b1, name_x0:name_x1] < 170).any(axis=0)
        xs = np.nonzero(seg)[0]
        indents.append(name_x0 + int(xs[0]) if len(xs) else None)

    body_x1 = col_edges[-1][1]
    body = (x_a, rows[0][0] - 3 if rows else hb1, body_x1, rows[-1][1] + 3 if rows else hb1)
    return _Table(columns, col_edges, header_text, rows, cut, indents, clean, body)


# ---------------------------------------------------------------------------
# Overview screenshots: cell reading
# ---------------------------------------------------------------------------

def _grid_from_words(table, words):
    """Assigns OCR words to (row, column) cells using row bands and column edges."""
    grid = [[[] for _ in table.columns] for _ in table.rows]
    for wd in words:
        r_idx = None
        best = 0.0
        for i, (b0, b1) in enumerate(table.rows):
            ov = min(b1, wd['y1']) - max(b0, wd['y0'])
            if ov > best:
                best, r_idx = ov, i
        if r_idx is None:
            continue
        c_idx = None
        for j, (e0, e1) in enumerate(table.col_edges):
            if e0 <= wd['xc'] < e1:
                c_idx = j
                break
        if c_idx is None:
            continue
        grid[r_idx][c_idx].append(wd)
    return [[' '.join(w['text'] for w in sorted(cell, key=lambda w: w['x0'])) for cell in row] for row in grid]


def _ocr_grid(table, scale, mode):
    x0, y0, x1, y1 = table.body
    crop = table.clean[max(0, y0):y1, x0:x1]
    words = _ocr_words(crop, scale=scale, mode=mode, psm=6, x_off=x0, y_off=max(0, y0))
    return _grid_from_words(table, words)


def _ocr_cell(table, r, c, scale, mode, whitelist):
    b0, b1 = table.rows[r]
    e0, e1 = table.col_edges[c]
    crop = table.clean[max(0, b0 - 3):b1 + 3, e0:e1]
    return _ocr_text(crop, scale=scale, mode=mode, psm=7, whitelist=whitelist)


_DASHES = str.maketrans({'—': '-', '–': '-', '~': '-', '−': '-', ',': '.', '_': '-'})
_DIGIT_FIXES = str.maketrans({'O': '0', 'o': '0', 'Q': '0', 'D': '0', 'l': '1', 'I': '1', '|': '1',
                              'S': '5', 's': '5', 'Z': '2', 'z': '2', 'A': '4', 'B': '8', 'g': '9',
                              '&': '8', '$': '5'})


def _parse_number(text, decimals=2, max_int_digits=3):
    """Parses a plain float with exactly `decimals` decimals ('-0.19', '107.85'). None if unsure."""
    if not text:
        return None
    s = text.translate(_DASHES).replace(' ', '')
    if 'N/A' in s.upper():
        return None
    m = re.fullmatch(r'(-?)([0-9OoQDlI|SsZzAB&$]{1,%d})\.([0-9OoQDlI|SsZzAB&$]{%d})' % (max_int_digits, decimals), s)
    if not m:
        return None
    sign, ip, fp = m.groups()
    try:
        v = float(f"{ip.translate(_DIGIT_FIXES)}.{fp.translate(_DIGIT_FIXES)}")
    except ValueError:
        return None
    return -v if sign else v


def _parse_delta(text):
    """
    Parses a delta cell: '0.10 L' -> (0.10, 'L'), '0.01' -> (0.01, None), '0.956' -> (0.95, 'G').
    The second element is the (normalised) direction letter, '?' for an unrecognised
    trailing glyph, or None when the cell has no letter. Returns None if unparseable.
    """
    if not text:
        return None
    s = text.translate(_DASHES).replace(' ', '')
    m = re.fullmatch(r'(-?)([0-9OoQlI|]{1,3})\.([0-9OoQ]{2})(\S{0,2})', s)
    if not m:
        return None
    sign, ip, fp, tail = m.groups()
    try:
        v = float(f"{ip.translate(_DIGIT_FIXES)}.{fp.translate(_DIGIT_FIXES)}")
    except ValueError:
        return None
    if sign:
        v = -v
    letter = (_LETTER_FIXES.get(tail[0], '?') if tail else None)
    return v, letter


def _apply_letter_sign(col, value, letter):
    """Uses an unambiguous direction letter to fix a lost/extra minus sign."""
    if col in _SIGN_LETTERS and letter and abs(value) >= 0.015:
        pos, neg = _SIGN_LETTERS[col]
        if letter == pos and value < 0:
            return -value
        if letter == neg and value > 0:
            return -value
    return value


def _check_trial_row(vals, check_de):
    """Arithmetic self-checks of one DeltaE row: DC²+DH² = Da²+Db² and DE² = DL²+Da²+Db²."""
    dl, da, db, dc, dh, de = vals
    ok = abs(math.hypot(dc, dh) - math.hypot(da, db)) <= _CHECK_TOL
    if check_de:
        ok = ok and abs(math.sqrt(dl * dl + da * da + db * db) - de) <= _CHECK_TOL
    return ok


def _check_lab_row(vals):
    """C* = sqrt(a*²+b*²), h* = atan2(b*, a*), plausible ranges."""
    L, a, b, C, h = vals
    if not (0 <= L <= 100.5) or C < 0 or not (0 <= h <= 360):
        return False
    if abs(math.hypot(a, b) - C) > _CHECK_TOL:
        return False
    if C >= 0.05:
        hh = math.degrees(math.atan2(b, a)) % 360
        diff = abs((hh - h + 180) % 360 - 180)
        if diff > math.degrees(0.0075 / C) + 0.02:
            return False
    return True


def _sqrt_or_none(x):
    return math.sqrt(x) if x >= 0 else None


def _trial_estimates(k, v, check_de):
    """Values of cell k implied by the other cells of a DeltaE row (magnitudes)."""
    dl, da, db, dc, dh, de = v
    s = _sqrt_or_none
    est = []
    if k == 0 and check_de:
        est = [s(de * de - da * da - db * db)]
    elif k == 1:
        est = [s(dc * dc + dh * dh - db * db)] + ([s(de * de - dl * dl - db * db)] if check_de else [])
    elif k == 2:
        est = [s(dc * dc + dh * dh - da * da)] + ([s(de * de - dl * dl - da * da)] if check_de else [])
    elif k == 3:
        est = [s(da * da + db * db - dh * dh)]
    elif k == 4:
        est = [s(da * da + db * db - dc * dc)]
    elif k == 5 and check_de:
        est = [math.sqrt(dl * dl + da * da + db * db)]
    return [e for e in est if e is not None]


def _lab_estimates(k, v):
    """Values of LAB cell k implied by the other cells (signed)."""
    L, a, b, C, h = v
    hr = math.radians(h)
    if k == 1:
        return [C * math.cos(hr)]
    if k == 2:
        return [C * math.sin(hr)]
    if k == 3:
        return [math.hypot(a, b)]
    if k == 4:
        return [math.degrees(math.atan2(b, a)) % 360]
    return []  # L* is not constrained


def _lcs(a, b):
    """Length of the longest common subsequence of two short strings."""
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def _numeric_skeleton(raw):
    s = raw.translate(_DASHES).replace(' ', '')
    s = re.sub(r'[A-Za-z?¥|]+$', '', s) if re.search(r'\d', s) else s
    return s.translate(_DIGIT_FIXES)


def _vote(cands):
    """Most common candidate (ties -> first seen)."""
    c = Counter(x for x in cands if x is not None)
    if not c:
        return None
    best = max(c.values())
    for x in cands:
        if x is not None and c[x] == best:
            return x


class _Cell:
    """Collects OCR readings of one table cell across preprocessing variants."""

    def __init__(self, kind, col=None):
        self.kind = kind      # 'delta' or 'num'
        self.col = col
        self.raws = []

    def add(self, raw):
        self.raws.append(raw or '')

    def parsed(self):
        out = []
        for raw in self.raws:
            if self.kind == 'delta':
                p = _parse_delta(raw)
                if p is None:
                    out.append(None)
                else:
                    out.append((_apply_letter_sign(self.col, p[0], p[1]), p[1]))
            else:
                v = _parse_number(raw)
                out.append(None if v is None else (v, None))
        return out

    def values(self):
        return [p[0] if p else None for p in self.parsed()]

    def agreed(self):
        vals = self.values()
        return None not in vals and len(set(vals)) == 1

    def letter_info(self, value=None):
        """(letter_present_votes, letter_absent_votes, valid_letter_votes) over all readings."""
        present = absent = 0
        letters = []
        for p in self.parsed():
            if p is None:
                continue
            if p[1]:
                present += 1
                if self.col in _VALID_LETTERS and p[1] in _VALID_LETTERS[self.col]:
                    letters.append(p[1])
            else:
                absent += 1
        return present, absent, letters

    def similarity(self, value):
        target = f"{value:.2f}"
        best = 0.0
        for raw in self.raws:
            sk = _numeric_skeleton(raw)
            if not sk:
                continue
            best = max(best, _lcs(target, sk) / max(len(target), len(sk)))
        return best


def _solve_row(cells, check):
    """
    Picks the most-voted combination of candidate values that passes `check`.
    Returns (values, ok).
    """
    options, counters = [], []
    for cell in cells:
        cnt = Counter(v for v in cell.values() if v is not None)
        counters.append(cnt)
        options.append([v for v, _ in cnt.most_common(4)] or [None])
    best, best_score = None, -1
    n = 1
    for o in options:
        n *= len(o)
    if n <= 5000:
        for combo in product(*options):
            if any(v is None for v in combo):
                continue
            if check(combo):
                score = sum(cnt[v] for cnt, v in zip(counters, combo))
                if score > best_score:
                    best, best_score = combo, score
    if best is not None:
        return list(best), True
    return [o[0] for o in options], False


def _repair_row(cells, vals, check, estimates, sign_hint):
    """
    When exactly one cell is misread, recompute it from the row's arithmetic
    constraints and keep the candidate that best matches what OCR saw.
    Returns (values, repaired_index) or (vals, None).
    """
    if sum(v is None for v in vals) > 1:
        return vals, None
    results = []
    for k in range(len(cells)):
        others = list(vals)
        if any(others[i] is None for i in range(len(others)) if i != k):
            continue
        others[k] = 0.0
        ests = estimates(k, others)
        cands = set()
        for e in ests:
            for d in range(-3, 4):
                x = round(round(e, 2) + d * 0.01, 2)
                for sx in ({x, -x} if sign_hint(k) is None else {abs(x) * sign_hint(k)}):
                    cands.add(round(sx, 2))
        for x in sorted(cands):
            trial = list(vals)
            trial[k] = x
            if not check(trial):
                continue
            sim = cells[k].similarity(x)
            results.append((sim, k, x))
    if not results:
        return vals, None
    results.sort(reverse=True)
    best_sim = results[0][0]
    top = [r for r in results if abs(r[0] - best_sim) < 1e-9]
    if best_sim < 0.6 or len({(k, x) for _, k, x in top}) != 1:
        return vals, None
    _, k, x = results[0]
    out = list(vals)
    out[k] = x
    return out, k


_GRID_VARIANTS = [(4, 'gray'), (3, 'gray'), (4, 'otsu'), (5, 'gray')]
_CELL_VARIANTS = [(4, 'gray', True), (3, 'gray', True), (5, 'gray', True), (4, 'gray', False), (6, 'gray', True)]
_NUM_WHITELIST = '0123456789.-'
_DELTA_WHITELIST = '0123456789.-LDRGBY '


class _GridCache:
    """Lazily OCRs the table body with several preprocessing variants."""

    def __init__(self, table):
        self.table = table
        self.grids = []

    def ensure(self, n):
        while len(self.grids) < min(n, len(_GRID_VARIANTS)):
            scale, mode = _GRID_VARIANTS[len(self.grids)]
            self.grids.append(_ocr_grid(self.table, scale, mode))
        return self.grids[:n]


def _insensitive(vals, k, check):
    """True when the row check would also pass with a clearly different value in cell k."""
    for d in (-0.05, 0.05, -0.5, 0.5):
        alt = list(vals)
        alt[k] = round(vals[k] + d, 2)
        try:
            if check(alt):
                return True
        except (ValueError, ZeroDivisionError):
            continue
    return False


def _read_numeric_row(table, cache, r, col_idx, kinds, check, estimates, stats):
    """
    Like `_read_numeric_row_core`, plus: cells the arithmetic check cannot pin down
    (L*, or a small DH* next to a large DC*) need a clear OCR majority, otherwise they
    are returned in `uncertain` for the glyph reader / a warning.
    Returns (cells, values, ok, uncertain_indices).
    """
    cells, vals, ok = _read_numeric_row_core(table, cache, r, col_idx, kinds, check, estimates, stats)
    if any(v is None for v in vals):
        return cells, vals, ok, set()
    weak = [k for k in range(len(cells)) if _insensitive(vals, k, check)]
    if not weak:
        return cells, vals, ok, set()

    def unclear(k):
        vs = [v for v in cells[k].values() if v is not None]
        return not vs or Counter(vs)[vals[k]] * 3 < len(vs) * 2

    if len(cells[0].raws) < len(_GRID_VARIANTS):
        have = len(cells[0].raws)
        cache.ensure(len(_GRID_VARIANTS))
        for k in weak:
            for g in cache.grids[have:]:
                cells[k].add(g[r][col_idx[k]])
    for k in weak:
        if unclear(k):
            cell = cells[k]
            wl = _DELTA_WHITELIST if cell.kind == 'delta' else _NUM_WHITELIST
            for scale, mode, use_wl in _CELL_VARIANTS:
                cell.add(_ocr_cell(table, r, col_idx[k], scale, mode, wl if use_wl else None))
            # re-pick the best supported value that still passes the row check
            for v, _ in Counter(x for x in cell.values() if x is not None).most_common():
                alt = list(vals)
                alt[k] = v
                if check(alt):
                    vals = alt
                    break
    return cells, vals, ok, {k for k in weak if unclear(k)}


def _read_numeric_row_core(table, cache, r, col_idx, kinds, check, estimates, stats):
    """
    Reads the numeric cells of row r with escalating effort:
    2 full-table OCR passes -> 4 passes -> per-cell OCR -> single-cell arithmetic repair.
    Returns (cells, values, ok).
    """
    cells = [_Cell(kind, col) for kind, col in kinds]

    def add_grids(grids):
        for cell, j in zip(cells, col_idx):
            for g in grids:
                cell.add(g[r][j])

    add_grids(cache.ensure(2))
    vals, ok = _solve_row(cells, check)
    if ok and all(c.agreed() for c in cells):
        return cells, vals, True

    cache.ensure(len(_GRID_VARIANTS))
    add_grids(cache.grids[2:])
    vals, ok = _solve_row(cells, check)
    if ok:
        return cells, vals, True

    for cell, j in zip(cells, col_idx):
        wl = _DELTA_WHITELIST if cell.kind == 'delta' else _NUM_WHITELIST
        for scale, mode, use_wl in _CELL_VARIANTS:
            cell.add(_ocr_cell(table, r, j, scale, mode, wl if use_wl else None))
    vals, ok = _solve_row(cells, check)
    if ok:
        return cells, vals, True

    def sign_hint(k):
        cell = cells[k]
        if cell.kind != 'delta':
            return None
        if cell.col in _SIGN_LETTERS:
            pos, neg = _SIGN_LETTERS[cell.col]
            lets = [p[1] for p in cell.parsed() if p and p[1] in (pos, neg)]
            if lets:
                return 1 if _vote(lets) == pos else -1
        signs = [1 if raw.translate(_DASHES).strip().startswith('-') else 0 for raw in cell.raws if raw.strip()]
        if signs:
            return -1 if sum(signs) * 2 > len(signs) else 1
        return None

    fixed, k = _repair_row(cells, vals, check, estimates, sign_hint)
    if k is not None:
        stats['repaired'] = stats.get('repaired', 0) + 1
        return cells, fixed, True
    return cells, vals, False


def _format_delta(cell, value, warnings, where):
    """Formats a delta value as '0.10 L' / '-0.89 G' or a plain float when the cell shows no letter."""
    v = 0.0 if value == 0 else value
    present, absent, letters = cell.letter_info(v)
    col = cell.col
    if col in _SIGN_LETTERS:
        has_letter = present > absent or (present == 0 and absent == 0) or abs(v) >= 0.10
        if abs(v) < 0.005:
            has_letter = False
        if not has_letter:
            return v
        pos, neg = _SIGN_LETTERS[col]
        return f"{v:.2f} {pos if v > 0 else neg}"
    # DH*: the letter depends on the hue direction and must be read from the image
    if present <= absent and not letters:
        return v
    if letters:
        return f"{v:.2f} {_vote(letters)}"
    warnings.append(f"{where}: {col} direction letter unreadable")
    return v


def _normalize_sub_label(text):
    u = text.upper().replace(' ', '')
    if 'TL84' in u or 'TL8' in u or '84' in u:
        return 'TL84-10'
    if 'F02' in u or 'CWF' in u or 'FO2' in u or 'FQ2' in u or 'F0' in u:
        return 'F02-10 (CWF)'
    if 'LED' in u or 'B2' in u or 'EDB' in u:
        return 'LEDB2-10'
    return None


def _row_levels(indents):
    """Classifies rows as top-level (False) or indented sub-rows (True)."""
    xs = [x for x in indents if x is not None]
    if not xs:
        return [False] * len(indents)
    base = min(xs)
    return [(x is not None and x > base + 7) for x in indents]


def _clean_name(text):
    s = text.strip().strip('|').strip()
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'S\$', 'S', s).replace('$', 'S')
    return s


def _fix_digit_tokens(name):
    """'Coloro 0S6-S6-16' -> 'Coloro 056-56-16': letter/digit confusions inside numeric codes."""
    def fix(m):
        tok = m.group(0)
        if re.search(r'\d', tok) and re.fullmatch(r'[0-9SOIl|-]+', tok) and '-' in tok:
            return tok.translate(str.maketrans({'S': '5', 'O': '0', 'I': '1', 'l': '1', '|': '1'}))
        return tok
    return re.sub(r'[0-9SOIl|-]{3,}', fix, name)


def _fold_name(name):
    return re.sub(r'[^A-Z0-9]', '', name.upper().replace('I', 'L').replace('O', '0'))


def _read_name(grids, r, prefer_prefix=None):
    names = [_clean_name(g[r][0]) for g in grids if g[r][0].strip()]
    if not names:
        return ''
    if prefer_prefix:
        good = [n for n in names if n.lower().startswith(prefer_prefix.lower())]
        if good:
            names = good
    return _vote(names)


def _read_lab(gray, header, stats):
    """
    Reads the LAB ('Standard Name | L* | a* | b* | C* | h*') table.
    Returns (lab, issue). lab['rows'] holds 4 lists [L, a, b, C, h].
    """
    table = _locate_table(gray, header, 'lab')
    if table is None or not table.rows:
        return None, 'LAB table not found'
    cols = table.columns
    if 'INVALID' in cols:
        return None, ("the middle table shows DL*/Da/Db/DE*/MI columns instead of L*/a*/b*/C*/h* "
                      "(no LAB values on this page)")
    if not all(c in cols for c in LAB_COLUMNS):
        return None, f"LAB table headers not recognised ({' | '.join(t for t in table.header_text if t)})"

    cache = _GridCache(table)
    cache.ensure(2)
    levels = _row_levels(table.indents)
    if not levels or levels[0]:
        return None, 'LAB table layout not recognised'
    if len(table.rows) < 4:
        return None, f'LAB table has only {len(table.rows)} visible rows'

    col_idx = [cols.index(c) for c in LAB_COLUMNS]
    kinds = [('num', c) for c in LAB_COLUMNS]
    rows, row_ok, lab_unsure = [], [], []
    for r in range(4):
        if r == 0 and all(_parse_number(cache.grids[0][0][j]) is None for j in col_idx):
            return None, 'LAB values are not numeric'
        cells, vals, ok, unsure = _read_numeric_row(table, cache, r, col_idx, kinds, _check_lab_row,
                                                    _lab_estimates, stats)
        if any(v is None for v in vals):
            return None, f'LAB row {r + 1} could not be read'
        row_ok.append(ok)
        lab_unsure.append(unsure)
        rows.append([0.0 if v == 0 else v for v in vals])

    standard_name = _fix_digit_tokens(_read_name(cache.grids, 0) or '')
    if not re.search(r'[A-Za-z0-9]{3}', standard_name or ''):
        standard_name = ''
    lab = {'standard_name': standard_name, 'rows': rows, 'verified': all(row_ok),
           '_ctx': {'table': table, 'col_idx': col_idx, 'row_ok': row_ok, 'unsure': lab_unsure}}
    return lab, None


def _read_trials(gray, header, color_name, stats):
    """
    Reads the 'Trial Name' DeltaE table.
    Returns (trials, info, ctx). Row dicts hold raw numbers in '_vals' until
    `_finalize_trials` formats them.
    """
    table = _locate_table(gray, header, 'trial')
    info = {'cut_rows': 0, 'warnings': []}
    if table is None or not table.rows:
        info['warnings'].append('Trial Name table not found')
        return [], info, None
    info['cut_rows'] = table.cut_rows
    cols = table.columns
    missing = [c for c in DELTA_COLS + ['DE*'] if c not in cols]
    if missing:
        info['warnings'].append(f"Trial table headers not recognised: missing {', '.join(missing)}")
        return [], info, None

    cache = _GridCache(table)
    grids = cache.ensure(2)
    levels = _row_levels(table.indents)
    d_idx = [cols.index(c) for c in DELTA_COLS + ['DE*']]
    mi_idx = [cols.index(c) if c in cols else None for c in MI_COLS]
    kinds = [('delta', c) for c in DELTA_COLS] + [('num', 'DE*')]
    for col, j in zip(MI_COLS, mi_idx):
        if j is None:
            info['warnings'].append(f"{col} column not found in the Trial Name table; it is left blank")

    # Is DE* plain CIELAB DE76? (true for the default iControl setup; if the job uses
    # CMC / DE2000 only the DC/DH check is applied)
    de_hits = de_total = 0
    for r in range(len(table.rows)):
        vals = []
        for k, j in enumerate(d_idx):
            p = _parse_delta(grids[0][r][j]) if k < 5 else (_parse_number(grids[0][r][j]), None)
            vals.append(p[0] if p else None)
        if None not in vals:
            de_total += 1
            dl, da, db, _, _, de = vals
            if abs(math.sqrt(dl * dl + da * da + db * db) - de) <= _CHECK_TOL:
                de_hits += 1
    check_de = de_total == 0 or de_hits >= 0.5 * de_total

    def check(combo):
        return _check_trial_row(combo, check_de)

    def estimates(k, v):
        return _trial_estimates(k, v, check_de)

    def read_row(r):
        cells, vals, ok, unsure = _read_numeric_row(table, cache, r, d_idx, kinds, check, estimates, stats)
        dh = cells[4]
        present, absent, letters = dh.letter_info()
        if vals[4] is not None and present > absent and not letters:
            # a DH* letter is visible but unreadable: try harder on this one cell
            for scale, mode, use_wl in _CELL_VARIANTS:
                dh.add(_ocr_cell(table, r, d_idx[4], scale, mode, _DELTA_WHITELIST if use_wl else None))
        return {'_r': r, '_vals': list(vals), '_cells': cells, '_ok': ok, '_unsure': set(unsure)}

    def read_mi(r):
        out = {}
        for col, j in zip(MI_COLS, mi_idx):
            if j is None:
                out[col] = None
                continue
            cell = _Cell('num', col)
            for g in cache.ensure(len(_GRID_VARIANTS)):
                cell.add(g[r][j])
            if not cell.agreed():
                for scale, mode, use_wl in _CELL_VARIANTS:
                    cell.add(_ocr_cell(table, r, j, scale, mode, _NUM_WHITELIST if use_wl else None))
            vals = cell.values()
            out[col] = _vote(vals)
            c = Counter(v for v in vals if v is not None)
            out['_mi_sure_' + col] = out[col] is not None and len(c) == 1
        return out

    trials = []
    current = None
    for r in range(len(table.rows)):
        if not levels[r]:
            name = _read_name(cache.grids, r, prefer_prefix=color_name)
            if not name:
                current = None
                continue
            row = read_row(r)
            row.update(read_mi(r))
            current = {'name': name, 'rows': OrderedDict()}
            current['rows']['D65'] = row
            trials.append(current)
        else:
            if current is None:
                continue  # sub-rows of a trial whose D65 row is scrolled out of view
            label = None
            for g in cache.grids:
                label = _normalize_sub_label(g[r][0])
                if label:
                    break
            if label is None or label in current['rows']:
                # fall back on the fixed order D65 -> TL84 -> CWF -> LEDB2
                pos = len(current['rows'])
                label = ILLUMINANTS[pos] if pos < len(ILLUMINANTS) else None
            if label is None:
                continue
            current['rows'][label] = read_row(r)

    ctx = {'table': table, 'd_idx': d_idx, 'mi_idx': mi_idx, 'check': check}
    return trials, info, ctx


# ---------------------------------------------------------------------------
# Glyph templates: a second, independent reader for numbers
# ---------------------------------------------------------------------------
# iControl renders every digit with the same pixel-exact bitmap, so digits that
# were read by tesseract *and* passed the arithmetic checks are used as templates
# to re-read cells. This catches errors the checks cannot see (MI values, L*,
# signs of DH*) - e.g. tesseract reading '4.88' as '4.38'.

_GLYPH_MAX_DIST = 0.08
_GLYPH_MIN_MARGIN = 0.03


def _cell_glyph_patches(table, r, j):
    """Normalised darkness patches of the glyphs in a cell (left to right)."""
    b0, b1 = table.rows[r]
    e0, e1 = table.col_edges[j]
    cell = table.clean[max(0, b0 - 2):b1 + 2, e0:e1].astype(np.float32)
    d = 255.0 - cell
    m = float(d.max()) if d.size else 0.0
    if m < 60:
        return None
    d /= m
    ink = d > 0.6
    rows = np.nonzero(ink.any(axis=1))[0]
    if len(rows) == 0:
        return None
    top, bot = rows[0], rows[-1]
    runs = _runs(ink[top:bot + 1].any(axis=0))
    return [(s, e, d[top:bot + 1, s:e]) for s, e in runs]


class _GlyphBank:
    def __init__(self):
        self.patches = {}   # char -> list of arrays

    def __len__(self):
        return sum(len(v) for v in self.patches.values())

    def add_cell(self, table, r, j, value):
        if value is None or value == 0:
            return
        text = f"{value:.2f}"
        segs = _cell_glyph_patches(table, r, j)
        if not segs or len(segs) < len(text):
            return
        segs = segs[:len(text)]
        # sanity: '.' is a 1-2 px glyph, everything else is >= 3 px wide
        for ch, (s, e, _) in zip(text, segs):
            w = e - s
            if (ch == '.') != (w <= 2):
                return
        # the glyph after the number (if any) must be separated by a real gap
        all_segs = _cell_glyph_patches(table, r, j)
        if len(all_segs) > len(text) and all_segs[len(text)][0] - segs[-1][1] < 2:
            return
        for ch, (_, _, patch) in zip(text, segs):
            lst = self.patches.setdefault(ch, [])
            if len(lst) < 12 and not any(p.shape == patch.shape and np.abs(p - patch).mean() < 0.01 for p in lst):
                lst.append(patch)

    def classify(self, patch):
        h, w = patch.shape
        best = {}
        for ch, lst in self.patches.items():
            for t in lst:
                th, tw = t.shape
                if th != h or abs(tw - w) > 1:
                    continue
                W = max(w, tw)
                for oa in range(W - w + 1):
                    for ob in range(W - tw + 1):
                        A = np.zeros((h, W), np.float32)
                        B = np.zeros((h, W), np.float32)
                        A[:, oa:oa + w] = patch
                        B[:, ob:ob + tw] = t
                        dist = float(np.abs(A - B).mean())
                        if dist < best.get(ch, 9.0):
                            best[ch] = dist
        if not best:
            return None, 9.0, 9.0
        ranked = sorted(best.items(), key=lambda kv: kv[1])
        second = ranked[1][1] if len(ranked) > 1 else 9.0
        return ranked[0][0], ranked[0][1], second

    def read(self, table, r, j):
        """Reads the number at the start of a cell. Returns a float or None when unsure."""
        segs = _cell_glyph_patches(table, r, j)
        if not segs:
            return None
        text = ''
        after_dot = None
        for (_, _, patch) in segs:
            ch, d1, d2 = self.classify(patch)
            if ch is None or d1 > _GLYPH_MAX_DIST or d2 - d1 < _GLYPH_MIN_MARGIN:
                return None
            text += ch
            if ch == '.':
                if after_dot is not None:
                    return None
                after_dot = 0
            elif after_dot is not None:
                after_dot += 1
                if after_dot == 2:
                    break
        if not re.fullmatch(r'-?\d{1,3}\.\d\d', text):
            return None
        return float(text)


def _glyph_pass(trials, tctx, lab, stats, warnings):
    """Builds glyph templates from verified cells and re-reads every number with them."""
    bank = _GlyphBank()
    if tctx:
        table, d_idx = tctx['table'], tctx['d_idx']
        for t in trials:
            for row in t['rows'].values():
                if row['_ok']:
                    for k, j in enumerate(d_idx):
                        if k not in row['_unsure']:
                            bank.add_cell(table, row['_r'], j, row['_vals'][k])
    if lab and '_ctx' in lab:
        lctx = lab['_ctx']
        for r, ok in enumerate(lctx['row_ok']):
            if ok:
                for k in range(1, 5):  # a*, b*, C*, h* are verified; L* is not
                    if k not in lctx['unsure'][r]:
                        bank.add_cell(lctx['table'], r, lctx['col_idx'][k], lab['rows'][r][k])
    stats['glyph_templates'] = len(bank)
    if not len(bank):
        return

    if tctx:
        table, d_idx, mi_idx, check = tctx['table'], tctx['d_idx'], tctx['mi_idx'], tctx['check']
        for t in trials:
            for lbl, row in t['rows'].items():
                r = row['_r']
                vals = row['_vals']
                g = [bank.read(table, r, j) for j in d_idx]
                merged = [gv if gv is not None else v for gv, v in zip(g, vals)]
                changed = [k for k in range(6) if g[k] is not None and vals[k] is not None and g[k] != vals[k]]
                if None not in merged and (changed or not row['_ok']) and check(merged):
                    if changed:
                        stats['glyph_fixes'] = stats.get('glyph_fixes', 0) + len(changed)
                        stats.setdefault('glyph_log', []).extend(
                            f"{t['name']}/{lbl} {DELTAE_COLUMNS[2 + k]}: {vals[k]} -> {g[k]}" for k in changed)
                    if not row['_ok']:
                        stats['glyph_verified_rows'] = stats.get('glyph_verified_rows', 0) + 1
                    row['_vals'] = merged
                    row['_ok'] = True
                elif changed:
                    warnings.append(f"{t['name']} / {lbl}: glyph reader disagrees with OCR "
                                    f"({', '.join(f'{DELTAE_COLUMNS[2 + k]} {vals[k]} vs {g[k]}' for k in changed)})")
                for k in list(row['_unsure']):
                    if g[k] is not None and row['_vals'][k] == g[k]:
                        row['_unsure'].discard(k)   # confirmed by the glyph reader
                if lbl == 'D65':
                    for col, j in zip(MI_COLS, mi_idx):
                        if j is None:
                            continue
                        gv = bank.read(table, r, j)
                        if gv is not None:
                            if gv != row.get(col):
                                stats['glyph_fixes'] = stats.get('glyph_fixes', 0) + 1
                                stats.setdefault('glyph_log', []).append(f"{t['name']} {col}: {row.get(col)} -> {gv}")
                            row[col] = gv
                            row['_mi_sure_' + col] = True
    if lab and '_ctx' in lab:
        lctx = lab['_ctx']
        for r in range(4):
            vals = lab['rows'][r]
            g = [bank.read(lctx['table'], r, j) for j in lctx['col_idx']]
            merged = [gv if gv is not None else v for gv, v in zip(g, vals)]
            changed = [k for k in range(5) if g[k] is not None and g[k] != vals[k]]
            if changed and _check_lab_row(merged):
                stats['glyph_fixes'] = stats.get('glyph_fixes', 0) + len(changed)
                stats.setdefault('glyph_log', []).extend(
                    f"LAB {LAB_ROW_LABELS[r]} {LAB_COLUMNS[k]}: {vals[k]} -> {g[k]}" for k in changed)
                lab['rows'][r] = merged
                lctx['row_ok'][r] = True
            elif changed:
                warnings.append(f"LAB row {LAB_ROW_LABELS[r]}: glyph reader disagrees with OCR")
            if g[0] is None:
                lctx.setdefault('l_unsure', []).append(r)
            for k in sorted(lctx['unsure'][r]):
                if k > 0 and not (g[k] is not None and lab['rows'][r][k] == g[k]):
                    warnings.append(f"LAB {LAB_ROW_LABELS[r]} {LAB_COLUMNS[k]} = {lab['rows'][r][k]} "
                                    f"could not be cross-checked; please verify")
        lab['verified'] = all(lctx['row_ok'])


def _finalize_trials(trials, warnings):
    """Formats the numbers of each row and drops the helper fields."""
    for t in trials:
        ok_all = True
        for lbl, row in list(t['rows'].items()):
            vals, cells = row['_vals'], row['_cells']
            out = {}
            for k, col in enumerate(DELTA_COLS):
                out[col] = None if vals[k] is None else _format_delta(cells[k], vals[k], warnings,
                                                                      f"{t['name']} / {lbl}")
            out['DE*'] = vals[5]
            for k in sorted(row.get('_unsure', ())):
                warnings.append(f"{t['name']} / {lbl}: {DELTAE_COLUMNS[2 + k]} = {vals[k]} could not be "
                                f"cross-checked; please verify")
            for col in MI_COLS:
                if col in row:
                    out[col] = row[col]
                    if lbl == 'D65' and row[col] is not None and not row.get('_mi_sure_' + col, True):
                        warnings.append(f"{t['name']}: {col} = {row[col]} is uncertain; please verify")
            ok_all &= row['_ok']
            t['rows'][lbl] = out
        t['verified'] = ok_all
        t['complete'] = all(lbl in t['rows'] for lbl in ILLUMINANTS) and all(
            t['rows'][lbl].get(c) is not None for lbl in ILLUMINANTS for c in DELTA_COLS + ['DE*'])


@dataclass
class OverviewPage:
    lab: dict | None = None
    lab_issue: str | None = None
    trials: list = field(default_factory=list)
    cut_rows: int = 0
    warnings: list = field(default_factory=list)
    found: bool = False
    stats: dict = field(default_factory=dict)


def find_overview_headers(image_bytes):
    img = _decode(image_bytes)
    if img is None:
        return {}
    return _find_headers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def is_valid_overview_image(image_bytes):
    """Screens an Overview screenshot during upload by locating the Trial Name table."""
    return 'trial' in find_overview_headers(image_bytes)


def extract_overview(image_bytes, color_name=None):
    """Extracts the LAB table and DeltaE trials from one Overview screenshot."""
    page = OverviewPage()
    stats = page.stats
    img = _decode(image_bytes)
    if img is None:
        page.warnings.append('image could not be decoded')
        return page
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    headers = _find_headers(gray)
    if 'standard' in headers:
        try:
            page.lab, page.lab_issue = _read_lab(gray, headers['standard'], stats)
        except Exception as e:  # never let a LAB problem kill the DeltaE table
            page.lab, page.lab_issue = None, f'LAB read failed: {e}'
    else:
        page.lab_issue = 'Standard Name table not found'
    tctx = None
    if 'trial' in headers:
        page.found = True
        page.trials, info, tctx = _read_trials(gray, headers['trial'], color_name, stats)
        page.cut_rows = info['cut_rows']
        page.warnings.extend(info['warnings'])
    else:
        page.warnings.append('Trial Name table not found')

    _glyph_pass(page.trials, tctx, page.lab, stats, page.warnings)
    _finalize_trials(page.trials, page.warnings)
    if page.lab:
        lctx = page.lab.pop('_ctx', {})
        for r in lctx.get('l_unsure', []):
            page.warnings.append(f"LAB {LAB_ROW_LABELS[r]} L* = {page.lab['rows'][r][0]} could not be "
                                 f"cross-checked; please verify")
    return page


def _fix_trial_names(trials, hint_tokens=()):
    """
    Fixes the one systematic OCR confusion in trial names of this font: a final '5'
    read as 'S' ('..._R3_TS' -> '..._R3_T5'), when sibling trial names or the
    uploaded material filenames show the same prefix followed by a digit.
    """
    tokens = set(hint_tokens)
    for t in trials:
        tokens.update(x for x in re.split(r'[_\s]+', t['name']) if x)
    for t in trials:
        parts = re.split(r'([_\s]+)', t['name'])
        for i, p in enumerate(parts):
            if len(p) >= 2 and p.endswith('S'):
                prefix = p[:-1]
                if prefix + '5' in tokens or any(re.fullmatch(re.escape(prefix) + r'\d', x) for x in tokens):
                    parts[i] = prefix + '5'
        t['name'] = ''.join(parts)


def merge_overview_pages(pages, hint_tokens=()):
    """
    Merges Overview pages (already ordered by page number).
    Trials are de-duplicated by name keeping the first complete copy.
    LAB is taken from the first page with a valid LAB table (verified preferred).
    Returns (trials, lab, warnings).
    """
    for page in pages:
        _fix_trial_names(page.trials, hint_tokens)
    all_trials = [t for page in pages for t in page.trials]
    _fix_trial_names(all_trials, hint_tokens)
    merged = OrderedDict()
    for page in pages:
        for t in page.trials:
            key = _fold_name(t['name'])
            if key not in merged:
                merged[key] = t
            elif not merged[key]['complete'] and t['complete']:
                merged[key] = t
            elif merged[key]['complete'] and t['complete'] and not merged[key]['verified'] and t['verified']:
                merged[key] = t
    warnings = []
    for t in merged.values():
        if not t['complete']:
            warnings.append(f"trial '{t['name']}' is incomplete ({len(t['rows'])}/4 rows visible)")
        elif not t['verified']:
            warnings.append(f"trial '{t['name']}' failed the DE/DC/DH consistency check; please verify")

    labs = [p.lab for p in pages if p.lab]
    lab = next((l for l in labs if l['verified']), labs[0] if labs else None)
    if lab and not lab['verified']:
        warnings.append('LAB values failed the C*/h* consistency check; please verify')
    if lab and not lab['standard_name']:
        names = [l['standard_name'] for l in labs if l['standard_name']]
        if names:
            lab = dict(lab, standard_name=names[0])
    return list(merged.values()), lab, warnings


def trials_to_dataframe(trials):
    rows = []
    for t in trials:
        for lbl in ILLUMINANTS:
            cells = t['rows'].get(lbl)
            if cells is None:
                continue
            row = {'Trial Name': t['name'] if lbl == 'D65' else None, 'Illuminance': lbl}
            for c in DELTA_COLS + ['DE*']:
                row[c] = cells.get(c)
            for c in MI_COLS:
                row[c] = cells.get(c) if lbl == 'D65' else None
            rows.append(row)
    return pd.DataFrame(rows, columns=DELTAE_COLUMNS)


def extract_overview_table(image_bytes, color_name):
    """Backward compatible helper: DeltaE table of a single Overview page as a DataFrame."""
    page = extract_overview(image_bytes, color_name)
    trials, _, _ = merge_overview_pages([page])
    return trials_to_dataframe(trials)


# ---------------------------------------------------------------------------
# FMD (Full Material Declaration) sheets
# ---------------------------------------------------------------------------

def _norm_header(v):
    return re.sub(r'\s+', '', str(v)).upper() if v is not None else ''


def _cas_header_in(rows):
    """(row, col), 1-based, of the 'CAS #' header among value rows, or None."""
    fallback = None
    for r, row in enumerate(rows, start=1):
        for c, v in enumerate(row, start=1):
            h = _norm_header(v)
            if h in ('CAS#', 'CASNO', 'CASNO.', 'CASNUMBER', 'CAS-NO', 'CASRN'):
                return r, c
            if fallback is None and isinstance(v, str) and 'NAME' not in h \
                    and re.search(r'(?i)(?:^|[^a-z])CAS(?![a-z])', v):
                fallback = (r, c)                # 'CAS number', 'CAS No', 'No. CAS', ...'
    return fallback


def _find_cas_header(ws, max_rows=40):
    """Returns (row, col) of the 'CAS #' header cell, or None."""
    return _cas_header_in(ws.iter_rows(min_row=1, max_row=min(ws.max_row or 0, max_rows), values_only=True))


def _shift_col(col, at_col, delta):
    return col + delta if col > at_col else col


def _shift_range(ref, at_col, delta=1):
    """Shifts the columns of an A1 range string (space separated parts) right of `at_col` by `delta`."""
    from openpyxl.utils.cell import range_boundaries, get_column_letter
    out = []
    for part in str(ref).split():
        try:
            min_col, min_row, max_col, max_row = range_boundaries(part)
        except ValueError:
            out.append(part)
            continue
        if min_col is None:
            out.append(part)
            continue
        min_col, max_col = _shift_col(min_col, at_col, delta), _shift_col(max_col, at_col, delta)
        if min_row is None:
            out.append(f"{get_column_letter(min_col)}:{get_column_letter(max_col)}")
        else:
            a = f"{get_column_letter(min_col)}{min_row}"
            b = f"{get_column_letter(max_col)}{max_row}"
            out.append(a if a == b else f"{a}:{b}")
    return ' '.join(out)


def _shift_formula(formula, at_col, delta=1):
    """Shifts same-sheet cell references in a formula ('=A1+L6') for a column insert/delete."""
    from openpyxl.formula.tokenizer import Tokenizer, Token
    from openpyxl.utils import column_index_from_string, get_column_letter

    def fix_ref(m):
        d1, letters, d2, digits = m.groups()
        col = column_index_from_string(letters)
        return f"{d1}{get_column_letter(_shift_col(col, at_col, delta))}{d2}{digits}"

    text = formula if formula.startswith('=') else '=' + formula
    tok = Tokenizer(text)
    parts = []
    for t in tok.items:
        v = t.value
        if t.type == Token.OPERAND and t.subtype == Token.RANGE and '!' not in v \
                and (re.search(r'\d', v) or ':' in v):
            v = re.sub(r'(\$?)\b([A-Z]{1,3})(\$?)(\d*)\b', fix_ref, v)
        parts.append(v)
    out = '=' + ''.join(parts)
    return out if formula.startswith('=') else out[1:]


def _copy_style(src, dst):
    if src.has_style:
        dst.font = copy(src.font)
        dst.border = copy(src.border)
        dst.fill = copy(src.fill)
        dst.number_format = src.number_format
        dst.protection = copy(src.protection)
        dst.alignment = copy(src.alignment)


def add_fmd_sheet(wb_out, fmd_bytes, sheet_name, online_cas=True, cas_lookup_fn=None):
    """
    Copies the first sheet of an FMD workbook into `wb_out` as `sheet_name`,
    inserting a 'CAS Name' column right after 'CAS #'. Returns a list of warnings.
    """
    import openpyxl
    from openpyxl.utils import get_column_letter

    if cas_lookup_fn is None:
        from cas_lookup import lookup_cas_name as cas_lookup_fn

    import warnings as _warnings

    warnings = []
    with _warnings.catch_warnings():
        # e.g. "Data Validation extension is not supported and will be removed" (Garmin template)
        _warnings.simplefilter('ignore', UserWarning)
        wb_f = openpyxl.load_workbook(io.BytesIO(fmd_bytes), data_only=False)
        wb_v = openpyxl.load_workbook(io.BytesIO(fmd_bytes), data_only=True)
    # The declaration is the first sheet with a CAS column (Garmin templates add instruction
    # sheets after it); fall back to the first sheet.
    idx = next((i for i, ws in enumerate(wb_f.worksheets) if _find_cas_header(ws)), 0)
    src = wb_f.worksheets[idx]
    src_v = wb_v.worksheets[idx]
    dst = wb_out.create_sheet(title=sheet_name)

    hdr = _find_cas_header(src)
    if hdr is None:
        warnings.append(f"{sheet_name}: no 'CAS #' column found; sheet copied without CAS names")
        hdr_row, cas_col = None, None
    else:
        hdr_row, cas_col = hdr
    existing = cas_col is not None and _norm_header(src.cell(hdr_row, cas_col + 1).value) == 'CASNAME'
    insert = cas_col is not None and not existing
    shift = (lambda c: c + 1 if c > cas_col else c) if insert else (lambda c: c)

    max_row, max_col = src.max_row, src.max_column
    for row in src.iter_rows(min_row=1, max_row=max_row, max_col=max_col):
        for c in row:
            if c.__class__.__name__ == 'MergedCell':
                continue
            val = c.value
            if c.data_type == 'f' and isinstance(val, str) and insert:
                try:
                    val = _shift_formula(val, cas_col)
                except Exception:
                    cached = src_v.cell(c.row, c.column).value
                    val = cached if cached is not None else val
            d = dst.cell(row=c.row, column=shift(c.column), value=val)
            _copy_style(c, d)
            if c.hyperlink:
                d.hyperlink = copy(c.hyperlink)
            if c.comment:
                from openpyxl.comments import Comment
                d.comment = Comment(c.comment.text, c.comment.author)

    # column widths / row heights. Only columns that hold data are copied: FMD exports often set a
    # width on every column up to XFD, and expanding (then shifting) that range writes 16k <col>
    # entries that Excel "repairs" away ("Removed Feature: Column information ...").
    last_col = src.max_column
    for key, dim in src.column_dimensions.items():
        lo, hi = (dim.min or 0), (dim.max or 0)
        if not lo:
            from openpyxl.utils import column_index_from_string
            lo = hi = column_index_from_string(key)
        for ci in range(lo, min(hi, last_col) + 1):
            if shift(ci) > 16384:
                continue
            nd = dst.column_dimensions[get_column_letter(shift(ci))]
            if dim.width:
                nd.width = dim.width
            nd.hidden = dim.hidden
    for ri, dim in src.row_dimensions.items():
        if dim.height:
            dst.row_dimensions[ri].height = dim.height
        dst.row_dimensions[ri].hidden = dim.hidden

    for mr in src.merged_cells.ranges:
        dst.merge_cells(_shift_range(mr.coord, cas_col) if insert else mr.coord)
    for dv in src.data_validations.dataValidation:
        ndv = copy(dv)
        ndv.sqref = _shift_range(str(dv.sqref), cas_col) if insert else str(dv.sqref)
        dst.add_data_validation(ndv)
    for cf in src.conditional_formatting:
        rng = _shift_range(str(cf.sqref), cas_col) if insert else str(cf.sqref)
        for rule in cf.rules:
            rule = copy(rule)
            if insert and rule.formula:
                try:
                    rule.formula = [_shift_formula(f, cas_col) for f in rule.formula]
                except Exception:
                    pass
            dst.conditional_formatting.add(rng, rule)
    if src.freeze_panes:
        dst.freeze_panes = _shift_range(src.freeze_panes, cas_col) if insert else src.freeze_panes
    if src.auto_filter and src.auto_filter.ref:
        dst.auto_filter.ref = _shift_range(src.auto_filter.ref, cas_col) if insert else src.auto_filter.ref
    dst.sheet_view.showGridLines = src.sheet_view.showGridLines

    if cas_col is None:
        return warnings

    # Normalise the CAS header ('CAS number', 'CAS No.') to the 'CAS #' the viewer looks for.
    if str(dst.cell(hdr_row, cas_col).value).strip() != 'CAS #':
        dst.cell(hdr_row, cas_col).value = 'CAS #'
    name_col = cas_col + 1
    if insert:
        h = dst.cell(row=hdr_row, column=name_col, value='CAS Name')
        _copy_style(src.cell(hdr_row, cas_col), h)

    unknown = []
    longest = len('CAS Name')
    for r in range(hdr_row + 1, max_row + 1):
        row_has_data = any(src.cell(r, c).value not in (None, '') for c in range(1, max_col + 1))
        cas_val = src.cell(r, cas_col).value
        target = dst.cell(row=r, column=name_col)
        if insert:
            _copy_style(src.cell(r, cas_col), target)
        if not row_has_data:
            continue
        if existing and target.value not in (None, ''):
            continue
        name, status = cas_lookup_fn(cas_val, online=online_cas)
        if status in ('invalid', 'unknown'):
            unknown.append(str(cas_val).strip())
            target.value = None
        else:
            target.value = name
            longest = max(longest, len(str(name)))
    if insert:
        src_w = src.column_dimensions[get_column_letter(cas_col)].width
        dst.column_dimensions[get_column_letter(name_col)].width = max(src_w or 0, min(60, longest * 1.05 + 2))
    if unknown:
        warnings.append(f"{sheet_name}: no name found for CAS number(s) {', '.join(dict.fromkeys(unknown))}"
                        + ("" if online_cas else " (online lookup is off)"))
    return warnings


# ---------------------------------------------------------------------------
# FMD tables supplied as images ('<Color> <Material> <Supplier>_FMD.png')
# ---------------------------------------------------------------------------

# Canonical spellings for OCR'd header cells (matched fuzzily).
_FMD_IMAGE_HEADERS = ['Product Name', 'Chemical Type', 'Chemical Name', 'Substance', 'CAS number',
                      '%(Approx.)', '% (Approx.)', 'Weight %', 'Concentration', 'Remarks']
# OCR character -> digits it may really be. Letters/symbols must be replaced; a digit may be
# swapped for one of its look-alikes at most once per value.
_CAS_LETTER_DIGITS = {
    'O': '0', 'o': '0', 'D': '0', 'Q': '0', 'U': '0', 'C': '0',
    'l': '1', 'I': '1', 'i': '1', '|': '1', '!': '1', ']': '1', '[': '1', 'j': '1', 'J': '1',
    't': '1', 'L': '1', '/': '1',
    'S': '5', 's': '5', '$': '5', 'B': '8', 'G': '6', 'b': '6', 'Z': '2', 'z': '2',
    'A': '4', 'q': '9', 'g': '9', 'T': '7', '?': '7',
}
_CAS_DIGIT_SWAPS = {
    '0': '869', '1': '74', '2': '7', '3': '85', '4': '1', '5': '63',
    '6': '508', '7': '12', '8': '3069', '9': '80',
}
_PCT_RE = re.compile(r'^[<>≤≥~]?\d+(?:[.,]\d+)?(?:-\d+(?:[.,]\d+)?)?(?: ?%)?$')
# Avient product codes 'AC12425033-ZN'. A selection edge or text caret can split them or turn the
# dash into 'L' / '{' ('AC 12425033LZN'); see also `_fmd_carets`. A soft fix: the shape only.
_PRODUCT_CODE_RE = re.compile(r'\b([A-Z]{2}) ?(\d{8}) ?[-|lIL{\[]{1,2} ?([A-Z]{2})\b')
_PRODUCT_SHAPE_RE = re.compile(r'\b[A-Z]{2}\d{8}-[A-Z]{2}\b')
_PCT_DIGITS = str.maketrans({'O': '0', 'o': '0', 'Q': '0', 'I': '1', 'l': '1', '|': '1', ']': '1', '}': '1',
                             'J': '1'})
_TEXT_OK = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ()-.,/&%+:;#'<>")


@dataclass
class FmdImageTable:
    header: list                      # column titles (CAS column is 'CAS #')
    rows: list                        # list of row value lists (strings, '' when blank)
    cas_col: int | None = None
    product_col: int | None = None
    flagged: dict = field(default_factory=dict)    # row index -> note for CAS cells to check
    warnings: list = field(default_factory=list)


def _fmd_ink_cut(gray):
    """Grey level above which pixels are background / watermark. A light watermark shows up as a
    histogram peak between the text and the white paper; cut a little below it."""
    hist = np.bincount(gray.ravel(), minlength=256)
    band = hist[140:246]
    peak = int(np.argmax(band)) + 140
    if band.max() > 0.004 * gray.size:
        return max(150, peak - 22)
    return 200


def _fmd_flatten(img):
    """
    (grey, coloured) for an FMD picture with its background flattened to white. Screenshots are
    hand-made, so cells may sit on a text selection (blue, grey, yellow), shading or a light
    watermark: each pixel is divided by the local background (median over 25 px, wider than any
    stroke), which turns those white and keeps dark ink dark. Areas whose background is darker than
    their text (a dark-mode selection) are inverted first. `coloured` marks saturated ink on a
    plain background (stamps), which is not text.
    """
    gray = _fmd_uninvert(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    bg = cv2.medianBlur(gray, 25)
    flat = np.clip(gray.astype(np.float32) * 255.0 / np.maximum(bg, 1), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_bg = cv2.medianBlur(hsv[:, :, 1], 25)
    coloured = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 100) & (sat_bg < 40)
    return flat, coloured


def _fmd_uninvert(gray):
    """Inverts dark bands with light text (a dark-mode selection): wide dark blobs whose rim is
    dark. Thin rules are dropped first (so a band touching one stays a band) and closing fills
    the band's text holes. Black ink closed into a blob is not a band: under 60 % of its box is dark."""
    dark = (gray < 110).astype(np.uint8)

    def opened(img, k):
        return cv2.morphologyEx(img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
    rules = (opened(dark, (40, 1)) & (1 - opened(dark, (1, 7)))) | (opened(dark, (1, 40)) & (1 - opened(dark, (7, 1))))
    blobs = cv2.morphologyEx(dark & (1 - rules), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(blobs, connectivity=4)
    out = gray
    for x, y, w, h, a in stats[1:]:
        if h < 8 or w < h or a < 0.5 * w * h:
            continue
        box = gray[y:y + h, x:x + w]
        rim = np.concatenate([box[:2].ravel(), box[-2:].ravel(), box[:, :2].ravel(), box[:, -2:].ravel()])
        if float(np.median(rim)) < 110 and float((box < 110).mean()) >= 0.6:   # mostly dark: not ink
            out = out.copy() if out is gray else out
            out[y:y + h, x:x + w] = 255 - box
    return out


def _fmd_clean(flat, coloured, cut):
    """Flattened grey with everything lighter than the ink cut, and coloured stamps, painted white."""
    out = flat.copy()
    out[out > cut] = 255
    out[coloured] = 255
    return out


def _fmd_carets(clean):
    """Mask of text carets and stray UI strokes: 1-3 px wide vertical runs clearly taller than the
    capitals (>= 1.2x the 80th-percentile glyph height) with no glyph stroke alongside. A caret at
    the end of a selection otherwise reads as 'l' / 'L' / '{' ('AC12425033LZN')."""
    ink = (clean < 128).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    hs = [h for x, y, w, h, a in stats[1:] if h >= 4 and a >= 6]
    if not hs:
        return np.zeros_like(ink, dtype=bool)
    L = int(math.ceil(1.2 * float(np.percentile(hs, 80))))
    runs = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    out = np.zeros_like(ink, dtype=bool)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    H, W = ink.shape
    for i, (x, y, w, h, a) in enumerate(stats[1:], start=1):
        if w > 3 or h < L:
            continue
        side = np.concatenate([ink[y:y + h, max(0, x - 3):x], ink[y:y + h, x + w:min(W, x + w + 3)]], axis=1)
        if side.size and float(side.max(axis=1).mean()) >= 0.5:
            continue                                         # a stroke alongside: part of a glyph
        out[lab == i] = True
    return out


def _rule_positions(mask, axis, min_len):
    """Centres of long straight rules in a binary mask (axis=0: vertical rules -> x positions)."""
    if axis == 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    else:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    prof = (lines > 0).sum(axis=axis)
    return [int((a + b - 1) / 2) for a, b in _runs(prof > 0, min_gap=3)], lines


def _fmd_layout(img):
    """Finds the table grid. Returns dict(cut, clean, line_mask, cols=[(x0, x1)], header=(y0, y1),
    rows=[(y0, y1)], row_h) or None."""
    flat, coloured = _fmd_flatten(img)
    cut = _fmd_ink_cut(flat)
    clean = _fmd_clean(flat, coloured, cut)
    H, W = clean.shape
    dark = (clean < 160).astype(np.uint8) * 255
    vx, vlines = _rule_positions(dark, 0, max(40, H // 4))
    hy, hlines = _rule_positions(dark, 1, max(80, W // 4))
    # rules plus a pixel either side (anti-aliasing, JPEG ringing that would join text rows)
    line_mask = cv2.dilate(((vlines > 0) | (hlines > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    noline = clean.copy()
    noline[line_mask] = 255
    line_mask |= _fmd_carets(noline)                         # erased with the rules
    noline[line_mask] = 255

    y_lo, y_hi = (hy[0], hy[-1]) if len(hy) >= 2 else (0, H)
    ink_rows = (noline[y_lo:y_hi] < 128).sum(axis=1)
    bands = [(a + y_lo, b + y_lo) for a, b in _runs(ink_rows > 0, min_gap=3)]
    if not bands:
        return None
    med = float(np.median([b - a for a, b in bands]))
    bands = [(a, b) for a, b in bands if b - a >= 0.4 * med]
    if len(bands) < 2:
        return None
    row_h = float(np.median([b - a for a, b in bands]))

    # header = bands above the first rule that has text on both sides
    split = next((y for y in hy if any(b <= y for a, b in bands) and any(a >= y for a, b in bands)), None)
    if split is not None:
        head = [b for b in bands if b[1] <= split]
        body = [b for b in bands if b[0] >= split]
    else:
        head, body = bands[:1], bands[1:]
    header = (head[0][0], head[-1][1])

    # columns: vertical rules, else wide white gaps
    x_lo, x_hi = 0, W
    ink_cols = (noline[header[0]:body[-1][1]] < 128).sum(axis=0) if body else None
    if len(vx) >= 2:
        edges = list(vx)
        if ink_cols is not None and ink_cols[:edges[0]].sum() > 0:
            edges.insert(0, 0)
        if ink_cols is not None and ink_cols[edges[-1]:].sum() > 0:
            edges.append(W)
        cols = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > row_h]
    else:
        runs = _runs(ink_cols > 0, min_gap=int(max(20, 1.2 * row_h))) if ink_cols is not None else []
        cols = []
        for i, (a, b) in enumerate(runs):
            left = x_lo if i == 0 else (runs[i - 1][1] + a) // 2
            right = x_hi if i == len(runs) - 1 else (b + runs[i + 1][0]) // 2
            cols.append((left, right))
    if len(cols) < 2:
        return None
    return dict(cut=cut, clean=clean, noline=noline, line_mask=line_mask, cols=cols,
                header=header, rows=body, row_h=row_h, flat=flat, coloured=coloured)


def _fmd_cell(lay, img, y0, y1, x0, x1, cut=None):
    """Crop of one cell (lines removed) from the image cleaned at `cut`."""
    if cut is None or cut == lay['cut']:
        src = lay['noline']
    else:
        key = ('noline', cut)
        if key not in lay:
            c = _fmd_clean(lay['flat'], lay['coloured'], cut)
            c[lay['line_mask']] = 255
            lay[key] = c
        src = lay[key]
    H, W = src.shape
    m = 4
    return src[max(0, y0 - m):min(H, y1 + m), max(0, x0 + 2):min(W, x1 - 1)]


def _has_ink(crop, min_px=12):
    return crop.size > 0 and int((crop < 128).sum()) >= min_px


def _fmd_scale(row_h):
    """Upscale so that a text line is ~50 px tall for tesseract."""
    return float(min(6.0, max(1.0, 50.0 / max(row_h, 1.0))))


def _text_score(t):
    return sum(ch not in _TEXT_OK for ch in t) + (5 if not t else 0)


def _fix_spaces(t):
    t = re.sub(r'\s+', ' ', t.replace('“', '"').replace('”', '"')).strip()
    return re.sub(r'(?<=[\d.,<>]) (?=[\d.,])', '', t)     # '<0. 1' -> '<0.1' (not '0,5 %')


def _cas_core(raw):
    s = str(raw).replace('‐', '-').replace('‑', '-').replace('–', '-').replace('—', '-')
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'(?<=\d)[.,](?=\d)', '', s)                 # '731.38' -> '73138'
    return s.strip(".,:;'\"`_~-")


def _cas_candidates(raw):
    """Valid CAS numbers reachable from an OCR read: letters mapped to digits plus at most one
    digit look-alike swap. Returns {cas: n_digit_swaps}."""
    core = _cas_core(raw)
    m = re.fullmatch(r'(\S{2,7}?)[-~_=]+(\S{2})[-~_=]+(\S)', core)
    if m:
        groups = list(m.groups())
    elif re.fullmatch(r'\d{5,10}', core):                  # dashes lost
        groups = [core[:-3], core[-3:-1], core[-1]]
    else:
        return {}
    chars = list(''.join(groups))
    sizes = [len(g) for g in groups]
    base = []
    for ch in chars:
        if ch.isdigit():
            base.append(ch)
        elif ch in _CAS_LETTER_DIGITS:
            base.append(_CAS_LETTER_DIGITS[ch])
        else:
            return {}

    def fmt(ds):
        a, b = sizes[0], sizes[0] + sizes[1]
        return f"{''.join(ds[:a])}-{''.join(ds[a:b])}-{''.join(ds[b:])}"

    from cas_lookup import normalize_cas
    out = {}
    cas = normalize_cas(fmt(base))
    if cas:
        out[cas] = 0
    for i, d in enumerate(base):
        for alt in _CAS_DIGIT_SWAPS.get(d, ''):
            ds = base[:i] + [alt] + base[i + 1:]
            if ds[0] == '0':
                continue
            cas = normalize_cas(fmt(ds))
            if cas and cas not in out:
                out[cas] = 1
    return out


def _read_cas_cell(lay, img, y0, y1, x0, x1, scale):
    """Reads one CAS cell. Returns (text, note) where note is None for a check-digit-valid read
    or 'n/a', 'corrected ...' when a look-alike swap was needed, 'unverified ...' when nothing
    valid was found (the raw text is kept)."""
    from cas_lookup import normalize_cas, is_na

    variants = [
        (None, 1.0, 'gray', None),
        (None, 1.5, 'gray', None),
        (None, 1.0, 'otsu', None),
        (lay['cut'] - 15, 1.25, 'gray', None),
        (min(235, lay['cut'] + 15), 1.0, 'gray', None),
        (None, 2.0, 'gray', None),
        (None, 1.0, 'gray', '0123456789-/naNA'),
        (None, 1.5, 'thr', '0123456789-/naNA'),
        (None, 0.75, 'gray', None),
    ]
    reads = []
    for cut, mult, mode, wl in variants:
        crop = _fmd_cell(lay, img, y0, y1, x0, x1, cut)
        t = _ocr_text(crop, scale=max(1.0, scale * mult), mode=mode, psm=7, whitelist=wl)
        reads.append(t)
        core = _cas_core(t)
        if t and (is_na(t) or re.fullmatch(r'(?i)n\s*/\s*a', core)):
            return _na_text(t), None                           # 'n/a' as printed
        cas = normalize_cas(core)
        if cas:
            return cas, None
    # nothing read as a valid number: try look-alike corrections, voting across reads
    votes = Counter()
    for t in reads:
        for cas, cost in _cas_candidates(t).items():
            votes[cas] += 2 if cost == 0 else 1
    raw = reads[0] or next((r for r in reads if r), '')
    if votes:
        ranked = votes.most_common()
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            return ranked[0][0], f"corrected from OCR '{raw}' using the CAS check digit"
    if any(re.fullmatch(r'(?i)n\s*/\s*a', _cas_core(t) or '') for t in reads):
        return 'n/a', None
    return raw, f"OCR read '{raw}', which is not a valid CAS number; please check"


def _fix_pct(t):
    """'0.1-]' -> '0.1-1', '—<0.1' -> '<0.1', 'O.1-1' -> '0.1-1', '|-2' -> '1-2', '<0. |' -> '<0.1':
    OCR slips that make a percentage unreadable. Anything that still is not one is unchanged."""
    if _PCT_RE.match(t):
        return t
    t2 = re.sub(r'^[^\d<>≤≥~OoQIl|\]}J]+', '', t)
    t2 = re.sub(r'(?<=[\d.,<>\-]) (?=\S)|(?<=\S) (?=[\d.,\-])', '', t2)       # '<0. |' -> '<0.|'
    t2 = re.sub(r'\)$', '1', t2).translate(_PCT_DIGITS)                       # '<0.)' -> '<0.1'
    return t2 if _PCT_RE.match(t2) else t


def _na_text(t):
    """CAS cell 'n/a' as printed; 'na' / 'n|a' (slash lost or misread) -> 'n/a'."""
    s = re.sub(r'\s+', '', t)
    m = re.fullmatch(r'([nN])[|lI1]?([aA])', s)
    return f"{m.group(1)}/{m.group(2)}" if m else s


def _product_ok(t):
    """Soft product-code check: a long digit run must look like an Avient code ('AC12425033-ZN')."""
    return not re.search(r'\d{6,}', t) or bool(_PRODUCT_SHAPE_RE.search(t))


def _read_text_cell(lay, img, y0, y1, x0, x1, scale, kind):
    """Reads a non-CAS cell as printed. Two reads at different scales that agree (and look
    plausible) win; otherwise the most common plausible read of four. kind 'product' prefers
    reads shaped like a product code (`_product_ok`)."""
    crop = _fmd_cell(lay, img, y0, y1, x0, x1)

    def plausible(t):
        return bool(_PCT_RE.match(t)) if kind == 'pct' else (bool(t) and _text_score(t) == 0)

    hint = _product_ok if kind == 'product' else (lambda t: True)
    reads = []
    for mult, mode in [(1.0, 'gray'), (1.5, 'gray'), (1.25, 'otsu'), (0.75, 'gray')]:
        t = _fix_spaces(_ocr_text(crop, scale=max(1.0, scale * mult), mode=mode, psm=7))
        t = _fix_pct(t) if kind == 'pct' else t
        reads.append(t)
        if len(reads) >= 2 and plausible(t) and hint(t) and reads.count(t) >= 2:
            return t
    good = [t for t in reads if plausible(t)]
    good = [t for t in good if hint(t)] or good
    if good:
        return Counter(good).most_common(1)[0][0]       # ties: earliest read
    return min(reads, key=_text_score)


def _canonical_fmd_header(text):
    import difflib
    t = _fix_spaces(text)
    if re.search(r'(?i)(?:^|[^a-z])CAS(?![a-z])', t) and 'name' not in t.lower():
        return 'CAS #'
    key = re.sub(r'[^a-z%]', '', t.lower())
    best, score = None, 0.0
    for h in _FMD_IMAGE_HEADERS:
        r = difflib.SequenceMatcher(None, key, re.sub(r'[^a-z%]', '', h.lower())).ratio()
        if r > score:
            best, score = h, r
    if score >= 0.7:
        return best
    if '%' in t or 'approx' in t.lower():
        return '%(Approx.)'
    return t


def _fmd_header_texts(lay, img):
    y0, y1 = lay['header']
    scale = _fmd_scale(lay['row_h'])
    out = []
    for (x0, x1) in lay['cols']:
        crop = _fmd_cell(lay, img, y0, y1, x0, x1)
        if not _has_ink(crop):
            out.append('')
            continue
        psm = 7 if (y1 - y0) < 1.6 * lay['row_h'] else 6
        t = _ocr_text(crop, scale=scale, psm=psm)
        out.append(_fix_spaces(t.replace('\n', ' ')))
    return out


def _looks_like_cas(text):
    """True for a cell that reads as a CAS number (check digit valid, or one look-alike away)."""
    from cas_lookup import normalize_cas
    return bool(text) and (normalize_cas(_cas_core(text)) is not None or bool(_cas_candidates(text)))


def _fmd_columns(lay, img, header_texts):
    """(header, cas_col, headerless). A table whose top row has a 'CAS' title is read as usual.
    A crop without the title row ('ONCOLOR-GREEN ... | PIGMENT | 1345-16-0 | 0.1-1') is
    recognised by a column of CAS numbers; its top row is then data, and the columns are
    named from what they hold (Product Name, Chemical Type, CAS #, %(Approx.))."""
    header = [_canonical_fmd_header(h) for h in header_texts]
    cas_col = next((i for i, h in enumerate(header) if h == 'CAS #'), None)
    if cas_col is not None:
        return header, cas_col, False
    cas_col = next((j for j, t in enumerate(header_texts) if _looks_like_cas(t)), None)
    if cas_col is None:
        return header, None, False
    names = []
    text_names = iter(['Product Name', 'Chemical Type'])
    for j, t in enumerate(header_texts):
        if j == cas_col:
            names.append('CAS #')
        elif _PCT_RE.match(_fix_pct(_fix_spaces(t))) and j > cas_col:
            names.append('%(Approx.)')
        else:
            names.append(next(text_names, f'Column {j + 1}'))
    return names, cas_col, True


def is_valid_fmd_image(image_bytes):
    """Upload screening for FMD pictures: a table with a CAS column, recognised by its title
    ('CAS number') or, for a crop without the title row, by the CAS numbers themselves."""
    try:
        img = _decode(image_bytes)
        if img is None:
            return False
        lay = _fmd_layout(img)
        if lay is None:
            return False
        return _fmd_columns(lay, img, _fmd_header_texts(lay, img))[1] is not None
    except Exception:
        return False


def _fmd_column_texts(lay, img, j, bands, scale, mult):
    """Reads column `j` over all `bands` in one tesseract call; returns the text per band."""
    x0, x1 = lay['cols'][j]
    top = bands[0][0]
    crop = _fmd_cell(lay, img, top, bands[-1][1], x0, x1)
    words = _ocr_words(crop, scale=max(1.0, scale * mult), mode='gray', psm=6, x_off=max(0, x0 + 2),
                       y_off=max(0, top - 4))
    per = [[] for _ in bands]
    for w in words:
        i = min(range(len(bands)), key=lambda k: abs((bands[k][0] + bands[k][1]) / 2.0 - w['yc']))
        if bands[i][0] - lay['row_h'] <= w['yc'] <= bands[i][1] + lay['row_h']:
            per[i].append(w)
    return [_fix_spaces(' '.join(w['text'] for w in sorted(ws, key=lambda w: w['x0']))) for ws in per]


def _fmd_column_reads(lay, img, j, bands, scale, kind):
    """Per band, the cell text when a whole-column read settles it, else None (read the cell)."""
    from cas_lookup import normalize_cas, is_na
    a = _fmd_column_texts(lay, img, j, bands, scale, 1.0)
    if kind == 'cas':
        out = []
        for t in a:
            core = _cas_core(t)
            if t and (is_na(t) or re.fullmatch(r'(?i)n\s*/\s*a', core)):
                out.append(_na_text(t))
            else:
                out.append(normalize_cas(core))
        return out
    b = _fmd_column_texts(lay, img, j, bands, scale, 1.5)

    def fix(t):
        return _fix_pct(t) if kind == 'pct' else t

    def ok(t):
        if kind == 'pct':
            return bool(_PCT_RE.match(t))
        return bool(t) and _text_score(t) == 0 and (kind != 'product' or _product_ok(t))

    return [fix(x) if fix(x) == fix(y) and ok(fix(x)) else None for x, y in zip(a, b)]


def extract_fmd_image(image_bytes):
    """OCRs an FMD table picture into an `FmdImageTable`. Raises ValueError when no table with a
    CAS column is found. CAS numbers are validated by their check digit (see `_read_cas_cell`);
    every other cell is kept as printed ('0,5 %', '<0.1', 'n/a')."""
    img = _decode(image_bytes)
    if img is None:
        raise ValueError("not a readable image")
    lay = _fmd_layout(img)
    if lay is None:
        raise ValueError("no table found in the image")
    header, cas_col, headerless = _fmd_columns(lay, img, _fmd_header_texts(lay, img))
    scale = _fmd_scale(lay['row_h'])
    if cas_col is None:
        raise ValueError("no 'CAS' column found in the table")
    product_col = next((i for i, h in enumerate(header) if 'product' in h.lower()), None)
    pct_cols = {i for i, h in enumerate(header) if '%' in h or 'approx' in h.lower()}

    table = FmdImageTable(header=header, rows=[], cas_col=cas_col, product_col=product_col)
    bands = ([lay['header']] if headerless else []) + list(lay['rows'])
    # Fast path: one tesseract call per column (two for text columns); a cell whose read is
    # check-digit valid (CAS) or the same at both scales (text) is taken, the rest are read
    # cell by cell.
    kinds = ['cas' if j == cas_col else 'pct' if j in pct_cols else 'product' if j == product_col else 'text'
             for j in range(len(lay['cols']))]
    fast = [_fmd_column_reads(lay, img, j, bands, scale, k) for j, k in enumerate(kinds)]
    for i, (y0, y1) in enumerate(bands):
        row = []
        for j, (x0, x1) in enumerate(lay['cols']):
            crop = _fmd_cell(lay, img, y0, y1, x0, x1)
            if not _has_ink(crop):
                row.append('')
                continue
            text = fast[j][i]
            if text is not None:
                pass
            elif j == cas_col:
                text, note = _read_cas_cell(lay, img, y0, y1, x0, x1, scale)
                if note:
                    table.flagged[len(table.rows)] = note
            else:
                text = _read_text_cell(lay, img, y0, y1, x0, x1, scale, kinds[j])
                if j == product_col:
                    text = _PRODUCT_CODE_RE.sub(r'\1\2-\3', text)
            row.append(text)
        if any(row):
            table.rows.append(row)
    for j in pct_cols:                    # '<0,1' among '<0.1's: a separator misread at low zoom
        spell = Counter(r[j] for r in table.rows if r[j])
        for r in table.rows:
            twins = [v for v in spell if v != r[j] and v.replace(',', '.') == r[j].replace(',', '.')]
            if twins and spell[twins[0]] > spell[r[j]]:
                r[j] = twins[0]
    for i, note in table.flagged.items():
        table.warnings.append(f"row {i + 1} CAS: {note}")
    if headerless:
        table.warnings.append("the picture has no column titles; columns were named from their contents "
                              f"({', '.join(header)})")
    return table


def add_fmd_image_sheet(wb_out, image_bytes, sheet_name, supplier='', source_name='',
                        online_cas=True, cas_lookup_fn=None, table=None):
    """
    Writes an FMD picture as an `FMD_<Material>` sheet the viewer's `parse_fmd` reads:

        row 1  Description  | <product name>   (no Manufacturer row: it is always Avient)
        row 2  Source       | <file> (OCR)
        row 4  <table header with 'CAS #' followed by an inserted 'CAS Name'>
        row 5+ one row per table row, values as printed (text)

    CAS cells that could not be validated are highlighted with a comment. Returns warnings.
    """
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    if cas_lookup_fn is None:
        from cas_lookup import lookup_cas_name as cas_lookup_fn
    if table is None:
        table = extract_fmd_image(image_bytes)
    warnings = [f"{sheet_name}: {w}" for w in table.warnings]

    product = ''
    if table.product_col is not None:
        product = next((r[table.product_col] for r in table.rows if r[table.product_col]), '')

    ws = wb_out.create_sheet(title=sheet_name)
    bold = Font(bold=True)
    thin = Side(style='thin', color='999999')
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill('solid', fgColor='D9D9D9')
    flag_fill = PatternFill('solid', fgColor='FFF2CC')

    ws['A1'], ws['B1'] = 'Description', product or None
    ws['A2'], ws['B2'] = 'Source', f"{source_name or 'image'} (read by OCR)"
    for ref in ('A1', 'A2'):
        ws[ref].font = bold

    hdr_row = 4
    header = list(table.header)
    cas = table.cas_col
    out_header = header[:cas + 1] + ['CAS Name'] + header[cas + 1:]
    for j, h in enumerate(out_header, start=1):
        c = ws.cell(row=hdr_row, column=j, value=h)
        c.font, c.fill, c.border = bold, head_fill, box
        c.alignment = Alignment(wrap_text=True, vertical='center')

    unknown = []
    for i, row in enumerate(table.rows):
        r = hdr_row + 1 + i
        cas_val = row[cas]
        name, status = cas_lookup_fn(cas_val, online=online_cas)
        if status in ('invalid', 'unknown'):
            unknown.append(str(cas_val).strip())
            name = None
        values = row[:cas + 1] + [name] + row[cas + 1:]
        for j, v in enumerate(values, start=1):
            c = ws.cell(row=r, column=j, value=(v if v not in ('', None) else None))
            c.border = box
            c.number_format = '@'        # keep '0,5 %' / '<0.1' as text
        if i in table.flagged:
            c = ws.cell(row=r, column=cas + 1)
            c.fill = flag_fill
            c.comment = Comment(table.flagged[i], 'iColor extractor')

    # widths only for the columns that hold data
    for j in range(1, len(out_header) + 1):
        vals = [ws.cell(row=r, column=j).value for r in range(hdr_row, hdr_row + 1 + len(table.rows))]
        longest = max((len(str(v)) for v in vals if v is not None), default=8)
        ws.column_dimensions[get_column_letter(j)].width = max(10, min(60, longest * 1.1 + 2))
    ws.freeze_panes = ws.cell(row=hdr_row + 1, column=1).coordinate

    if unknown:
        warnings.append(f"{sheet_name}: no name found for CAS number(s) {', '.join(dict.fromkeys(unknown))}"
                        + ("" if online_cas else " (online lookup is off)"))
    return warnings


# ---------------------------------------------------------------------------
# FMD recognition by content, declared base resin
# ---------------------------------------------------------------------------

# Base resin trade names as a declaration lists them ('GRIVORY GV XE 11107 NAT', 'GRIVORY GVX-5H').
# Extend when FMDs for other materials (bands, ...) name new ones.
_RESIN_RE = re.compile(r'(?i)\b(?:GRIVORY|GRILAMID|GRILON|ULTRAMID|ZYTEL|DURETHAN|TECHNYL|AKULON|STANYL|'
                       r'RILSAN|PEBAX|TROGAMID|LEXAN|MAKROLON|ELASTOLLAN|DESMOPAN|ESTANE|PELLETHANE|'
                       r'HYTREL|ARNITEL|SILASTIC|ELASTOSIL)\b')
# Material families recognised in a resin name even when no screenshot names them.
_RESIN_FAMILIES = ('XE', 'GVX')
_FAMILY_TOKEN_RE = re.compile(r'^[A-Z]{2,5}$')


def _family_tokens(materials):
    """Short ALL-CAPS material codes in material names: ['R1 T2 GVX', 'XE', 'Ref', 'Band'] -> ['GVX', 'XE']."""
    out = []
    for m in materials:
        for t in re.split(r'[\s_()]+', m or ''):
            if _FAMILY_TOKEN_RE.match(t) and t not in out:
                out.append(t)
    return out


def _declaration_rows(data, max_rows=300, max_col=100):
    """(value rows, CAS header (row, col) or None) of an FMD workbook's declaration sheet: the
    first sheet whose CAS column (header within the first 60 rows) holds CAS numbers, else the
    first with a CAS header, else the first sheet."""
    import openpyxl
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.simplefilter('ignore', UserWarning)      # read-only sheets warn while iterating
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            first = None
            for ws in wb.worksheets:
                rows = list(ws.iter_rows(max_row=max_rows, max_col=max_col, values_only=True))
                hdr = _cas_header_in(rows[:60])
                if hdr and _has_cas_values(rows, hdr):
                    return rows, hdr
                if first is None or (hdr and first[1] is None):
                    first = (rows, hdr)
            return first or ([], None)
        finally:
            wb.close()


def _has_cas_values(rows, hdr):
    """True when the column under the CAS header holds at least one valid CAS number."""
    from cas_lookup import normalize_cas
    if hdr is None:
        return False
    r, c = hdr
    return any(len(row) >= c and normalize_cas(row[c - 1]) for row in rows[r:r + 200])


def is_fmd_workbook(data):
    """Content check for an FMD .xlsx: a sheet with a CAS column ('CAS #', 'CAS number') holding
    CAS numbers, like the Garmin 'Homogenous Material' table."""
    try:
        return _has_cas_values(*_declaration_rows(data))
    except Exception:
        return False


def _find_resin(rows):
    for row in rows:
        for v in row:
            if isinstance(v, str) and _RESIN_RE.search(v):
                return re.sub(r'\s+', ' ', v).strip()
    return None


def fmd_resin(data, name='', table=None):
    """Base resin an FMD declares ('GRIVORY GV XE 11107 NAT', 'GRIVORY GVX-5H') or None: the first
    entry naming a known resin trade name (`_RESIN_RE`). Best effort. For a picture pass the
    `FmdImageTable` when it has been read already; otherwise it is OCR'd."""
    try:
        if table is None and str(name).lower().endswith(IMAGE_EXTS):
            table = extract_fmd_image(data)
        rows = table.rows if table is not None else _declaration_rows(data)[0]
    except Exception:
        return None
    return _find_resin(rows)


def resin_family(resin, materials=()):
    """Material family of a declared resin: 'GRIVORY GV XE 11107 NAT' -> 'XE', 'GRIVORY GVX-65H
    NATURAL' -> 'GVX'. Candidates are `_RESIN_FAMILIES` plus the ALL-CAPS codes in `materials`
    (e.g. the color's screenshot materials). None when nothing matches."""
    if not resin:
        return None
    cands = {t.upper(): t for t in list(_RESIN_FAMILIES) + _family_tokens(materials)}
    return next((cands[t] for t in re.split(r'[^A-Z0-9]+', resin.upper()) if t in cands), None)


def is_leftover(name):
    """A file whose name places it nowhere: not '<Color> <Material>.png', '<Color> Overview.png',
    an FMD name or a .jb5 job, e.g. 'sky blue.xlsx', 'rust.png', 'DuskBlue_Study.xlsx',
    'remeasure.png'. Only these are searched by content."""
    base = os.path.basename(name)
    return (not base.startswith('~$') and classify_file(base) is None
            and base.lower().endswith(IMAGE_EXTS + ('.xlsx',)))


def is_fmd_content(name, data):
    """FMD by content: a workbook with a CAS column of CAS numbers, or a picture of such a table."""
    low = name.lower()
    if low.endswith('.xlsx'):
        return is_fmd_workbook(data)
    return low.endswith(IMAGE_EXTS) and is_valid_fmd_image(data)


def _clean_sample(line):
    """'MN duskBlue_GVX_R3_T2_rem: v |' -> 'duskBlue_GVX_R3_T2_rem': drops the colour swatch / arrow
    read as letters around an iColor sample name."""
    words = [w.strip(":;.,~|'\"°") for w in line.split()]
    while words and len(words[0]) <= 3 and '_' not in words[0]:
        words.pop(0)
    while words and (len(words[-1]) <= 2 or not re.search(r'[A-Za-z0-9]', words[-1])):
        words.pop()
    return '_'.join(words)


def spectra_sample_name(image_bytes):
    """Sample name of an iColor spectral screenshot ('DuskBlue_GVX_R3_T2_remeasure'), or None. The
    sample box above the %R table cuts long names ('DuskBlue_GVX_R3_T2_rem'); the legend line it
    starts gives the full name."""
    img = _decode(image_bytes)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    shown = _clean_sample(_ocr_text(gray[:int(H * 0.07), :int(W * 0.11)], scale=3, psm=7))
    if not re.search(r'[A-Za-z]{3}', shown):
        return None
    sk = re.sub(r'[^a-z0-9]', '', shown.lower())
    legend = [_clean_sample(t) for t in _ocr_text(gray[:int(H * 0.6), int(W * 0.9):], scale=3, psm=6).splitlines()]
    best = None
    for name in legend:
        lk = re.sub(r'[^a-z0-9]', '', name.lower())
        if len(lk) < len(sk) - 1:
            continue
        d = _osa_distance(sk, lk[:len(sk)])
        rank = (d, abs(len(lk) - len(sk)))
        if d <= max(1, len(sk) // 8) and (best is None or rank < best[0]):
            best = (rank, name)
    return best[1] if best else shown


def detect_content(name, data, search_fmd=True, search_spectra=False, search_overview=False):
    """
    What a leftover file (`is_leftover`) holds, by content: {'kind': 'overview' | 'material' |
    'fmd', 'label': name read from the content ('' if none)} or None. Overview and spectra
    checks come first, so FMD OCR never runs on a picture that is a screenshot.
    """
    if name.lower().endswith(IMAGE_EXTS):
        if search_overview and is_valid_overview_image(data):
            label = ''
            try:
                page = extract_overview(data)
                label = next((t['name'] for t in page.trials if t.get('name')), '') \
                    or (page.lab or {}).get('standard_name') or ''
            except Exception:
                pass
            return {'kind': 'overview', 'label': label}
        if search_spectra and is_valid_spectra_image(data):
            return {'kind': 'material', 'label': spectra_sample_name(data) or ''}
    if search_fmd and is_fmd_content(name, data):
        return {'kind': 'fmd', 'label': ''}
    return None


@dataclass
class QueuePlan:
    names: OrderedDict = field(default_factory=OrderedDict)   # queued name -> the file's own name
    fmd_material: dict = field(default_factory=dict)          # queued name -> material (found FMDs)
    jb5_color: dict = field(default_factory=dict)             # job file -> color named by its samples
    notes: list = field(default_factory=list)                 # (color or None, message)

    def groups(self, typos=None):
        """`group_files_by_color` of the planned names, found FMDs filed under their material and
        job files under the color their samples name."""
        groups = group_files_by_color(list(self.names), typos)
        for g in groups.values():
            for n in g['fmd']:
                if n in self.fmd_material:
                    g['fmd'][n], g['fmd_suppliers'][n] = self.fmd_material[n], ''
        for n, color in self.jb5_color.items():
            src = next((c for c, g in groups.items() if n in g['jb5']), None)
            if src is None or src == color or color not in groups:
                continue
            groups[color]['jb5'][n] = groups[src]['jb5'].pop(n)
            if not _has_files(groups[src]) and not groups[src]['jb5']:
                del groups[src]
        return groups


_FOUND_WHAT = {'fmd': 'an FMD', 'material': 'a spectral graph screenshot', 'overview': 'an overview screenshot'}


def plan_queue(files, search_fmd=True, search_spectra=False, search_overview=False, scan=True):
    """
    Which queued files ({'name', 'bytes'[, 'detected', 'scanned_for']}) are used, and under
    which name. Rules:

    - Named files (`classify_file`) are taken as they are, unscreened.
    - Leftover files (`is_leftover`) are searched by content for the enabled kinds
      (`detect_content`; a precomputed 'detected' from the upload is reused). A color with a
      named FMD is not searched for FMDs.
    - A found file's color comes from the name read from its content, else from its file name
      (`match_color_name`). An FMD without one goes to the batch's only color lacking an FMD;
      otherwise found files without a color are reported and not used.
    - A found spectra screenshot is named '<Color> <sample rest>' and dropped if a named one has
      the same material; a found overview becomes the color's next 'Overview N' page.
    - A job file (.jb5) whose name matches no color of the other files goes to the color its
      samples' names give (`jb5_samples_color`); reading a job is cheap, so this runs always.
    `scan=False` uses only the precomputed detections (cheap; for the UI).
    """
    flags = {'fmd': search_fmd, 'material': search_spectra, 'overview': search_overview}
    on = {k for k, v in flags.items() if v}
    seen = OrderedDict()
    for f in files:
        seen.setdefault(f['name'], f)                    # identical names: first upload wins
    plan = QueuePlan()
    for n in seen:
        if classify_file(n) is not None:
            plan.names[n] = n
    groups = group_files_by_color(list(plan.names))
    colors = list(groups)
    with_fmd = {c for c, g in groups.items() if g['fmd']}
    others = [c for c, g in groups.items() if _has_files(g)]
    for c, g in groups.items():
        if _has_files(g):
            continue
        for n in g['jb5']:
            hit = jb5_samples_color(seen[n]['bytes'], others)
            if hit:
                plan.jb5_color[n] = hit
                plan.notes.append((hit, f"{n}: its name gives no color of this batch; its samples are "
                                        f"named {hit}'s, so it is used for {hit}"))
    gone = {c for c, g in groups.items() if not _has_files(g) and all(n in plan.jb5_color for n in g['jb5'])}
    colors = [c for c in colors if c not in gone]

    found = []
    for n, f in seen.items():
        if not on or not is_leftover(n):
            continue
        if 'detected' in f and (not scan or on <= set(f.get('scanned_for', on))):
            det = f['detected']
        elif scan:
            color = match_color_name(_stem(n), colors)[0]
            det = detect_content(n, f['bytes'], search_fmd=search_fmd and color not in with_fmd,
                                 search_spectra=search_spectra, search_overview=search_overview)
        else:
            det = None
        if det and det['kind'] in on:
            found.append((n, det))

    mats = {c: {frozenset(m.lower().split()) for m in g['materials'].values()} for c, g in groups.items()}
    pages = {c: set(g['overviews'].values()) for c, g in groups.items()}
    ov_bytes = {c: {seen[n]['bytes'] for n in g['overviews']} for c, g in groups.items()}
    fmd_found, colorless = set(), []

    def add(alias, n, color, what):
        base, ext = alias.rsplit('.', 1)
        k = 2
        while alias in plan.names:
            alias = f"{base} {k}.{ext}" if not base.endswith('_FMD') else f"{base[:-4]} {k}_FMD.{ext}"
            k += 1
        plan.names[alias] = n
        plan.notes.append((color, f"{n}: found {what} by its contents; used as '{alias}'"))
        return alias

    for n, det in found:
        kind, label, ext = det['kind'], det.get('label') or '', n.rsplit('.', 1)[1]
        what = _FOUND_WHAT[kind] + (f" ({label})" if label else '')
        color, text = None, ''
        for text in (label, _stem(n)):
            color = match_color_name(text, colors)[0] if text else None
            if color:
                break
        if color is None:
            if kind == 'fmd':
                colorless.append(n)
            else:
                plan.notes.append((None, f"{n}: found {what} but couldn't tell which color it belongs to; not used"))
            continue
        rest = _after_color(text, color)
        if kind == 'fmd':
            if color in with_fmd:
                plan.notes.append((color, f"{n}: found {what}, but {color} already has a named FMD; not used"))
                continue
            words = rest.split()
            material = rest if words and all(w.isupper() or w.lower() == 'band' for w in words) else ''
            material = 'Band' if material.lower() == 'band' else material
            alias = add(f"{color} {material}_FMD.{ext}" if material else f"{color}_FMD.{ext}", n, color, what)
            plan.fmd_material[alias] = material
            fmd_found.add(color)
        elif kind == 'material':
            material = rest or _stem(n)
            key = frozenset(material.lower().split())
            if key in mats.setdefault(color, set()):
                plan.notes.append((color, f"{n}: found {what}, the same material as a named {color} screenshot; not used"))
                continue
            mats[color].add(key)
            add(f"{color} {material}.{ext}", n, color, what)
        else:
            if seen[n]['bytes'] in ov_bytes.get(color, ()):
                plan.notes.append((color, f"{n}: found {what}, identical to a named {color} overview; not used"))
                continue
            page = max(pages.setdefault(color, set()) or {0}) + 1
            pages[color].add(page)
            add(f"{color} Overview {page}.{ext}", n, color, what)

    lacking = [c for c in colors if c not in with_fmd and c not in fmd_found]
    for n in colorless:
        if len(lacking) == 1:
            alias = add(f"{lacking[0]}_FMD.{n.rsplit('.', 1)[1]}", n, lacking[0],
                        f"an FMD (its name doesn't say which color; {lacking[0]} is the only color without one)")
            plan.fmd_material[alias] = ''
        else:
            plan.notes.append((None, f"found an FMD in {n} but couldn't tell which color it belongs to; not used"))
    return plan


def scan_upload(name, data, queued_names=(), search_fmd=True, search_spectra=False, search_overview=False):
    """
    Upload screening: the queue entry for a file, or None to screen it out.

    - A name with an 'FMD' token, or an iColor job file (.jb5), is always queued, unscreened; if
      it cannot be read, `build_color_workbooks` says so in a warning instead of the file
      vanishing at upload.
    - Overview / Material screenshots are queued when their tables are found.
    - A leftover file (`is_leftover`) is searched by content for the enabled kinds and queued
      with what was found ('detected'), unless nothing was; colors with a named FMD among
      `queued_names` (the queue plus this upload) are not searched for FMDs.
    """
    kind = classify_file(name)
    if kind in ('fmd', 'jb5'):                 # unreadable ones are reported by the build
        return {'name': name, 'bytes': data}
    if kind in ('overview', 'material'):
        ok = is_valid_overview_image(data) if kind == 'overview' else is_valid_spectra_image(data)
        return {'name': name, 'bytes': data} if ok else None
    if not is_leftover(name) or not (search_fmd or search_spectra or search_overview):
        return None
    groups = group_files_by_color([n for n in queued_names if classify_file(n) is not None])
    color = match_color_name(_stem(name), list(groups))[0]
    has_fmd = color is not None and bool(groups[color]['fmd'])
    det = detect_content(name, data, search_fmd=search_fmd and not has_fmd,
                         search_spectra=search_spectra, search_overview=search_overview)
    if det is None:
        return None
    flags = {'fmd': search_fmd, 'material': search_spectra, 'overview': search_overview}
    return {'name': name, 'bytes': data, 'detected': det, 'scanned_for': [k for k, v in flags.items() if v]}


# ---------------------------------------------------------------------------
# Workbook building
# ---------------------------------------------------------------------------

@dataclass
class ColorResult:
    color: str
    spectra: pd.DataFrame | None = None
    trials: list = field(default_factory=list)
    lab: dict | None = None
    lab_issue: str | None = None
    fmd_sheets: list = field(default_factory=list)
    sheets: list = field(default_factory=list)
    overview_pages: int = 0
    cut_rows: int = 0
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)       # where the data came from (`describe_sources`)

    @property
    def source_text(self):
        return describe_sources(self.sources) if self.sources else ''


@dataclass
class BuildResult:
    workbooks: OrderedDict = field(default_factory=OrderedDict)   # color -> xlsx bytes
    colors: OrderedDict = field(default_factory=OrderedDict)      # color -> ColorResult
    combined_xlsx: bytes | None = None
    processed: int = 0
    skipped: int = 0
    warnings: list = field(default_factory=list)
    errors: list = field(default_factory=list)                     # problems the user must fix


def safe_sheet_name(name, taken=()):
    base = re.sub(r'[\[\]:*?/\\]', '_', str(name)).strip("'")[:31] or 'Sheet'
    out, n = base, 2
    while out.lower() in {t.lower() for t in taken}:
        suffix = f"_{n}"
        out = base[:31 - len(suffix)] + suffix
        n += 1
    return out


def _spectral_column(material):
    return 'Band' if material.lower() == 'band' else f'Housing ({material})'


def _merge_spectra(frames):
    """frames: list of (column_name, df[WL, Value]) -> merged DataFrame or None."""
    merged = None
    seen = set()
    for col, df in sorted(frames, key=lambda x: x[0].lower()):
        if col in seen:
            continue
        seen.add(col)
        df = df.rename(columns={'Value': col})
        merged = df if merged is None else pd.merge(merged, df, on='WL (nm)', how='outer')
    if merged is None:
        return None
    return merged.sort_values('WL (nm)').reset_index(drop=True)


def _write_df(ws, df):
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if (isinstance(v, float) and math.isnan(v)) else v for v in row])


def _autosize(ws, min_width=8, max_width=45):
    from openpyxl.utils import get_column_letter
    widths = {}
    for row in ws.iter_rows():
        for c in row:
            if c.value is not None:
                widths[c.column] = max(widths.get(c.column, 0), len(str(c.value)))
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = max(min_width, min(max_width, w + 2))


def write_lab_sheet(ws, lab):
    ws['A1'] = lab.get('standard_name') or None
    for k, h in enumerate(LAB_COLUMNS):
        ws.cell(row=1, column=2 + k, value=h)
    for r, (label, vals) in enumerate(zip(LAB_ROW_LABELS, lab['rows'])):
        ws.cell(row=2 + r, column=1, value=label)
        for k, v in enumerate(vals):
            ws.cell(row=2 + r, column=2 + k, value=float(v))
    _autosize(ws, min_width=10)


def write_deltae_sheet(ws, trials):
    _write_df(ws, trials_to_dataframe(trials))
    _autosize(ws, min_width=9)


def _material_tokens(materials):
    toks = set()
    for m in materials:
        toks.update(x for x in re.split(r'[\s_()]+', m) if x)
    return toks


def fmd_label_conflict(color, file, label, resin, materials):
    """Error text when an FMD's label and its declared resin family disagree ('Citrine XE
    GARMIN_FMD.png' declaring GRIVORY GVX-5H), else None. Such an FMD is left out: which one is
    right is for the user to sort out."""
    family = resin_family(resin, materials)
    if not label or not family or family.upper() in label.upper().split():
        return None
    fams = _family_tokens(m for m in materials if m.lower() != 'band')
    measured = f" ({color} was measured on {', '.join(fams)})" if fams else ''
    return f"{file} is labelled {label} but declares {resin}{measured}. Check the file and re-upload."


# ---------------------------------------------------------------------------
# iColor job files (.jb5): spectra (default source), LAB / ΔE / MI (backup and cross-check)
# ---------------------------------------------------------------------------

JOB_CHECK_TOL = 0.1      # Overview vs job-file value: a larger difference is reported
JOB_MATCH_TOL = 0.05     # value match: D65 DE* and the three MIs all this close
_REF_MATERIALS = ('ref', 'reference', 'standard', 'std')   # the standard's screenshot, by material


def read_job(data):
    """`jb5.read_jb5` that never raises: (job, None), or (None, reason) for an unreadable job or
    one without samples."""
    try:
        job = jb5mod.read_jb5(data)
    except Exception as e:
        return None, f"could not read the job file ({e})"
    if job.standard is None:
        return None, '; '.join(job.warnings) or 'no measured samples in the job file'
    return job, None


def jb5_samples_color(data, colors):
    """The color (one of `colors`) that most of a job's sample names start with, or None."""
    job, _ = read_job(data)
    if job is None:
        return None
    votes = Counter(match_color_name(s.name, colors)[0] for s in [job.standard] + job.trials)
    votes.pop(None, None)
    top = votes.most_common(2)
    if not top or (len(top) > 1 and top[1][1] == top[0][1]):
        return None
    return top[0][0]


def load_color_job(names, data_of):
    """
    One job from a color's .jb5 files: (job or None, warnings, names used). The first readable
    job gives the standard; later jobs add the trials it lacks (a job measured against another
    standard is left out: its ΔE values would not compare).
    """
    job, warns, used = None, [], []
    for n in names:
        j, err = read_job(data_of[n])
        if j is None:
            warns.append(f"{n}: {err}; the screenshots are used instead")
            continue
        if job is None:
            job = jb5mod.Jb5Job(standard=j.standard, trials=list(j.trials))
        elif not np.allclose(j.standard.reflectance, job.standard.reflectance, atol=0.01):
            warns.append(f"{n}: measured against {j.standard.name}, not {job.standard.name} as {used[0]}; "
                         f"not used")
            continue
        else:
            have = {t.name for t in job.trials}
            job.trials += [t for t in j.trials if t.name not in have]
        used.append(n)
    return job, warns, used


def _sample_material(name, color):
    """The material a job sample's name gives within `color`: 'DuskBlue_XE_R1_T2' -> 'XE R1 T2',
    'RoseMauveT2_GVX_GT11005' -> 'T2 GVX GT11005', 'PrupleMauve_Band' -> 'Band'."""
    head = re.split(r'[\s_]+', name.strip(), maxsplit=1)[0]
    if match_color_name(name, [color])[0]:
        rest = _after_color(name, color)
    elif is_color_typo(head, color):
        rest = _after_color(name, head)
    else:
        rest = re.sub(r'[\s_]+', ' ', name).strip()
    return 'Band' if rest.lower() == 'band' else rest


def _tag_keys(text):
    """
    Token sets a sample and a screenshot material are matched by (order, case, '_' and
    parentheses ignored): (all tokens, tokens without single-letter tags). Single-letter tags are
    a screenshot's '(A)' / '(R)' and a job name's trailing '_R' / '_A':
    'R1 T4 (R) XE' -> ({r1, t4, r, xe}, {r1, t4, xe}); 'XE R1 T4 R' -> the same.
    """
    inner = ' '.join(re.findall(r'\(([^)]*)\)', text))
    outer = [x.lower() for x in re.split(r'[\s_()]+', re.sub(r'\([^)]*\)', ' ', text)) if x]
    tags = [x.lower() for x in re.split(r'[\s_()]+', inner) if x]
    full = frozenset(outer + tags)
    loose = [x for x in tags if len(x) > 1]
    if not tags and len(outer) > 1 and len(outer[-1]) == 1 and outer[-1].isalpha():
        outer = outer[:-1]
    return full, frozenset(outer + loose)


def job_spectral_columns(color, job, materials):
    """
    Where a job's samples go in `color`'s spectral sheet: ([(sample, column, screenshot name or
    None)], notes). `materials` maps the color's spectral screenshots to their materials.

    - The standard takes the reference screenshot's column: material 'Ref' (or 'Reference',
      'Standard', 'Std'), else the screenshot whose material is part of the standard's name
      ('Coloro' for 'Coloro_122-40-14'); 'Housing (Ref)' when there is none.
    - A trial takes the column of the screenshot with the same tokens (`_tag_keys`: exact first,
      then without single-letter tags), when that match is unique; else a column named from the
      sample ('Housing (XE R1 T4 R)').
    """
    free = OrderedDict(materials)
    shot_keys = {n: _tag_keys(m) for n, m in free.items()}
    ref = next((n for key in _REF_MATERIALS for n, m in free.items() if m.lower() == key), None)
    if ref:
        del free[ref]
    trials = [(t, _sample_material(t.name, color)) for t in job.trials]
    keys = {t.name: _tag_keys(m) for t, m in trials}
    shot_of = {}
    for level in (0, 1):
        for t, _ in trials:
            if t.name in shot_of:
                continue
            k = keys[t.name][level]
            hits = [n for n in free if shot_keys[n][level] == k]
            rivals = [u for u, _ in trials if u.name not in shot_of and u is not t and keys[u.name][level] == k]
            if len(hits) == 1 and not rivals:
                shot_of[t.name] = hits[0]
                del free[hits[0]]
    if ref is None:
        std = {x.lower() for x in re.split(r'[\s_]+', job.standard.name) if x}
        cands = [n for n in free if shot_keys[n][0] <= std]
        if len(cands) == 1:
            ref = cands[0]
            del free[ref]

    taken = {_spectral_column(m).lower() for m in free.values()}       # screenshots still read
    out, notes = [], []

    def place(sample, column, shot):
        if column.lower() in taken:
            column = _spectral_column(re.sub(r'[\s_]+', ' ', sample.name).strip())
        taken.add(column.lower())
        out.append((sample, column, shot))

    place(job.standard, _spectral_column(materials[ref]) if ref else 'Housing (Ref)', ref)
    for t, material in trials:
        shot = shot_of.get(t.name)
        place(t, _spectral_column(materials[shot] if shot else material), shot)
        if not shot:
            notes.append(f"{t.name}: no screenshot of this sample; spectra from the job file as "
                         f"'{out[-1][1]}'")
    return out, notes


def job_spectra_frame(sample, start_wl, end_wl, interval):
    """A job sample's reflectance as the screenshot path gives it: WL / Value rows over the
    requested range (within the stored 360-780 nm), 2 decimals."""
    wls = [w for w in range(int(start_wl), int(end_wl) + 1, int(interval))
           if jb5mod.FULL_WL[0] <= w <= jb5mod.FULL_WL[-1]]
    return pd.DataFrame({'WL (nm)': wls, 'Value': [round(float(v), 2) for v in sample.at(wls)]})


def _value_key(trial):
    """D65 DE* and MI-(1,2..4) of a trial dict, or None if any is missing."""
    d65 = trial['rows'].get('D65') or {}
    vals = [d65.get(c) for c in ['DE*'] + MI_COLS]
    return None if any(v is None for v in vals) else [float(v) for v in vals]


def _match_trials(trials, rec):
    """Overview trial index -> job sample name: by name (case, spaces and '_' ignored), then by
    values (the one job sample whose D65 DE* and MIs are all within JOB_MATCH_TOL)."""
    by_key = {}
    for n in rec:
        by_key.setdefault(_color_key(n), n)
    match = {}
    for i, t in enumerate(trials):
        n = by_key.get(_color_key(t['name']))
        if n and n not in match.values():
            match[i] = n
    cands = {}
    for i, t in enumerate(trials):
        ov = _value_key(t)
        if i in match or ov is None:
            continue
        cands[i] = [n for n, r in rec.items() if n not in match.values()
                    and all(abs(a - b) <= JOB_MATCH_TOL + 1e-9 for a, b in zip(ov, _value_key(r)))]
    for i, hits in cands.items():
        if len(hits) == 1 and sum(hits[0] in h for h in cands.values()) == 1:
            match[i] = hits[0]
    return match


def _differs(a, b):
    return a is not None and b is not None and round(abs(float(a) - float(b)), 2) > JOB_CHECK_TOL


def reconcile_with_job(trials, lab, job):
    """
    The Overview's trials and LAB checked against, and completed from, the values recomputed
    from the job (`jb5.trial_rows`, `jb5.lab_table`). Returns (trials, lab, warnings, info).

    - Each Overview trial is matched to a job sample (`_match_trials`) and takes the job's name
      (the Overview can be stale); its DE* and MIs are cross-checked (> JOB_CHECK_TOL reported)
      and its missing rows / values are filled from the job.
    - Job samples the Overview lacks are added; LAB comes from the job when the Overview has none,
      else its L*, a*, b* are cross-checked.
    `info`: {'lab': 'job' | None, 'trials_job': added, 'trials_filled': completed, 'renamed': n}.
    """
    std = job.standard
    rec = OrderedDict((s.name, jb5mod.trial_rows(std, s)) for s in job.trials)
    match = _match_trials(trials, rec)
    warns, out = [], []
    info = {'lab': None, 'trials_job': 0, 'trials_filled': 0, 'renamed': 0}
    for i, t in enumerate(trials):
        n = match.get(i)
        if n is None:
            warns.append(f"trial '{t['name']}' (Overview) is not in the job file; kept as read")
            out.append(t)
            continue
        if t['name'] != n:
            warns.append(f"Overview names {t['name']}; the job file names it {n}; used {n}")
            info['renamed'] += 1
        rows, filled = {}, 0
        for lbl in ILLUMINANTS:
            orow, jrow = t['rows'].get(lbl), rec[n]['rows'][lbl]
            row = dict(orow or {})
            for c in ['DE*'] + (MI_COLS if lbl == 'D65' else []):
                if orow is not None and _differs(orow.get(c), jrow.get(c)):
                    warns.append(f"{n} / {lbl}: {c} is {float(orow[c]):.2f} in the Overview but "
                                 f"{float(jrow[c]):.2f} recomputed from the job file; check the Overview reading")
            for c, v in jrow.items():
                if row.get(c) is None:
                    row[c] = v
                    filled += 1
            rows[lbl] = row
        t = dict(t, name=n, rows=rows)
        if filled:
            t['complete'] = True
            info['trials_filled'] += 1
            warns.append(f"{n}: {filled} value(s) missing from the Overview recomputed from the job file")
        out.append(t)
    for n, r in rec.items():
        if n not in match.values():
            out.append(r)
            info['trials_job'] += 1
            warns.append(f"{n}: not in the Overview; ΔE / MI recomputed from the job file")

    jl = jb5mod.lab_table(std)
    if lab is None:
        lab, info['lab'] = jl, 'job'
        warns.append(f"LAB: recomputed from the job file (standard {std.name})")
    else:
        for lbl, orow, jrow in zip(LAB_ROW_LABELS, lab['rows'], jl['rows']):
            for k, c in enumerate(LAB_COLUMNS[:3]):
                if _differs(orow[k], jrow[k]):
                    warns.append(f"LAB {lbl} {c} is {float(orow[k]):.2f} in the Overview but {jrow[k]:.2f} "
                                 f"recomputed from the job file; check the Overview reading")
        if not lab.get('standard_name'):
            lab = dict(lab, standard_name=std.name)
    return out, lab, warns, info


def describe_sources(src):
    """One line on where a color's data came from, e.g. 'Spectra: job file (13), screenshots (0)
    · LAB/ΔE: overview, 2 trials from the job file'."""
    if src.get('job'):
        spectra = f"Spectra: job file ({src['spectra_job']}), screenshots ({src['spectra_shots']})"
    else:
        spectra = f"Spectra: screenshots ({src['spectra_shots']})"
    extras = [x for x in (
        'LAB' if src.get('lab') == 'job' else '',
        f"{src['trials_job']} trial{'s' * (src['trials_job'] != 1)}" if src.get('trials_job') else '',
        f"gaps in {src['trials_filled']} trial{'s' * (src['trials_filled'] != 1)}" if src.get('trials_filled') else '',
    ) if x]
    if src.get('overview'):
        lab = 'LAB/ΔE: overview' + (f", {', '.join(extras)} from the job file" if extras else '')
    elif extras:
        lab = 'LAB/ΔE: job file'
    else:
        lab = 'LAB/ΔE: none'
    return f"{spectra} · {lab}"


def build_color_workbooks(files, start_wl=360, end_wl=750, interval=10, online_cas=True,
                          progress=None, cas_lookup_fn=None, search_fmd=True, search_spectra=False,
                          search_overview=False, on_color=None):
    """
    Processes queued files ({'name': str, 'bytes': bytes}) into one workbook per color.
    `on_color(color, ColorResult)`, if given, is called as each color's workbook is finished.

    Sheet order per workbook: <Color> (spectra), LAB, DeltaE, FMD_<Material>...; empty
    sheets are omitted. Also returns the legacy combined workbook (spectra sheets only).

    Files whose name places them nowhere are searched by content for the enabled kinds
    (`plan_queue`). Byte-identical FMDs of one color give one sheet. An FMD whose label and
    declared resin disagree is left out with an error in `result.errors` (`fmd_label_conflict`).

    A color's job file (.jb5) gives the spectra of its samples (`job_spectral_columns`); their
    screenshots are not read. The Overview stays the source of LAB / ΔE / MI; the job fills what
    it lacks and cross-checks the rest (`reconcile_with_job`). Each step is reported in the
    color's warnings and summed up in `ColorResult.sources`.
    """
    import openpyxl

    result = BuildResult()
    plan = plan_queue(files, search_fmd=search_fmd, search_spectra=search_spectra,
                      search_overview=search_overview)
    data_of = {}
    for f in files:
        data_of.setdefault(f['name'], f['bytes'])
    by_name = OrderedDict((q, data_of[n]) for q, n in plan.names.items())
    originals = {q: n for q, n in plan.names.items() if q != n}     # found by content -> file name
    typos = []
    groups = plan.groups(typos)
    result.skipped += len(data_of) - len(set(plan.names.values()))
    color_notes = {}
    for color, note in plan.notes:
        if color in groups:
            color_notes.setdefault(color, []).append(note)
        else:
            result.warnings.append(note)

    total = sum(len(g['materials']) + len(g['overviews']) + len(g['fmd']) + len(g['jb5'])
                for g in groups.values()) or 1
    done = 0

    def tick(label):
        nonlocal done
        done += 1
        if progress:
            progress(done / total, label)

    finished = None
    for color, g in groups.items():
        if on_color and finished is not None:
            on_color(finished, result.colors[finished])
        finished = color
        cr = ColorResult(color=color)
        result.colors[color] = cr
        cr.warnings.extend(color_notes.get(color, []))
        cr.warnings.extend(f"{n}: '{typed}' looks like a typo of {c}; grouped under {c}"
                           for n, typed, c in typos if c == color)

        # --- job file: spectra of its samples ---
        frames, covered, n_job = [], set(), 0
        job, job_warns, job_used = load_color_job(list(g['jb5']), by_name)
        cr.warnings.extend(job_warns)
        result.processed += len(job_used)
        result.skipped += len(g['jb5']) - len(job_used)
        for name in g['jb5']:
            tick(name)
        if job is not None:
            placed, notes = job_spectral_columns(color, job, g['materials'])
            cr.warnings.extend(notes)
            n_job = len(placed)
            for sample, column, shot in placed:
                frames.append((column, job_spectra_frame(sample, start_wl, end_wl, interval)))
                if shot:
                    covered.add(shot)

        # --- spectra screenshots (samples the job file lacks) ---
        for name, material in g['materials'].items():
            if name in covered:                                      # the job file has it: no OCR
                result.processed += 1
                tick(name)
                continue
            spec_warn = []
            df, ok = extract_data_from_image(by_name[name], start_wl, end_wl, interval, spec_warn)
            cr.warnings.extend(f"{name}: {w}" for w in spec_warn)
            if ok and not df.empty:
                frames.append((_spectral_column(material), df))
                result.processed += 1
            else:
                result.skipped += 1
            tick(name)
        cr.spectra = _merge_spectra(frames)

        # --- overview pages ---
        pages = []
        for name, page_no in sorted(g['overviews'].items(), key=lambda kv: (kv[1], kv[0])):
            page = extract_overview(by_name[name], color)
            pages.append(page)
            cr.cut_rows += page.cut_rows
            for k, v in page.stats.items():
                if isinstance(v, (int, float)):
                    cr.stats[k] = cr.stats.get(k, 0) + v
            cr.warnings.extend(f"{name}: {w}" for w in page.warnings)
            if page.found or page.lab:
                result.processed += 1
            else:
                result.skipped += 1
            tick(name)
        cr.overview_pages = len(pages)
        if pages:
            trials, lab, warns = merge_overview_pages(pages, _material_tokens(g['materials'].values()))
            cr.trials, cr.lab = trials, lab
            cr.warnings.extend(warns)
            if lab is None:
                issues = [p.lab_issue for p in pages if p.lab_issue]
                cr.lab_issue = issues[0] if issues else 'LAB table not found'
                if job is None:
                    cr.warnings.append(f"LAB missing: {cr.lab_issue}")
        n_overview = len(cr.trials)
        info = {}
        if job is not None:
            cr.trials, cr.lab, warns, info = reconcile_with_job(cr.trials, cr.lab, job)
            if info['lab'] and cr.lab_issue:
                warns = [f"LAB: the Overview has none ({cr.lab_issue})"] + warns
            cr.warnings.extend(warns)
        cr.sources = {
            'job': job is not None,
            'spectra_job': n_job,
            'spectra_shots': len(frames) - n_job,
            'overview': bool(pages),
            'lab': 'job' if info.get('lab') else ('overview' if cr.lab else None),
            'trials_overview': n_overview,
            'trials_job': info.get('trials_job', 0),
            'trials_filled': info.get('trials_filled', 0),
            'renamed': info.get('renamed', 0),
        }

        # --- workbook ---
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        if cr.spectra is not None:
            ws = wb.create_sheet(safe_sheet_name(color))
            _write_df(ws, cr.spectra)
            cr.sheets.append(ws.title)
        if cr.lab:
            ws = wb.create_sheet(safe_sheet_name('LAB', wb.sheetnames))
            write_lab_sheet(ws, cr.lab)
            cr.sheets.append(ws.title)
        if cr.trials:
            ws = wb.create_sheet(safe_sheet_name('DeltaE', wb.sheetnames))
            write_deltae_sheet(ws, cr.trials)
            cr.sheets.append(ws.title)
        housing = _family_tokens(m for m in g['materials'].values() if m.lower() != 'band')
        seen = {}                                                    # FMD bytes -> file name
        for name, label in sorted(g['fmd'].items(), key=lambda kv: kv[0] in originals):
            supplier = g.get('fmd_suppliers', {}).get(name, '')
            source = originals.get(name, name)
            data = by_name[name]
            if data in seen:
                cr.warnings.append(f"{source}: identical to '{seen[data]}'; skipped (no second FMD sheet)")
                result.skipped += 1
                tick(name)
                continue
            seen[data] = source
            is_image = name.lower().endswith(IMAGE_EXTS)
            title = None
            try:
                table = extract_fmd_image(data) if is_image else None
                resin = fmd_resin(data, name, table=table)
                error = fmd_label_conflict(color, source, label, resin, g['materials'].values())
                if error:                                            # left out; the user decides
                    cr.errors.append(error)
                    result.errors.append(error)
                    result.skipped += 1
                    tick(name)
                    continue
                # sheet material: the label, else the declared resin's family, else the color's
                # only housing material
                material = label or resin_family(resin, g['materials'].values()) \
                    or (housing[0] if len(housing) == 1 else '')
                title = fmd_sheet_title(material, supplier, wb.sheetnames)
                if is_image:
                    warns = add_fmd_image_sheet(wb, data, title, supplier=supplier, source_name=source,
                                                online_cas=online_cas, cas_lookup_fn=cas_lookup_fn, table=table)
                else:
                    warns = add_fmd_sheet(wb, data, title, online_cas=online_cas, cas_lookup_fn=cas_lookup_fn)
                cr.warnings.extend(warns)
                cr.fmd_sheets.append(title)
                cr.sheets.append(title)
                result.processed += 1
            except Exception as e:
                if title in wb.sheetnames:
                    wb.remove(wb[title])
                what = 'FMD image' if is_image else 'FMD workbook'
                cr.warnings.append(f"{source}: could not read {what} ({e})")
                result.skipped += 1
            tick(name)
        if wb.sheetnames:
            buf = io.BytesIO()
            wb.save(buf)
            result.workbooks[color] = buf.getvalue()

    # --- legacy combined workbook (spectra only) ---
    if on_color and finished is not None:
        on_color(finished, result.colors[finished])
    spectra_colors = [c for c, cr in result.colors.items() if cr.spectra is not None]
    if spectra_colors:
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        for c in sorted(spectra_colors):
            ws = wb.create_sheet(safe_sheet_name(c, wb.sheetnames))
            _write_df(ws, result.colors[c].spectra)
        buf = io.BytesIO()
        wb.save(buf)
        result.combined_xlsx = buf.getvalue()
    return result


def make_zip(workbooks):
    """Zips {color: xlsx_bytes} as '<Color>.xlsx' files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for color, data in workbooks.items():
            fname = re.sub(r'[\\/:*?"<>|]', '_', color) + '.xlsx'
            zf.writestr(fname, data)
    return buf.getvalue()
