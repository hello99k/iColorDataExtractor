"""
Headless tests for the iColor extraction pipeline.

Run either with pytest:
    pytest -q tests/
or as a script (prints the per-color report and writes the sample zip):
    python tests/test_extract.py

Environment variables
    ICOLOR_DATA_DIR  folder with one sub-folder of screenshots per color
                     (default: ../data/zip10-20 next to this repo)
    ICOLOR_EXAMPLE   reference workbook (default: ../data/oliveexample.xlsx)
    ICOLOR_OUT_DIR   where the sample output zip / FMD fixture are written
                     (default: <tmp>/icolor_test_output)
"""

import glob
import io
import os
import sys
import tempfile
import time
import zipfile
from functools import lru_cache

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)

import extractor as ex  # noqa: E402
import cas_lookup  # noqa: E402

DATA_DIR = os.environ.get('ICOLOR_DATA_DIR', os.path.join(APP_DIR, '..', 'data', 'zip10-20'))
EXAMPLE = os.environ.get('ICOLOR_EXAMPLE', os.path.join(APP_DIR, '..', 'data', 'oliveexample.xlsx'))
OUT_DIR = os.environ.get('ICOLOR_OUT_DIR', os.path.join(tempfile.gettempdir(), 'icolor_test_output'))


def _skip_if_missing(path):
    if not os.path.exists(path):
        try:
            import pytest
            pytest.skip(f"{path} not available")
        except ImportError:
            raise SystemExit(f"{path} not available")


# ---------------------------------------------------------------------------
# Ground truth, read off the screenshots by eye
# ---------------------------------------------------------------------------

def _rows(*rows):
    """(DL, Da, Db, DC, DH, DE[, MI12, MI13, MI14]) tuples -> list of dict rows."""
    out = []
    for r in rows:
        d = dict(zip(['DL*', 'Da*', 'Db*', 'DC*', 'DH*', 'DE*'], r[:6]))
        if len(r) > 6:
            d.update(zip(ex.MI_COLS, r[6:]))
        out.append(d)
    return out


TRUTH = {
    'SkyBlue': {
        'lab': ('Coloro_122-72-07', [[75.68, -2.69, -9.33, 9.71, 253.92], [74.81, -2.48, -10.66, 10.94, 256.91],
                                      [74.62, -1.77, -11.15, 11.29, 260.96], [74.38, -3.16, -10.73, 11.19, 253.60]]),
        'trials': {
            'SkyBlue_XE': _rows(('-2.31 D', '0.98 R', '-0.18 B', '-0.05 D', '1.00 R', 2.51, 0.54, 0.51, 0.84),
                                ('-2.17 D', '0.49 R', '-0.34 B', '0.23 B', '0.54 R', 2.25),
                                ('-2.09 D', '0.58 R', '0.04 Y', '-0.12 D', '0.57 R', 2.17),
                                ('-2.07 D', '0.56 R', '-0.88 B', '0.71 B', '0.76 R', 2.32)),
            'SkyBlue_Band': _rows(('-1.62 D', '0.53 R', '0.33 Y', '-0.46 D', '0.43 R', 1.74, 1.53, 0.44, 1.21),
                                  ('-1.81 D', '1.96 R', '-0.16 B', '-0.11 D', '1.96 R', 2.68),
                                  ('-1.63 D', '0.96 R', '0.41 Y', '-0.51 D', '0.91 R', 1.94),
                                  ('-1.48 D', '1.29 R', '-0.60 B', '0.30 B', '1.39 R', 2.06)),
        },
        'n_trials': 2,
    },
    'Melon': {
        'lab': ('Coloro_24-80-25', [[84.04, 20.29, 31.52, 37.49, 57.23], [87.07, 15.96, 36.17, 39.53, 66.19],
                                     [87.60, 12.92, 36.91, 39.11, 70.71], [88.63, 17.02, 40.83, 44.24, 67.37]]),
        'trials': {
            'Melon_Band': _rows(('-4.47 D', '-2.04 G', '-3.39 B', '-3.96 D', '-0.13 R', 5.97, 5.60, 4.88, 5.82),
                                ('-4.42 D', '3.50 R', '-2.56 B', '-0.70 D', '-4.28 R', 6.19),
                                ('-6.57 D', '1.40 R', '-6.14 B', '-5.17 D', '-3.60 R', 9.10),
                                ('-5.51 D', '2.72 R', '-6.56 B', '-4.69 D', '-5.34 R', 8.99)),
        },
        'n_trials': 1,
    },
    'FernGreen': {
        'lab': ('Coloro 056-56-16', [[59.42, -12.59, 25.97, 28.86, 115.87], [59.15, -8.61, 27.17, 28.50, 107.58],
                                      [59.16, -8.77, 27.24, 28.62, 107.85], [59.29, -5.87, 26.16, 26.81, 102.64]]),
        'trials': {
            'FernGreen_GVX': _rows(('5.28 L', '0.84 R', '-2.03 B', '-2.19 D', '0.14 G', 5.71, 4.20, 1.92, 2.78),
                                   ('6.29 L', '-3.16 G', '-1.21 B', 0.00, '3.38 G', 7.14),
                                   ('5.64 L', '-1.00 G', '-2.46 B', '-1.98 D', '1.77 G', 6.24),
                                   ('5.48 L', '-1.92 G', '-2.23 B', '-1.64 D', '2.44 G', 6.22)),
            'FernGreen_Band': _rows(('6.34 L', '1.88 R', '-1.07 B', '-1.75 D', '-1.26 Y', 6.70, 5.63, 2.55, 4.02),
                                    ('7.68 L', '-3.46 G', '0.13 Y', '1.35 B', '3.19 G', 8.43),
                                    ('7.63 L', '-0.02 G', '0.04 Y', '0.05 B', 0.01, 7.63),
                                    ('7.08 L', '-2.06 G', '-0.74 B', '-0.18 D', '2.18 G', 7.41)),
        },
        'n_trials': 2,
    },
    'DuskBlue': {
        'lab': ('Coloro_122-40-14', [[43.40, -1.01, -17.03, 17.06, 266.61], [41.92, -2.26, -20.19, 20.32, 263.62],
                                      [41.90, -0.85, -20.18, 20.20, 267.58], [41.53, -3.99, -20.28, 20.67, 258.86]]),
        'order': ['DuskBlue_GVX_R1_T2', 'DuskBlue_GVX_R1_T3', 'DuskBlue_GVX_R1_T4_R', 'DuskBlue_GVX_R2_T1',
                  'DuskBlue_GVX_R3_T2_R', 'DuskBlue_GVX_R3_T3_A', 'DuskBlue_GVX_R3_T4', 'DuskBlue_GVX_R3_T5',
                  'DuskBlue_Al_B2', 'DuskBlue_Al_B3', 'DuskBlue_Al_C2', 'DuskBlue_Al_B1', 'DuskBlue_Al_A2'],
        'd65': {
            'DuskBlue_GVX_R1_T2': ('-9.24 D', '1.38 R', '-1.22 B', '1.20 B', '1.40 R', 9.42, 0.96, 0.29, 0.60),
            'DuskBlue_GVX_R1_T3': ('-8.86 D', '0.95 R', '-2.09 B', '2.06 B', '1.01 R', 9.15, 0.87, 0.49, 0.54),
            'DuskBlue_GVX_R1_T4_R': ('-8.06 D', '1.16 R', '-2.48 B', '2.45 B', '1.22 R', 8.52, 0.88, 0.53, 0.64),
            'DuskBlue_GVX_R2_T1': ('-4.77 D', '-0.48 G', '-4.13 B', '4.15 B', '-0.21 G', 6.32, 0.77, 1.21, 1.12),
            'DuskBlue_GVX_R3_T2_R': ('-4.14 D', '0.36 R', '-0.85 B', '0.84 B', '0.40 R', 4.24, 1.37, 0.58, 0.37),
            'DuskBlue_GVX_R3_T3_A': ('-4.19 D', '0.85 R', '-0.55 B', '0.52 B', '0.87 R', 4.31, 1.48, 0.44, 0.60),
            'DuskBlue_GVX_R3_T4': ('-4.65 D', '-0.38 G', '-3.88 B', '3.89 B', '-0.13 G', 6.07, 0.77, 1.16, 0.99),
            'DuskBlue_GVX_R3_T5': ('-5.08 D', '-0.69 G', '-2.98 B', '3.02 B', '-0.47 G', 5.93, 0.90, 1.10, 0.73),
            'DuskBlue_Al_B2': ('-14.53 D', '0.33 R', '3.27 Y', '-3.29 D', '0.15 R', 14.89, 1.11, 0.16, 1.48),
            'DuskBlue_Al_B3': ('-16.90 D', '0.41 R', '3.15 Y', '-3.17 D', '0.25 R', 17.19, 1.08, 0.19, 1.41),
            'DuskBlue_Al_C2': ('-13.97 D', '0.44 R', '3.34 Y', '-3.36 D', '0.26 R', 14.37, 1.09, 0.11, 1.46),
            'DuskBlue_Al_B1': ('-11.05 D', '-0.28 G', '3.33 Y', '-3.30 D', '-0.53 G', 11.54, 1.08, 0.32, 1.69),
            'DuskBlue_Al_A2': ('-13.53 D', '-0.06 G', '3.05 Y', '-3.04 D', '-0.27 G', 13.87, 1.11, 0.32, 1.57),
        },
        'sub': {  # (trial, illuminant) -> row
            ('DuskBlue_GVX_R1_T2', 'TL84-10'): ('-8.81 D', '2.03 R', '-0.67 B', '0.54 B', '2.06 R', 9.06),
            ('DuskBlue_GVX_R3_T2_R', 'TL84-10'): ('-3.57 D', '1.27 R', 0.00, '-0.10 D', '1.26 R', 3.79),
            ('DuskBlue_GVX_R3_T3_A', 'TL84-10'): ('-3.54 D', '1.77 R', '0.42 Y', '-0.54 D', '1.74 R', 3.99),
            ('DuskBlue_Al_A2', 'LEDB2-10'): ('-13.46 D', '1.50 R', '2.84 Y', '-3.05 D', '0.99 R', 13.84),
        },
        'n_trials': 13,
    },
    'RoseMauve': {
        'lab': None,   # the middle table is the 'DL* | Da | Db | DE* | MI' variant on both pages
        'order': ['RoseMauveT2_GVX_GT11005', 'RoseMauveT2_GVX_GT11010', 'RoseMauveT2_GVX_GT11015',
                  'RoseMauveT3_GVX_GT11005', 'RoseMauveT3_GVX_GT11010', 'RoseMauveT3_GVX_GT11015',
                  'RoseMauveT5_GVX_GT11010', 'RoseMauveT5_GVX_GT11005', 'RoseMauveT5_GVX_GT11015'],
        'd65': {
            'RoseMauveT2_GVX_GT11010': (-0.00, '-3.57 G', '-1.10 B', '-3.73 D', '0.17 Y', 3.74, 4.95, 3.88, 5.31),
            'RoseMauveT5_GVX_GT11015': ('-1.11 D', '-1.58 G', '0.34 Y', '-1.36 D', '0.88 Y', 1.96, 5.43, 3.85, 5.35),
        },
        'sub': {
            ('RoseMauveT2_GVX_GT11005', 'TL84-10'): (0.00, '0.87 R', '1.70 Y', '1.52 B', '1.15 Y', 1.91),
            ('RoseMauveT3_GVX_GT11010', 'TL84-10'): ('0.02 L', '0.97 R', '3.69 Y', '2.59 B', '2.80 Y', 3.81),
            ('RoseMauveT3_GVX_GT11015', 'TL84-10'): (0.01, '1.11 R', '4.00 Y', '2.88 B', '2.99 Y', 4.15),
        },
        'n_trials': 9,
    },
    'OliveGreen': {
        'sub': {
            ('OliveGreen_Band', 'TL84-10'): ('7.17 L', '0.56 R', '0.22 Y', '0.22 B', '-0.56 R', 7.20),
            ('OliveGreen_Band', 'F02-10 (CWF)'): ('7.20 L', '-0.03 G', '0.32 Y', '0.32 B', 0.02, 7.20),
        },
        'n_trials': 2,
    },
    'BrightWhite': {
        'lab': ('NCS S 052-B50G', [[93.85, -2.45, 0.29, 2.47, 173.15], [93.69, -1.98, -0.25, 2.00, 187.15],
                                    [93.58, -1.68, -0.18, 1.68, 186.04], [93.53, -1.51, -1.15, 1.90, 217.35]]),
        'd65': {'BrightWhite_Band': ('-2.98 D', '0.74 R', '-1.43 B', '-0.41 D', '1.56 B', 3.39, 0.21, 0.21, 0.84)},
        'n_trials': 2,
    },
    'Rust': {
        'lab': ('Coloro 017-42-20', [[45.58, 28.37, 23.86, 37.07, 40.06], [47.79, 27.37, 27.70, 38.94, 45.35],
                                      [47.51, 20.34, 27.19, 33.95, 53.19], [49.86, 25.40, 31.47, 40.45, 51.10]]),
        'n_trials': 2,
    },
}
EXPECTED_TRIALS = {'BrightWhite': 2, 'Citrine': 2, 'Citron': 2, 'DuskBlue': 13, 'FernGreen': 2, 'Melon': 1,
                   'MineralWhite': 2, 'OliveDrab': 3, 'OliveGreen': 2, 'PastelPink': 2, 'Pink': 1,
                   'PurpleMauve': 1, 'Raspberry': 0, 'RoseMauve': 9, 'Rust': 2, 'SkyBlue': 2, 'SportBlue': 1}
EXPECTED_NO_LAB = {'RoseMauve', 'Raspberry'}


# ---------------------------------------------------------------------------
# FMD fixture: the reference FMD_XE sheet without its CAS Name column
# ---------------------------------------------------------------------------

def make_fmd_fixture(out_path, example=EXAMPLE, sheet='FMD_XE'):
    """Copies `sheet` into a new workbook, deleting the CAS Name column (K), styles kept."""
    from copy import copy
    from openpyxl.utils import get_column_letter
    src = openpyxl.load_workbook(example)[sheet]
    cas_row, cas_col = ex._find_cas_header(src)
    drop = cas_col + 1
    assert src.cell(cas_row, drop).value == 'CAS Name'
    wb = openpyxl.Workbook()
    dst = wb.active
    dst.title = 'Sheet1'

    def m(c):
        return c - 1 if c > drop else c
    for row in src.iter_rows():
        for c in row:
            if c.column == drop:
                continue
            d = dst.cell(row=c.row, column=m(c.column), value=c.value)
            ex._copy_style(c, d)
    for key, dim in src.column_dimensions.items():
        for ci in range(dim.min or 1, (dim.max or dim.min or 1) + 1):
            if ci == drop:
                continue
            dst.column_dimensions[get_column_letter(m(ci))].width = dim.width
    for ri, dim in src.row_dimensions.items():
        dst.row_dimensions[ri].height = dim.height
    for dv in src.data_validations.dataValidation:
        ndv = copy(dv)
        ndv.sqref = ex._shift_range(str(dv.sqref), drop, -1)
        dst.add_data_validation(ndv)
    for cf in src.conditional_formatting:
        for rule in cf.rules:
            rule = copy(rule)
            rule.formula = [ex._shift_formula(f, drop, -1) for f in rule.formula]
            dst.conditional_formatting.add(ex._shift_range(str(cf.sqref), drop, -1), rule)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wb.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Full pipeline run (cached so several tests can share it)
# ---------------------------------------------------------------------------

def _load_files():
    files = []
    for folder in sorted(glob.glob(os.path.join(DATA_DIR, '*'))):
        for p in sorted(glob.glob(os.path.join(folder, '*'))):
            name = os.path.basename(p)
            if name.lower().endswith(ex.IMAGE_EXTS) or ex.is_fmd_filename(name):
                with open(p, 'rb') as fh:
                    files.append({'name': name, 'bytes': fh.read()})
    return files


@lru_cache(maxsize=1)
def run_pipeline():
    _skip_if_missing(DATA_DIR)
    files = _load_files()
    fixture = os.path.join(OUT_DIR, 'fmd_test', 'OliveDrab XE_FMD.xlsx')
    if os.path.exists(EXAMPLE):
        make_fmd_fixture(fixture)
        with open(fixture, 'rb') as fh:
            files.append({'name': os.path.basename(fixture), 'bytes': fh.read()})
    t0 = time.time()
    result = ex.build_color_workbooks(files, online_cas=False)
    elapsed = time.time() - t0
    os.makedirs(OUT_DIR, exist_ok=True)
    zip_path = os.path.join(OUT_DIR, 'iColor_workbooks.zip')
    with open(zip_path, 'wb') as fh:
        fh.write(ex.make_zip(result.workbooks))
    if result.combined_xlsx:
        with open(os.path.join(OUT_DIR, 'iColor_combined_legacy.xlsx'), 'wb') as fh:
            fh.write(result.combined_xlsx)
    return result, zip_path, elapsed


def _trial_map(cr):
    return {t['name']: t for t in cr.trials}


def _cmp(actual, expected):
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return abs(actual - expected) < 1e-9
    return actual == expected


def check_row(where, row, expected, errors):
    for col, exp in expected.items():
        got = row.get(col)
        if not _cmp(got, exp):
            errors.append(f"{where} {col}: got {got!r}, expected {exp!r}")


def spot_check(result):
    """Compares the pipeline output against TRUTH and the reference workbook. Returns error list."""
    errors = []
    for color, truth in TRUTH.items():
        cr = result.colors.get(color)
        if cr is None:
            errors.append(f"{color}: missing")
            continue
        trials = _trial_map(cr)
        if 'n_trials' in truth and len(cr.trials) != truth['n_trials']:
            errors.append(f"{color}: {len(cr.trials)} trials, expected {truth['n_trials']}")
        if 'order' in truth and [t['name'] for t in cr.trials] != truth['order']:
            errors.append(f"{color}: trial order {[t['name'] for t in cr.trials]}")
        if 'lab' in truth:
            if truth['lab'] is None:
                if cr.lab is not None:
                    errors.append(f"{color}: LAB should be missing")
            elif cr.lab is None:
                errors.append(f"{color}: LAB missing")
            else:
                name, rows = truth['lab']
                if cr.lab['standard_name'] != name:
                    errors.append(f"{color}: standard name {cr.lab['standard_name']!r} != {name!r}")
                for lbl, got, exp in zip(ex.LAB_ROW_LABELS, cr.lab['rows'], rows):
                    if any(abs(a - b) > 1e-9 for a, b in zip(got, exp)):
                        errors.append(f"{color}: LAB {lbl} {got} != {exp}")
        for tname, rows in truth.get('trials', {}).items():
            t = trials.get(tname)
            if t is None:
                errors.append(f"{color}: trial {tname} missing")
                continue
            for lbl, exp in zip(ex.ILLUMINANTS, rows):
                check_row(f"{color} {tname}/{lbl}", t['rows'].get(lbl, {}), exp, errors)
        for tname, row in truth.get('d65', {}).items():
            t = trials.get(tname)
            if t is None:
                errors.append(f"{color}: trial {tname} missing")
                continue
            check_row(f"{color} {tname}/D65", t['rows']['D65'], _rows(row)[0], errors)
        for (tname, lbl), row in truth.get('sub', {}).items():
            t = trials.get(tname)
            if t is None:
                errors.append(f"{color}: trial {tname} missing")
                continue
            check_row(f"{color} {tname}/{lbl}", t['rows'].get(lbl, {}), _rows(row)[0], errors)

    # OliveDrab: the reference workbook's DeltaE / LAB sheets are OliveDrab's real values
    if os.path.exists(EXAMPLE):
        ref = openpyxl.load_workbook(EXAMPLE)
        wb = openpyxl.load_workbook(io.BytesIO(result.workbooks['OliveDrab']))
        want = [list(r) for r in ref['DeltaE'].iter_rows(values_only=True)]
        got = [list(r) for r in wb['DeltaE'].iter_rows(values_only=True)]
        if got != want:
            errors.append("OliveDrab: DeltaE sheet differs from the reference workbook")
            for a, b in zip(got, want):
                if a != b:
                    errors.append(f"   got {a}\n   ref {b}")
        want = [list(r) for r in ref['LAB'].iter_rows(values_only=True)]
        got = [list(r) for r in wb['LAB'].iter_rows(values_only=True)]
        if got[0][0] != 'Coloro_043-32-06' or got[0][1:] != want[0][1:] or got[1:] != want[1:]:
            errors.append(f"OliveDrab: LAB sheet differs from the reference: {got}")
    return errors


def report(result, elapsed):
    lines = [f"{'Color':<13}{'pages':>6}{'trials':>7}{'rows':>6}{'LAB':>5}{'cut':>5}{'chk-ok':>7}"
             f"{'glyph-fix':>10}  sheets", '-' * 96]
    for color, cr in result.colors.items():
        n_rows = sum(len(t['rows']) for t in cr.trials)
        ok = sum(1 for t in cr.trials if t['verified'] and t['complete'])
        lines.append(f"{color:<13}{cr.overview_pages:>6}{len(cr.trials):>7}{n_rows:>6}"
                     f"{'yes' if cr.lab else 'no':>5}{cr.cut_rows:>5}{f'{ok}/{len(cr.trials)}':>7}"
                     f"{cr.stats.get('glyph_fixes', 0):>10}  {', '.join(cr.sheets)}")
        for w in cr.warnings:
            lines.append(f"{'':13}  ! {w}")
    lines.append(f"\nprocessed {result.processed} files, skipped {result.skipped}, {elapsed:.0f}s")
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# pytest tests
# ---------------------------------------------------------------------------

def test_filename_parsing():
    assert ex.overview_page_number('OliveDrab Overview.png') == 0
    assert ex.overview_page_number('DuskBlue Overview 2.png') == 2
    assert ex.overview_page_number('DuskBlue overview3.PNG') == 3
    assert ex.overview_page_number('DuskBlue Overview (2).jpg') == 2
    assert ex.overview_page_number('OliveDrab XE.png') is None
    assert ex.classify_file('OliveDrab XE.png') == 'material'
    assert ex.classify_file('remeasure.png') is None
    assert ex.classify_file('DuskBlue_Study.xlsx') is None
    assert ex.parse_fmd_filename('DuskBlue GVX GARMIN_FMD.xlsx') == ('DuskBlue', 'GVX')
    assert ex.parse_fmd_filename('OliveDrab XE_FMD.xlsx') == ('OliveDrab', 'XE')
    assert ex.parse_fmd_filename('OliveDrab band_FMD.xlsx') == ('OliveDrab', 'Band')
    assert ex.fmd_sheet_name('XE') == 'FMD_XE'
    assert len(ex.fmd_sheet_name('X' * 40)) == 31
    groups = ex.group_files_by_color(['RoseMauve Overview 1.png', 'RoseMauveT2 GVX GT11005.png',
                                      'RoseMauve Coloro.png', 'OliveDrab XE_FMD.xlsx', 'OliveDrab Band.png'])
    assert set(groups) == {'RoseMauve', 'OliveDrab'}
    assert groups['RoseMauve']['materials']['RoseMauveT2 GVX GT11005.png'] == 'T2 GVX GT11005'
    assert groups['OliveDrab']['fmd'] == {'OliveDrab XE_FMD.xlsx': 'XE'}


def test_cas_lookup_offline():
    assert cas_lookup.normalize_cas(' 1314-98-3 ') == '1314-98-3'
    assert cas_lookup.normalize_cas('1314-98-4') is None          # bad check digit
    assert cas_lookup.normalize_cas('n/a') is None
    assert cas_lookup.lookup_cas_name('n/a') == ('n/a', 'na')
    assert cas_lookup.lookup_cas_name(None) == ('n/a', 'na')
    assert cas_lookup.lookup_cas_name('1345-16-0', online=False) == ('C.I. Pigment Blue 28', 'builtin')
    assert cas_lookup.lookup_cas_name('13463-67-7', online=False)[0] == 'Titanium dioxide'
    assert cas_lookup.lookup_cas_name('50-00-0', online=False) == (None, 'unknown')
    assert cas_lookup.lookup_cas_name('1234-56-0', online=False) == (None, 'invalid')
    for cas in cas_lookup.BUILTIN_CAS_NAMES:
        assert cas_lookup.normalize_cas(cas) == cas, cas


def test_cas_lookup_online_sends_only_cas(monkeypatch=None):
    calls = []

    class Resp:
        status_code = 200

        def json(self):
            return {'PropertyTable': {'Properties': [{'CID': 712, 'Title': 'Formaldehyde'}]}}

    def fake_get(url, timeout):
        calls.append(url)
        assert timeout <= 10
        return Resp()

    orig = cas_lookup.requests.get
    cas_lookup.requests.get = fake_get
    try:
        name, status = cas_lookup.lookup_cas_name('50-00-0', online=True)
    finally:
        cas_lookup.requests.get = orig
    assert (name, status) == ('Formaldehyde', 'online')
    assert calls and all(u.startswith(cas_lookup.PUBCHEM_BASE) and '/50-00-0/' in u for u in calls)
    # invalid numbers never go online
    calls.clear()
    cas_lookup.requests.get = fake_get
    try:
        assert cas_lookup.lookup_cas_name('not-a-cas', online=True) == (None, 'invalid')
    finally:
        cas_lookup.requests.get = orig
    assert not calls


def test_fmd_cas_name_column():
    _skip_if_missing(EXAMPLE)
    fixture = make_fmd_fixture(os.path.join(OUT_DIR, 'fmd_test', 'OliveDrab XE_FMD.xlsx'))
    raw = openpyxl.load_workbook(fixture).active
    assert raw['J5'].value == 'CAS #' and raw['K5'].value != 'CAS Name'
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    with open(fixture, 'rb') as fh:
        warnings = ex.add_fmd_sheet(wb, fh.read(), 'FMD_XE', online_cas=False)
    assert warnings == []
    got = wb['FMD_XE']
    ref = openpyxl.load_workbook(EXAMPLE)['FMD_XE']
    for r in range(1, ref.max_row + 1):
        for c in range(1, ref.max_column + 1):
            assert got.cell(r, c).value == ref.cell(r, c).value, (r, c, got.cell(r, c).value, ref.cell(r, c).value)
    assert got['A2'].font.b and got['K5'].font.b and got['K5'].alignment.wrap_text
    assert got.column_dimensions['J'].width == ref.column_dimensions['J'].width
    assert got.column_dimensions['L'].width == ref.column_dimensions['L'].width
    assert str(got.data_validations.dataValidation[0].sqref) == 'S6:S20'
    assert got.row_dimensions[5].height == ref.row_dimensions[5].height


def test_fmd_unknown_cas_warns():
    _skip_if_missing(EXAMPLE)
    fixture = make_fmd_fixture(os.path.join(OUT_DIR, 'fmd_test', 'OliveDrab XE_FMD.xlsx'))
    wb_in = openpyxl.load_workbook(fixture)
    wb_in.active['J7'] = '50-00-0'     # valid CAS, not in the built-in table
    wb_in.active['J8'] = ''             # blank -> n/a
    buf = io.BytesIO()
    wb_in.save(buf)
    wb = openpyxl.Workbook()
    warnings = ex.add_fmd_sheet(wb, buf.getvalue(), 'FMD_XE', online_cas=False)
    ws = wb['FMD_XE']
    assert ws['K7'].value is None and ws['K8'].value == 'n/a'
    assert len(warnings) == 1 and '50-00-0' in warnings[0]


def test_pipeline_all_colors():
    result, zip_path, elapsed = run_pipeline()
    # one workbook per color, sheet order, no empty sheets
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert names == {f"{c}.xlsx" for c in result.workbooks}
    for color, data in result.workbooks.items():
        wb = openpyxl.load_workbook(io.BytesIO(data))
        order = [s for s in [color, 'LAB', 'DeltaE'] if s in wb.sheetnames]
        assert wb.sheetnames[:len(order)] == order, (color, wb.sheetnames)
        assert all(s.startswith('FMD_') for s in wb.sheetnames[len(order):]), wb.sheetnames
        for ws in wb.worksheets:
            assert ws.max_row > 1, (color, ws.title)
    od = openpyxl.load_workbook(io.BytesIO(result.workbooks['OliveDrab']))
    assert od.sheetnames == ['OliveDrab', 'LAB', 'DeltaE', 'FMD_XE']
    assert 'LAB' not in openpyxl.load_workbook(io.BytesIO(result.workbooks['RoseMauve'])).sheetnames
    for color, n in EXPECTED_TRIALS.items():
        cr = result.colors[color]
        assert len(cr.trials) == n, (color, len(cr.trials))
        for t in cr.trials:
            assert t['complete'], (color, t['name'])
            assert list(t['rows']) == ex.ILLUMINANTS, (color, t['name'])
        assert (cr.lab is None) == (color in EXPECTED_NO_LAB), color
    errors = spot_check(result)
    assert not errors, '\n'.join(errors)


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    for fn in [test_filename_parsing, test_cas_lookup_offline, test_cas_lookup_online_sends_only_cas,
               test_fmd_cas_name_column, test_fmd_unknown_cas_warns]:
        fn()
        print(f"PASS {fn.__name__}")
    result, zip_path, elapsed = run_pipeline()
    print()
    print(report(result, elapsed))
    errs = spot_check(result)
    print(f"\nspot-check mismatches: {len(errs)}")
    for e in errs:
        print('  ', e)
    print(f"\nzip: {zip_path}")
    try:
        test_pipeline_all_colors()
        print("PASS test_pipeline_all_colors")
    except AssertionError as e:
        print(f"FAIL test_pipeline_all_colors: {e}")
        sys.exit(1)


# %R cells the original single-pass reader dropped or misread, checked by eye against the screenshots.
SPECTRAL_SPOT = [
    ('OliveDrab Cerakote.png', 530, 7.47),       # previously missing
    ('SportBlue Band.png', 680, 7.17),           # previously missing
    ('Rust Band.png', 690, 36.27),               # previously 3.27
    ('BrightWhite XE.png', 410, 77.77),          # previously 71.77
    ('DuskBlue B1 Al.png', 430, 11.77),          # previously 1.77
    ('DuskBlue R1 T4 (R) GVX.png', 360, 14.36),  # previously 14.3
]


def test_spectral_every_row_read():
    """Every material screenshot yields the full 360-750 nm table, read by glyph templates."""
    result, _, _ = run_pipeline()
    for color, cr in result.colors.items():
        if cr.spectra is None:
            continue
        assert len(cr.spectra) == 40, color
        nan = cr.spectra.isna().sum()
        assert not nan.any(), (color, nan[nan > 0].to_dict())
        assert not [w for w in cr.warnings if '%R' in w], (color, cr.warnings)


def test_spectral_spot_values():
    _skip_if_missing(DATA_DIR)
    for name, wl, expected in SPECTRAL_SPOT:
        path = glob.glob(os.path.join(DATA_DIR, '*', name))
        assert path, name
        with open(path[0], 'rb') as fh:
            values, uncertain = ex.read_spectral_table(fh.read())
        assert values.get(wl) == expected, (name, wl, values.get(wl))
        assert sorted(values) == list(range(360, 751, 10)), name
        assert not uncertain, (name, uncertain)


# ---------------------------------------------------------------------------
# FMD inputs: '<Color> <Material> [<SUPPLIER>]_FMD.(xlsx|png|jpg)'
# ---------------------------------------------------------------------------

FMD_DIR = os.environ.get('ICOLOR_FMD_DIR', os.path.join(APP_DIR, '..', 'data', 'fmd_garmin'))
FMD_IMAGE = os.path.join(FMD_DIR, 'OliveDrab XE GARMIN_FMD.png')
VIEWER_DIR = os.environ.get('ICOLOR_VIEWER_DIR', os.path.join(APP_DIR, '..', 'Spectral-Graph-Viewer'))

# Read off the picture by eye (Product Name is printed on the first row only).
FMD_IMAGE_TRUTH = [
    # Chemical Type, CAS number, %(Approx.)
    ('PIGMENT', '1309-37-1', '<0.1'),
    ('PIGMENT', '1314-98-3', '0,5 %'),
    ('PIGMENT', '1333-86-4', '<0.1'),
    ('ADDITIVE', '1592-23-0', '<0.1'),
    ('CARRIER', '25038-74-8', '0.1-1'),
    ('PIGMENT', '346709-25-9', '0.1-1'),
    ('CARRIER (PA)', 'n/a', '2,296 %'),
    ('ADDITIVE', '42774-15-2', '<0.1'),
    ('ADDITIVE', '73138-45-1', '<0.1'),
    ('ADDITIVE', '110-30-5', '<0.1'),
    ('CARRIER', '25038-54-4', '0.1-1'),
    ('GRIVORY GV XE 11107', 'n/a', '96'),
]
FMD_IMAGE_PRODUCT = 'ONCOLOR-GREEN AG64425063-ZN'


def _viewer_core():
    if not os.path.exists(os.path.join(VIEWER_DIR, 'color_core.py')):
        _skip_if_missing(os.path.join(VIEWER_DIR, 'color_core.py'))
    if VIEWER_DIR not in sys.path:
        sys.path.insert(0, VIEWER_DIR)
    import color_core
    return color_core


def _wb_bytes(wb):
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _assert_cols_sane(xlsx_bytes, sheet):
    """The sheet's <cols> must not list more entries than the sheet has columns, nor go past XFD."""
    import re
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    idx = wb.sheetnames.index(sheet) + 1
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        xml = zf.read(f'xl/worksheets/sheet{idx}.xml').decode()
    cols = re.findall(r'<col\b[^>]*>', xml)
    maxes = [int(m) for c in cols for m in re.findall(r'\bmax="(\d+)"', c)]
    assert len(cols) <= wb[sheet].max_column, (sheet, len(cols), wb[sheet].max_column)
    assert all(m <= 16384 for m in maxes), (sheet, max(maxes))
    assert all(m <= wb[sheet].max_column for m in maxes), (sheet, max(maxes), wb[sheet].max_column)


def test_fmd_filename_rules():
    parts = ex.fmd_filename_parts
    assert parts('OliveDrab XE GARMIN_FMD.png') == ('OliveDrab', 'XE', 'GARMIN')
    assert parts('DuskBlue GVX GARMIN_FMD.xlsx') == ('DuskBlue', 'GVX', 'GARMIN')
    assert parts('MineralWhite XE GARMIN_FMD.xlsx') == ('MineralWhite', 'XE', 'GARMIN')
    assert parts('OliveDrab XE_FMD.xlsx') == ('OliveDrab', 'XE', '')
    assert parts('OliveDrab XE FMD.jpg') == ('OliveDrab', 'XE', '')
    assert parts('OliveDrab band_FMD.xlsx') == ('OliveDrab', 'Band', '')
    assert parts('OliveDrab Cerakote AVIENT_FMD.jpeg') == ('OliveDrab', 'Cerakote', 'AVIENT')
    # multi-word / short ALL-CAPS materials are not mistaken for a supplier
    assert parts('DuskBlue R1 T2 GVX_FMD.xlsx') == ('DuskBlue', 'R1 T2 GVX', '')
    assert parts('RoseMauve T2 GVX GT11005_FMD.xlsx') == ('RoseMauve', 'T2 GVX GT11005', '')
    assert parts('DuskBlue R1 T2 GVX GARMIN_FMD.png') == ('DuskBlue', 'R1 T2 GVX', 'GARMIN')
    assert parts('OliveDrab_FMD.xlsx') == ('OliveDrab', '', '')
    assert ex.parse_fmd_filename('OliveDrab XE GARMIN_FMD.png') == ('OliveDrab', 'XE')

    assert ex.is_fmd_filename('OliveDrab XE GARMIN_FMD.png')
    assert ex.is_fmd_filename('OliveDrab XE GARMIN_FMD.JPG')
    assert not ex.is_fmd_filename('OliveDrab XE.png')
    assert not ex.is_fmd_filename('~$OliveDrab XE_FMD.xlsx')
    assert ex.classify_file('OliveDrab XE GARMIN_FMD.png') == 'fmd'
    assert ex.classify_file('OliveDrab XE GARMIN_FMD.jpeg') == 'fmd'
    assert ex.classify_file('OliveDrab Overview.png') == 'overview'

    groups = ex.group_files_by_color([
        'OliveDrab XE.png', 'OliveDrab Overview.png', 'OliveDrab XE GARMIN_FMD.png', 'OliveDrab XE_FMD.xlsx',
        'DuskBlue GVX GARMIN_FMD.xlsx', 'MineralWhite XE GARMIN_FMD.xlsx', 'MineralWhite XE.png',
        'MineralWhite XE Avient_FMD.xlsx'])
    assert groups['OliveDrab']['fmd'] == {'OliveDrab XE GARMIN_FMD.png': 'XE', 'OliveDrab XE_FMD.xlsx': 'XE'}
    assert groups['OliveDrab']['fmd_suppliers'] == {'OliveDrab XE GARMIN_FMD.png': 'GARMIN',
                                                    'OliveDrab XE_FMD.xlsx': ''}
    assert groups['DuskBlue']['fmd'] == {'DuskBlue GVX GARMIN_FMD.xlsx': 'GVX'}
    # mixed-case supplier after a known screenshot material of the same color
    assert groups['MineralWhite']['fmd']['MineralWhite XE Avient_FMD.xlsx'] == 'XE'
    assert groups['MineralWhite']['fmd_suppliers']['MineralWhite XE Avient_FMD.xlsx'] == 'Avient'

    # two FMDs for one material keep unique sheet names
    assert ex.fmd_sheet_title('XE', 'GARMIN', []) == 'FMD_XE'
    assert ex.fmd_sheet_title('XE', 'GARMIN', ['FMD_XE']) == 'FMD_XE_GARMIN'
    assert ex.fmd_sheet_title('XE', '', ['FMD_XE']) == 'FMD_XE_2'
    assert ex.fmd_sheet_title('XE', 'GARMIN', ['FMD_XE', 'FMD_XE_GARMIN']) == 'FMD_XE_GARMIN_2'


def test_cas_ocr_corrections():
    # letters that must be digits are mapped; one digit look-alike swap is allowed
    assert ex._cas_candidates('73l38-45-1') == {'73138-45-1': 0, '78138-45-1': 1, '73738-45-1': 1, '73188-45-1': 1}
    assert '1309-37-1' in ex._cas_candidates('l3O9-37-1')
    assert ex._cas_candidates('l3O9-37-1')['1309-37-1'] == 0
    assert ex._cas_candidates('25O38-S4-4')['25038-54-4'] == 0
    assert ex._cas_candidates('1309371')['1309-37-1'] == 0              # dashes lost
    assert ex._cas_candidates('1309-37-7')['1309-37-1'] == 1            # 1 read as 7
    assert ex._cas_candidates('n/a') == {} and ex._cas_candidates('PIGMENT') == {}


def _fmd_image_table():
    _skip_if_missing(FMD_IMAGE)
    with open(FMD_IMAGE, 'rb') as fh:
        return ex.extract_fmd_image(fh.read())


def test_fmd_image_table():
    tab = _fmd_image_table()
    assert tab.header == ['Product Name', 'Chemical Type', 'CAS #', '%(Approx.)']
    assert tab.cas_col == 2 and tab.product_col == 0
    assert len(tab.rows) == len(FMD_IMAGE_TRUTH)
    assert [r[2] for r in tab.rows] == [t[1] for t in FMD_IMAGE_TRUTH]       # every CAS exactly
    assert [r[1] for r in tab.rows] == [t[0] for t in FMD_IMAGE_TRUTH]
    assert [r[3] for r in tab.rows] == [t[2] for t in FMD_IMAGE_TRUTH]       # as printed, commas kept
    assert [r[0] for r in tab.rows] == [FMD_IMAGE_PRODUCT] + [''] * (len(FMD_IMAGE_TRUTH) - 1)
    assert not tab.flagged and not tab.warnings
    for cas in (t[1] for t in FMD_IMAGE_TRUTH):
        assert cas == 'n/a' or cas_lookup.normalize_cas(cas) == cas


def test_fmd_image_screening():
    _skip_if_missing(FMD_IMAGE)
    with open(FMD_IMAGE, 'rb') as fh:
        assert ex.is_valid_fmd_image(fh.read())
    shot = os.path.join(DATA_DIR, 'OliveDrab', 'OliveDrab XE.png')
    if os.path.exists(shot):
        with open(shot, 'rb') as fh:
            assert not ex.is_valid_fmd_image(fh.read())
    assert not ex.is_valid_fmd_image(b'not an image')


def test_fmd_image_sheet():
    _skip_if_missing(FMD_IMAGE)
    with open(FMD_IMAGE, 'rb') as fh:
        data = fh.read()
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    warnings = ex.add_fmd_image_sheet(wb, data, 'FMD_XE', supplier='GARMIN',
                                      source_name=os.path.basename(FMD_IMAGE), online_cas=False)
    # no OCR doubts; the only possible warning is a name missing from the offline table (there are none
    # for this picture since the table gained PY192 / Solvent Green 5 / the HALS additives)
    assert all('no name found' in w for w in warnings), warnings
    ws = wb['FMD_XE']
    assert (ws['A1'].value, ws['B1'].value) == ('Description', FMD_IMAGE_PRODUCT)
    assert not any(c.value == 'Manufacturer' for row in ws.iter_rows(max_row=3) for c in row)
    assert [c.value for c in ws[4]] == ['Product Name', 'Chemical Type', 'CAS #', 'CAS Name', '%(Approx.)']
    assert ws['A5'].value == FMD_IMAGE_PRODUCT and ws['A6'].value is None
    for i, (ctype, cas, pct) in enumerate(FMD_IMAGE_TRUTH):
        r = 5 + i
        assert (ws.cell(r, 2).value, ws.cell(r, 3).value, ws.cell(r, 5).value) == (ctype, cas, pct)
        assert isinstance(ws.cell(r, 5).value, str)
    assert ws['D5'].value == 'Iron(III) oxide (C.I. Pigment Red 101)'
    assert ws['D11'].value == 'n/a'                                         # n/a row
    assert ws['D13'].value == 'Fatty acids, montan-wax, ethylene esters'
    out = _wb_bytes(wb)
    _assert_cols_sane(out, 'FMD_XE')

    cc = _viewer_core()
    colors, _, warns = cc.load_inputs([('OliveDrab.xlsx', out)])
    assert not warns, warns
    fmd = colors['OliveDrab'].fmd['XE']
    assert 'Manufacturer' not in fmd.meta and fmd.meta['Description'] == FMD_IMAGE_PRODUCT
    assert list(fmd.table.columns) == ['Product Name', 'Chemical Type', 'CAS #', 'CAS Name', '%(Approx.)']
    assert len(fmd.table) == len(FMD_IMAGE_TRUTH)
    assert list(fmd.table['%(Approx.)']) == [t[2] for t in FMD_IMAGE_TRUTH]


GARMIN_XLSX = {
    # file: (MPN, [(substance, CAS)...])
    'DuskBlue GVX GARMIN_FMD.xlsx': ('AG02425078', [
        ('COLORANT', '1314-98-3'), ('COLORANT', '1345-16-0'), ('COLORANT', '68186-91-4'),
        ('COLORANT', '12769-96-9'), ('POLYAMIDE', 'n/a'), ('ADDITIVE', '73138-45-1'),
        ('GRIVORY GV XE 11107 NAT', 'n/a')]),
    'MineralWhite XE GARMIN_FMD.xlsx': ('AG03425084', [
        ('COLORANT', '1309-37-1'), ('COLORANT', '1314-98-3'), ('ADDITIVE', '1592-23-0'),
        ('COLORANT', '68186-90-3'), ('POLYAMIDE', 'n/a'), ('POLYMER', '25038-54-4'),
        ('Esters of montanwax acids', 'n/a'), ('ADDITIVE', '73138-45-1'), ('ADDITIVE', '42774-15-2'),
        ('GRIVORY GV XE 11107 NAT', 'n/a')]),
}


def test_fmd_garmin_xlsx():
    cc = None
    for fname, (mpn, rows) in GARMIN_XLSX.items():
        path = os.path.join(FMD_DIR, fname)
        _skip_if_missing(path)
        color, material, supplier = ex.fmd_filename_parts(fname)
        assert supplier == 'GARMIN'
        title = ex.fmd_sheet_title(material, supplier)
        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        with open(path, 'rb') as fh:
            warnings = ex.add_fmd_sheet(wb, fh.read(), title, online_cas=False)
        assert all('no name found' in w for w in warnings), warnings
        ws = wb[title]
        assert wb.sheetnames == [title]
        assert (ws['J5'].value, ws['K5'].value) == ('CAS #', 'CAS Name')
        assert (ws['A2'].value, ws['B2'].value) == ('Manufacturer', 'AVIENT TAIWAN CO., LTD')
        assert ws['B3'].value == mpn
        for i, (substance, cas) in enumerate(rows):
            r = 6 + i
            assert (ws.cell(r, 3).value, ws.cell(r, 10).value) == (substance, cas), (fname, r)
            expected = cas_lookup.lookup_cas_name(cas, online=False)[0]
            assert ws.cell(r, 11).value == expected, (fname, r, ws.cell(r, 11).value)
        assert ws['T5'].value == 'Is it recycled material?'          # columns after CAS shifted right
        out = _wb_bytes(wb)
        _assert_cols_sane(out, title)

        cc = cc or _viewer_core()
        colors, _, warns = cc.load_inputs([(f'{color}.xlsx', out)])
        assert not warns, warns
        fmd = colors[color].fmd[material]
        assert fmd.meta['MPN'] == mpn
        assert 'CAS #' in fmd.table.columns and 'CAS Name' in fmd.table.columns
        assert len(fmd.table) == len(rows)


def test_fmd_cas_header_variants():
    """An xlsx whose table says 'CAS number' (no header block) is normalised to 'CAS #' + 'CAS Name'."""
    wb_in = openpyxl.Workbook()
    ws = wb_in.active
    ws.append(['Product Name', 'Chemical Type', 'CAS number', '%(Approx.)'])
    ws.append(['ONCOLOR-GREEN', 'PIGMENT', '1309-37-1', '<0.1'])
    ws.append([None, 'CARRIER (PA)', 'n/a', '2,296 %'])
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    assert ex.add_fmd_sheet(wb, _wb_bytes(wb_in), 'FMD_XE', online_cas=False) == []
    out = wb['FMD_XE']
    assert [c.value for c in out[1]] == ['Product Name', 'Chemical Type', 'CAS #', 'CAS Name', '%(Approx.)']
    assert out['D2'].value == 'Iron(III) oxide (C.I. Pigment Red 101)' and out['E3'].value == '2,296 %'


def test_fmd_build_duplicate_materials():
    """Image + xlsx FMDs for the same color/material both land in that color's workbook."""
    _skip_if_missing(FMD_IMAGE)
    old = os.path.join(APP_DIR, '..', 'data', 'upload', 'OliveDrab XE_FMD.xlsx')
    _skip_if_missing(old)
    files = [{'name': os.path.basename(p), 'bytes': open(p, 'rb').read()}
             for p in [old, FMD_IMAGE] + [os.path.join(FMD_DIR, f) for f in GARMIN_XLSX]]
    res = ex.build_color_workbooks(files, online_cas=False)
    assert res.colors['OliveDrab'].fmd_sheets == ['FMD_XE', 'FMD_XE_GARMIN']
    # this 'DuskBlue GVX' fixture declares GRIVORY GV XE 11107: left out with an error
    assert res.colors['DuskBlue'].fmd_sheets == [] and 'DuskBlue' not in res.workbooks
    assert res.errors == ["DuskBlue GVX GARMIN_FMD.xlsx is labelled GVX but declares GRIVORY GV XE 11107 NAT. "
                          "Check the file and re-upload."]
    assert res.colors['MineralWhite'].fmd_sheets == ['FMD_XE']
    for color, data in res.workbooks.items():
        for sheet in openpyxl.load_workbook(io.BytesIO(data)).sheetnames:
            _assert_cols_sane(data, sheet)
    cc = _viewer_core()
    colors, _, warns = cc.load_inputs([(f'{c}.xlsx', d) for c, d in res.workbooks.items()])
    assert not warns, warns
    assert set(colors['OliveDrab'].fmd) == {'XE', 'XE_GARMIN'}
    assert 'Manufacturer' not in colors['OliveDrab'].fmd['XE_GARMIN'].meta
    assert 'DuskBlue' not in colors and set(colors['MineralWhite'].fmd) == {'XE'}
