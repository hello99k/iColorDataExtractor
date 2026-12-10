"""
Files found by content (FMDs without 'FMD' in the name, misnamed spectra / overview screenshots),
declared base resin and label conflicts, color-name matching and typos, duplicate skipping. Synthetic workbooks only, except the tests on the Pre-Final pictures, which
skip when ICOLOR_PREFINAL_DIR (default ../data/Pre-Final/Current) is absent.

    pytest -q tests/test_fmd_content.py
"""

import io
import os
import sys

import cv2
import numpy as np
import openpyxl
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)

import extractor as ex  # noqa: E402

PREFINAL = os.environ.get('ICOLOR_PREFINAL_DIR', os.path.join(APP_DIR, '..', 'data', 'Pre-Final', 'Current'))

XE = 'GRIVORY GV XE 11107 NAT'
GVX = 'GRIVORY GVX-65H NATURAL'


def _fmd_xlsx(resin=XE, mpn='AG52425074', cas=('1309-37-1', '1314-98-3', '25038-54-4')):
    """A workbook shaped like the Garmin FMD template: header block, 'Homogenous Material' table
    with 'CAS #' in column J, instruction sheet after it."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'FMD'
    ws.append([])
    ws.append(['Manufacturer', 'AVIENT TAIWAN CO., LTD', 'IPN', f'140-{mpn}'])
    ws.append(['MPN', mpn, 'Description', f'140-{mpn}'])
    ws.append(['Part Mass (mg)', None, 'User Defined 1'])
    ws.append(['Homogenous Material', 'Weight (mg)', 'Substance in Material', 'Average Weight of Material (mg)',
               'Min Weight of Material (mg)', 'Max Weight of Material (mg)', '% Average Weight of Material',
               'Min % Average Weight of Material', 'Max % Average Weight of Material', 'CAS #'])
    for i, c in enumerate(cas):
        ws.append([f'ONCOLOR-BLUE {mpn}-ZN' if i == 0 else None, None, 'COLORANT', None, None, None, 0.5,
                   None, None, c])
    if resin:
        ws.append([None, None, resin, None, None, None, 94, None, None, 'n/a'])
    wb.create_sheet('FMD Instruction')['A1'] = 'Fill in the CAS # column'
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _study_xlsx():
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(['WL (nm)', 'Coloro', 'GVX R1 T2'])
    for wl in range(360, 760, 10):
        ws.append([wl, 21.4, 12.6])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _blank_png():
    ok, buf = cv2.imencode('.png', np.full((200, 400, 3), 255, np.uint8))
    return buf.tobytes()


def _needs_tesseract():
    import shutil
    if not shutil.which('tesseract'):
        pytest.skip('tesseract not installed')


def _table_png(selected=False):
    """A ruled FMD table picture with a title row; `selected` draws the product code as selected
    text (blue band) with a text caret at its right edge, as in a screenshot taken while editing."""
    font, size = cv2.FONT_HERSHEY_SIMPLEX, 0.7
    cols = [10, 330, 560, 760, 900]
    rows = [['Product Name', 'Chemical Type', 'CAS number', '%(Approx.)'],
            ['ONCOLOR-RED AG32425077-ZN', 'PIGMENT', '1309-37-1', '<0.1'],
            ['', 'PIGMENT', '1314-98-3', '1-2'],
            ['', 'CARRIER', '25038-54-4', '3-4'],
            ['', 'GRIVORY GV XE 11107', 'n/a', '95']]
    rh, top = 40, 20
    img = np.full((top + rh * len(rows) + 20, 920, 3), 255, np.uint8)
    for x in cols:
        cv2.line(img, (x, top), (x, top + rh * len(rows)), (0, 0, 0), 1)
    for i in (0, 1, len(rows)):
        cv2.line(img, (cols[0], top + rh * i), (cols[-1], top + rh * i), (0, 0, 0), 1)
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            cv2.putText(img, t, (cols[j] + 8, top + rh * i + 28), font, size, (0, 0, 0), 1, cv2.LINE_AA)
    if selected:
        x0 = cols[0] + 8 + cv2.getTextSize('ONCOLOR-RED ', font, size, 1)[0][0] - 2
        x1 = x0 + cv2.getTextSize('AG32425077', font, size, 1)[0][0] + 3
        y0, y1 = top + rh + 4, top + 2 * rh - 4
        img[y0:y1, x0:x1] = (255, 190, 130)
        cv2.putText(img, 'AG32425077', (x0 + 2, top + rh + 28), font, size, (0, 0, 0), 1, cv2.LINE_AA)
        img[y0:y1, x1] = 0                                                   # caret
    return cv2.imencode('.png', img)[1].tobytes()


def _no_ocr(monkeypatch):
    """Screenshots only name colors / materials here: skip their OCR."""
    monkeypatch.setattr(ex, 'extract_data_from_image', lambda *a, **k: (pd.DataFrame(), False))


def test_upload_screening_rules(monkeypatch):
    def name(n, data, known=(), **kw):
        e = ex.scan_upload(n, data, known, **kw)
        return e and e['name']
    # a name with an 'FMD' token is always queued, whatever its content
    assert name('OliveDrab XE_FMD.xlsx', b'not a workbook') == 'OliveDrab XE_FMD.xlsx'
    assert name('OliveDrab XE GARMIN_FMD.png', _blank_png()) == 'OliveDrab XE GARMIN_FMD.png'
    assert name('OliveDrab_FMD.xlsx', _study_xlsx(), search_fmd=False) == 'OliveDrab_FMD.xlsx'
    # leftovers are searched by content and keep their own name, with what was found
    e = ex.scan_upload('sky blue.xlsx', _fmd_xlsx())
    assert e['name'] == 'sky blue.xlsx' and e['detected'] == {'kind': 'fmd', 'label': ''}
    assert name('sky blue.xlsx', _fmd_xlsx(), search_fmd=False) is None
    assert name('DuskBlue_Study.xlsx', _study_xlsx()) is None
    assert name('Rust.jb5', b'\x00' * 16) == 'Rust.jb5'      # job files: always queued, read at build
    # a color with a named FMD (queued or in the same upload) is not searched for another
    assert name('duskblue.xlsx', _fmd_xlsx(), ['DuskBlue GVX GARMIN_FMD.xlsx', 'DuskBlue R1 T2 GVX.png']) is None
    assert name('rust.xlsx', _fmd_xlsx(), ['DuskBlue GVX GARMIN_FMD.xlsx', 'Rust XE.png']) == 'rust.xlsx'
    # images that pass as screenshots are queued as such, without FMD OCR
    def no_fmd_ocr(_):
        raise AssertionError('FMD OCR ran on a screenshot')
    monkeypatch.setattr(ex, 'is_valid_fmd_image', no_fmd_ocr)
    monkeypatch.setattr(ex, 'is_valid_spectra_image', lambda b: True)
    monkeypatch.setattr(ex, 'is_valid_overview_image', lambda b: True)
    assert name('Rust XE.png', b'png') == 'Rust XE.png'
    assert name('Rust Overview.png', b'png') == 'Rust Overview.png'
    monkeypatch.setattr(ex, 'spectra_sample_name', lambda b: 'Rust_XE_remeasure')
    e = ex.scan_upload('remeasure.png', b'png', search_spectra=True)
    assert e['detected'] == {'kind': 'material', 'label': 'Rust_XE_remeasure'}


def test_unnamed_fmd_picture_found():
    _needs_tesseract()
    png = _table_png()
    assert ex.is_fmd_content('rust.png', png)
    assert not ex.is_fmd_content('remeasure.png', _blank_png())
    e = ex.scan_upload('rust.png', png, ['Rust XE.png'])                       # fails the spectra check
    assert e['detected']['kind'] == 'fmd'
    plan = ex.plan_queue([{'name': 'Rust XE.png', 'bytes': b'png'}, {'name': 'rust.png', 'bytes': png}])
    assert plan.names == {'Rust XE.png': 'Rust XE.png', 'Rust_FMD.png': 'rust.png'}
    tab = ex.extract_fmd_image(png)
    assert [r[2] for r in tab.rows] == ['1309-37-1', '1314-98-3', '25038-54-4', 'n/a']
    assert ex.fmd_resin(png, 'rust.png') == 'GRIVORY GV XE 11107'


def test_fmd_picture_with_selected_text():
    _needs_tesseract()
    tab = ex.extract_fmd_image(_table_png(selected=True))
    assert tab.rows[0][0] == 'ONCOLOR-RED AG32425077-ZN'
    assert [r[2] for r in tab.rows] == ['1309-37-1', '1314-98-3', '25038-54-4', 'n/a']
    for raw in ('ONCOLOR-YELLOW AC 12425033LZN', 'ONCOLOR-YELLOW AC12425033{ZN', 'ONCOLOR-GREEN AC63425096-ZN'):
        fixed = ex._PRODUCT_CODE_RE.sub(r'\1\2-\3', raw)
        assert fixed.split()[-1] in ('AC12425033-ZN', 'AC63425096-ZN'), fixed


# Hand-made screenshot variations of an FMD picture (bgr array): each must read like the original.
def _box(img, row=1, col=1):
    lay = ex._fmd_layout(img)
    (x0, x1), (y0, y1) = lay['cols'][col], lay['rows'][row]
    return x0, x1, y0, y1


def _select(img, color, invert=False):
    """Text selection over one cell: coloured band (light-on-dark when `invert`) plus a caret."""
    img = img.copy()
    x0, x1, y0, y1 = _box(img)
    a, b, ya, yb = x0 + 6, x1 - 8, y0 - 3, y1 + 3
    ink = 1 - cv2.cvtColor(img[ya:yb, a:b], cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255
    fg = np.full(3, 255 if invert else 0, np.float32)
    img[ya:yb, a:b] = (np.array(color, np.float32) * (1 - ink) + fg * ink).astype(np.uint8)
    img[ya:yb, b] = 255 if invert else 0
    return img


def _caret(img):
    img = img.copy()
    x0, x1, y0, y1 = _box(img)
    cols = np.where((cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 128).any(axis=0))[0]
    img[y0 - 3:y1 + 3, x0 + int(cols.max()) + 3] = 0
    return img


def _watermark(img):
    H, W = img.shape[:2]
    over = img.copy()
    cv2.putText(over, 'DRAFT', (W // 5, int(H * 0.8)), cv2.FONT_HERSHEY_SIMPLEX, H / 90, (200, 200, 200), max(3, H // 40))
    return np.minimum(img, over)


def _resize(img, f):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)


SCREENSHOT_VARIANTS = {
    'blue selection': lambda i: _select(i, (255, 190, 130)),
    'grey selection': lambda i: _select(i, (200, 200, 200)),
    'yellow selection': lambda i: _select(i, (120, 240, 255)),
    'dark-mode selection': lambda i: _select(i, (90, 60, 40), invert=True),
    'caret': _caret,
    'zoom 0.75': lambda i: _resize(i, 0.75),
    'zoom 1.5': lambda i: _resize(i, 1.5),
    'jpeg 60': lambda i: cv2.imdecode(cv2.imencode('.jpg', i, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR),
    'watermark': _watermark,
    'blur': lambda i: cv2.GaussianBlur(i, (3, 3), 0.8),
}


def _rows_of(img):
    return ex.extract_fmd_image(cv2.imencode('.png', img)[1].tobytes()).rows


@pytest.mark.parametrize('variant', list(SCREENSHOT_VARIANTS))
def test_fmd_picture_variations_synthetic(variant):
    _needs_tesseract()
    img = cv2.imdecode(np.frombuffer(_table_png(), np.uint8), cv2.IMREAD_COLOR)
    clean = _rows_of(img)
    assert [r[2] for r in clean] == ['1309-37-1', '1314-98-3', '25038-54-4', 'n/a']
    assert _rows_of(SCREENSHOT_VARIANTS[variant](img)) == clean


@pytest.mark.parametrize('rel', ['Citron2/Citron GVX GARMIN_FMD.png', 'OliveDrab/OliveDrab XE GARMIN_FMD.png',
                                 'Citrine/Citrine XE GARMIN_FMD.png', 'FernGreen2/FernGreen GVX GARMIN_FMD.png',
                                 'Rust/rust.png'])
def test_fmd_picture_variations_real(rel):
    img = cv2.imdecode(np.frombuffer(_prefinal(rel), np.uint8), cv2.IMREAD_COLOR)
    clean = _rows_of(img)
    for name, fn in SCREENSHOT_VARIANTS.items():
        assert _rows_of(fn(img)) == clean, name


def test_named_fmd_unreadable_is_reported():
    files = [{'name': 'OliveDrab XE_FMD.xlsx', 'bytes': b'not a workbook'},
             {'name': 'OliveDrab XE GARMIN_FMD.png', 'bytes': b'not a picture'}]
    res = ex.build_color_workbooks(files, online_cas=False)
    cr = res.colors['OliveDrab']
    assert cr.fmd_sheets == [] and res.skipped == 2
    assert any(w.startswith('OliveDrab XE_FMD.xlsx: could not read FMD workbook') for w in cr.warnings)
    assert any(w.startswith('OliveDrab XE GARMIN_FMD.png: could not read FMD image') for w in cr.warnings)


def test_fmd_workbook_by_content():
    assert ex.is_fmd_workbook(_fmd_xlsx())
    assert ex.is_fmd_content('sky blue.xlsx', _fmd_xlsx())
    assert not ex.is_fmd_workbook(_study_xlsx())
    assert not ex.is_fmd_workbook(_fmd_xlsx(cas=('not a number',), resin=None))
    assert not ex.is_fmd_workbook(b'not a workbook')
    # the declaration may sit behind other sheets
    wb = openpyxl.load_workbook(io.BytesIO(_fmd_xlsx()))
    wb.move_sheet('FMD', offset=1)
    buf = io.BytesIO()
    wb.save(buf)
    assert wb.sheetnames[0] == 'FMD Instruction' and ex.is_fmd_workbook(buf.getvalue())
    for n in ('DuskBlue_Study.xlsx', 'sky blue.xlsx', 'rust.png', 'remeasure.png'):
        assert ex.is_leftover(n), n
    for n in ('Rust.jb5', 'Rust XE.png', 'Rust Overview.png', 'Rust XE_FMD.xlsx', '~$sky blue.xlsx'):
        assert not ex.is_leftover(n), n


def test_fmd_resin_family():
    assert ex.fmd_resin(_fmd_xlsx(XE)) == XE
    assert ex.fmd_resin(_fmd_xlsx(GVX), 'x.xlsx') == GVX
    assert ex.fmd_resin(_fmd_xlsx(None)) is None
    assert ex.fmd_resin(b'garbage') is None
    tab = ex.FmdImageTable(header=['Product Name', 'Chemical Type', 'CAS #', '%(Approx.)'],
                           rows=[['ONCOLOR-YELLOW AC12425033-ZN', 'PIGMENT', '1309-37-1', '<0.1'],
                                 ['', 'GRIVORY  GVX-5H', 'n/a', '89.5']], cas_col=2, product_col=0)
    assert ex.fmd_resin(b'', 'Citrine XE GARMIN_FMD.png', table=tab) == 'GRIVORY GVX-5H'

    fam = ex.resin_family
    assert fam(XE) == 'XE' and fam('GRIVORY GV XE 11107') == 'XE'
    assert fam('GRIVORY GVX-5H') == 'GVX' and fam(GVX) == 'GVX'
    assert fam(None) is None and fam('ELASTOLLAN 1185A') is None
    # families named by the color's screenshots count too
    assert fam('ELASTOLLAN TPU 1185A', ['Band', 'TPU', 'Ref']) == 'TPU'
    assert ex._family_tokens(['R1 T2 GVX', 'A2 (A) Al', 'Ref', 'Band', 'XE', 'T2 GVX GT11005']) == ['GVX', 'XE']

    conflict = ex.fmd_label_conflict
    assert conflict('Citrine', 'Citrine XE GARMIN_FMD.png', 'XE', 'GRIVORY GVX-5H', ['Band', 'GVX', 'Ref']) == (
        "Citrine XE GARMIN_FMD.png is labelled XE but declares GRIVORY GVX-5H (Citrine was measured on GVX). "
        "Check the file and re-upload.")
    assert conflict('Rust', 'f', 'XE', XE, ['XE']) is None
    assert conflict('Rust', 'f', '', XE, ['XE']) is None                    # no label: nothing to disagree
    assert conflict('Rust', 'f', 'Band', 'ELASTOLLAN 1185A', ['XE']) is None  # resin family unknown
    assert conflict('Rust', 'f', 'R1 T2 GVX', 'GRIVORY GVX-5H', []) is None


def test_color_names_and_typos():
    m = ex.match_color_name
    known = ['SkyBlue', 'DuskBlue', 'PurpleMauve', 'Melon', 'RoseMauve']
    assert m('sky blue', known) == ('SkyBlue', 'exact') and m('SKYBLUE', known) == ('SkyBlue', 'exact')
    assert m('duskblue', known) == ('DuskBlue', 'exact')
    assert m('DuskBlue_Study', known) == ('DuskBlue', 'prefix')
    assert m('DuskBlue_GVX_R3_T2_remeasure', known) == ('DuskBlue', 'prefix')
    assert m('PrupleMauve', known) == ('PurpleMauve', 'typo')
    assert m('Lemon', known) == (None, None)                                  # not 'Melon'
    assert m('remeasure', known) == (None, None)
    assert ex.is_color_typo('PrupleMauve', 'PurpleMauve') and ex.is_color_typo('SkyBlu', 'SkyBlue')
    assert not ex.is_color_typo('Citron', 'Citrine') and not ex.is_color_typo('RoseMauveT2', 'RoseMauve')
    assert ex._after_color('DuskBlue_GVX_R3_T2_remeasure', 'DuskBlue') == 'GVX R3 T2 remeasure'
    assert ex._after_color('sky blue XE', 'SkyBlue') == 'XE'

    typos = []
    groups = ex.group_files_by_color([
        'SkyBlue XE.png', 'SkyBlue Overview.png', 'sky blue XE GARMIN_FMD.xlsx', 'skyblue_FMD.xlsx',
        'PurpleMauve Band.png', 'PurpleMauve Overview.png', 'PrupleMauve Ref.png', 'Periwinkle_FMD.xlsx'], typos)
    assert list(groups) == ['SkyBlue', 'PurpleMauve', 'Periwinkle']
    assert groups['SkyBlue']['fmd'] == {'sky blue XE GARMIN_FMD.xlsx': 'XE', 'skyblue_FMD.xlsx': ''}
    assert groups['SkyBlue']['fmd_suppliers']['sky blue XE GARMIN_FMD.xlsx'] == 'GARMIN'
    assert groups['PurpleMauve']['materials'] == {'PurpleMauve Band.png': 'Band', 'PrupleMauve Ref.png': 'Ref'}
    assert typos == [('PrupleMauve Ref.png', 'PrupleMauve', 'PurpleMauve')]
    assert ex._clean_sample('MN duskBlue_GVX_R3_T2_rem: v |') == 'duskBlue_GVX_R3_T2_rem'
    assert ex._clean_sample('Ml DuskBlue Al_A2') == 'DuskBlue_Al_A2' and ex._clean_sample('= @v O =') == ''


def test_fmd_search_rules(monkeypatch):
    _no_ocr(monkeypatch)
    scanned = []
    real = ex.is_fmd_content
    monkeypatch.setattr(ex, 'is_fmd_content', lambda n, d: scanned.append(n) or real(n, d))
    dusk = _fmd_xlsx(GVX, mpn='AG53425078')
    files = [
        {'name': 'DuskBlue GVX GARMIN_FMD.xlsx', 'bytes': dusk},
        {'name': 'duskblue.xlsx', 'bytes': _fmd_xlsx(GVX)},          # color has a named FMD: never scanned
        {'name': 'DuskBlue_Study.xlsx', 'bytes': _study_xlsx()},
        {'name': 'DuskBlue R1 T2 GVX.png', 'bytes': b'png'},
        {'name': 'SkyBlue XE.png', 'bytes': b'png'},
        {'name': 'sky blue.xlsx', 'bytes': _fmd_xlsx(XE)},            # no named FMD: found
        {'name': 'Rust XE.png', 'bytes': b'png'},
        {'name': 'Rust Band.png', 'bytes': b'png'},
        {'name': 'Rust Ref.png', 'bytes': b'png'},
        {'name': 'notes.xlsx', 'bytes': _fmd_xlsx(None)},            # no color in the name: the only color left
        {'name': 'Rust.jb5', 'bytes': b'\x00' * 16},
    ]
    res = ex.build_color_workbooks(files, online_cas=False)
    assert sorted(scanned) == ['notes.xlsx', 'sky blue.xlsx']
    assert res.colors['DuskBlue'].fmd_sheets == ['FMD_GVX']
    assert res.colors['SkyBlue'].fmd_sheets == ['FMD_XE']                 # material from the declared resin
    assert "sky blue.xlsx: found an FMD by its contents; used as 'SkyBlue_FMD.xlsx'" in res.colors['SkyBlue'].warnings
    assert res.colors['Rust'].fmd_sheets == ['FMD_XE']                    # resin unknown: the only housing material
    assert any(w.startswith('notes.xlsx: found an FMD (its name') for w in res.colors['Rust'].warnings)
    assert not res.errors

    # two colors without an FMD: an FMD with no color in its name is reported, not guessed
    res = ex.build_color_workbooks(files + [{'name': 'Melon Band.png', 'bytes': b'png'}], online_cas=False)
    assert res.colors['Rust'].fmd_sheets == [] and res.colors['Melon'].fmd_sheets == []
    assert "found an FMD in notes.xlsx but couldn't tell which color it belongs to; not used" in res.warnings

    # search off: FMDs only from file names, nothing scanned
    scanned.clear()
    res = ex.build_color_workbooks(files, online_cas=False, search_fmd=False)
    assert scanned == [] and res.colors['SkyBlue'].fmd_sheets == [] and res.colors['Rust'].fmd_sheets == []
    assert res.colors['DuskBlue'].fmd_sheets == ['FMD_GVX']


def test_fmd_label_conflict_and_duplicates(monkeypatch):
    _no_ocr(monkeypatch)
    xe = _fmd_xlsx(XE, mpn='AG02425078')
    files = [
        {'name': 'Citrine GVX.png', 'bytes': b'png'}, {'name': 'Citrine Band.png', 'bytes': b'png'},
        {'name': 'Citrine XE GARMIN_FMD.xlsx', 'bytes': _fmd_xlsx('GRIVORY GVX-5H')},
        {'name': 'DuskBlue R1 T2 GVX.png', 'bytes': b'png'},
        {'name': 'DuskBlue GVX GARMIN_FMD.xlsx', 'bytes': _fmd_xlsx(XE)},
        {'name': 'OliveDrab XE.png', 'bytes': b'png'},
        {'name': 'OliveDrab XE GARMIN_FMD.xlsx', 'bytes': xe},
        {'name': 'OliveDrab XE_FMD.xlsx', 'bytes': xe},                       # byte-identical copy
    ]
    res = ex.build_color_workbooks(files, online_cas=False)
    assert res.colors['Citrine'].fmd_sheets == [] and res.colors['DuskBlue'].fmd_sheets == []
    assert res.errors == [
        "Citrine XE GARMIN_FMD.xlsx is labelled XE but declares GRIVORY GVX-5H (Citrine was measured on GVX). "
        "Check the file and re-upload.",
        f"DuskBlue GVX GARMIN_FMD.xlsx is labelled GVX but declares {XE} (DuskBlue was measured on GVX). "
        "Check the file and re-upload."]
    assert res.colors['Citrine'].errors == res.errors[:1]
    od = res.colors['OliveDrab']
    assert od.fmd_sheets == ['FMD_XE']
    assert "OliveDrab XE_FMD.xlsx: identical to 'OliveDrab XE GARMIN_FMD.xlsx'; skipped (no second FMD sheet)" \
        in od.warnings
    assert 'Citrine' not in res.workbooks or 'FMD_GVX' not in openpyxl.load_workbook(
        io.BytesIO(res.workbooks['Citrine'])).sheetnames


def test_spectra_search(monkeypatch):
    _no_ocr(monkeypatch)
    monkeypatch.setattr(ex, 'is_valid_spectra_image', lambda b: b.startswith(b'spec'))
    monkeypatch.setattr(ex, 'is_valid_overview_image', lambda b: False)
    monkeypatch.setattr(ex, 'is_valid_fmd_image', lambda b: False)
    names = {b'spec2': 'DuskBlue_GVX_R3_T2_remeasure', b'spec3': 'DuskBlue_GVX_R1_T2', b'spec4': ''}
    monkeypatch.setattr(ex, 'spectra_sample_name', lambda b: names.get(b))
    files = [{'name': 'DuskBlue R1 T2 GVX.png', 'bytes': b'png'}, {'name': 'DuskBlue Overview 1.png', 'bytes': b'ov'},
             {'name': 'remeasure2.png', 'bytes': b'spec2'},
             {'name': 'again.png', 'bytes': b'spec3'},                 # same material as a named screenshot
             {'name': 'mystery.png', 'bytes': b'spec4'}]               # no sample name, no color in its name
    assert set(ex.plan_queue(files).names) == {'DuskBlue R1 T2 GVX.png', 'DuskBlue Overview 1.png'}   # off by default
    plan = ex.plan_queue(files, search_spectra=True)
    assert plan.names['DuskBlue GVX R3 T2 remeasure.png'] == 'remeasure2.png'
    assert set(plan.names.values()) == {'DuskBlue R1 T2 GVX.png', 'DuskBlue Overview 1.png', 'remeasure2.png'}
    notes = [n for _, n in plan.notes]
    assert any(n.startswith('again.png: found a spectral graph screenshot') and 'not used' in n for n in notes)
    assert any(n.startswith("mystery.png: found a spectral graph screenshot but couldn't tell") for n in notes)
    assert plan.groups()['DuskBlue']['materials']['DuskBlue GVX R3 T2 remeasure.png'] == 'GVX R3 T2 remeasure'


def test_overview_search(monkeypatch):
    monkeypatch.setattr(ex, 'is_valid_overview_image', lambda b: b == b'ov2')
    monkeypatch.setattr(ex, 'is_valid_spectra_image', lambda b: False)
    monkeypatch.setattr(ex, 'is_valid_fmd_image', lambda b: False)
    monkeypatch.setattr(ex, 'extract_overview', lambda b, c=None: ex.OverviewPage(
        trials=[{'name': 'DuskBlue_GVX_R3_T2_remeasure', 'rows': {}}]))
    files = [{'name': 'DuskBlue R1 T2 GVX.png', 'bytes': b'png'}, {'name': 'DuskBlue Overview 1.png', 'bytes': b'ov'},
             {'name': 'cropped.png', 'bytes': b'ov2'}]
    assert 'cropped.png' not in ex.plan_queue(files).names.values()
    plan = ex.plan_queue(files, search_overview=True)
    assert plan.names['DuskBlue Overview 2.png'] == 'cropped.png'


# ---------------------------------------------------------------------------
# Pre-Final pictures (private data; skipped when absent)
# ---------------------------------------------------------------------------

def _prefinal(rel):
    path = os.path.join(PREFINAL, rel)
    if not os.path.exists(path):
        pytest.skip(f"{path} not available")
    with open(path, 'rb') as fh:
        return fh.read()


@pytest.mark.parametrize('rel, product, resin', [
    ('Citrine/Citrine XE GARMIN_FMD.png', 'ONCOLOR-YELLOW AC12425033-ZN', 'GRIVORY GVX-5H'),   # selected text
    ('FernGreen2/FernGreen GVX GARMIN_FMD.png', 'ONCOLOR-GREEN AC63425096-ZN', 'GRIVORY GVX-5H'),
    ('Rust/rust.png', 'ONCOLOR-VIOLET AG44425021-ZN', 'GRIVORY GV XE 11107'),
])
def test_prefinal_fmd_pictures(rel, product, resin):
    tab = ex.extract_fmd_image(_prefinal(rel))
    assert tab.rows[0][tab.product_col] == product
    assert ex.fmd_resin(b'', rel, table=tab) == resin
    assert not tab.flagged


def test_prefinal_found_files():
    for rel in ('SkyBlue/sky blue.xlsx', 'DuskBlue/duskblue.xlsx', 'Rust/rust.png'):
        assert ex.is_fmd_content(os.path.basename(rel), _prefinal(rel)), rel
    for rel in ('DuskBlue/DuskBlue_Study.xlsx', 'RoseMauve/RoseMauve_Study.xlsx', 'DuskBlue/remeasure.png',
                'DuskBlue/remeasure2.png', 'DuskBlue/remeasure3.png'):
        assert not ex.is_fmd_content(os.path.basename(rel), _prefinal(rel)), rel
    assert ex.spectra_sample_name(_prefinal('DuskBlue/remeasure2.png')) == 'DuskBlue_GVX_R3_T2_remeasure'
    assert ex.spectra_sample_name(_prefinal('DuskBlue/remeasure3.png')) == 'DuskBlue_GVX_R3_T3_remeasure'
