"""
iColor job files (.jb5) in the workbook build: grouping, spectral columns, Overview trials renamed
and checked against the job, gaps filled from it, OCR skipped for the samples it has.

Synthetic jobs (built like tests/test_jb5.py) with OCR stubbed out, plus an optional run on the
real Pre-Final data: set ICOLOR_PREFINAL_DIR to the folder holding its color folders.
"""
import glob
import io
import os
import sys

import numpy as np
import openpyxl
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import extractor as ex  # noqa: E402
import jb5  # noqa: E402
from test_jb5 import _job  # noqa: E402

WL = jb5.FULL_WL.astype(float)


def _curve(peak, width=60.0, base=20.0, height=40.0):
    return base + height * np.exp(-((WL - peak) / width) ** 2)


STD = _curve(480)
SAMPLES = {                                     # distinct spectra -> distinct ΔE / MI
    'DuskBlue_XE_R1_T2': _curve(485, 62, 21),
    'DuskBlue_XE_R1_T4_R': _curve(470, 55, 19, 44),
    'DuskBlue_XE_R2_T1_R': _curve(490, 70, 22, 36),
    'DuskBlue_Al_A2': _curve(500, 50, 18, 42),
    'DuskBlue_Al_B1': _curve(460, 66, 20, 38),
}


def _dusk_job(names=None, std_name='Coloro_122-40-14'):
    names = list(SAMPLES) if names is None else names
    return _job((std_name, STD), (std_name, STD), *[(n, SAMPLES[n]) for n in names])


def _sample(name):
    return jb5.Jb5Sample(name, np.round(np.asarray(SAMPLES[name], '<f4').astype(float), 3))


STD_SAMPLE = jb5.Jb5Sample('Coloro_122-40-14', np.round(np.asarray(STD, '<f4').astype(float), 3))


def _ov_trial(job_name, shown_name=None, de_shift=0.0, drop=()):
    """An Overview trial as OCR would give it: the job's values under the name the Overview shows."""
    t = jb5.trial_rows(STD_SAMPLE, _sample(job_name))
    rows = {lbl: dict(r) for lbl, r in t['rows'].items() if lbl not in drop}
    if de_shift:
        rows['D65']['DE*'] = round(rows['D65']['DE*'] + de_shift, 2)
    return {'name': shown_name or job_name, 'rows': rows, 'complete': not drop, 'verified': True}


@pytest.fixture
def ocr(monkeypatch):
    """Stubs the screenshot readers; records which screenshots were OCR'd."""
    calls = {'spectra': [], 'overview': []}
    pages = {}

    def spectra(data, start_wl, end_wl, interval, warnings=None):
        calls['spectra'].append(data)
        wls = list(range(start_wl, end_wl + 1, interval))
        return pd.DataFrame({'WL (nm)': wls, 'Value': [12.34] * len(wls)}), True

    def overview(data, color=None):
        calls['overview'].append(data)
        return pages[data]

    monkeypatch.setattr(ex, 'extract_data_from_image', spectra)
    monkeypatch.setattr(ex, 'extract_overview', overview)
    calls['pages'] = pages
    return calls


def _sheet(wb_bytes, name):
    ws = openpyxl.load_workbook(io.BytesIO(wb_bytes))[name]
    return [list(r) for r in ws.iter_rows(values_only=True)]


# ---------------------------------------------------------------------------
# Upload classification and grouping
# ---------------------------------------------------------------------------

def test_jb5_classified_and_grouped():
    assert ex.classify_file('OliveDrab.jb5') == 'jb5'
    assert ex.classify_file('OliveDrab.JB5') == 'jb5'
    assert not ex.is_leftover('OliveDrab.jb5')
    typos = []
    groups = ex.group_files_by_color([
        'PurpleMauve Ref.png', 'PurpleMauve Band.png', 'PurpleMauve Overview.png', 'PrupleMauve.jb5',
        'DuskBlue Coloro.png', 'DuskBlue_Study.jb5', 'OliveDrab XE.png', 'oliveDRAB.jb5'], typos)
    assert list(groups) == ['PurpleMauve', 'DuskBlue', 'OliveDrab']
    assert list(groups['PurpleMauve']['jb5']) == ['PrupleMauve.jb5']
    assert ('PrupleMauve.jb5', 'PrupleMauve', 'PurpleMauve') in typos
    assert list(groups['DuskBlue']['jb5']) == ['DuskBlue_Study.jb5']
    assert list(groups['OliveDrab']['jb5']) == ['oliveDRAB.jb5']
    # a job file alone forms its color; screenshots with a trial suffix fold into it
    groups = ex.group_files_by_color(['RoseMauve.jb5', 'RoseMauveT2 GVX GT11005.png'])
    assert list(groups) == ['RoseMauve']
    assert groups['RoseMauve']['materials'] == {'RoseMauveT2 GVX GT11005.png': 'T2 GVX GT11005'}


def test_jb5_typo_with_tied_counts():
    typos = []
    groups = ex.group_files_by_color(['PurpleMauve Ref.png', 'PrupleMauve.jb5'], typos)
    assert list(groups) == ['PurpleMauve'] and 'PrupleMauve.jb5' in groups['PurpleMauve']['jb5']
    assert typos == [('PrupleMauve.jb5', 'PrupleMauve', 'PurpleMauve')]


def test_jb5_filed_by_sample_names():
    files = [{'name': 'DuskBlue Coloro.png', 'bytes': b'x'},
             {'name': 'OliveDrab Ref.png', 'bytes': b'y'},
             {'name': 'job 7.jb5', 'bytes': _dusk_job()}]
    plan = ex.plan_queue(files, scan=False)
    groups = plan.groups()
    assert list(groups) == ['DuskBlue', 'OliveDrab']
    assert list(groups['DuskBlue']['jb5']) == ['job 7.jb5']
    assert any(c == 'DuskBlue' and 'job 7.jb5' in m and "DuskBlue's" in m for c, m in plan.notes)


def test_jb5_upload_always_queued(monkeypatch):
    monkeypatch.setattr(ex, 'detect_content', lambda *a, **k: pytest.fail('a job file is not searched'))
    assert ex.scan_upload('Citrine.jb5', b'\x00' * 10) == {'name': 'Citrine.jb5', 'bytes': b'\x00' * 10}


# ---------------------------------------------------------------------------
# Spectral columns
# ---------------------------------------------------------------------------

def test_job_spectral_columns():
    job = jb5.read_jb5(_dusk_job())
    materials = {'DuskBlue Coloro.png': 'Coloro', 'DuskBlue R1 T2 XE.png': 'R1 T2 XE',
                 'DuskBlue R1 T4 (R) XE.png': 'R1 T4 (R) XE', 'DuskBlue R2 T1 XE.png': 'R2 T1 XE',
                 'DuskBlue A2 (A) Al.png': 'A2 (A) Al'}
    placed, notes = ex.job_spectral_columns('DuskBlue', job, materials)
    got = {s.name: (col, shot) for s, col, shot in placed}
    assert got == {
        'Coloro_122-40-14': ('Housing (Coloro)', 'DuskBlue Coloro.png'),
        'DuskBlue_XE_R1_T2': ('Housing (R1 T2 XE)', 'DuskBlue R1 T2 XE.png'),
        'DuskBlue_XE_R1_T4_R': ('Housing (R1 T4 (R) XE)', 'DuskBlue R1 T4 (R) XE.png'),   # exact tokens
        'DuskBlue_XE_R2_T1_R': ('Housing (R2 T1 XE)', 'DuskBlue R2 T1 XE.png'),           # trailing _R
        'DuskBlue_Al_A2': ('Housing (A2 (A) Al)', 'DuskBlue A2 (A) Al.png'),              # extra (A)
        'DuskBlue_Al_B1': ('Housing (Al B1)', None),                                      # no screenshot
    }
    assert notes == ["DuskBlue_Al_B1: no screenshot of this sample; spectra from the job file as 'Housing (Al B1)'"]


def test_job_spectral_columns_prefix_band_and_ref():
    job = jb5.Jb5Job(jb5.Jb5Sample('Coloro_008-54-10', STD),
                     [jb5.Jb5Sample('RoseMauveT2_GVX_GT11005', STD), jb5.Jb5Sample('RoseMauve_Band', STD),
                      jb5.Jb5Sample('RoseMauve_Cerakote', STD)])
    materials = {'RoseMauve Ref.png': 'Ref', 'RoseMauveT2 GVX GT11005.png': 'T2 GVX GT11005',
                 'RoseMauve Band.png': 'Band', 'RoseMauve Cerakote.png': 'Cerakote'}
    cols = [c for _, c, _ in ex.job_spectral_columns('RoseMauve', job, materials)[0]]
    assert cols == ['Housing (Ref)', 'Housing (T2 GVX GT11005)', 'Band', 'Housing (Cerakote)']
    # no screenshots at all: the standard is 'Housing (Ref)', trials are named from the job
    cols = [c for _, c, _ in ex.job_spectral_columns('RoseMauve', job, {})[0]]
    assert cols == ['Housing (Ref)', 'Housing (T2 GVX GT11005)', 'Band', 'Housing (Cerakote)']


def test_tag_keys():
    assert ex._tag_keys('R1 T4 (R) XE') == ex._tag_keys('XE R1 T4 R')
    assert ex._tag_keys('A2 (A) Al')[1] == ex._tag_keys('Al A2')[1]
    assert ex._tag_keys('A2 (A) Al')[0] != ex._tag_keys('Al A2')[0]


# ---------------------------------------------------------------------------
# Build: spectra from the job, OCR skipped
# ---------------------------------------------------------------------------

def test_build_spectra_from_job_skips_ocr(ocr):
    files = [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job(['DuskBlue_XE_R1_T2'])},
             {'name': 'DuskBlue Coloro.png', 'bytes': b'shot-coloro'},
             {'name': 'DuskBlue R1 T2 XE.png', 'bytes': b'shot-r1t2'},
             {'name': 'DuskBlue B3 Al.png', 'bytes': b'shot-b3'}]          # not in the job: OCR
    res = ex.build_color_workbooks(files, online_cas=False)
    assert ocr['spectra'] == [b'shot-b3']
    cr = res.colors['DuskBlue']
    assert list(cr.spectra.columns) == ['WL (nm)', 'Housing (B3 Al)', 'Housing (Coloro)', 'Housing (R1 T2 XE)']
    assert cr.spectra['WL (nm)'].tolist() == list(range(360, 751, 10))
    want = np.round(_sample('DuskBlue_XE_R1_T2').at(range(360, 751, 10)), 2)
    assert cr.spectra['Housing (R1 T2 XE)'].tolist() == pytest.approx(want.tolist(), abs=1e-9)
    assert cr.spectra['Housing (B3 Al)'].tolist() == [12.34] * 40
    # no Overview: LAB and ΔE come from the job
    assert cr.lab['rows'] == jb5.lab_table(STD_SAMPLE)['rows']
    assert [t['name'] for t in cr.trials] == ['DuskBlue_XE_R1_T2']
    assert 'LAB: recomputed from the job file (standard Coloro_122-40-14)' in cr.warnings
    assert 'DuskBlue_XE_R1_T2: not in the Overview; ΔE / MI recomputed from the job file' in cr.warnings
    assert cr.source_text == 'Spectra: job file (2), screenshots (1) · LAB/ΔE: job file'
    assert _sheet(res.workbooks['DuskBlue'], 'LAB')[0][0] == 'Coloro_122-40-14'
    assert res.colors['DuskBlue'].sheets == ['DuskBlue', 'LAB', 'DeltaE']


def test_empty_job_falls_back_to_screenshots(ocr):
    files = [{'name': 'Citrine.jb5', 'bytes': b'\x09\xff\xfe\xff' + b'\x00' * 400},
             {'name': 'Citrine Ref.png', 'bytes': b'shot-ref'},
             {'name': 'Citrine GVX.png', 'bytes': b'shot-gvx'}]
    res = ex.build_color_workbooks(files, online_cas=False)
    cr = res.colors['Citrine']
    assert sorted(ocr['spectra']) == [b'shot-gvx', b'shot-ref']
    assert 'Citrine.jb5: no measured samples in the job file; the screenshots are used instead' in cr.warnings
    assert list(cr.spectra.columns) == ['WL (nm)', 'Housing (GVX)', 'Housing (Ref)']
    assert cr.source_text == 'Spectra: screenshots (2) · LAB/ΔE: none'
    unreadable = ex.build_color_workbooks([{'name': 'Citrine.jb5', 'bytes': b'garbage'},
                                           {'name': 'Citrine Ref.png', 'bytes': b'r'}], online_cas=False)
    assert any(w.startswith('Citrine.jb5: ') and 'screenshots are used instead' in w
               for w in unreadable.colors['Citrine'].warnings)


# ---------------------------------------------------------------------------
# Build: Overview values renamed, cross-checked and completed from the job
# ---------------------------------------------------------------------------

def _overview_page(trials, lab=None):
    return ex.OverviewPage(lab=lab, trials=trials, found=True, lab_issue=None if lab else 'LAB table not found')


def test_overview_trials_renamed_by_name_and_values(ocr):
    ocr['pages'][b'ov'] = _overview_page([
        _ov_trial('DuskBlue_XE_R1_T2', 'DuskBlue_GVX_R1_T2'),          # stale name: values decide
        _ov_trial('DuskBlue_XE_R2_T1_R', 'DuskBlue_GVX_R2_T1'),        # stale name and remeasure tag
        _ov_trial('DuskBlue_Al_A2', 'duskblue al a2'),                 # same name but case / spaces
        _ov_trial('DuskBlue_Al_B1'),
    ], lab=jb5.lab_table(STD_SAMPLE) | {'source': 'ocr'})
    files = [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job()},
             {'name': 'DuskBlue Overview.png', 'bytes': b'ov'}]
    cr = ex.build_color_workbooks(files, online_cas=False).colors['DuskBlue']
    assert [t['name'] for t in cr.trials] == [
        'DuskBlue_XE_R1_T2', 'DuskBlue_XE_R2_T1_R', 'DuskBlue_Al_A2', 'DuskBlue_Al_B1',
        'DuskBlue_XE_R1_T4_R']                                         # not in the Overview: added
    for w in ['Overview names DuskBlue_GVX_R1_T2; the job file names it DuskBlue_XE_R1_T2; used DuskBlue_XE_R1_T2',
              'Overview names DuskBlue_GVX_R2_T1; the job file names it DuskBlue_XE_R2_T1_R; used DuskBlue_XE_R2_T1_R',
              'Overview names duskblue al a2; the job file names it DuskBlue_Al_A2; used DuskBlue_Al_A2',
              'DuskBlue_XE_R1_T4_R: not in the Overview; ΔE / MI recomputed from the job file']:
        assert w in cr.warnings
    assert not [w for w in cr.warnings if 'check the Overview reading' in w]
    assert cr.source_text == 'Spectra: job file (6), screenshots (0) · LAB/ΔE: overview, 1 trial from the job file'
    assert cr.sources['renamed'] == 3


def test_value_match_must_be_unique(ocr):
    twin = SAMPLES['DuskBlue_XE_R1_T2']
    job = _job(('Std', STD), ('Std', STD), ('DuskBlue_XE_A', twin), ('DuskBlue_XE_B', twin + 0.001))
    std = jb5.Jb5Sample('Std', np.round(np.asarray(STD, '<f4').astype(float), 3))
    t = jb5.trial_rows(std, jb5.Jb5Sample('x', np.round(np.asarray(twin, '<f4').astype(float), 3)))
    ocr['pages'][b'ov'] = _overview_page([dict(t, name='DuskBlue_GVX_A')])
    cr = ex.build_color_workbooks([{'name': 'DuskBlue.jb5', 'bytes': job},
                                   {'name': 'DuskBlue Overview.png', 'bytes': b'ov'}], online_cas=False).colors['DuskBlue']
    assert cr.trials[0]['name'] == 'DuskBlue_GVX_A'
    assert "trial 'DuskBlue_GVX_A' (Overview) is not in the job file; kept as read" in cr.warnings


def test_gaps_filled_and_cross_check(ocr):
    lab = jb5.lab_table(STD_SAMPLE)
    lab = dict(lab, rows=[list(r) for r in lab['rows']], standard_name='')
    lab['rows'][1][0] = round(lab['rows'][1][0] + 0.25, 2)            # TL84 L* misread
    lab['rows'][2][1] = round(lab['rows'][2][1] + 0.08, 2)            # within tolerance
    ov = _ov_trial('DuskBlue_XE_R1_T2', de_shift=0.3, drop=('LEDB2-10',))
    ov['rows']['D65']['MI-(1,3)'] = None
    ocr['pages'][b'ov'] = _overview_page([ov, _ov_trial('DuskBlue_Al_B1', de_shift=0.1)], lab=lab)
    files = [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job(['DuskBlue_XE_R1_T2', 'DuskBlue_Al_B1'])},
             {'name': 'DuskBlue Overview.png', 'bytes': b'ov'}]
    res = ex.build_color_workbooks(files, online_cas=False)
    cr = res.colors['DuskBlue']
    checks = [w for w in cr.warnings if 'check the Overview reading' in w]
    rec = jb5.trial_rows(STD_SAMPLE, _sample('DuskBlue_XE_R1_T2'))['rows']
    assert len(checks) == 2, checks
    assert checks[0] == (f"DuskBlue_XE_R1_T2 / D65: DE* is {rec['D65']['DE*'] + 0.3:.2f} in the Overview but "
                         f"{rec['D65']['DE*']:.2f} recomputed from the job file; check the Overview reading")
    assert checks[1].startswith('LAB TL84-10 L* is ')
    t = cr.trials[0]
    assert t['rows']['LEDB2-10'] == rec['LEDB2-10'] and t['rows']['D65']['MI-(1,3)'] == rec['D65']['MI-(1,3)']
    assert t['rows']['D65']['DE*'] == pytest.approx(rec['D65']['DE*'] + 0.3)      # the Overview's value stays
    assert 'DuskBlue_XE_R1_T2: 7 value(s) missing from the Overview recomputed from the job file' in cr.warnings
    assert cr.lab['rows'][1][0] == lab['rows'][1][0] and cr.lab['standard_name'] == 'Coloro_122-40-14'
    assert cr.source_text == 'Spectra: job file (3), screenshots (0) · LAB/ΔE: overview, gaps in 1 trial from the job file'
    rows = _sheet(res.workbooks['DuskBlue'], 'DeltaE')
    assert rows[0] == ex.DELTAE_COLUMNS and len(rows) == 1 + 8


def test_overview_without_lab_gets_job_lab(ocr):
    ocr['pages'][b'ov'] = _overview_page([_ov_trial('DuskBlue_XE_R1_T2')])
    files = [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job(['DuskBlue_XE_R1_T2'])},
             {'name': 'DuskBlue Overview.png', 'bytes': b'ov'}]
    cr = ex.build_color_workbooks(files, online_cas=False).colors['DuskBlue']
    assert cr.lab['rows'] == jb5.lab_table(STD_SAMPLE)['rows']
    assert not [w for w in cr.warnings if w.startswith('LAB missing')]
    assert 'LAB: the Overview has none (LAB table not found)' in cr.warnings
    assert cr.source_text == 'Spectra: job file (2), screenshots (0) · LAB/ΔE: overview, LAB from the job file'


# ---------------------------------------------------------------------------
# Real data (private; skipped when absent)
# ---------------------------------------------------------------------------

PREFINAL = os.environ.get('ICOLOR_PREFINAL_DIR', '')


@pytest.mark.skipif(not os.path.isdir(os.path.join(PREFINAL, 'DuskBlue')),
                    reason='set ICOLOR_PREFINAL_DIR to the Pre-Final color folders')
def test_prefinal_jobs():
    files = [{'name': os.path.basename(p), 'bytes': open(p, 'rb').read()}
             for c in ('DuskBlue', 'RoseMauve', 'Raspberry')
             for p in sorted(glob.glob(os.path.join(PREFINAL, c + '*', '*'))) if os.path.isfile(p)]
    res = ex.build_color_workbooks(files, online_cas=False)
    dusk, rose, rasp = (res.colors[c] for c in ('DuskBlue', 'RoseMauve', 'Raspberry'))
    assert dusk.sources['spectra_job'] == 14 and dusk.sources['spectra_shots'] == 0
    assert sum(1 for w in dusk.warnings if w.startswith('Overview names DuskBlue_GVX_')) == 8
    job = jb5.read_jb5(open(glob.glob(os.path.join(PREFINAL, 'DuskBlue*', 'DuskBlue.jb5'))[0], 'rb').read())
    assert sorted(t['name'] for t in dusk.trials) == sorted(t.name for t in job.trials)
    assert not [w for c in (dusk, rose, rasp) for w in c.warnings if 'check the Overview reading' in w]
    assert rose.sources['lab'] == 'job' and 'LAB' in rose.sheets
    assert rasp.sources['lab'] == 'job' and rasp.sheets[:3] == ['Raspberry', 'LAB', 'DeltaE']
    for cr in (dusk, rose):
        assert 'FMD_' in ' '.join(cr.sheets)
