"""Tests for the iColor job-file reader (jb5.py). Synthetic files only, plus an optional check against
a real job: set ICOLOR_JB5 to an OliveDrab.jb5 to run it."""
import os
import struct
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import jb5  # noqa: E402


def _record(name, values):
    """One sample record laid out like iColor's: name field, two spectrum headers, 43 floats."""
    head = struct.pack('<HHI', 700, 400, 10) + b'\x00' * 4
    vals = np.asarray(values, '<f4')
    body = name.encode('latin-1').ljust(0x38, b'\x00')
    return b'\xab' * 20 + body + head + vals[:3].tobytes() + head + vals.tobytes() + b'\xcd' * 30


def _job(*records):
    return b'\x09\xff\xfe\xff' + b''.join(_record(n, v) for n, v in records) + b'\x00' * 64


FLAT = np.full(43, 40.0)
RISING = np.linspace(20, 60, 43)


def test_reads_standard_and_trials():
    data = _job(('Coloro_043-32-06', FLAT), ('Coloro_043-32-06', FLAT),
                ('OliveDrab_XE', RISING), ('OliveDrab_Band', FLAT + 1))
    job = jb5.read_jb5(data)
    assert job.standard.name == 'Coloro_043-32-06'
    assert [t.name for t in job.trials] == ['OliveDrab_XE', 'OliveDrab_Band']
    assert job.trials[0].at([360, 780]).tolist() == pytest.approx([20, 60])
    assert job.trials[0].at([340, 800]).tolist() == pytest.approx([20, 60])     # ends repeat


def test_standard_repeated_after_a_trial():
    data = _job(('Coloro_008-54-10', FLAT), ('RoseMauveT2_GVX_GT11005', RISING), ('Coloro_008-54-10', FLAT))
    job = jb5.read_jb5(data)
    assert job.standard.name == 'Coloro_008-54-10'
    assert [t.name for t in job.trials] == ['RoseMauveT2_GVX_GT11005']


def test_empty_job():
    job = jb5.read_jb5(b'\x09\xff\xfe\xff' + b'\x00' * 400)
    assert job.standard is None and job.trials == [] and job.warnings


def test_white_and_identical_trial():
    white = jb5.Jb5Sample('White', np.full(43, 100.0))
    for _, key in jb5.ILLUMINANTS:
        assert jb5.lab(white, key).tolist() == pytest.approx([100, 0, 0], abs=1e-6)
    std = jb5.Jb5Sample('Std', RISING)
    rows = jb5.trial_rows(std, jb5.Jb5Sample('Same', RISING.copy()))['rows']
    for label, _ in jb5.ILLUMINANTS:
        assert rows[label]['DE*'] == 0 and rows[label]['DL*'] == 0     # no direction letter
    assert rows['D65']['MI-(1,2)'] == 0


def test_delta_cells_and_mi():
    std = jb5.Jb5Sample('Std', RISING)
    t = jb5.trial_rows(std, jb5.Jb5Sample('Lighter', RISING * 1.1))
    d65 = t['rows']['D65']
    assert d65['DL*'].endswith(' L') and float(d65['DL*'].split()[0]) > 0
    assert set(d65) >= {'DL*', 'Da*', 'Db*', 'DC*', 'DH*', 'DE*', 'MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)'}
    assert 'MI-(1,2)' not in t['rows']['TL84-10']


@pytest.mark.parametrize('h, dh, letter', [
    (31.2, -1, 'R'), (21.7, -1, 'B'), (5.1, -1, 'B'), (19.5, 1, 'Y'), (91.0, 1, 'G'), (98.0, -1, 'R'),
    (113.1, -1, 'Y'), (104.6, -1, 'R'), (173.1, 1, 'B'), (187.1, -1, 'Y'), (217.4, -1, 'G'),
    (253.6, 1, 'R'), (266.6, -1, 'G'), (288.7, -1, 'G'), (347.7, -1, 'B'),
])
def test_hue_letters_match_icolor(h, dh, letter):
    # (standard hue, sign of ΔH*) -> letter, as printed by iColor in the Garmin jobs
    assert jb5._hue_letter(h, dh) == letter


def test_color_and_material():
    assert jb5.color_and_material('OliveDrab_XE') == ('OliveDrab', 'XE')
    assert jb5.color_and_material('DuskBlue_GVX_R1_T2') == ('DuskBlue', 'GVX_R1_T2')
    assert jb5.color_and_material('Melon_band') == ('Melon', 'Band')


REAL = os.environ.get('ICOLOR_JB5')


@pytest.mark.skipif(not REAL or not os.path.exists(REAL or ''), reason='set ICOLOR_JB5 to OliveDrab.jb5')
def test_real_olivedrab_job():
    job = jb5.read_jb5(open(REAL, 'rb').read())
    assert job.standard.name == 'Coloro_043-32-06'
    assert jb5.lab_table(job.standard)['rows'][0][:3] == pytest.approx([35.12, -0.19, 10.47], abs=0.02)
    xe = jb5.trial_rows(job.standard, next(t for t in job.trials if t.name == 'OliveDrab_XE'))['rows']
    assert xe['D65']['DE*'] == pytest.approx(1.31, abs=0.02)
    assert xe['D65']['MI-(1,2)'] == pytest.approx(2.98, abs=0.05)
    assert xe['D65']['DL*'] == '0.10 L'
