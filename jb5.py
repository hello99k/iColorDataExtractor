"""
X-Rite iColor job files (.jb5): measured spectra of the standard and its trials.

A .jb5 is an MFC archive. Each sample record holds its name (ASCII, e.g. 'OliveDrab_XE') and its
reflectance in % at 360-780 nm every 10 nm (43 values; the instrument measures 400-700 nm and
iColor repeats the end values outside that range). Records are found by the spectrum header that
precedes the values (end nm, start nm as uint16, interval 10, then 8 zero bytes, written twice);
the name sits 0x38 bytes before the first header.

LAB, ΔE and MI are not stored; they are computed here the way iColor shows them:
  - L*a*b* with iColor's 10° weights for D65 / TL84 / CWF / LED-B2 (icolor_weights.py),
  - ΔE*ab (CIE76), ΔC*, ΔH* (signed), direction letters as iColor prints them,
  - MI-(1,n): |ΔLab under illuminant n - ΔLab under D65| (additive correction).
"""
import re
import struct
from dataclasses import dataclass, field

import numpy as np

from icolor_weights import WAVELENGTHS, WEIGHTS

JB5_EXT = '.jb5'
FULL_WL = np.arange(360, 790, 10)                     # the 43 stored values
# DeltaE-sheet illuminant label -> LAB-sheet label / weights key (same order as extractor.ILLUMINANTS)
ILLUMINANTS = [('D65', 'D65'), ('TL84-10', 'TL84-10'), ('F02-10 (CWF)', 'CWF'), ('LEDB2-10', 'LEDB2-10')]
LETTER_MIN = 0.02                                     # iColor prints no direction letter below this

_HDR_RE = re.compile(rb'(?s)(..)(..)\x0a\x00\x00\x00\x00\x00\x00\x00')
_NAME_BACK = 0x38


@dataclass
class Jb5Sample:
    name: str
    reflectance: np.ndarray                           # % at FULL_WL
    measured: tuple = (400, 700)

    def at(self, wavelengths):
        """Reflectance (%) at the given wavelengths; outside 360-780 nm the end values repeat."""
        return np.interp(np.asarray(wavelengths, float), FULL_WL, self.reflectance)


@dataclass
class Jb5Job:
    standard: Jb5Sample | None = None
    trials: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def is_jb5_filename(filename):
    return str(filename).lower().endswith(JB5_EXT)

def read_jb5(data):
    """Parses a .jb5. The standard is the record whose name appears more than once (iColor stores
    it twice); without a repeat, the first record. An empty job gives Jb5Job() with no samples."""
    heads = []
    for m in _HDR_RE.finditer(data):
        end, start = struct.unpack('<HH', m.group(1) + m.group(2))
        if 300 <= start < end <= 800:
            heads.append((m.start(), m.end(), start, end))
    records, i = [], 0
    while i + 1 < len(heads):
        a, b = heads[i], heads[i + 1]
        if b[0] - a[1] == 12 and a[2:] == b[2:] and b[1] + 43 * 4 <= len(data):
            raw = data[max(0, a[0] - _NAME_BACK):a[0]].split(b'\x00')[0]
            vals = np.frombuffer(data[b[1]:b[1] + 43 * 4], dtype='<f4').astype(float)
            name = raw.decode('latin-1').strip()
            if name and np.all(np.isfinite(vals)) and vals.min() >= 0 and vals.max() < 200:
                records.append(Jb5Sample(name, np.round(vals, 3), (a[2], a[3])))
            i += 2
        else:
            i += 1
    job = Jb5Job()
    if not records:
        job.warnings.append('no measured samples in the job file')
        return job
    names = [r.name for r in records]
    std = next((n for n in names if names.count(n) > 1), names[0])
    job.standard = next(r for r in records if r.name == std)
    seen = {std}
    for r in records:
        if r.name not in seen:
            seen.add(r.name)
            job.trials.append(r)
    return job


def color_and_material(name):
    """'OliveDrab_XE' -> ('OliveDrab', 'XE'); 'DuskBlue_GVX_R1_T2' -> ('DuskBlue', 'GVX_R1_T2');
    'RoseMauveT2_GVX_GT11005' -> ('RoseMauveT2', 'GVX_GT11005') (callers fold trial suffixes)."""
    head, _, rest = name.partition('_')
    return head, ('Band' if rest.lower() == 'band' else rest)


# ---------------------------------------------------------------------------
# Colorimetry
# ---------------------------------------------------------------------------

def _f(t):
    d = 6 / 29
    return np.where(t > d ** 3, np.cbrt(t), t / (3 * d * d) + 4 / 29)


def lab(sample, illuminant):
    """L*a*b* of a sample under 'D65' / 'TL84-10' / 'CWF' / 'LEDB2-10' (iColor weights, 10°)."""
    w = np.asarray(WEIGHTS[illuminant])
    xyz = (sample.at(WAVELENGTHS) / 100.0) @ w
    fx, fy, fz = _f(xyz / w.sum(0))
    return np.array([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)])


def _lch(v):
    return float(np.hypot(v[1], v[2])), float(np.degrees(np.arctan2(v[2], v[1])) % 360)


def lab_table(standard):
    """The extractor's LAB dict for the standard: rows [L, a, b, C, h] per LAB-sheet illuminant."""
    rows = []
    for _, key in ILLUMINANTS:
        v = lab(standard, key)
        c, h = _lch(v)
        rows.append([round(float(x), 2) for x in (*v, c, h)])
    return {'standard_name': standard.name, 'rows': rows, 'verified': True, 'source': 'jb5'}


def _hue_letter(h_std, dh):
    """iColor's ΔH* letter: the next hue axis (R 0°, Y 90°, G 180°, B 270°) in the direction the hue
    turns, skipping an axis less than 22.5° away from the standard's hue."""
    if dh >= 0:
        axis = int(np.ceil((h_std + 22.5) / 90.0)) * 90
    else:
        axis = int(np.floor((h_std - 22.5) / 90.0)) * 90
    return 'RYGB'[(axis // 90) % 4]


def _cell(v, letter):
    v = round(float(v), 2)
    v = 0.0 if v == 0 else v
    return f"{v:.2f} {letter}" if abs(v) >= LETTER_MIN else v


def trial_rows(standard, trial):
    """The extractor's trial dict ({'name', 'rows': {illuminant: {...}}, 'complete', 'verified'})
    with ΔL*, Δa*, Δb*, ΔC*, ΔH* (lettered as in iColor), ΔE* and, on the D65 row, MI-(1,2..4)."""
    rows, deltas = {}, {}
    for label, key in ILLUMINANTS:
        s, t = lab(standard, key), lab(trial, key)
        d = t - s
        (cs, hs), (ct, ht) = _lch(s), _lch(t)
        dc = ct - cs
        de = float(np.linalg.norm(d))
        dh_abs = float(np.sqrt(max(de ** 2 - d[0] ** 2 - dc ** 2, 0.0)))
        turn = (ht - hs + 180) % 360 - 180
        dh = dh_abs if turn >= 0 else -dh_abs
        deltas[label] = d
        rows[label] = {
            'DL*': _cell(d[0], 'L' if d[0] > 0 else 'D'),
            'Da*': _cell(d[1], 'R' if d[1] > 0 else 'G'),
            'Db*': _cell(d[2], 'Y' if d[2] > 0 else 'B'),
            'DC*': _cell(dc, 'B' if dc > 0 else 'D'),
            'DH*': _cell(dh, _hue_letter(hs, dh)),
            'DE*': round(de, 2),
        }
    ref = deltas['D65']
    for k, (label, _) in enumerate(ILLUMINANTS[1:], start=2):
        rows['D65'][f'MI-(1,{k})'] = round(float(np.linalg.norm(deltas[label] - ref)), 2)
    return {'name': trial.name, 'rows': rows, 'complete': True, 'verified': True, 'source': 'jb5'}
