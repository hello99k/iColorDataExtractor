"""
CAS number -> chemical name lookup used for the FMD 'CAS Name' column.

1. A built-in table of pigments / additives that commonly show up in Full
   Material Declarations for coloured plastics.
2. Optionally, PubChem PUG REST (only the CAS number itself is ever sent).

`lookup_cas_names(cas_numbers, online=True)` is the main entry point.
"""

from __future__ import annotations

import re
from collections import Counter
from urllib.parse import quote

try:  # requests is optional: without it only the built-in table is used
    import requests
except ImportError:  # pragma: no cover
    requests = None

try:
    import streamlit as st
    _cache = st.cache_data(show_spinner=False, ttl=7 * 24 * 3600, max_entries=2000)
except Exception:  # pragma: no cover - streamlit missing
    from functools import lru_cache
    _cache = lru_cache(maxsize=2000)


PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
ONLINE_TIMEOUT = 4  # seconds per request

# Common colorants / fillers / additives in pigmented plastics.
BUILTIN_CAS_NAMES = {
    # --- from the reference FMD ---
    "1314-98-3": "Zinc sulfide",
    "1345-16-0": "C.I. Pigment Blue 28",
    "68186-91-4": "Pigment Black 28",
    "12769-96-9": "C.I. Pigment Violet 15",
    "73138-45-1": "Fatty acids, montan-wax, ethylene esters",
    # --- white pigments / fillers ---
    "13463-67-7": "Titanium dioxide",
    "1317-80-2": "Titanium dioxide (rutile)",
    "1314-13-2": "Zinc oxide",
    "7727-43-7": "Barium sulfate",
    "471-34-1": "Calcium carbonate",
    "14807-96-6": "Talc",
    "12001-26-2": "Mica",
    "7631-86-9": "Silicon dioxide",
    "1344-28-1": "Aluminium oxide",
    "21645-51-2": "Aluminium hydroxide",
    "1309-48-4": "Magnesium oxide",
    "65997-17-3": "Glass, oxide, chemicals (glass fibre)",
    # --- blacks ---
    "1333-86-4": "Carbon black",
    "7782-42-5": "Graphite",
    "1317-61-9": "Iron(II,III) oxide (C.I. Pigment Black 11)",
    # --- iron oxides ---
    "1309-37-1": "Iron(III) oxide (C.I. Pigment Red 101)",
    "1332-37-2": "Iron oxide",
    "51274-00-1": "Iron oxide yellow (C.I. Pigment Yellow 42)",
    "20344-49-4": "Iron hydroxide oxide (FeO(OH))",
    # --- inorganic / mixed metal oxide pigments ---
    "57455-37-5": "Ultramarine blue (C.I. Pigment Blue 29)",
    "1308-38-9": "Chromium(III) oxide (C.I. Pigment Green 17)",
    "68186-85-6": "C.I. Pigment Green 50",
    "68187-11-1": "C.I. Pigment Blue 36",
    "68186-90-3": "C.I. Pigment Brown 24",
    "8007-18-9": "C.I. Pigment Yellow 53",
    "1344-37-2": "C.I. Pigment Yellow 34",
    "12656-85-8": "C.I. Pigment Red 104",
    "7429-90-5": "Aluminium",
    "14059-33-7": "Bismuth vanadate (C.I. Pigment Yellow 184)",
    # --- organic pigments ---
    "147-14-8": "Copper phthalocyanine (C.I. Pigment Blue 15)",
    "1328-53-6": "C.I. Pigment Green 7",
    "14302-13-7": "C.I. Pigment Green 36",
    "81-77-6": "Indanthrone (C.I. Pigment Blue 60)",
    "6358-30-1": "C.I. Pigment Violet 23",
    "1047-16-1": "Quinacridone (C.I. Pigment Violet 19)",
    "980-26-7": "C.I. Pigment Red 122",
    "84632-65-5": "C.I. Pigment Red 254",
    "5281-04-9": "C.I. Pigment Red 57:1",
    "4424-06-0": "C.I. Pigment Orange 43",
    "5567-15-7": "C.I. Pigment Yellow 83",
    "5590-18-1": "C.I. Pigment Yellow 110",
    "30125-47-4": "C.I. Pigment Yellow 138",
    "36888-99-0": "C.I. Pigment Yellow 139",
    "31837-42-0": "C.I. Pigment Yellow 151",
    "42844-93-9": "Nickel benzimidazolone azomethine complex (C.I. Pigment Orange 68)",
    "3089-17-6": "2,9-Dichloroquinacridone (C.I. Pigment Red 202)",
    "56279-27-7": "C.I. Pigment Yellow 192",
    "346709-25-9": "Pyrimido[5,4-g]pteridine-tetramine tosylate, base-hydrolyzed (pteridine yellow)",
    # --- solvent dyes ---
    "81-48-1": "C.I. Solvent Violet 13",
    "128-80-3": "C.I. Solvent Green 3",
    "81-39-0": "C.I. Solvent Red 52",
    "82-38-2": "C.I. Solvent Red 111",
    "20749-68-2": "C.I. Solvent Red 135",
    "2744-50-5": "Diisobutyl perylenedicarboxylate (C.I. Solvent Green 5)",
    # --- waxes, lubricants, stabilisers, brighteners ---
    "8002-53-7": "Montan wax",
    "110-30-5": "N,N'-Ethylenebis(stearamide)",
    "57-11-4": "Stearic acid",
    "557-05-1": "Zinc stearate",
    "1592-23-0": "Calcium stearate",
    "6683-19-8": "Pentaerythritol tetrakis(3-(3,5-di-tert-butyl-4-hydroxyphenyl)propionate)",
    "2082-79-3": "Octadecyl 3-(3,5-di-tert-butyl-4-hydroxyphenyl)propionate",
    "23128-74-7": "N,N'-Hexane-1,6-diylbis(3-(3,5-di-tert-butyl-4-hydroxyphenylpropionamide))",
    "31570-04-4": "Tris(2,4-di-tert-butylphenyl) phosphite",
    "7128-64-5": "2,5-Thiophenediylbis(5-tert-butyl-1,3-benzoxazole)",
    "42774-15-2": "N,N'-Bis(2,2,6,6-tetramethyl-4-piperidyl)isophthalamide (HALS)",
    "202483-55-4": "Polymeric HALS (Hostavin N30 type)",
    "119345-01-6": "Phosphonite antioxidant (P-EPQ type)",
    "23949-66-8": "2-Ethoxy-2'-ethyloxanilide (UV absorber)",
    # --- common base polymers ---
    "9002-88-4": "Polyethylene",
    "9003-07-0": "Polypropylene",
    "9003-53-6": "Polystyrene",
    "25038-54-4": "Polyamide 6",
    "32131-17-2": "Polyamide 66",
    "25038-74-8": "Polyamide 12",
}

_CAS_RE = re.compile(r'^(\d{2,7})-(\d{2})-(\d)$')
_NA_VALUES = {'', 'n/a', 'na', 'n.a.', 'none', '-', '--', 'not applicable'}


def normalize_cas(value):
    """Returns a canonical CAS string ('1314-98-3') or None if `value` is not a valid CAS number."""
    if value is None:
        return None
    s = str(value).strip().replace('‐', '-').replace('‑', '-').replace('–', '-').replace(' ', '')
    m = _CAS_RE.match(s)
    if not m:
        return None
    digits = (m.group(1) + m.group(2))[::-1]
    check = sum((i + 1) * int(d) for i, d in enumerate(digits)) % 10
    if check != int(m.group(3)):
        return None
    return f"{int(m.group(1))}-{m.group(2)}-{m.group(3)}"


def is_na(value):
    return value is None or str(value).strip().lower() in _NA_VALUES


def _pick_synonym(synonym_lists):
    """Most common first 'real' synonym across PubChem substance records."""
    votes = Counter()
    for syns in synonym_lists:
        for s in syns:
            if _CAS_RE.match(s) or re.match(r'^(EINECS|EC|UNII|DTXSID|CHEMBL|NSC|SCHEMBL)[\s\-]', s, re.I) \
                    or re.fullmatch(r'[A-Z0-9]{8,12}', s):
                continue
            votes[s] += 1
            break
    return votes.most_common(1)[0][0] if votes else None


@_cache
def _pubchem_name(cas):
    """Looks a (validated) CAS number up on PubChem. Returns a name or None."""
    if requests is None or normalize_cas(cas) != cas:
        return None
    key = quote(cas, safe='-')
    try:
        r = requests.get(f"{PUBCHEM_BASE}/compound/name/{key}/property/Title/JSON", timeout=ONLINE_TIMEOUT)
        if r.status_code == 200:
            props = r.json().get('PropertyTable', {}).get('Properties', [])
            if props and props[0].get('Title'):
                return props[0]['Title']
        r = requests.get(f"{PUBCHEM_BASE}/substance/name/{key}/synonyms/JSON", timeout=ONLINE_TIMEOUT)
        if r.status_code == 200:
            info = r.json().get('InformationList', {}).get('Information', [])
            return _pick_synonym([i.get('Synonym', []) for i in info])
    except Exception:
        return None
    return None


def lookup_cas_name(value, online=True):
    """
    Name for one CAS cell value.
    Returns (name, status): status is 'na', 'builtin', 'online', 'invalid' or 'unknown'.
    """
    if is_na(value):
        return 'n/a', 'na'
    cas = normalize_cas(value)
    if cas is None:
        return None, 'invalid'
    if cas in BUILTIN_CAS_NAMES:
        return BUILTIN_CAS_NAMES[cas], 'builtin'
    if online:
        name = _pubchem_name(cas)
        if name:
            return name, 'online'
    return None, 'unknown'


def lookup_cas_names(values, online=True):
    """
    Looks up many CAS cell values.
    Returns (names: dict value -> name-or-None, unknown: list of values that could not be resolved).
    """
    names, unknown = {}, []
    for v in values:
        key = '' if v is None else str(v).strip()
        if key in names:
            continue
        name, status = lookup_cas_name(v, online=online)
        names[key] = name
        if status in ('invalid', 'unknown'):
            unknown.append(key)
    return names, unknown
