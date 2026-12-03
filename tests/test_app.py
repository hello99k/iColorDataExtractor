"""
Smoke test of the Streamlit UI with streamlit.testing (no browser needed):
the app starts, renders the queue for pre-loaded files and processes it.

    pytest -q tests/test_app.py
"""

import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.dirname(HERE)
sys.path.insert(0, APP_DIR)
sys.path.insert(0, HERE)

from streamlit.testing.v1 import AppTest  # noqa: E402

DATA_DIR = os.environ.get('ICOLOR_DATA_DIR', os.path.join(APP_DIR, '..', 'data', 'zip10-20'))


def _app():
    os.chdir(APP_DIR)
    return AppTest.from_file(os.path.join(APP_DIR, 'app.py'), default_timeout=600)


def test_app_starts_empty():
    at = _app().run()
    assert not at.exception, at.exception
    assert any('queue is currently empty' in i.value for i in at.info)


def test_app_processes_queue():
    folder = os.path.join(DATA_DIR, 'OliveDrab')
    if not os.path.isdir(folder):
        import pytest
        pytest.skip('sample screenshots not available')
    from test_extract import make_fmd_fixture, OUT_DIR, EXAMPLE
    files = [{'name': os.path.basename(p), 'bytes': open(p, 'rb').read()}
             for p in sorted(glob.glob(os.path.join(folder, '*.png')))]
    if os.path.exists(EXAMPLE):
        fx = make_fmd_fixture(os.path.join(OUT_DIR, 'fmd_test', 'OliveDrab XE_FMD.xlsx'))
        files.append({'name': os.path.basename(fx), 'bytes': open(fx, 'rb').read()})

    at = _app()
    at.session_state['batches'] = [{'batch_id': 1, 'files': files}]
    at.session_state['batch_counter'] = 2
    at.run()
    assert not at.exception, at.exception
    at.toggle(key='online_cas').set_value(False)
    at.run()
    process = [b for b in at.button if 'Process Batch Queue' in b.label][0]
    process.click().run()
    assert not at.exception, at.exception
    assert at.session_state['is_processed']
    assert at.session_state['zip_data'] and at.session_state['excel_data']
    assert any('Successfully extracted' in s.value for s in at.success)
    rows = at.session_state['run_summary']['rows']
    assert rows[0]['Color'] == 'OliveDrab' and rows[0]['Trials'] == 3 and rows[0]['LAB'] == '✅'
    assert 'FMD_XE' in rows[0]['Sheets']
