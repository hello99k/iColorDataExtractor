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


def _process(at):
    at.button(key='process').click().run()
    assert not at.exception, at.exception


def _markdown(at):
    return "\n".join(m.value for m in at.markdown)


def test_app_starts_empty():
    at = _app().run()
    assert not at.exception, at.exception
    page = _markdown(at)
    # one step at a time: the upload view, nothing of the later steps
    assert 'Extract color data' in page and 'class="qlist"' not in page
    assert not at.info and not [b for b in at.button if b.key in ('process', 'start_over')]
    # options sit behind one control; their toggles show their state
    assert at.toggle(key='search_fmd').value is True and at.toggle(key='online_cas').value is True


def test_app_upload_lists_first_then_screens():
    """A drop is queued at once (pending) and listed; screening runs after the page is drawn."""
    from test_jb5_build import _dusk_job
    from test_fmd_content import _fmd_xlsx
    at = _app().run()
    at.session_state['batches'] = [{'batch_id': 1, 'known': ('DuskBlue.jb5', 'notes.xlsx'),
                                    'flags': {'search_fmd': True, 'search_spectra': False, 'search_overview': False},
                                    'files': [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job(), 'pending': True},
                                              {'name': 'notes.xlsx', 'bytes': b'not a workbook', 'pending': True}]}]
    at.session_state['batch_counter'] = 2
    at.run()
    assert not at.exception, at.exception
    files = at.session_state['batches'][0]['files']
    assert [f['name'] for f in files] == ['DuskBlue.jb5'] and not any(f.get('pending') for f in files)
    page = _markdown(at)
    assert 'DuskBlue' in page and 'Job file: spectra read from DuskBlue.jb5' in page
    assert 'class="qlist"' in page and '1 color in the queue' in page              # the queue view
    assert 'class="sw" style="background:#' in page                                 # DuskBlue's measured swatch
    assert at.button(key='process').label == 'Process 1 color'
    # the file set aside is named in a notice that stays until dismissed
    assert '<b>1 file</b> not in the queue' in page and '<span>notes.xlsx</span>' in page
    at.button(key='dismiss_0').click().run()
    assert not at.session_state['notices'] and 'notes.xlsx' not in _markdown(at)
    # the app name goes home (the upload page), keeping the queue
    at.button(key='home').click().run()
    assert 'Add more files' in _markdown(at) and at.session_state['batches']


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
    _process(at)
    assert at.session_state['is_processed']
    assert at.session_state['zip_data'] and at.session_state['excel_data']
    assert list(at.session_state['workbooks']) == ['OliveDrab']        # per-color download
    assert at.session_state['run_summary']['processed'] > 0
    assert '1 workbook ready' in _markdown(at) and '0 errors' in _markdown(at)
    rows = at.session_state['run_summary']['rows']
    assert rows[0]['Color'] == 'OliveDrab' and rows[0]['Trials'] == 3 and rows[0]['LAB'] == '✅'
    assert 'FMD_XE' in rows[0]['Sheets']


def test_app_search_toggles_and_fmd_errors():
    from test_fmd_content import _fmd_xlsx
    at = _app().run()
    assert not at.exception, at.exception
    assert at.toggle(key='search_fmd').value is True
    assert at.toggle(key='search_spectra').value is False and at.toggle(key='search_overview').value is False
    files = [{'name': 'Citrine XE_FMD.xlsx', 'bytes': _fmd_xlsx('GRIVORY GVX-5H')},   # label vs declaration
             {'name': 'Rust XE_FMD.xlsx', 'bytes': _fmd_xlsx()},
             {'name': 'sky blue.xlsx', 'bytes': _fmd_xlsx(), 'detected': {'kind': 'fmd', 'label': ''},
              'scanned_for': ['fmd']}]
    at.session_state['batches'] = [{'batch_id': 1, 'files': files}]
    at.session_state['batch_counter'] = 2
    at.run()
    at.toggle(key='online_cas').set_value(False)
    at.run()
    assert not at.exception, at.exception
    _process(at)
    assert at.session_state['is_processed'] and at.session_state['zip_data']
    err = "Citrine XE_FMD.xlsx is labelled XE but declares GRIVORY GVX-5H. Check the file and re-upload."
    assert [e.value for e in at.error] == [err]
    summary = at.session_state['run_summary']
    assert summary['color_errors'] == {'Citrine': [err]}
    page = _markdown(at)
    assert 'Error in Citrine' in page and '1 error' in page          # red, naming the color
    # an option change (on the queue view) keeps the results, marked as made with the old options
    at.button(key='change').click().run()
    at.toggle(key='search_spectra').set_value(True).run()
    assert at.session_state['is_processed'] and at.session_state['results_stale']
    at.button(key='view_results').click().run()
    assert not at.exception, at.exception
    assert any('Options changed' in w.value for w in at.warning)
    assert {r['Color']: r['Sheets'] for r in summary['rows']} == {'Citrine': '', 'Rust': 'FMD_XE'}
    # no SkyBlue screenshots in the batch and every color has an FMD: reported, not guessed
    assert "found an FMD in sky blue.xlsx but couldn't tell which color it belongs to; not used" in summary['warnings']


def test_app_job_file_only():
    from test_jb5_build import _dusk_job
    at = _app().run()
    files = [{'name': 'DuskBlue.jb5', 'bytes': _dusk_job()}]
    at.session_state['batches'] = [{'batch_id': 1, 'files': files}]
    at.session_state['batch_counter'] = 2
    at.run()
    assert not at.exception, at.exception
    at.toggle(key='online_cas').set_value(False)
    at.run()
    page = _markdown(at)
    assert 'title="Job file: spectra read from DuskBlue.jb5' in page      # queue card chip with its tooltip
    assert 'No overview' in page
    _process(at)
    rows = at.session_state['run_summary']['rows']
    assert rows[0]['Color'] == 'DuskBlue' and rows[0]['Trials'] == 5 and rows[0]['LAB'] == '✅'
    assert rows[0]['Sources'] == 'Spectra: job file (6), screenshots (0) · LAB/ΔE: job file'
    assert [b for b in at.button if b.key == 'change'] and 'class="qlist"' not in _markdown(at)   # the results view
    at.button(key='change').click().run()                                 # back to the cards, marked done
    assert 'class="state ok">Done' in _markdown(at)
    at.button(key='start_over').click().run()
    assert not at.session_state['batches'] and not at.session_state['is_processed']
