#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
What trackBatch needs to know about each clip, read from its Excel file ONCE and remembered.

Opening hundreds of Excel files takes a while, and files that are only in OneDrive have to be downloaded first.
So each file is opened once, everything the menu needs is taken from it, and that summary is saved on this
computer (not in OneDrive; see saveFolder). The next launch opens only the Excel files that changed.

The saved summaries are only a shortcut. If they are missing, damaged, or from another version of these
scripts, the Excel files are simply read again. It is always safe to delete the folder.

A summary (get) is a dictionary:
    status     what has been done for the clip (trackBatch.clipStatus)
    info       cruise bouts, speeds, tracked steps (cruiseSummaries.readClip), or None if the path is not analyzed
    species    from the identity sheet
    marks      {steptracking sheet: {'L1_down': [times], ...}}
    timing     [(leg, touch-down)] of the steps in the step_timing sheet, or None if there is no such sheet
    analysis   {steptracking sheet: fingerprint of the marks that analyzeSteps used}

Reading is about 3 times faster with python-calamine (pip install python-calamine). Without it, openpyxl is used.
"""

import atexit
import hashlib
import os
import pickle
import sys
import tempfile
import time

ANALYSIS_SHEET = 'step_analysis'   # which marks the step analysis was made from (analyzeSteps)
RESULT_SHEETS = ['step_timing', 'step_stats', 'gait_styles']   # what analyzeSteps saves
TRY_AGAIN = 60                     # seconds before a file that could not be read is tried again

#### opening an Excel file ###################################################

class _FastBook:
    ''' an Excel file, read with python-calamine '''

    def __init__(self, excel_file):
        from python_calamine import CalamineWorkbook
        self.book = CalamineWorkbook.from_path(excel_file)
        self.sheetnames = list(self.book.sheet_names)

    def rows(self, sheet, n=None):
        ''' the rows of a sheet as tuples (None = empty cell); n: only the first n rows '''
        page = self.book.get_sheet_by_name(sheet)
        rows = page.to_python(skip_empty_area=False, nrows=n) if n else page.to_python(skip_empty_area=False)
        return [tuple(None if value == '' else value for value in row) for row in rows]

    def close(self):
        self.book.close()

class _SlowBook:
    ''' the same with openpyxl '''

    def __init__(self, excel_file):
        import openpyxl
        self.book = openpyxl.load_workbook(excel_file, read_only=True)
        self.sheetnames = self.book.sheetnames

    def rows(self, sheet, n=None):
        return [tuple(None if value == '' else value for value in row)
                for row in self.book[sheet].iter_rows(max_row=n, values_only=True)]

    def close(self):
        self.book.close()

def openBook(excel_file):
    try:
        return _FastBook(excel_file)
    except OSError:
        raise
    except Exception:   # not installed, or a file it cannot read
        return _SlowBook(excel_file)

#### one summary #############################################################

def read(movie_file, excel_file):
    ''' the summary of one clip, from its Excel file '''
    import cruiseSummaries
    book = openBook(excel_file)
    try:
        sheets = book.sheetnames
        status = {'excel': True, 'tracked': False, 'analyzed': 'path_stats' in sheets, 'measured': False,
                  'legs_measured': False, 'legs_auto': 'leg4_length_auto' in sheets, 'flagged': False, 'warning': '',
                  'step_sheets': [s for s in sheets if s.startswith('steptracking')],
                  'steps_analyzed': 'step_timing' in sheets}
        if 'pathtracking' in sheets:
            status['tracked'] = 'xcoords' in next(iter(book.rows('pathtracking', 1)), ())
        path_stats = pairs(book, 'path_stats')
        status['measured'] = number(path_stats.get('manual length (pixels)')) > 0
        status['body_measured'] = status['measured'] or 'body_length' in sheets   # manualCritterMeasurement, bodies
        warning = str(path_stats.get('tracking warning') or '').strip()
        if warning not in ['', 'nan']:   # a bad track (analyzeTrack): track it again by clicking
            status['flagged'], status['warning'] = True, warning
        if 'leg4_length' in sheets:  # marked by hand, or automatic lengths from an older version of leg4Length
            automatic = any(row[:2] == ('method', 'automatic') for row in book.rows('leg4_length'))
            status['legs_auto' if automatic else 'legs_measured'] = True
        status['track_ok'] = status['tracked'] and not status['flagged']
        marks = {s: marksOf(book.rows(s)[1:]) for s in status['step_sheets']}
        return {'status': status, 'info': cruiseSummaries.clipInfo(movie_file, book, path_stats, marks),
                'species': str(pairs(book, 'identity').get('species') or ''), 'marks': marks,
                'cruising': str(path_stats.get('cruise bout timing') or ''),
                'timing': timingOf(book), 'missing': [s for s in RESULT_SHEETS if s not in sheets],
                'wrong_labels': wrongLabels(book, path_stats.get('cruise bout timing')), 'analysis': pairs(book, ANALYSIS_SHEET) if ANALYSIS_SHEET in sheets else {}}
    finally:
        book.close()

def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')

def pairs(book, sheet):
    ''' the first two columns of a sheet, as a dictionary '''
    if sheet not in book.sheetnames:
        return {}
    return {row[0]: row[1] for row in book.rows(sheet)[1:] if len(row) > 1 and row[0] is not None}

def marksOf(rows):
    ''' {'L1_down': [times], ...} from the rows of a steptracking sheet (without its header) '''
    marks = {}
    for row in rows:
        if len(row) > 1 and row[0]:
            times = [number(x) for x in str(row[1] if row[1] is not None else '').split()]
            marks[str(row[0])] = sorted(t for t in times if t == t)
    return marks

def timingOf(book):
    if 'step_timing' not in book.sheetnames:
        return None
    rows = book.rows('step_timing')
    header = list(rows[0]) if rows else []
    if 'legID' not in header or 'DownTime' not in header:
        return []
    leg, down = header.index('legID'), header.index('DownTime')
    return sorted((str(row[leg]), round(number(row[down]), 3)) for row in rows[1:] if row[leg])

def wrongLabels(book, cruising):
    '''
    number of steps in step_timing whose cruising label does not fit the cruise bouts: called cruising with a stance
    outside them, or not cruising well inside one. The path was analyzed again since.
    0 if there are no such labels, or path_stats has no cruise bouts row
    '''
    if 'step_timing' not in book.sheetnames or 'cruise bout timing' not in pairs(book, 'path_stats'):
        return 0
    rows = book.rows('step_timing')
    header = list(rows[0]) if rows else []
    if not {'DownTime', 'UpTime', 'cruising_during_step'} <= set(header):
        return 0
    down, up, label = [header.index(c) for c in ['DownTime', 'UpTime', 'cruising_during_step']]
    bouts = []
    for bout in str(cruising or '').split(';'):
        ends = [number(x) for x in bout.strip().split('-')]
        if len(ends) == 2:
            bouts.append(ends)
    slack = .1   # seconds: labels go by video frames, so a stance can stick out of its bout by a frame or two
    wrong = 0
    for row in rows[1:]:
        cruised = str(row[label]).lower() in ['true', '1', '1.0']
        room = slack if cruised else -slack
        inside = any(a - room <= number(row[down]) and number(row[up]) <= b + room for a, b in bouts)
        wrong += cruised != inside
    return wrong

#### is the step analysis up to date? ########################################

def fingerprint(marks, cruising=''):
    ''' a short code for the marks of a bout and the cruise bouts of its clip: it changes if any of them changes '''
    text = ';'.join(leg_state + ':' + ' '.join('{:.3f}'.format(t) for t in sorted(times))
                    for leg_state, times in sorted(marks.items()) if times)
    return hashlib.sha1((text + '|' + str(cruising or '').strip()).encode()).hexdigest()[:12]

def completeSteps(marks):
    ''' [(leg, touch-down)] of the complete steps in a bout: the ones that analyzeSteps saves '''
    steps = []
    for leg in sorted(set(k.split('_')[0] for k in marks)):
        downs, ups = marks.get(leg + '_down', []), marks.get(leg + '_up', [])
        if not downs or not ups:
            continue
        if downs[0] > ups[0]:
            ups = ups[1:]
        if ups and ups[-1] > downs[-1]:
            ups = ups[:-1]
        if len(downs) == len(ups) + 1:
            steps += [(leg, round(t, 3)) for t in downs[:-1]]
    return steps

def analysisIsCurrent(summary, sheets):
    '''
    was the step analysis (step_timing) made from the marks that are in these steptracking sheets now?
    With the fingerprints that analyzeSteps saves; for clips analyzed before Dec 26 2026, by comparing the steps
    and their cruising labels. A clip that misses a results sheet is not current
    '''
    if summary['timing'] is None or summary['missing']:
        return False
    marks = {s: summary['marks'].get(s, {}) for s in sheets}
    if summary['analysis']:
        return summary['analysis'] == {s: fingerprint(m, summary['cruising']) for s, m in marks.items()}
    return summary['wrong_labels'] == 0 and summary['timing'] == sorted(step for m in marks.values() for step in completeSteps(m))

#### remembering the summaries ###############################################

def saveFolder():
    ''' where summaries are saved: a folder on this computer that no cloud app syncs '''
    if sys.platform == 'darwin':
        base = os.path.expanduser('~/Library/Caches')
    elif os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or tempfile.gettempdir()
    else:
        base = os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
    return os.path.join(base, 'crittergait')

def _code():
    ''' changes when the scripts that make the summaries change: older summaries are not used then '''
    import cruiseSummaries
    code = hashlib.sha1()
    for script in [__file__, cruiseSummaries.__file__]:
        with open(script, 'rb') as f:
            code.update(f.read())
    return code.hexdigest()

_folders = {}     # folder: {excel file name: ((time changed, size), summary)}
_changed = set()  # folders with new summaries that are not saved yet
problems = {}     # excel file: (when it was tried, (time changed, size), what went wrong)

def _saveFile(folder):
    return os.path.join(saveFolder(), hashlib.sha1(folder.encode()).hexdigest()[:16] + '.pickle')

def _load(folder):
    ''' the saved summaries of the clips in this folder ({} if there are none that can be used) '''
    try:
        with open(_saveFile(folder), 'rb') as f:
            saved = pickle.load(f)
        if saved['code'] == _code() and saved['folder'] == folder and isinstance(saved['clips'], dict):
            return saved['clips']
    except Exception:   # missing or damaged: everything is read again
        pass
    return {}

def save():
    ''' save the new summaries for the next launch '''
    for folder in list(_changed):
        _changed.discard(folder)
        try:
            here = set(os.listdir(folder))
            clips = {name: clip for name, clip in _folders[folder].items() if name in here}
            os.makedirs(saveFolder(), exist_ok=True)
            handle, temporary = tempfile.mkstemp(dir=saveFolder())
            with os.fdopen(handle, 'wb') as f:
                pickle.dump({'code': _code(), 'folder': folder, 'clips': clips}, f, protocol=4)
            os.replace(temporary, _saveFile(folder))
        except Exception:   # no room, or not allowed: the next launch reads the files again
            pass

atexit.register(save)

def get(movie_file):
    ''' the summary of a clip, or None if it has no Excel file or that cannot be read now (see problems) '''
    excel_file = os.path.abspath(os.path.splitext(movie_file)[0] + '.xlsx')
    folder, name = os.path.split(excel_file)
    try:
        stat = os.stat(excel_file)
    except OSError:
        return None
    version = (stat.st_mtime_ns, stat.st_size)
    if folder not in _folders:
        _folders[folder] = _load(folder)
    clips = _folders[folder]
    if name in clips and clips[name][0] == version:
        return clips[name][1]
    tried = problems.get(excel_file)
    if tried and tried[1] == version and time.time() - tried[0] < TRY_AGAIN:
        return None
    try:
        summary = read(os.path.basename(movie_file), excel_file)
    except Exception as problem:   # e.g. OneDrive is busy, or the file is damaged: not remembered
        problems[excel_file] = (time.time(), version, type(problem).__name__ + ': ' + str(problem))
        return None
    problems.pop(excel_file, None)
    clips[name] = (version, summary)
    _changed.add(folder)
    return summary
