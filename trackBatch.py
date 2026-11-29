#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 13:05 2026
Rewritten Nov 2026

@author: iwoods

Run the steps of the tracking pipeline on many clips, from one menu.

usage:
    python trackBatch.py           menu (stays open until you quit)
    python trackBatch.py status    print what has been done for each clip, then stop

The menu shows, for each step, how many clips still need it, and suggests the
next step. Choosing clips:  n = every clip that still needs this step,
a = all, 3 = one clip, 2-5 = a range, 5- = from 5 to the end, 1,3,7 = a list.

If one clip fails, the batch carries on with the others; a summary is shown
at the end, and every run is recorded in trackBatch_log.txt
"""

import glob
import os
import re
import sys
import time
import traceback
from pathlib import Path

LOG_FILE = 'trackBatch_log.txt'

#### what has been done for each clip #######################################

_status_cache = {}

def clipStatus(movie_file):
    '''
    What has been done for this clip, from the sheets in its excel file.
    Reads only the sheet names (and two small pieces), so it is fast.
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    status = {'excel': False, 'tracked': False, 'analyzed': False, 'measured': False,
              'steps': False, 'steps_analyzed': False}
    if not os.path.exists(excel_file):
        return status
    mtime = os.path.getmtime(excel_file)
    if _status_cache.get(excel_file, (None,))[0] == mtime:
        return _status_cache[excel_file][1]
    status['excel'] = True
    try:
        import openpyxl
        wb = openpyxl.load_workbook(excel_file, read_only=True)
        sheets = wb.sheetnames
        if 'pathtracking' in sheets:
            header = next(wb['pathtracking'].iter_rows(min_row=1, max_row=1, values_only=True), ())
            status['tracked'] = 'xcoords' in header
        if 'path_stats' in sheets:
            status['analyzed'] = True
            for row in wb['path_stats'].iter_rows(values_only=True):
                if row and row[0] == 'manual length (pixels)':
                    try:
                        status['measured'] = float(row[1]) > 0
                    except (TypeError, ValueError):
                        pass
        status['steps'] = any(s.startswith('steptracking') for s in sheets)
        status['steps_analyzed'] = 'step_timing' in sheets
        wb.close()
    except Exception:
        pass  # unreadable excel file: show as not done
    _status_cache[excel_file] = (mtime, status)
    return status

#### the steps ###############################################################

def rawVideos():
    ''' movies here that have not been split into clips yet (not marked or time-stamped) '''
    return [m for m in getMovies() if not isClip(m) and '_timestamps' not in m]

def videosToSplit():
    ''' excel files in original_videos (they move to video_archive once split) '''
    return sorted(os.path.basename(x) for x in glob.glob(os.path.join('original_videos', '*.xlsx')))

def measuredFrames():
    ''' frames saved by the manual sizer (one per clip), for grabCritter '''
    if not os.path.isdir('measured_frames'):
        return []
    return sorted(x for x in os.listdir('measured_frames') if x.endswith('_measured_frame.png'))

def clips():
    ''' movie clips here (names end in _start-end, from splitMovie), or any movie with an excel file '''
    return [m for m in getMovies() if isClip(m) or os.path.exists(os.path.splitext(m)[0] + '.xlsx')]

def isClip(movie_file):
    return re.search(r'_[0-9.]+-[0-9.]+$', os.path.splitext(movie_file)[0]) is not None

def getMovies():
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob('*.' + ext))
    return sorted(set(movies))

# each step: menu key, script, short label, what it does, group,
#   which files it works on, status that means 'done', status needed first
STEPS = [
    ('1', 'clipMarker.py', 'clipMarker', 'mark the clips in raw videos, then cut them', 'PREPARE VIDEOS', rawVideos, None, None),
    ('2', 'splitMovie.py', 'splitMovie', "cut clips using the 'clip times' sheet", 'PREPARE VIDEOS', videosToSplit, None, None),
    ('t', 'timeStamper.py', 'timeStamper', 'old way: time-stamp videos, type clip times', 'PREPARE VIDEOS', rawVideos, None, None),
    ('3', 'autoTracker.py', 'autoTracker', 'track the path, then analyze it', 'TRACK THE PATH', clips, 'tracked', None),
    ('4', 'clickerTracker.py', 'clickerTracker', 'track by clicking (if autoTracker fails)', 'TRACK THE PATH', clips, 'tracked', None),
    ('5', 'analyzeTrack.py', 'analyzeTrack', 'analyze paths (stop speed, group cruising)', 'TRACK THE PATH', clips, 'analyzed', 'tracked'),
    ('6', 'batchclipManualMeasurements.py', 'manual sizer', 'measure length and width on a chosen frame', 'MEASURE', clips, 'measured', 'analyzed'),
    ('7', 'grabCritter.py', 'grabCritter', 'crop the measured frame of the animal', 'MEASURE', measuredFrames, None, None),
    ('8', 'frameStepper.py', 'frameStepper', 'record leg up/down times (one clip)', 'STEPS', clips, 'steps', 'analyzed'),
    ('9', 'analyzeSteps.py', 'analyzeSteps', 'step timing and gait styles', 'STEPS', clips, 'steps_analyzed', 'steps'),
    ('p', 'plotClip.py', 'plotClip', 'look at the plots for all clips', 'LOOK', clips, None, 'analyzed'),
]

def stepByKey(key):
    for step in STEPS:
        if step[0] == key:
            return step
    return None

def stepCounts(step):
    ''' (files, number that still need this step and are ready for it) '''
    key, script, label, description, group, files_fn, done_key, needs_key = step
    files = files_fn()
    if done_key is None:
        return files, len(files) if script != 'plotClip.py' else None
    todo = [f for f in files if needsStep(f, done_key, needs_key)]
    return files, len(todo)

def needsStep(movie_file, done_key, needs_key):
    status = clipStatus(movie_file)
    return (not status[done_key]) and (needs_key is None or status[needs_key])

#### menus ###################################################################

def main():
    print('\ntrackBatch: the tracking pipeline for the clips in ' + os.path.basename(os.getcwd()))
    while True:
        key = mainMenu()
        if key in ['q', 'quit', 'exit']:
            print('Bye!\n')
            return
        if key == 's':
            printStatus()
            continue
        step = stepByKey(key)
        if step is None:
            print('==> "' + key + '" is not on the menu')
            continue
        runStep(step)

# steps to suggest next, in pipeline order (optional steps are left out)
MAIN_PATH = ['clipMarker.py', 'splitMovie.py', 'autoTracker.py', 'frameStepper.py', 'analyzeSteps.py']

def mainMenu():
    print()
    group = ''
    suggestion = None
    for step in STEPS:
        key, script, label, description, step_group, files_fn, done_key, needs_key = step
        if step_group != group:
            group = step_group
            print('  ' + group)
        files, todo = stepCounts(step)
        if script == 'plotClip.py':
            note = str(len(files)) + ' clips'
        elif done_key is None:
            note = (str(todo) + ' waiting') if todo else ''
        else:
            done = sum(clipStatus(f)[done_key] for f in files)
            note = (str(done) + ' of ' + str(len(files)) + ' done') if files else ''
        if suggestion is None and script in MAIN_PATH and todo:
            suggestion = (key, label, todo)
        print('   ' + key.rjust(2) + '  ' + label.ljust(15) + description.ljust(44) + note)
    print('\n    s  status of every clip      q  quit')
    if suggestion:
        print('\n  next: ' + suggestion[0] + ' (' + suggestion[1] + ') for ' + str(suggestion[2]) +
              (' file' if suggestion[2] == 1 else ' files') + ' not done yet')
    try:
        return input('\nChoose: ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        return 'q'

def printStatus():
    files = clips()
    if len(files) == 0:
        print('\nNo clips here yet.')
        return
    width = max(len(os.path.splitext(f)[0]) for f in files) + 2
    print('\n  ' + 'clip'.ljust(width) + 'tracked  analyzed  measured  steps  steps analyzed')
    for f in files:
        s = clipStatus(f)
        mark = lambda k: ('✓' if s[k] else '·')
        print('  ' + os.path.splitext(f)[0].ljust(width) + mark('tracked').center(7) + '  ' + mark('analyzed').center(8) +
              '  ' + mark('measured').center(8) + '  ' + mark('steps').center(5) + '  ' + mark('steps_analyzed').center(14))

def chooseFiles(step, one_only=False):
    '''
    show the files for this step (with what has been done) and ask which to do.
    returns a list of files, or [] to go back to the menu.
    '''
    key, script, label, description, group, files_fn, done_key, needs_key = step
    files = files_fn()
    if len(files) == 0:
        print('\n==> No files for ' + label + ' here.')
        return []
    todo = [i for i, f in enumerate(files) if done_key is not None and needsStep(f, done_key, needs_key)]

    print('\n' + label + ': ' + description + '\n')
    for i, f in enumerate(files):
        line = '  ' + str(i + 1).rjust(3) + '  ' + f
        if done_key is not None:
            s = clipStatus(f)
            if s[done_key]:
                line += '   ✓ done'
            elif needs_key is not None and not s[needs_key]:
                line += '   (needs ' + needs_key.replace('_', ' ') + ' first)'
        print(line)

    if one_only:
        prompt = '\nWhich clip? (number, or Enter to go back): '
    else:
        options = ['n = the ' + str(len(todo)) + ' not done yet'] if done_key is not None else []
        options += ['a = all', '3 = one', '2-5 = range', '5- = from 5 on', '1,3,7 = list', 'Enter = back']
        prompt = '\n' + ',  '.join(options) + '\nWhich files? '
    while True:
        try:
            entry = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return []
        if entry == '':
            return []
        if entry == 'n' and done_key is not None:
            return [files[i] for i in todo]
        indices = parseSelection(entry, len(files))
        if indices is None or (one_only and len(indices) != 1):
            print('==> "' + entry + '" is not a valid choice, try again')
            continue
        return [files[i] for i in indices]

def parseSelection(entry, n):
    ''' a / 3 / 2-5 / 5- / 1,3,7  ->  list of 0-based indices, or None if not valid '''
    entry = entry.replace(' ', '')
    try:
        if entry == 'a':
            return list(range(n))
        if ',' in entry:
            numbers = [int(x) for x in entry.split(',') if x]
        elif '-' in entry:
            start, end = entry.split('-', 1)
            numbers = list(range(int(start), (int(end) if end else n) + 1))
        else:
            numbers = [int(entry)]
    except ValueError:
        return None
    if len(numbers) == 0 or min(numbers) < 1 or max(numbers) > n:
        return None
    return [x - 1 for x in numbers]

def askYesNo(question, default=True):
    answer = input(question + (' [Y/n]: ' if default else ' [y/N]: ')).strip().lower()
    if answer == '':
        return default
    return answer.startswith('y')

#### running a step ##########################################################

def runStep(step):
    key, script, label, description, group, files_fn, done_key, needs_key = step

    if script == 'plotClip.py':  # one window for all clips
        import plotClip
        files = [f for f in clips() if clipStatus(f)['analyzed']]
        if len(files) == 0:
            print('\n==> No analyzed clips yet: run autoTracker first')
            return
        print('\nOpening plotClip for ' + str(len(files)) + ' clips (close the window to come back here)')
        runOne(label, plotClip.main, files)
        return

    if script == 'frameStepper.py':  # one clip at a time
        selected = chooseFiles(step, one_only=True)
        if selected:
            import frameStepper
            runOne(label, frameStepper.main, selected[0], 200)
        return

    selected = chooseFiles(step)
    if needs_key is not None:  # leave out clips that are not ready for this step
        not_ready = [f for f in selected if not clipStatus(f)[needs_key]]
        if not_ready:
            print('\n... skipping ' + str(len(not_ready)) + ' clip' + ('s' if len(not_ready) > 1 else '') +
                  ' that need' + ('' if len(not_ready) > 1 else 's') + ' ' + needs_key.replace('_', ' ') + ' first')
            selected = [f for f in selected if f not in not_ready]
    if len(selected) == 0:
        return

    # questions for the whole batch, asked before it starts
    if script == 'clipMarker.py':
        import clipMarker
        print('\nEach video opens in a window: check the suggested clips, then Enter to cut (h = help, q = skip)')
        run = lambda f: clipMarker.main(f)

    elif script == 'timeStamper.py':
        import timeStamper
        for folder in ['original_videos', 'timestamped_videos']:
            Path(folder).mkdir(exist_ok=True)
        run = lambda f: timeStamper.main(f)

    elif script == 'splitMovie.py':
        import splitMovie
        run = lambda f: splitMovie.main(f, False)

    elif script == 'grabCritter.py':
        import grabCritter
        run = lambda f: grabCritter.main(os.path.join('measured_frames', f))

    elif script == 'autoTracker.py':
        import autoTracker
        already = [f for f in selected if clipStatus(f)['tracked']]
        redo = 'ask'
        if already:
            print('\n' + str(len(already)) + ' of these clips already have tracking data.')
            choice = input('(r)edo them, (s)kip them, or (a)sk for each one? [s]: ').strip().lower()
            redo = 'always' if choice.startswith('r') else 'ask' if choice.startswith('a') else 'skip'
        showTracking = askYesNo('Play back each clip after tracking?', default=len(selected) <= 3)
        checkScale()
        run = lambda f: autoTracker.main(f, difference_threshold='auto', track=True,
                                         showTracking=showTracking, redo=redo)

    elif script == 'clickerTracker.py':
        import clickerTracker
        import plotClip
        def run(f):
            clickerTracker.main(f)
            plotClip.main([f], 'track')

    elif script == 'analyzeTrack.py':
        import analyzeTrack
        bls = askNumber('Speed (body lengths / sec) below which the animal counts as stopped', 0.1)
        checkScale()
        saved = analyzeTrack.loadCruiseSpeed('.')
        print('\nHow should cruising be defined?')
        print('   s = standard: no stops and no turns, for at least 3 seconds')
        print('   g = group: at or above 80% of the average speed of the active individuals in')
        print('       the clips you chose (active = moved at least 1 body length), no stops,')
        print('       no turns, for at least 3 seconds')
        if saved is not None:
            print('   f = this folder\'s saved group cruise speed: ' + str(saved) + ' body lengths/sec (cruise_speed.txt)')
        default = 'f' if saved is not None else 's'
        choice = input('Choose [' + default + ']: ').strip().lower() or default
        if choice.startswith('g'):
            print('\n... the group is the ' + str(len(selected)) + ' clips you chose')
            start_time = time.time()
            group = lambda files: analyzeTrack.groupCruiseSpeed(files, fraction=0.8, min_bodylengths=1.0, bl_speed_threshold=bls)
            outcome = runOne(label + ' (group)', group, selected)
            printSummary(label + ' (group)', [(str(len(selected)) + ' clips', outcome)], time.time() - start_time)
            return
        cruise = saved if (choice.startswith('f') and saved is not None) else None
        if cruise is None and saved is not None:
            print('... standard cruising for these clips (cruise_speed.txt is still here: later runs,')
            print('    like the analysis after autoTracker, will use it until you delete it)')
        run = lambda f: analyzeTrack.main(f, bl_speed_threshold=bls, cruise_speed=cruise)

    elif script == 'batchclipManualMeasurements.py':
        import batchclipManualMeasurements
        already = [f for f in selected if clipStatus(f)['measured']]
        redo = False
        if already:
            redo = askYesNo('\n' + str(len(already)) + ' of these clips are already measured. Measure them again?', default=False)
        print('\nFor each clip, a frame is chosen where the animal is stretched out, straight and near the center.')
        print('Drag a line for the LENGTH, press Enter, then a line for the WIDTH, press Enter (s = skip a clip).')
        run = lambda f: batchclipManualMeasurements.doMeasurements([f], redo=redo)

    elif script == 'analyzeSteps.py':
        import analyzeSteps
        run = lambda f: analyzeSteps.main(f)

    runBatch(label, run, selected)

def askNumber(question, default):
    while True:
        entry = input(question + ' [' + str(default) + ']: ').strip()
        if entry == '':
            return default
        try:
            return float(entry)
        except ValueError:
            print('==> please enter a number')

def runBatch(label, run, files):
    ''' run one step on each file; keep going if one fails; summary at the end '''
    results = []
    start_time = time.time()
    for i, f in enumerate(files):
        print('\n' + '=' * 70 + '\n' + label + ': ' + f + '   (' + str(i + 1) + ' of ' + str(len(files)) + ')\n' + '=' * 70)
        if isMovie(f) and not movieReadable(f):
            print('==> cannot read this movie file (damaged, or not a video?)')
            outcome = 'cannot read this movie file (damaged, or not a video?)'
            writeLog(label, f, outcome)
        else:
            outcome = runOne(label, run, f)
        results.append((f, outcome))
        if outcome == 'stopped':
            break
    printSummary(label, results, time.time() - start_time)

def isMovie(f):
    return os.path.splitext(f)[1].lower() in ['.mp4', '.mov']

def movieReadable(movie_file):
    ''' can opencv read the first frame of this movie? '''
    import cv2
    vid = cv2.VideoCapture(movie_file)
    ok, frame = vid.read()
    vid.release()
    return ok

def runOne(label, function, *args):
    ''' run one thing, catch problems; returns 'ok', 'stopped' or an error message '''
    name = args[0] if isinstance(args[0], str) else str(len(args[0])) + ' clips'
    try:
        function(*args)
        outcome = 'ok'
    except KeyboardInterrupt:
        print('\n==> stopped (ctrl-C)')
        outcome = 'stopped'
    except SystemExit as e:  # some scripts call exit() when something is missing
        outcome = 'ok' if e.code in [None, 0, ''] else 'exited: ' + str(e.code).strip()
    except Exception as e:
        print('\n==> PROBLEM with ' + name + ': ' + type(e).__name__ + ': ' + str(e))
        outcome = type(e).__name__ + ': ' + str(e)
        writeLog(label, name, 'traceback:\n' + traceback.format_exc())
    writeLog(label, name, outcome)
    return outcome

def printSummary(label, results, seconds):
    ok = [f for f, o in results if o == 'ok']
    problems = [(f, o) for f, o in results if o not in ['ok', 'stopped']]
    print('\n' + '-' * 70)
    print(label + ' finished in ' + formatTime(seconds) + ': ' + str(len(ok)) + ' of ' + str(len(results)) + ' ok')
    for f, o in problems:
        print('   problem: ' + f + '  ->  ' + o)
    if any(o == 'stopped' for f, o in results):
        print('   stopped early (ctrl-C)')
    if problems:
        print('   (details in ' + LOG_FILE + ')')
    print('-' * 70)

def formatTime(seconds):
    if seconds < 90:
        return str(int(round(seconds))) + ' s'
    return str(int(seconds // 60)) + ' min ' + str(int(seconds % 60)) + ' s'

def writeLog(label, name, outcome):
    try:
        with open(LOG_FILE, 'a') as log:
            log.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\t' + label + '\t' + name + '\t' + outcome + '\n')
    except OSError:
        pass

def checkScale():
    '''
    analyzeTrack needs the scale (pixels per mm). It looks in path_stats, then for a
    *scale.txt file, then for a *micrometer*png image, and otherwise asks for each clip.
    If there is no scale file or micrometer image here, ask ONCE and save scale.txt
    '''
    if len(glob.glob('*scale.txt')) > 0 or len(glob.glob('*micrometer*png')) > 0:
        return
    print('\nNo scale.txt or micrometer image in this folder.')
    entry = input('Enter pixels per mm for these clips (or press Enter to skip): ').strip()
    if len(entry) == 0:
        print('... OK, no scale file. analyzeTrack will ask about scale for clips that need it')
        return
    try:
        pixels_per_mm = float(entry)
    except ValueError:
        print('... not a number; analyzeTrack will ask about scale for clips that need it')
        return
    with open('scale.txt', 'w') as f:
        f.write('1 mm=' + str(pixels_per_mm) + '\n')
    print('... saved scale.txt (' + str(pixels_per_mm) + ' pixels per mm)')

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        printStatus()
    else:
        main()
