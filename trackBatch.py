#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 13:05 2026
Rewritten Nov 2026

@author: iwoods

Run the steps of the tracking pipeline on many clips, from one menu.

Start it in the main folder (raw videos) or in the folder with the clips:
steps 1, 2 and t work in the main folder, the others in the folder with the clips
(here if there are clips here, otherwise tracking_in_progress/). See setFolders().

usage:
    python trackBatch.py           menu (stays open until you quit)
    python trackBatch.py status    print what has been done for each clip, then stop

The menu has three sections:
    1   divide the original videos into clips
    2a  track motion in the clips (path, speed, stops, turns, cruise bouts), and look at it
    2b  track steps in cruise bouts, and look at them: 6 (cruiseSummaries) chooses
        the bouts so each animal gets up to 15 s (at least 10 s) of step tracking while cruising, and
        saves the plan in step_tracking_plan.csv; 7 (frameStepper) works through it.
        Or a (autoStepper) tracks them automatically, and k (stepChecker) is a quick check of the
        marks it was unsure about: only then are the steps used
        8 (analyzeSteps) also does the clips whose step marks changed since they were analyzed
        m (leg4Length) is for the rear legs, at full stretch: you trace the crease and click the
        tip, in each clip with steps (one clip per animal for H. exemplaris and Ramazzottius).
        For those two it then offers to add the automatic lengths, which need no windows
        b (manualCritterMeasurement) is for the body length by hand, without the hind legs, one line per clip:
        for leg 4 lengths and body size only. It does not change speeds or cruise bouts
r runs everything that does not need you, one step after another: track new clips, analyze their paths, track
the steps in the bouts of the plan, analyze steps. Then it lists what waits for you.

For each step it shows how many clips (or bouts) still need it, and it suggests
the next step. Choosing clips:  n = every clip that still needs this step (or is out of date),
a = all, 3 = one clip, 2-5 = a range, 5- = from 5 to the end, 1,3,7 = a list.

If one clip fails, the batch carries on with the others; a summary is shown
at the end, and every run is recorded in trackBatch_log.txt

What it reads from the Excel files is remembered on this computer (clipSummary.py), so the next launch
only opens the files that changed.
"""

import glob
import os
import re
import sys
import time
import traceback
from pathlib import Path

import contextlib

import clipSummary
import cruiseSummaries
import gaitFunctions

LOG_FILE = 'trackBatch_log.txt'

#### which folder each step works in ########################################
# Steps 1, 2 and t (raw videos) work in the MAIN folder: the one with the raw videos, which
# clipMarker fills with original_videos/, video_archive/ and tracking_in_progress/.
# The other steps work in the CLIPS folder: tracking_in_progress/, or wherever there are clips.
# trackBatch can be started in either folder; it finds the other one.

MAIN_FOLDER = CLIPS_FOLDER = None

def setFolders():
    global MAIN_FOLDER, CLIPS_FOLDER, LOG_FILE
    MAIN_FOLDER = gaitFunctions.mainFolder()
    CLIPS_FOLDER = gaitFunctions.clipsFolder()
    LOG_FILE = os.path.join(CLIPS_FOLDER, 'trackBatch_log.txt')

def folderFor(step):
    return MAIN_FOLDER if step[1] in ['clipMarker.py', 'splitMovie.py', 'timeStamper.py'] else CLIPS_FOLDER

@contextlib.contextmanager
def inFolder(folder):
    ''' run the code inside the with-block in this folder, then come back '''
    here = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(here)

#### what has been done for each clip #######################################

NOT_DONE = {'excel': False, 'tracked': False, 'analyzed': False, 'measured': False, 'steps': False,
            'steps_analyzed': False, 'steps_current': False, 'legs_measured': False, 'legs_auto': False, 'body_measured': False,
            'step_sheets': [], 'flagged': False, 'warning': '', 'track_ok': False}

def clipStatus(movie_file):
    '''
    What has been done for this clip, from its excel file (clipSummary: read again only if it changed).
    'steps' counts only steptracking sheets of bouts that are not skipped in the
    step tracking plan: a clip whose tracked bouts are all skipped has no steps to analyze.
    'steps_analyzed': there is a step analysis;  'steps_current': and the step marks have not changed since
    '''
    summary = clipSummary.get(movie_file)
    if summary is None:
        return dict(NOT_DONE, excel=os.path.exists(os.path.splitext(movie_file)[0] + '.xlsx'))
    skipped = cruiseSummaries.skippedSheets()
    clip = os.path.basename(movie_file)
    used = [s for s in summary['status']['step_sheets'] if (clip, s) not in skipped]
    return dict(NOT_DONE, **dict(summary['status'], steps=len(used) > 0,
                                 steps_current=len(used) > 0 and clipSummary.analysisIsCurrent(summary, used)))

def outOfDate(movie_file):
    ''' were the steps of this clip analyzed before its step marks (or its cruise bouts) changed? '''
    status = clipStatus(movie_file)
    return status['steps'] and status['steps_analyzed'] and not status['steps_current']

#### the steps ###############################################################

def rawVideos():
    ''' movies here that have not been split into clips yet (not marked or time-stamped) '''
    return [m for m in getMovies() if not isClip(m) and '_timestamps' not in m]

def videosToSplit():
    ''' excel files in original_videos (they move to video_archive once split) '''
    return sorted(os.path.basename(x) for x in glob.glob(os.path.join('original_videos', '*.xlsx')))

def clips():
    ''' movie clips here (names end in _start-end, from splitMovie), or any movie with an excel file '''
    return [m for m in getMovies() if isClip(m) or os.path.exists(os.path.splitext(m)[0] + '.xlsx')]

def clipsWithSteps():
    ''' clips with step tracking that counts (approved if automatic, and not skipped in the plan) '''
    return [f for f in clips() if clipStatus(f)['steps']]

def isClip(movie_file):
    return re.search(r'_[0-9.]+-[0-9.]+$', os.path.splitext(movie_file)[0]) is not None

def getMovies():
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob('*.' + ext))
    return sorted(set(movies))

# the sections of the menu
DIVIDE = '1   DIVIDE ORIGINAL VIDEOS INTO CLIPS'
MOTION = '2a  TRACK MOTION IN THE CLIPS'
STEPPING = '2b  TRACK STEPS IN CRUISE BOUTS (' + str(cruiseSummaries.MIN_STRIDES) + '-' + \
           str(cruiseSummaries.MAX_STRIDES) + ' completed steps per animal)'

# each step: menu key, script, short label, what it does, section,
#   which files it works on, status that means 'done', status needed first
STEPS = [
    ('1', 'clipMarker.py', 'clipMarker', 'mark the clips in raw videos, then cut them', DIVIDE, rawVideos, None, None),
    ('2', 'splitMovie.py', 'splitMovie', "cut clips using the 'clip times' sheet", DIVIDE, videosToSplit, None, None),
    ('t', 'timeStamper.py', 'timeStamper', 'old way: time-stamp videos, type clip times', DIVIDE, rawVideos, None, None),
    ('3', 'autoTracker.py', 'autoTracker', 'track the path, then analyze it', MOTION, clips, 'tracked', None),
    ('4', 'clickerTracker.py', 'clickerTracker', 'track by clicking (flagged or untracked clips)', MOTION, clips, 'track_ok', None),
    ('5', 'analyzeTrack.py', 'analyzeTrack', 'analyze paths (stop speed, group cruising)', MOTION, clips, 'analyzed', 'tracked'),
    ('p', 'plotClip.py', 'plotClip', 'look at the paths: track, speed, turns, stops', MOTION, clips, None, 'analyzed'),
    ('6', 'cruiseSummaries.py', 'choose bouts', 'choose the cruise bouts to track steps in', STEPPING, clips, None, 'analyzed'),
    ('a', 'autoStepper.py', 'autoStepper', 'track the chosen bouts automatically, then k', STEPPING, clips, 'steps', 'analyzed'),
    ('k', 'stepChecker.py', 'stepChecker', 'quick check of automatic steps, then approve', STEPPING, clips, 'steps', 'analyzed'),
    ('7', 'frameStepper.py', 'frameStepper', 'record leg up/down times in the chosen bouts', STEPPING, clips, 'steps', 'analyzed'),
    ('m', 'leg4Length.py', 'leg4Length', 'mark leg 4 at full stretch: crease, then tip', STEPPING, clipsWithSteps, 'legs_measured', 'steps'),
    ('b', 'manualCritterMeasurement.py', 'bodyLength', 'body length by hand, where leg 4 is marked', STEPPING, clips, 'body_measured', 'tracked'),
    ('8', 'analyzeSteps.py', 'analyzeSteps', 'step timing and gait styles', STEPPING, clips, 'steps_current', 'steps'),
    ('g', 'plotClip.py', 'plotClip', 'look at the steps: steps, coordination, gaits', STEPPING, clips, None, 'steps_analyzed'),
]

def stepByKey(key):
    for step in STEPS:
        if step[0] == key:
            return step
    return None

def stepCounts(step):
    ''' (files, number that still need this step and are ready for it) '''
    key, script, label, description, group, files_fn, done_key, needs_key = step
    with inFolder(folderFor(step)):
        return countSteps(step)

def countSteps(step):
    key, script, label, description, group, files_fn, done_key, needs_key = step
    files = files_fn()
    if script == 'plotClip.py':
        return files, None
    if script == 'cruiseSummaries.py':  # animals with analyzed clips that are not in the plan yet
        return files, len(animalsNotInPlan(files))
    if script == 'frameStepper.py':  # bouts in the plan still to do (automatically tracked ones wait for stepChecker)
        plan = cruiseSummaries.currentPlan()
        return plan, sum(row['status'] in ['to do', 'started'] and not row.get('auto') for row in plan)
    if script == 'autoStepper.py':  # bouts in the plan with no marks at all
        return files, sum(len(rows) for rows in boutsToTrack().values())
    if script == 'stepChecker.py':
        return files, sum(len(sheets) for sheets in boutsToCheck(files).values())
    if done_key is None:
        return files, len(files)
    return files, len(filesToDo(step, files))

def filesToDo(step, files):
    key, script, label, description, group, files_fn, done_key, needs_key = step
    if script == 'leg4Length.py':  # one clip per animal in some taxa
        import leg4Length
        return leg4Length.toMark(files, [f for f in files if clipStatus(f)[done_key]])
    if script == 'manualCritterMeasurement.py':  # only needed where leg 4 was marked by hand
        import manualCritterMeasurement
        return manualCritterMeasurement.bodiesToMeasure(files)
    return [f for f in files if needsStep(f, done_key, needs_key)]

def animalsNotInPlan(files):
    ''' animals with cruise bouts in their analyzed clips that are not in the step tracking plan '''
    analyzed = set(cruiseSummaries.individualID(f) for f in files
                   if clipStatus(f)['analyzed'] and (cruiseSummaries.readClip(f) or {}).get('bouts'))
    return analyzed - cruiseSummaries.planAnimals()  # animals left out on purpose (not enough cruising) count as in it

def topUp():
    '''
    add bouts to the plan for animals that finished theirs but still need steps (cruiseSummaries.topUpPlan), and say so.
    returns {animal: why} for the animals that need more steps but have no bouts left
    '''
    added, stuck = cruiseSummaries.topUpPlan()
    if added:
        print('\n... bouts added to the plan, for animals with fewer than ' + str(cruiseSummaries.MIN_STRIDES) + ' completed steps:')
        for animal, n in added.items():
            print('      ' + animal + ': ' + str(n) + ' more bout' + ('' if n == 1 else 's'))
    return stuck

def printStuck(stuck):
    ''' the animals that need more steps but have no bouts left to track '''
    if stuck:
        plan = cruiseSummaries.currentPlan()
        print('\nFewer than ' + str(cruiseSummaries.MIN_STRIDES) + ' completed steps, and nothing more to track:')
        for animal, why in stuck.items():
            print('  ' + animal + '   {:g} steps: '.format(cruiseSummaries.animalSteps(plan, animal)) + why)

def boutsToTrack():
    ''' {animal: [rows of the plan]} with no step marks yet, by hand or automatic '''
    animals = {}
    for row in cruiseSummaries.currentPlan():
        if row['status'] == 'to do' and not row.get('auto'):
            animals.setdefault(row['individual'], []).append(row)
    return animals

def boutsToCheck(files):
    ''' {animal: [(clip, sheet)]} tracked automatically and waiting for a check '''
    animals = {}
    for f in files:
        info = cruiseSummaries.readClip(f)
        for sheet in (cruiseSummaries.autoWaiting(info) if info else []):
            animals.setdefault(info['individual'], []).append((f, sheet))
    return animals

def needsStep(movie_file, done_key, needs_key):
    status = clipStatus(movie_file)
    return (not status[done_key]) and (needs_key is None or status[needs_key])

#### menus ###################################################################

def main():
    setFolders()
    print('\ntrackBatch: the tracking pipeline')
    print('  raw videos (steps 1, 2): ' + MAIN_FOLDER)
    print('  clips (steps 3 - 8):    ' + CLIPS_FOLDER)
    while True:
        key = mainMenu()
        if key in ['q', 'quit', 'exit']:
            print('Bye!\n')
            return
        if key == 's':
            with inFolder(CLIPS_FOLDER):
                printStatus()
            continue
        if key == 'r':
            with inFolder(CLIPS_FOLDER):
                runUnattended()
            continue
        step = stepByKey(key)
        if step is None:
            print('==> "' + key + '" is not on the menu')
            continue
        with inFolder(folderFor(step)):
            runStep(step)
        if step[1] in ['clipMarker.py', 'splitMovie.py']:
            setFolders()  # tracking_in_progress/ may be new

# steps to suggest next, in pipeline order (optional steps are left out)
MAIN_PATH = ['clipMarker.py', 'splitMovie.py', 'autoTracker.py', 'clickerTracker.py', 'cruiseSummaries.py',
             'stepChecker.py', 'frameStepper.py', 'analyzeSteps.py', 'leg4Length.py']

MENU_WIDTH = 86

def mainMenu():
    group = ''
    suggestion = None
    with inFolder(CLIPS_FOLDER):
        topUp()
    print('\n' + '═' * MENU_WIDTH)
    for step in STEPS:
        key, script, label, description, step_group, files_fn, done_key, needs_key = step
        if step_group != group:
            group = step_group
            print('\n  ' + group + '\n  ' + '─' * (MENU_WIDTH - 2))
        if script == 'plotClip.py':  # looking at the results: set apart from the steps above
            print()
        with inFolder(folderFor(step)):
            files, todo = stepCounts(step)
            if script == 'plotClip.py':
                ready = sum(clipStatus(f)[needs_key] for f in files)
                note = (str(ready) + ' clips') if ready else ''
            elif script == 'cruiseSummaries.py':
                animals = len(cruiseSummaries.planAnimals())
                note = ('plan: ' + str(animals) + ' animals') if animals else ('no plan yet' if todo else '')
                if animals and todo:
                    note += ', ' + str(todo) + ' not in it yet'
            elif script == 'frameStepper.py':
                done = sum(row['status'] == 'done' for row in files)
                planned = sum(row['status'] != 'skipped' for row in files)
                note = (str(done) + ' of ' + str(planned) + ' bouts done') if planned else ''
            elif script == 'autoStepper.py':
                note = (str(todo) + ' bouts could be tracked') if todo else ''
            elif script == 'stepChecker.py':
                note = (str(todo) + ' bout' + ('s' if todo > 1 else '') + ' waiting') if todo else ''
            elif script == 'clickerTracker.py':  # clips with a bad (flagged) autoTracker track
                flagged = sum(clipStatus(f)['flagged'] for f in files)
                note = (str(flagged) + ' flagged bad track' + ('s' if flagged > 1 else '')) if flagged else ''
                todo = flagged  # suggest it only for flagged clips (untracked clips go to autoTracker first)
            elif script == 'manualCritterMeasurement.py':
                note = (str(todo) + ' to measure') if todo else ''
            elif done_key is None:
                note = (str(todo) + ' waiting') if todo else ''
            else:
                done = sum(clipStatus(f)[done_key] for f in files)
                note = (str(done) + ' of ' + str(len(files)) + ' done') if files else ''
                if script == 'analyzeSteps.py':
                    old = sum(outOfDate(f) for f in files)
                    note += (', ' + str(old) + ' out of date') if old else ''
        if suggestion is None and script in MAIN_PATH and todo:
            suggestion = (key, label, todo)
        print('   ' + key.rjust(3) + '  ' + label.ljust(15) + description.ljust(47) + note)
    clipSummary.save()
    print('\n' + '═' * MENU_WIDTH)
    print('     r  run everything that does not need you      s  status of every clip      q  quit')
    printUnreadable()
    if suggestion:
        key, label, todo = suggestion
        what = {'choose bouts': 'plan step tracking for ' + str(todo) + (' animal' if todo == 1 else ' animals'),
                'clickerTracker': 'track ' + str(todo) + (' clip' if todo == 1 else ' clips') +
                                  ' by clicking: autoTracker flagged their tracks as bad (n = all of them)',
                'stepChecker': 'check the steps of ' + str(todo) + (' automatically tracked bout' if todo == 1 else ' automatically tracked bouts'),
                'frameStepper': str(todo) + (' bout' if todo == 1 else ' bouts') + ' in the plan not done yet'}
        print('\n  ▶ next: ' + key + ' (' + label + '): ' + what[label] if label in what else
              '\n  ▶ next: ' + key + ' (' + label + ') for ' + str(todo) + (' file' if todo == 1 else ' files') + ' not done yet')
    try:
        return input('\nChoose: ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        return 'q'

def printUnreadable():
    ''' excel files that could not be opened: their clips are shown as not done '''
    if clipSummary.problems:
        names = sorted(os.path.basename(f) for f in clipSummary.problems)
        print('\n  ! ' + str(len(names)) + ' excel file' + (' cannot' if len(names) == 1 else 's cannot') +
              ' be read now (OneDrive?), so the clip' + (' is' if len(names) == 1 else 's are') + ' shown as not done: ' +
              ', '.join(names[:3]) + (' ...' if len(names) > 3 else ''))

def printStatus():
    files = clips()
    if len(files) == 0:
        print('\nNo clips here yet.')
        return
    width = max(len(os.path.splitext(f)[0]) for f in files) + 2
    print('\n  ' + 'clip'.ljust(width) + 'tracked  analyzed  measured  steps  steps analyzed  legs measured')
    for f in files:
        s = clipStatus(f)
        mark = lambda k: ('✓' if s[k] else '·')
        tracked = '!' if s['flagged'] else mark('tracked')
        print('  ' + os.path.splitext(f)[0].ljust(width) + tracked.center(7) + '  ' + mark('analyzed').center(8) +
              '  ' + mark('measured').center(8) + '  ' + mark('steps').center(5) + '  ' + ('old' if outOfDate(f) else mark('steps_analyzed')).center(14) +
              '  ' + ('a' if s['legs_auto'] and not s['legs_measured'] else mark('legs_measured')).center(13))
    if any(outOfDate(f) for f in files):
        print('\n  steps analyzed: old = the step marks or cruise bouts changed since, or a results sheet is missing: analyze them again with 8')
    if any(clipStatus(f)['legs_auto'] for f in files):
        print('\n  legs measured: ✓ = marked by hand, a = automatic only')
    if any(clipStatus(f)['flagged'] for f in files):
        print('\n  ! = bad track (flagged): track it again with 4 (clickerTracker)')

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
    needed = filesToDo(step, files) if done_key is not None else []
    todo = [i for i, f in enumerate(files) if f in needed]

    print('\n' + label + ': ' + description + '\n')
    for i, f in enumerate(files):
        line = '  ' + str(i + 1).rjust(3) + '  ' + f
        if done_key is not None:
            s = clipStatus(f)
            if s['flagged'] and script in ['autoTracker.py', 'clickerTracker.py']:
                line += '   ! BAD TRACK: ' + s['warning'].replace('BAD TRACK: ', '').replace('. Track again with clickerTracker', '')
            elif s[done_key]:
                line += '   ✓ done'
            elif script == 'analyzeSteps.py' and outOfDate(f):
                line += '   <- out of date: marks or cruise bouts changed, or a results sheet is missing'
            elif needs_key is not None and not s[needs_key]:
                line += '   (needs ' + needs_key.replace('_', ' ') + ' first)'
            elif script == 'leg4Length.py':
                line += '   <- to mark' if f in needed else '   (one clip per animal is enough)'
            elif script == 'manualCritterMeasurement.py':
                line += '   <- to measure' if f in needed else '   (no leg 4 marks by hand)'
        print(line)

    if one_only:
        prompt = '\nWhich clip? (number, or Enter to go back): '
    else:
        options = ['n = the ' + str(len(todo)) + ' not done yet' + (' or out of date' if script == 'analyzeSteps.py' else '')] if done_key is not None else []
        if script == 'clickerTracker.py':
            flagged = [i for i in todo if clipStatus(files[i])['flagged']]
            options = (['f = the ' + str(len(flagged)) + ' flagged (bad autoTracker track)'] if flagged else []) + \
                      ['n = the ' + str(len(todo)) + ' flagged or not tracked']
        repeat = script == 'leg4Length.py' and len(repeatTrial()) > 0
        if repeat:
            options += ['r = repeat trial, round 2']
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
        if entry == 'r' and not one_only and repeat:
            import leg4Length
            runOne('leg4Length repeat', leg4Length.repeatTrial, repeatTrial())
            return []
        if entry == 'f' and script == 'clickerTracker.py':
            return [files[i] for i in todo if clipStatus(files[i])['flagged']]
        indices = parseSelection(entry, len(files))
        if indices is None or (one_only and len(indices) != 1):
            print('==> "' + entry + '" is not a valid choice, try again')
            continue
        return [files[i] for i in indices]

def repeatTrial():
    ''' the clips here that are marked twice, to see how closely two rounds of marking agree (leg4Length.repeatTrial) '''
    import leg4Length
    return leg4Length.trialClips()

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
        files = [f for f in clips() if clipStatus(f)[needs_key]]
        if len(files) == 0:
            print('\n==> No analyzed clips yet: run autoTracker first' if needs_key == 'analyzed' else
                  '\n==> No clips with analyzed steps yet: run frameStepper, then analyzeSteps')
            return
        print('\nOpening plotClip for ' + str(len(files)) + ' clips (close the window to come back here)')
        runOne(label, plotClip.main, files, 'track' if needs_key == 'analyzed' else 'steps')
        return

    if script == 'cruiseSummaries.py':
        choosePlan()
        return

    if script == 'autoStepper.py':
        runAutoSteps()
        return

    if script == 'stepChecker.py':
        runStepChecks()
        return

    if script == 'frameStepper.py':  # one bout at a time, from the plan
        runPlan(step)
        return

    if script == 'leg4Length.py' and len(filesToDo(step, files_fn())) == 0:  # all marked
        offerAutoLengths()

    selected = chooseFiles(step)
    if needs_key is not None:  # leave out clips that are not ready for this step
        not_ready = [f for f in selected if not clipStatus(f)[needs_key]]
        if not_ready:
            print('\n... skipping ' + str(len(not_ready)) + ' clip' + ('s' if len(not_ready) > 1 else '') +
                  ' that need' + ('' if len(not_ready) > 1 else 's') + ' ' + needs_key.replace('_', ' ') + ' first')
            selected = [f for f in selected if f not in not_ready]
    if len(selected) == 0:
        return

    if script == 'leg4Length.py':  # by hand: q there stops the batch, k skips a clip
        runLegLengths(selected)
        return

    if script == 'manualCritterMeasurement.py':
        runBodyLengths(selected)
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

    elif script == 'autoTracker.py':
        import autoTracker
        already = [f for f in selected if clipStatus(f)['tracked']]
        redo = 'ask'
        if already:
            print('\n' + str(len(already)) + ' of these clips already have tracking data.')
            choice = input('(r)edo them, (s)kip them, or (a)sk for each one? [s]: ').strip().lower()
            redo = 'always' if choice.startswith('r') else 'ask' if choice.startswith('a') else 'skip'
        showTracking = askYesNo('Play back each clip after tracking?', default=len(selected) <= 3)
        checkScale([f for f in selected if redo != 'skip' or f not in already])
        run = lambda f: autoTracker.main(f, difference_threshold='auto', track=True,
                                         showTracking=showTracking, redo=redo)

    elif script == 'clickerTracker.py':
        import clickerTracker
        import plotClip
        checkScale(selected)
        def run(f):
            if clipStatus(f)['flagged']:
                print('... autoTracker\'s track was flagged: ' + clipStatus(f)['warning'])
            if clickerTracker.main(f, replace=True if clipStatus(f)['flagged'] else 'ask'):
                plotClip.main([f], 'track')

    elif script == 'analyzeTrack.py':
        import analyzeTrack
        checkScale(selected)
        saved = analyzeTrack.loadCruiseSpeed('.')
        saved_stop = analyzeTrack.loadStopSpeed('.')
        print('\nHow should cruising be defined?')
        print('   s = standard: no stops and no turns, for at least 3 seconds')
        print('   g = group: stop speed = 0.3 x the median walking speed of the active individuals')
        print('       in the clips you chose (active = moved at least 1 body length); cruising = at or')
        print('       above 80% of their average speed while moving, no stops, no turns, for at least 3 seconds')
        if saved is not None:
            print('   f = this folder\'s saved group speeds (cruise_speed.txt): cruise ' + str(saved) +
                  ', stop ' + str(saved_stop if saved_stop is not None else analyzeTrack.DEFAULT_STOP_SPEED) + ' body lengths/sec')
        default = 'f' if saved is not None else 's'
        choice = input('Choose [' + default + ']: ').strip().lower() or default
        if choice.startswith('g'):
            print('\n... the group is the ' + str(len(selected)) + ' clips you chose')
            start_time = time.time()
            group = lambda files: analyzeTrack.groupCruiseSpeed(files, fraction=0.8, min_bodylengths=1.0, bl_speed_threshold='relative')
            outcome = runOne(label + ' (group)', group, selected)
            printSummary(label + ' (group)', [(str(len(selected)) + ' clips', outcome)], time.time() - start_time)
            return
        cruise = saved if (choice.startswith('f') and saved is not None) else None
        if choice.startswith('f') and saved_stop is not None:
            bls = saved_stop
        else:
            bls = askNumber('Speed (body lengths / sec) below which the animal counts as stopped', analyzeTrack.DEFAULT_STOP_SPEED)
        if cruise is None and saved is not None:
            print('... standard cruising for these clips (cruise_speed.txt is still here: later runs,')
            print('    like the analysis after autoTracker, will use it until you delete it)')
        run = lambda f: analyzeTrack.main(f, bl_speed_threshold=bls, cruise_speed=cruise)

    elif script == 'analyzeSteps.py':
        import analyzeSteps
        run = lambda f: analyzeSteps.main(f)

    runBatch(label, run, selected)

    if script in ['autoTracker.py', 'analyzeTrack.py']:
        reportFlagged(selected)

def reportFlagged(files):
    ''' list the clips whose tracks are flagged as bad, and say what to do '''
    flagged = [f for f in files if clipStatus(f)['flagged']]
    if not flagged:
        return
    print('\n' + '!' * 70)
    print('!!! ' + str(len(flagged)) + (' clip has a BAD TRACK' if len(flagged) == 1 else ' clips have BAD TRACKS') +
          ' (flagged; no cruising is counted in them):')
    for f in flagged:
        print('!!!   ' + f + ': ' + clipStatus(f)['warning'].replace('BAD TRACK: ', '').replace('. Track again with clickerTracker', ''))
    print('!!! Track them again with 4 (clickerTracker): choose f for all flagged clips')
    print('!' * 70)
    for f in flagged:
        writeLog('flagged', f, clipStatus(f)['warning'])

#### step tracking in cruise bouts (2b) ######################################

def choosePlan():
    '''
    choose the cruise bouts to track steps in, so each animal gets MIN_STRIDES -
    MAX_STRIDES completed steps while cruising (cruiseSummaries), and save the plan.
    Strides become seconds with each animal's own stride period (cruiseSummaries.animalPeriods).
    Type e.g. 18-35 s to give seconds instead.
    '''
    print('\nchoose bouts: for each animal, the completed cruising steps it already has count first;')
    print('then the bouts closest to the animal\'s average speed while moving are added, up to the maximum')
    print('(a bout too long to fit gives just its middle part).')
    entry = input('Completed steps per animal, min-max [' + str(cruiseSummaries.MIN_STRIDES) + '-' +
                  str(cruiseSummaries.MAX_STRIDES) + '] (add s for seconds): ').strip()
    low, high = cruiseSummaries.MIN_STRIDES, cruiseSummaries.MAX_STRIDES
    seconds = entry.lower().rstrip().endswith('s')
    if entry:
        try:
            low, high = sorted(float(x) for x in entry.lower().rstrip('s ').replace(' ', '').split('-'))
        except ValueError:
            print('==> "' + entry + '" is not min-max: using ' + str(low) + '-' + str(high))
            seconds = False
    if not seconds:
        strides = (low, high)
        low, high, period, how = cruiseSummaries.strideSeconds(low, high, clips())
        print(cruiseSummaries.strideText(strides[0], strides[1], period, how))
        print('... so at least ' + str(low) + ' s of cruising per animal, plus about one stride for each piece tracked')
        print('(each animal uses its own stride period)')
    plan = cruiseSummaries.makePlan(clips(), low, high, strides=None if seconds else strides)
    cruiseSummaries.printPlan(plan, low, high)
    if len(plan) == 0:
        return
    if askYesNo('\nSave this plan (' + cruiseSummaries.PLAN_FILE + ') for frameStepper?'):
        cruiseSummaries.savePlan(plan)
        print('... saved. Next: 7 (frameStepper) works through the bouts to do')

def chooseAnimals(animals, describe, one_only=False):
    ''' show the animals ({animal: bouts}) and ask which to do; returns their names, or [] to go back '''
    names = list(animals)
    for i, animal in enumerate(names):
        print('  ' + str(i + 1).rjust(3) + '  ' + animal + '   ' + describe(animals[animal]))
    options = 'Enter = the first,  3 = animal 3,  b = back' if one_only else \
              'a = all,  3 = one animal,  2-5 = a range,  1,3,7 = a list,  Enter = back'
    while True:
        try:
            entry = input('\n' + options + '\nWhich animal' + ('' if one_only else 's') + '? ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            return []
        if entry == 'b' or (entry == '' and not one_only):
            return []
        indices = [0] if entry == '' else parseSelection(entry, len(names))
        if indices is None or (one_only and len(indices) != 1):
            print('==> "' + entry + '" is not a valid choice, try again')
            continue
        return [names[i] for i in indices]

def runAutoSteps():
    ''' autoStepper on the bouts in the plan that have no marks yet, for the animals chosen '''
    stuck = topUp()
    animals = boutsToTrack()
    printStuck(stuck)
    if not animals:
        print('\n==> No bouts to track: run 6 (choose bouts) first, or check the automatic ones with k')
        return
    print('\nautoStepper: animals with bouts in the plan that have no step marks yet\n')
    chosen = chooseAnimals(animals, lambda rows: '{} bout{}, {:.0f} s'.format(
        len(rows), '' if len(rows) == 1 else 's', sum(row['duration'] for row in rows)))
    if not chosen:
        return
    if not trackSteps([row for animal in chosen for row in animals[animal]], ask=True):
        return
    print('Next: k (stepChecker), a quick check of the marks it was unsure about. They are not used before that.')

def trackSteps(rows, ask):
    '''
    autoStepper on these bouts (rows of the plan), several clips at once. Species without settings are left out:
    ask = ask what they are first. Returns the results [(clip, outcome)]
    '''
    import autoStepper
    bouts = {}
    for row in rows:
        bouts.setdefault(row['clip'], []).append((row['start'], row['end'], row['sheet']))
    species = {f: (clipSummary.get(f) or {}).get('species', '') for f in bouts}
    unknown = [f for f in bouts if autoStepper.rowOf(autoStepper.speciesName(f, species[f])) is None]
    if unknown:
        names = sorted(set(autoStepper.speciesName(f, species[f]) for f in unknown))
        print('\n==> autoStepper has no settings for "' + '", "'.join(names) + '" (' + str(len(unknown)) + ' clips).')
        print('    It has: ' + ', '.join(autoStepper.SPECIES) + '.')
        print('    A new species first needs three hand-tracked animals, to test the tracker on (frameStepper, 7).')
        # clips labelled only 'tardigrade' or 'unknown', in a folder that is not named after the species
        unlabelled = [f for f in unknown if species[f].strip().lower() in autoStepper.NOT_A_SPECIES]
        if ask and unlabelled and chooseSpecies(len(unlabelled)):
            unknown = [f for f in unknown if autoStepper.rowOf(autoStepper.speciesName(f, species[f])) is None]
    for f in unknown:
        del bouts[f]
    if unknown:
        print('... ' + str(len(unknown)) + ' clips left out')
        writeLog('autoStepper', str(len(unknown)) + ' clips', 'left out: no settings for their species')
    return runParallel('autoStepper', autoStepper.trackClip, [(f, bouts[f]) for f in bouts]) if bouts else []

def chooseSpecies(n):
    ''' ask which species the clips without a species are, and save it for this folder. True if one was chosen '''
    import autoStepper
    names = list(autoStepper.SPECIES)
    print('\nThe excel files of ' + str(n) + ' clips do not say which species they are. If they are ALL one of these, choose it:')
    print('  ' + ',  '.join(str(i + 1) + ' = ' + name for i, name in enumerate(names)) + ',  Enter = none of these')
    entry = input('Which species? ').strip()
    if not entry.isdigit() or not 1 <= int(entry) <= len(names):
        return False
    with open(autoStepper.SPECIES_FILE, 'w') as f:
        f.write(names[int(entry) - 1] + '\n')
    print('... saved in ' + autoStepper.SPECIES_FILE + ' (delete that file to choose again)')
    return True

def runStepChecks():
    ''' stepChecker on the automatically tracked bouts, one animal at a time '''
    import stepChecker
    while True:
        stepChecker.printTally(clips())
        animals = boutsToCheck(clips())
        if not animals:
            print('\n==> No automatically tracked bouts waiting for a check (a = track some)')
            return
        print('\nstepChecker: animals with automatically tracked bouts to check\n')
        chosen = chooseAnimals(animals, lambda sheets: str(len(sheets)) + ' bout' + ('' if len(sheets) == 1 else 's'), one_only=True)
        if not chosen:
            return
        files = sorted(set(f for f, sheet in animals[chosen[0]]))
        waiting = [bout for f in files for bout in stepChecker.waitingBouts(f)]
        if runOne('stepChecker', stepChecker.main, waiting) == 'stopped':
            return

def runLegLengths(files):
    ''' leg4Length: mark the rear legs in these clips, then automatic lengths where they are missing '''
    import leg4Length
    again = [f for f in files if clipStatus(f)['legs_measured']]
    if again and not askYesNo('\n' + str(len(again)) + ' of these clips already ' + ('was' if len(again) == 1 else 'were') +
                              ' marked. Mark them again (the old marks are kept in leg_measures/)?', default=False):
        files = [f for f in files if f not in again]
    results = runLegs(files, 'hand') if files else {}
    if any(r[0] == 'quit' for r in results.values()):
        return
    offerAutoLengths()

def runBodyLengths(files):
    ''' the body length by hand in these clips (manualCritterMeasurement.measureBodies) '''
    import manualCritterMeasurement
    again = [f for f in files if clipStatus(f)['body_measured']]
    if again and not askYesNo('\n' + str(len(again)) + ' of these clips already ' + ('has' if len(again) == 1 else 'have') +
                              ' a body length by hand. Measure them again?', default=False):
        files = [f for f in files if f not in again]
    if not files:
        return
    results = {}
    outcome = runOne('bodyLength', lambda movies: results.update(manualCritterMeasurement.measureBodies(movies)), files)
    if outcome not in ['ok', 'stopped']:
        print('problem: ' + outcome)
    left = len(manualCritterMeasurement.bodiesToMeasure(clips()))
    print('\nbodyLength: ' + str(sum(r[0] == 'save' for r in results.values())) + ' of ' + str(len(files)) + ' done, ' +
          str(left) + ' with leg 4 marks still to measure')

def offerAutoLengths():
    import leg4Length
    files = clipsWithSteps()
    missing = leg4Length.toMeasure(files, [f for f in files if clipStatus(f)['legs_auto'] or f in _no_auto_length])
    if missing and askYesNo('\n' + str(len(missing)) + ' clip' + (' has' if len(missing) == 1 else 's have') +
                            ' no automatic lengths yet. Measure them now? (no windows)'):
        results = runLegs(missing, 'auto')
        _no_auto_length.update(f for f, r in results.items() if r[0] == 'no data')

_no_auto_length = set()  # clips that could not be measured automatically: not offered again until trackBatch restarts

def runLegs(files, how):
    import leg4Length
    results = {}
    outcome = runOne('leg4Length', lambda movies: results.update(leg4Length.measureClips(movies, how)), files)
    print('\n' + '-' * 70)
    if outcome not in ['ok', 'stopped']:
        print('problem: ' + outcome)
    print('leg4Length: ' + str(sum(r[0] == 'save' for r in results.values())) + ' of ' + str(len(files)) + ' done')
    for f, (result, message) in results.items():
        if result == 'no data':
            print('   not measured: ' + f + '  ->  ' + message)
    if how == 'hand':
        left = len(filesToDo(stepByKey('m'), clipsWithSteps()))
        print(str(left) + (' clip' if left == 1 else ' clips') + ' still to mark')
    print('-' * 70)
    return results

def runPlan(step):
    ''' frameStepper on the bouts in the plan, one after another '''
    import frameStepper
    while True:
        stuck = topUp()
        plan = cruiseSummaries.currentPlan()
        if len(plan) == 0:
            print('\nNo step tracking plan yet: run 6 (choose bouts) first.')
            if askYesNo('Track steps in a clip of your choice instead?', default=False):
                selected = chooseFiles(step, one_only=True)
                if selected:
                    runOne('frameStepper', frameStepper.main, selected[0], 200)
            return

        width = max(len(row['clip']) for row in plan)
        print('\nframeStepper: the bouts in the step tracking plan\n')
        animal = None
        for i, row in enumerate(plan):
            if row['individual'] != animal:
                animal = row['individual']
                print('  ' + animal + '  ({:g} completed steps'.format(cruiseSummaries.animalSteps(plan, animal)) +
                      (', needs ' + str(cruiseSummaries.MIN_STRIDES) + ': ' + stuck[animal] if animal in stuck else '') + ')')
            print('  ' + str(i + 1).rjust(4) + '  ' + cruiseSummaries.MARKS[row['status']].ljust(10) + '  ' +
                  row['clip'].ljust(width) + '  ' + (str(row['start']) + '-' + str(row['end'])).ljust(15) +
                  '{:5.1f} s'.format(row['duration']) +
                  cruiseSummaries.speedText(row.get(cruiseSummaries.SPEED, float('nan'))).rjust(8) + ' BL/s' +
                  cruiseSummaries.stepText(row) + cruiseSummaries.cruisingText(row) +
                  ('   tracked automatically: check it with k' if row.get('auto') else ''))
        todo = [i for i, row in enumerate(plan) if row['status'] == 'started'] + \
               [i for i, row in enumerate(plan) if row['status'] == 'to do' and not row.get('auto')]
        if todo:
            print('\nEnter = next bout to do (' + str(todo[0] + 1) + '),  3 = bout 3,  x3 = skip bout 3 (legs not trackable),')
        else:
            print('\nEvery bout in the plan is done' + (' or waits for a check (k)' if any(row.get('auto') for row in plan)
                                                      else ': 8 (analyzeSteps) next') + '.  3 = bout 3 again,  x3 = skip bout 3,')
        print('o = another clip (not in the plan),  b = back to the menu')
        try:
            entry = input('Which bout? ').strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if entry == 'b' or (entry == '' and not todo):
            return
        if entry == 'o':
            selected = chooseFiles(step, one_only=True)
            if selected:
                runOne('frameStepper', frameStepper.main, selected[0], 200)
            continue
        if entry.startswith('x') and entry[1:].isdigit() and 1 <= int(entry[1:]) <= len(plan):
            row = plan[int(entry[1:]) - 1]
            cruiseSummaries.setStatus(row['clip'], row['start'], 'skipped', sheet=row['sheet'])
            print('... skipped ' + row['clip'] + ' ' + str(row['start']) + '-' + str(row['end']) +
                  '. If ' + row['individual'] + ' needs more steps after its other bouts, more are added')
            continue
        if entry == '':
            index = todo[0]
        elif entry.isdigit() and 1 <= int(entry) <= len(plan):
            index = int(entry) - 1
        else:
            print('==> "' + entry + '" is not a valid choice, try again')
            continue
        row = plan[index]
        print('\n' + '=' * 70 + '\nframeStepper: ' + row['clip'] + '  ' + str(row['start']) + '-' + str(row['end']) +
              ' s  (' + row['individual'] + ')\n' + '=' * 70)
        outcome = runOne('frameStepper', frameStepper.main, row['clip'], 200, (row['start'], row['end']))
        if outcome == 'stopped':
            return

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
    return results

AT_ONCE = 3   # clips that autoStepper does at the same time

def runParallel(label, function, jobs, at_once=AT_ONCE):
    '''
    function(*job) for each job, several at the same time, each in its own process; job[0] is the clip.
    Each clip has its own excel file, so they never write in the same one. Returns [(clip, outcome)]
    '''
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    start_time, results, waiting = time.time(), [], []
    for job in jobs:
        if movieReadable(job[0]):
            waiting.append(job)
        else:
            results.append((job[0], 'cannot read this movie file (damaged, or not a video?)'))
            writeLog(label, *results[-1])
    at_once = min(at_once, len(waiting), os.cpu_count() or 1)
    if at_once <= 1:
        for job in waiting:
            print('\n' + job[0])
            results.append((job[0], runOne(label, function, *job)))
        printSummary(label, results, time.time() - start_time)
        return results
    print('\n' + label + ': ' + str(len(waiting)) + ' clips, ' + str(at_once) + ' at the same time  (ctrl-C stops after the clips under way)')
    # each process does its calculations on its own share of the processor
    limits = {name: str(max(1, (os.cpu_count() or 1) // at_once)) for name in
              ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']}
    before = {name: os.environ.get(name) for name in limits}
    os.environ.update(limits)
    try:
        with ProcessPoolExecutor(at_once, mp_context=multiprocessing.get_context('spawn'), initializer=_ignoreCtrlC) as pool:
            futures = {pool.submit(_quietly, function, job): job[0] for job in waiting}
            try:
                for future in as_completed(futures):
                    results.append(reportJob(label, futures, future, len(waiting)))
            except KeyboardInterrupt:
                print('\n==> stopping: the clips under way are finished first (about a minute)')
                for future in futures:
                    future.cancel()
                reported = [f for f, outcome in results]
                for future, f in futures.items():
                    if f not in reported and not future.cancelled():
                        results.append(reportJob(label, futures, future, len(waiting)))
                results.append((label, 'stopped'))
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    printSummary(label, results, time.time() - start_time)
    return results

def reportJob(label, futures, future, n):
    ''' print what one process of runParallel printed; returns (clip, outcome) '''
    f = futures[future]
    try:
        text, outcome, details = future.result()
    except Exception as e:   # the process itself stopped
        text, outcome, details = '', type(e).__name__ + ': ' + str(e), ''
    print('\n' + f + '   (' + str(sum(other.done() and not other.cancelled() for other in futures)) + ' of ' + str(n) + ')')
    print(text.rstrip() if outcome == 'ok' else (text.rstrip() + '\n==> PROBLEM: ' + outcome).strip(), flush=True)
    if details:
        writeLog(label, f, 'traceback:\n' + details)
    writeLog(label, f, outcome)
    return f, outcome

def _ignoreCtrlC():
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # ctrl-C is for trackBatch, which lets this clip finish

def _quietly(function, job):
    ''' in another process: (what it printed, 'ok' or the problem, details) '''
    import io
    text, outcome, details = io.StringIO(), 'ok', ''
    with contextlib.redirect_stdout(text):
        try:
            function(*job)
        except SystemExit as e:
            outcome = 'ok' if e.code in [None, 0, ''] else 'exited: ' + str(e.code).strip()
        except Exception as e:
            outcome, details = type(e).__name__ + ': ' + str(e), traceback.format_exc()
    return text.getvalue(), outcome, details

#### everything that does not need a person ###################################

@contextlib.contextmanager
def noQuestions():
    ''' inside the with-block, a script that asks something stops with an error instead of waiting for an answer '''
    import builtins
    ask = builtins.input
    def refuse(question=''):
        raise RuntimeError('needs an answer, so run this clip by itself: ' + str(question).strip())
    builtins.input = refuse
    try:
        yield
    finally:
        builtins.input = ask

def runUnattended():
    '''
    the steps that need no one, one after another: track the path of new clips (autoTracker) and analyze it, track the steps
    in the bouts of the plan (autoStepper), analyze steps (analyzeSteps). Then list what waits for a person.
    '''
    todo = lambda key: filesToDo(stepByKey(key), stepByKey(key)[5]())
    bouts = sum(len(rows) for rows in boutsToTrack().values())
    print('\nEverything that does not need you:')
    print('  track and analyze the path      ' + str(len(todo('3'))) + ' clips')
    print('  analyze the path                ' + str(len(todo('5'))) + ' clips tracked already')
    print('  track steps automatically       ' + str(bouts) + ' bouts in the plan')
    print('  analyze steps                   ' + str(len(todo('8'))) + ' clips')
    if not (todo('3') or todo('5') or bouts or todo('8')):
        print('\nNothing to do.')
        printWaiting()
        return
    if not askYesNo('\nStart? (no questions after this; ctrl-C stops)'):
        return
    if todo('3') or todo('5'):
        checkScale(todo('3') + todo('5'))
    start_time = time.time()
    with noQuestions():
        stopped = _runUnattended(todo)
    print('\n' + ('Stopped' if stopped else 'Finished') + ' after ' + formatTime(time.time() - start_time))
    printWaiting()

def _runUnattended(todo):
    ''' returns True if stopped with ctrl-C '''
    ended = lambda results: any(outcome == 'stopped' for f, outcome in results)
    if todo('3'):
        import autoTracker
        track = lambda f: autoTracker.main(f, difference_threshold='auto', track=True, showTracking=False, redo='skip')
        if ended(runBatch('autoTracker', track, todo('3'))):
            return True
    if todo('5'):
        import analyzeTrack
        cruise, stop = analyzeTrack.loadCruiseSpeed('.'), analyzeTrack.loadStopSpeed('.')   # the group speeds of this folder, if chosen
        analyze = lambda f: analyzeTrack.main(f, bl_speed_threshold=stop if stop is not None else analyzeTrack.DEFAULT_STOP_SPEED,
                                              cruise_speed=cruise)
        if ended(runBatch('analyzeTrack', analyze, todo('5'))):
            return True
    topUp()
    rows = [row for animal in boutsToTrack().values() for row in animal]
    if rows and ended(trackSteps(rows, ask=False)):
        return True
    if todo('8'):
        import analyzeSteps
        return ended(runBatch('analyzeSteps', analyzeSteps.main, todo('8')))
    return False

def printWaiting():
    ''' what only a person can do now '''
    files = clips()
    waiting = []
    flagged = [f for f in files if clipStatus(f)['flagged']]
    if flagged:
        waiting.append('4   track ' + str(len(flagged)) + ' clips by clicking: their tracks were flagged as bad')
    new = animalsNotInPlan(files)
    if new:
        waiting.append('p   look at the paths,  5  choose the group cruise speed,  6  choose bouts: ' +
                       str(len(new)) + ' animals are not in the plan yet')
    check = sum(len(sheets) for sheets in boutsToCheck(files).values())
    if check:
        waiting.append('k   check the automatic steps in ' + str(check) + ' bouts')
    by_hand = sum(row['status'] == 'started' for row in cruiseSummaries.currentPlan())
    if by_hand:
        waiting.append('7   finish ' + str(by_hand) + ' bouts that were started by hand')
    left = sum(len(rows) for rows in boutsToTrack().values())
    if left:
        waiting.append('7   track ' + str(left) + ' bouts by hand, or a (automatic) if their species has settings')
    legs = len(filesToDo(stepByKey('m'), clipsWithSteps()))
    if legs:
        waiting.append('m   mark leg 4 in ' + str(legs) + ' clips')
    print('\nWaiting for you:' if waiting else '\nNothing is waiting for you here.')
    for line in waiting:
        print('  ' + line)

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

def checkScale(files):
    '''
    Everything analyzeTrack needs to know about the scale (pixels per mm) of these clips, asked before the batch starts.
    Clips that were analyzed before have a scale. For new clips from our microscope camera: which objective? (one
    question for the whole batch, Enter = all 10x; see objectives.py). For new clips from other cameras,
    analyzeTrack looks for a *scale.txt file, then for a *micrometer*png image, and otherwise asks for each clip:
    if there is neither, ask ONCE here and save scale.txt
    '''
    import objectives
    others = objectives.ask([f for f in files if not clipStatus(f)['analyzed']])
    if not others or len(glob.glob('*scale.txt')) > 0 or len(glob.glob('*micrometer*png')) > 0:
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
        setFolders()
        with inFolder(CLIPS_FOLDER):
            printStatus()
    else:
        main()
