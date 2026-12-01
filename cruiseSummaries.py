#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  8 18:44:02 2023
Rewritten Nov 2026

@author: iwoods

Choose the cruise bouts to track steps in (with frameStepper), so that each animal
gets up to 15 seconds (at least 10) of step tracking during cruising.

usage:
    python cruiseSummaries.py          show the plan for the clips in this folder,
                                       and save it to step_tracking_plan.csv
    python cruiseSummaries.py 8 12     the same, aiming for 8-12 seconds per animal

Cruise bouts come from the path_stats sheet of each clip (made by analyzeTrack).
Clips are pooled by animal (analyzeTrack.individualID: the part of the file name
before the underscore), so the seconds add up across all of an animal's clips:
most clips have less than 10 s of cruising, and the plan usually combines bouts
from several clips. For each animal:
  1. bouts that already have step tracking (a steptracking sheet) count first
  2. then, while the animal has less than MAX_SECONDS:
       - if a bout is longer than the time still needed, the first part of the
         shortest such bout, just enough to reach MAX_SECONDS (at least
         MIN_PIECE seconds), so the data come from one long stretch of walking
       - otherwise, the longest whole bout, then look again
So each animal gets MAX_SECONDS if its clips have that much cruising; animals
with less than MIN_SECONDS are flagged.
Bouts marked 'skipped' in step_tracking_plan.csv (e.g. the legs could not be seen)
are left out when the plan is made again.

trackBatch runs this as step 8, and step 9 (frameStepper) works through the plan.
"""

import csv
import glob
import os
import re
import sys

## PARAMETERS TO ADJUST
MIN_SECONDS = 10   # step tracking during cruising: the least that is enough for an animal ...
MAX_SECONDS = 15   # ... and the amount to aim for, when the cruising is there
MIN_PIECE = 3      # shortest part of a bout worth tracking (= shortest cruise bout)
PLAN_FILE = 'step_tracking_plan.csv'
PLAN_COLUMNS = ['individual', 'clip', 'start', 'end', 'duration', 'cruise bout', 'status', 'sheet']
########################

#### reading the clips ########################################################

def sheetName(start, end):
    ''' the name frameStepper gives the steptracking sheet for this bout '''
    return 'steptracking_' + str(int(float(start))) + '-' + str(int(float(end)))

def sheetRange(sheet):
    ''' steptracking_12-18 -> (12, 18), or None '''
    match = re.search(r'steptracking_(\d+)-(\d+)', sheet)
    return (int(match.group(1)), int(match.group(2))) if match else None

_clip_cache = {}

def readClip(movie_file):
    ''' readExcel, but only reads the excel file again if it has changed '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    if not os.path.exists(excel_file):
        return None
    mtime = os.path.getmtime(excel_file)
    if _clip_cache.get(movie_file, (None,))[0] != mtime:
        _clip_cache[movie_file] = (mtime, readExcel(movie_file))
    return _clip_cache[movie_file][1]

def readExcel(movie_file):
    '''
    what we need from a clip's excel file:
    {'clip', 'individual', 'bouts': [(start, end)], 'sheets': {sheet: legs marked}, 'num_legs'}
    or None if the clip has no path_stats sheet (not analyzed yet)
    '''
    import openpyxl
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    if not os.path.exists(excel_file):
        return None
    try:
        wb = openpyxl.load_workbook(excel_file, read_only=True)
    except Exception:
        return None
    try:
        if 'path_stats' not in wb.sheetnames:
            return None
        path_stats = {row[0]: row[1] for row in wb['path_stats'].iter_rows(min_row=2, values_only=True) if row and len(row) > 1}
        bouts = []
        for bout in str(path_stats.get('cruise bout timing') or '').split(';'):
            try:
                start, end = [float(x) for x in bout.strip().split('-')]
                bouts.append((start, end))
            except ValueError:
                pass
        num_legs = 8
        if 'identity' in wb.sheetnames:
            for row in wb['identity'].iter_rows(min_row=2, values_only=True):
                if row and row[0] == 'num_legs':
                    try:
                        num_legs = int(float(row[1])) or 8
                    except (TypeError, ValueError):
                        pass
        sheets = {}
        for sheet in wb.sheetnames:
            if sheetRange(sheet) is None:
                continue
            legs = set()
            for row in wb[sheet].iter_rows(min_row=2, values_only=True):
                if row and row[0] and len(row) > 1 and row[1] not in (None, ''):
                    legs.add(str(row[0]).split('_')[0])
            sheets[sheet] = len(legs)
    finally:
        wb.close()
    return {'clip': movie_file, 'individual': individualID(movie_file), 'bouts': bouts,
            'sheets': sheets, 'num_legs': num_legs}

def individualID(movie_file):
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    if stem.startswith('20'):  # 20260607-s08-t09_036-060 -> 20260607-s08-t09 (no need to load analyzeTrack)
        return stem.split('_')[0]
    import analyzeTrack
    return analyzeTrack.individualID(movie_file)

def findClips():
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob('*.' + ext))
    return sorted(m for m in set(movies) if os.path.exists(os.path.splitext(m)[0] + '.xlsx'))

#### the plan ##################################################################

def entry(info, start, end, bout, status, sheet=None):
    return {'individual': info['individual'], 'clip': info['clip'], 'start': round(start, 3), 'end': round(end, 3),
            'duration': round(end - start, 3), 'cruise bout': bout, 'status': status,
            'sheet': sheet or sheetName(start, end)}

def boutText(bout):
    return str(bout[0]) + '-' + str(bout[1])

def makePlan(movie_files=None, min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS, skipped=None):
    '''
    returns {individual: {'bouts': [entries], 'total': seconds planned or tracked,
                          'available': seconds of cruising in all clips}}
    entries are dicts (PLAN_COLUMNS); status is done, started, to do or skipped
    skipped: set of (clip, start) to leave out (default: from the saved plan)
    '''
    if movie_files is None:
        movie_files = findClips()
    if skipped is None:
        skipped = skippedBouts()
    saved_times = {(row['clip'], row['sheet']): (row['start'], row['end']) for row in loadPlan()}
    clips_by_animal = {}
    for f in movie_files:
        info = readClip(f)
        if info is not None:
            clips_by_animal.setdefault(info['individual'], []).append(info)

    plan = {}
    for animal in sorted(clips_by_animal):
        tracked, candidates, passed_over = [], [], []
        available = 0
        for info in clips_by_animal[animal]:
            available += sum(e - s for s, e in info['bouts'])
            # bouts with step tracking already
            tracked_ranges = []
            for sheet, legs_marked in sorted(info['sheets'].items()):
                low, high = sheetRange(sheet)
                start, end, bout = low, high, 'not a cruise bout'
                inside = [b for b in info['bouts'] if int(b[0]) <= low and high <= b[1]]
                if inside:
                    bout = boutText(inside[0])
                    start, end = inside[0] if sheetName(*inside[0]) == sheet else (inside[0][0], high)
                saved = saved_times.get((os.path.basename(info['clip']), sheet))
                if saved:  # exact times of a part of a bout, from the saved plan
                    start, end = saved
                status = 'done' if legs_marked >= info['num_legs'] else 'started'
                tracked.append(entry(info, start, end, bout, status, sheet))
                tracked_ranges.append((low, high + 1))
            # the other bouts
            for s, e in info['bouts']:
                if any(s < high and e > low for low, high in tracked_ranges):
                    continue  # (part of) this bout is tracked already
                if (os.path.basename(info['clip']), round(s, 3)) in skipped:
                    passed_over.append(entry(info, s, e, boutText((s, e)), 'skipped'))
                    continue
                candidates.append(entry(info, s, e, boutText((s, e)), 'to do'))

        total = sum(b['duration'] for b in tracked)
        chosen = []
        while total < max_seconds and candidates:
            room = max_seconds - total
            too_long = [c for c in candidates if c['duration'] > room]
            if too_long:  # the first part of a long bout fills up to the maximum
                if room < MIN_PIECE:
                    break
                pick = min(too_long, key=lambda c: c['duration'])
                candidates.remove(pick)
                pick = dict(pick, end=round(pick['start'] + room, 3), duration=round(room, 3),
                            sheet=sheetName(pick['start'], pick['start'] + room))
            else:  # every bout fits: the longest whole bout
                pick = max(candidates, key=lambda c: c['duration'])
                candidates.remove(pick)
            chosen.append(pick)
            total += pick['duration']

        bouts = sorted(tracked + chosen + passed_over, key=lambda b: (b['clip'], b['start']))
        plan[animal] = {'bouts': bouts, 'total': round(total, 2), 'available': round(available, 2),
                        'clips': len(clips_by_animal[animal])}
    return plan

def planRows(plan):
    return [b for animal in plan for b in plan[animal]['bouts']]

#### the saved plan ############################################################

def savePlan(plan, file_name=PLAN_FILE):
    with open(file_name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        writer.writeheader()
        for row in planRows(plan):
            writer.writerow(dict(row, clip=os.path.basename(row['clip'])))

def loadPlan(file_name=PLAN_FILE):
    ''' the saved plan as a list of rows (dicts), or [] '''
    if not os.path.exists(file_name):
        return []
    with open(file_name, newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ['start', 'end', 'duration']:
            row[key] = float(row[key])
    return rows

def skippedBouts(file_name=PLAN_FILE):
    return {(row['clip'], round(row['start'], 3)) for row in loadPlan(file_name) if row['status'] == 'skipped'}

def currentPlan(file_name=PLAN_FILE):
    '''
    the saved plan, with the status of each bout brought up to date from the
    steptracking sheets (done = every leg marked, started = some legs marked)
    '''
    rows = loadPlan(file_name)
    for row in rows:
        if row['status'] == 'skipped':
            continue
        info = readClip(row['clip'])
        legs_marked = info['sheets'].get(row['sheet'], 0) if info else 0
        if legs_marked == 0:
            row['status'] = 'to do'
        else:
            row['status'] = 'done' if legs_marked >= info['num_legs'] else 'started'
    return rows

def setStatus(clip, start, status, file_name=PLAN_FILE):
    ''' change the status of one bout in the saved plan (e.g. to skipped) '''
    rows = loadPlan(file_name)
    for row in rows:
        if row['clip'] == os.path.basename(clip) and abs(row['start'] - start) < 1e-3:
            row['status'] = status
    with open(file_name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

#### showing the plan ##########################################################

MARKS = {'done': '✓ done', 'started': '… started', 'to do': '▸ to do', 'skipped': '✗ skipped'}

def printPlan(plan, min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS):
    if len(plan) == 0:
        print('\nNo analyzed clips here: run autoTracker (and analyzeTrack) first')
        return
    print('\nStep tracking plan: ' + str(min_seconds) + '-' + str(max_seconds) + ' s of cruising for each animal')
    width = max(len(os.path.basename(b['clip'])) for b in planRows(plan)) if planRows(plan) else 20
    enough, short, todo_bouts = 0, [], 0
    for animal, p in plan.items():
        tracked = sum(b['duration'] for b in p['bouts'] if b['status'] in ['done', 'started'])
        todo = [b for b in p['bouts'] if b['status'] == 'to do']
        todo_bouts += len(todo)
        print('\n  ' + animal + '   {:.1f} s planned ({:.1f} s tracked)   {:.1f} s of cruising in {} clip{}'.format(
              p['total'], tracked, p['available'], p['clips'], '' if p['clips'] == 1 else 's'))
        for b in p['bouts']:
            part = '' if b['cruise bout'] in ['not a cruise bout', boutText((b['start'], b['end']))] \
                else '   (first part of ' + b['cruise bout'] + ')'
            if b['cruise bout'] == 'not a cruise bout':
                part = '   (not a cruise bout)'
            print('     ' + MARKS[b['status']].ljust(10) + '  ' + os.path.basename(b['clip']).ljust(width) + '  ' +
                  (str(b['start']) + '-' + str(b['end'])).ljust(15) + '{:5.1f} s'.format(b['duration']) + part)
        if p['total'] >= min_seconds and len(todo) == 0:
            enough += 1
        if p['total'] < min_seconds:
            short.append(animal)
            if len(p['bouts']) == 0:
                print('     (no cruise bouts)')
    print('\n' + str(len(plan)) + (' animal: ' if len(plan) == 1 else ' animals: ') + str(enough) +
          ' with all planned bouts tracked, ' + str(todo_bouts) + ' bout' + ('' if todo_bouts == 1 else 's') + ' to do')
    if short:
        print('Not enough cruising for ' + str(min_seconds) + ' s: ' + ', '.join(short))

def main(min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS, save=True):
    plan = makePlan(min_seconds=min_seconds, max_seconds=max_seconds)
    printPlan(plan, min_seconds, max_seconds)
    if save and len(plan) > 0:
        savePlan(plan)
        print('Saved in ' + PLAN_FILE)
    return plan

if __name__ == "__main__":
    if len(sys.argv) > 2:
        main(float(sys.argv[1]), float(sys.argv[2]))
    else:
        main()
