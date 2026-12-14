#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  8 18:44:02 2023
Rewritten Nov 2026

@author: iwoods

Choose the cruise bouts to track steps in (with frameStepper), so that each animal
gets up to MAX_STRIDES strides (at least MIN_STRIDES) of step tracking during cruising.

usage:
    python cruiseSummaries.py               show the plan for the clips in this folder,
                                            and save it to step_tracking_plan.csv
    python cruiseSummaries.py 18 20         the same, aiming for 18-20 strides per animal
    python cruiseSummaries.py 18 20 s       the same, in seconds instead of strides

Strides, not seconds (Dec 2026): slow species step slowly, so the same number of seconds
gives them fewer strides. The target in strides is turned into seconds for the folder:
seconds = strides x the group stride period. The stride period is measured from the
step tracking already done in the folder (legs 1-3: median time from one touch-down to
the next, per animal, then the median over animals). With no step tracking yet, it is
estimated as STRIDE_LENGTH body lengths / the median speed of the cruise bouts.

Cruise bouts come from the path_stats sheet of each clip (made by analyzeTrack).
Cruising itself is defined by analyzeTrack: best with the group definition for the
folder (trackBatch step 5, then g), so the speed threshold comes from the average
speed of all the animals in the folder.

Clips are pooled by animal (analyzeTrack.individualID: the part of the file name
before the underscore), so the seconds add up across all of an animal's clips:
most clips have less than 10 s of cruising, and the plan usually combines bouts
from several clips. For each animal:
  1. bouts that already have step tracking (a steptracking sheet) count first
  2. the other bouts are ranked by how close their speed is to the animal's
     average speed while moving (every frame of all its clips in which it is not
     stopped, in body lengths / sec: the speed the group cruise speed is based on),
     so the steps tracked are typical of how that animal walks
  3. in that order, whole bouts are added while they fit within MAX_SECONDS;
     a bout too long to fit gives just the part (MAX_SECONDS minus what is planned,
     at least MIN_PIECE seconds) whose speed is closest to the average
Short pieces (Dec 2026): bouts, segments and gaps shorter than MIN_PIECE_STRIDES strides
(and MIN_PIECE seconds) are left out; already tracked bouts still count.
Segments (Dec 2026): a cruise bout longer than one segment plus one gap (SEGMENT_STRIDES +
GAP_STRIDES strides, using the group stride period) is split into segments of SEGMENT_STRIDES
strides with GAP_STRIDES strides between them; the gaps are not tracked. Segments are chosen
one per bout first (the segment of each bout closest to the average speed, bouts in the order
above), then a second per bout, and so on, so the strides are spread over as many bouts and
clips as possible. Each segment is its own row in the plan (and its own steptracking sheet).
An animal with too little cruising for the target with gaps gets the gaps too (chosen last),
so segments never cost an animal strides it needs.
So each animal gets MAX_SECONDS if its clips have that much cruising; animals
with less than MIN_SECONDS are flagged.
Bouts marked 'skipped' in step_tracking_plan.csv (e.g. the legs could not be seen)
are left out when the plan is made again, also when they already have step marks
(their steptracking sheet stays in the Excel file).

trackBatch runs this as step 8, and step 9 (frameStepper) works through the plan.
"""

import csv
import glob
import os
import re
import sys

import numpy as np

## PARAMETERS TO ADJUST
MIN_STRIDES = 18   # step tracking during cruising: the least that is enough for an animal ...
MAX_STRIDES = 20   # ... and the amount to aim for, when the cruising is there (Dec 13 2026: 20 for all taxa, from 5+ pieces of ~10 s)
STRIDE_LENGTH = 0.28  # body lengths per stride, for an estimate before any steps are tracked
                      # (median of Milnesium, Ramazzottius and H. exemplaris, Dec 2026)
MIN_SECONDS = 18   # the same in seconds, for plans made in seconds
MAX_SECONDS = 35
MIN_PIECE = 3      # shortest part of a bout worth tracking (= shortest cruise bout), in seconds ...
MIN_PIECE_STRIDES = 3  # ... and in strides: with a stride period, pieces must also be at least this
                       # many strides long (Dec 2026: a piece loses about one stride at each end, so a
                       # 2-stride piece gives almost no heatmap offsets, wave-fit strides or PPC cycles).
                       # Bouts and segments shorter than this are left out of the plan.
SEGMENT_STRIDES = 4  # long cruise bouts are split into segments of about this many strides ...
GAP_STRIDES = 5      # ... with about this many strides left untracked between segments
                     # (Dec 2026: strides far apart in one bout differ about as much as strides
                     # from different bouts, so spaced segments from many bouts and clips give a
                     # more reliable per-animal value than one long stretch). 0 = no segments.
PLAN_FILE = 'step_tracking_plan.csv'
PLAN_COLUMNS = ['individual', 'clip', 'start', 'end', 'duration', 'speed (bodylengths/sec)', 'cruise bout', 'status', 'sheet']
SPEED = 'speed (bodylengths/sec)'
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
    {'clip', 'individual', 'bouts': [(start, end)], 'sheets': {sheet: legs marked}, 'num_legs',
     'times', 'speeds' (body lengths / sec in each frame, from the pathtracking sheet)}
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
        times, speeds, moving = np.array([]), np.array([]), np.array([], dtype=bool)
        if 'pathtracking' in wb.sheetnames:
            rows = wb['pathtracking'].iter_rows(values_only=True)
            header = list(next(rows, []))
            if all(c in header for c in ['times', 'speed', 'lengths']):
                columns = [header.index(c) for c in ['times', 'speed', 'lengths']]
                columns.append(header.index('stops') if 'stops' in header else None)
                data = np.array([[toFloat(r[c]) if c is not None and c < len(r) else 0 for c in columns]
                                 for r in rows if r])
                if len(data) > 0:
                    body_length = np.nanmedian(data[:, 2])
                    times = data[:, 0]
                    speeds = data[:, 1] / body_length if body_length > 0 else np.full(len(data), np.nan)
                    # moving = not stopped (the last frame has no speed), as in analyzeTrack.movingSpeeds
                    moving = data[:, 3] == 0
                    moving[-1] = False
        sheets, step_periods = {}, []
        for sheet in wb.sheetnames:
            if sheetRange(sheet) is None:
                continue
            legs = set()
            for row in wb[sheet].iter_rows(min_row=2, values_only=True):
                if row and row[0] and len(row) > 1 and row[1] not in (None, ''):
                    leg_state = str(row[0])
                    legs.add(leg_state.split('_')[0])
                    if leg_state.endswith('_down') and leg_state[1:2] in ['1', '2', '3']:
                        downs = sorted(toFloat(x) for x in str(row[1]).split())
                        step_periods.extend(np.diff([d for d in downs if np.isfinite(d)]))
            sheets[sheet] = len(legs)
    finally:
        wb.close()
    return {'clip': movie_file, 'individual': individualID(movie_file), 'bouts': bouts,
            'sheets': sheets, 'num_legs': num_legs, 'times': times, 'speeds': speeds, 'moving': moving,
            'step_periods': np.array(step_periods, dtype=float)}

def toFloat(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def boutSpeed(info, start, end):
    ''' average speed (body lengths / sec) from start to end, or nan '''
    inside = (info['times'] >= start) & (info['times'] < end)
    values = info['speeds'][inside] if len(info['speeds']) else []
    values = values[np.isfinite(values)] if len(values) else values
    return float(np.mean(values)) if len(values) else np.nan

def closestPart(info, start, end, length, target):
    ''' the part of a bout, length seconds long, whose average speed is closest to target '''
    times, speeds = info['times'], info['speeds']
    inside = np.where((times >= start) & (times <= end))[0]
    if len(inside) < 2 or not np.isfinite(target):
        return start, start + length
    best, best_gap = start, np.inf
    for i in inside:
        if times[i] + length > end + 1e-6:
            break
        part = speeds[(times >= times[i]) & (times < times[i] + length)]
        part = part[np.isfinite(part)]
        if len(part) and abs(np.mean(part) - target) < best_gap:
            best, best_gap = float(times[i]), abs(np.mean(part) - target)
    return best, best + length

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
            'duration': round(end - start, 3), SPEED: round(boutSpeed(info, start, end), 3),
            'cruise bout': bout, 'status': status, 'sheet': sheet or sheetName(start, end), 'info': info}

def boutText(bout):
    return str(bout[0]) + '-' + str(bout[1])

def minPiece(period=None):
    ''' shortest piece worth tracking, in seconds: MIN_PIECE, or MIN_PIECE_STRIDES strides if longer '''
    if period is not None and np.isfinite(period) and period > 0:
        return max(MIN_PIECE, MIN_PIECE_STRIDES * period)
    return MIN_PIECE

def segments(start, end, period, segment_strides=SEGMENT_STRIDES, gap_strides=GAP_STRIDES):
    '''
    a cruise bout as [(start, end)] segments of segment_strides strides with gap_strides strides
    between them; the whole bout if it is not longer than one segment plus one gap (or no period).
    A last segment shorter than a full one is kept if it is at least minPiece(period) seconds.
    '''
    if period is None or not (np.isfinite(period) and period > 0) or segment_strides <= 0:
        return [(start, end)]
    length, gap = segment_strides * period, gap_strides * period
    if end - start <= length + gap:
        return [(start, end)]
    parts, t = [], start
    while t + minPiece(period) <= end + 1e-9:
        parts.append((round(t, 3), round(min(t + length, end), 3)))
        t += length + gap
    return parts

def gaps(start, end, parts, min_piece=MIN_PIECE):
    ''' the stretches of a bout between (and after) its segments, at least min_piece seconds long '''
    out, t = [], start
    for s, e in list(parts) + [(end, end)]:
        if s - t >= min_piece:
            out.append((round(t, 3), round(s, 3)))
        t = max(t, e)
    return out

def makePlan(movie_files=None, min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS, skipped=None, period=None):
    '''
    returns {individual: {'bouts': [entries], 'total': seconds planned or tracked,
                          'available': seconds of cruising in all clips}}
    entries are dicts (PLAN_COLUMNS); status is done, started, to do or skipped
    skipped: set of (clip, start) to leave out (default: from the saved plan)
    period: group stride period in seconds, for splitting long bouts into segments
            (default: stridePeriod; nan = no segments)
    '''
    if movie_files is None:
        movie_files = findClips()
    if period is None:
        period = stridePeriod(movie_files)[0] if SEGMENT_STRIDES > 0 else np.nan
    if skipped is None:
        skipped = skippedBouts()
    min_piece = minPiece(period)
    skipped_sheets = skippedSheets()  # skipped bouts that already have step marks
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
                tracked_ranges.append((low, high + 1))
                if (os.path.basename(info['clip']), sheet) in skipped_sheets or \
                        (os.path.basename(info['clip']), round(start, 3)) in skipped:
                    # skipped after tracking: the sheet stays in the Excel file, but the bout is left out
                    passed_over.append(entry(info, start, end, bout, 'skipped', sheet))
                    continue
                status = 'done' if legs_marked >= info['num_legs'] else 'started'
                tracked.append(entry(info, start, end, bout, status, sheet))
            # the other bouts
            for s, e in info['bouts']:
                parts = segments(s, e, period)
                if len(parts) == 1 and any(s < high and e > low for low, high in tracked_ranges):
                    continue  # (part of) this bout is tracked already
                pieces = [(ps, pe, False) for ps, pe in parts]
                if len(parts) > 1:
                    pieces += [(ps, pe, True) for ps, pe in gaps(s, e, parts, min_piece)]
                for ps, pe, is_gap in pieces:
                    if pe - ps < min_piece - 1e-6:
                        continue  # too short to be worth tracking (MIN_PIECE_STRIDES)
                    if any(ps < high and pe > low for low, high in tracked_ranges):
                        continue  # this segment (or the bout around it) is tracked already
                    if (os.path.basename(info['clip']), round(ps, 3)) in skipped:
                        passed_over.append(entry(info, ps, pe, boutText((s, e)), 'skipped'))
                        continue
                    c = entry(info, ps, pe, boutText((s, e)), 'to do')
                    c['segment_of'] = (info['clip'], s) if len(parts) > 1 else None
                    c['gap'] = is_gap
                    candidates.append(c)

        # the animal's average speed while moving: every frame of all its clips in which it is
        # not stopped (the speed the group cruise speed is based on, analyzeTrack.groupCruiseSpeed)
        moving_speeds = []
        for info in clips_by_animal[animal]:
            if len(info['speeds']):
                moving_speeds.extend(info['speeds'][info['moving']])
        moving_speeds = np.array(moving_speeds, dtype=float)
        moving_speeds = moving_speeds[np.isfinite(moving_speeds)]
        average = float(np.mean(moving_speeds)) if len(moving_speeds) else np.nan

        # closest to the average speed first (bouts without a speed last, longest first)
        def gap(c):
            return abs(c[SPEED] - average) if np.isfinite(c[SPEED]) and np.isfinite(average) else np.inf
        candidates.sort(key=lambda c: (gap(c), -c['duration']))
        # spread over bouts: the best segment of every bout first, then the second best, ...
        seen = {}
        for c in candidates:
            key = c.get('segment_of') or id(c)
            c['round'] = seen.get(key, 0)
            seen[key] = c['round'] + 1
        # gaps between segments only when the animal needs them: after every segment
        enough_without_gaps = sum(b['duration'] for b in tracked) + \
            sum(c['duration'] for c in candidates if not c.get('gap')) >= min_seconds
        if enough_without_gaps:
            candidates = [c for c in candidates if not c.get('gap')]
        candidates.sort(key=lambda c: (bool(c.get('gap')), c['round']))  # stable: speed order within a round

        total = sum(b['duration'] for b in tracked)
        chosen = []
        for c in candidates:
            room = max_seconds - total
            if room < min_piece:
                break
            if c['duration'] <= room:
                pick = c
            elif c.get('segment_of'):  # a segment: shorten it rather than move it
                pick = entry(c['info'], c['start'], round(c['start'] + room, 3), c['cruise bout'], 'to do')
            else:  # the part of this bout closest to the average speed
                start, end = closestPart(c['info'], c['start'], c['end'], room, average)
                pick = entry(c['info'], start, end, c['cruise bout'], 'to do')
            chosen.append(pick)
            total += pick['duration']

        bouts = sorted(tracked + chosen + passed_over, key=lambda b: (b['clip'], b['start']))
        for b in bouts:
            for key in ('info', 'segment_of', 'round', 'gap'):
                b.pop(key, None)
        plan[animal] = {'bouts': bouts, 'total': round(total, 2), 'available': round(available, 2), 'speed': average,
                        'clips': len(clips_by_animal[animal])}
    return plan

def planRows(plan):
    return [b for animal in plan for b in plan[animal]['bouts']]

#### strides ##################################################################

def stridePeriod(movie_files=None):
    '''
    the group stride period (seconds): from step tracking already done in these clips
    (legs 1-3, time from one touch-down to the next; per animal the median, then the median
    over animals), or an estimate (STRIDE_LENGTH / median speed of the cruise bouts).
    Returns (period, how it was found)
    '''
    if movie_files is None:
        movie_files = findClips()
    periods, bout_speeds = {}, []
    for f in movie_files:
        info = readClip(f)
        if info is None:
            continue
        periods.setdefault(info['individual'], []).extend(info.get('step_periods', []))
        bout_speeds.extend(boutSpeed(info, s, e) for s, e in info['bouts'])
    per_animal = []
    for p in periods.values():
        p = np.array([x for x in p if 0.1 < x < 20])
        if len(p) >= 10:
            p = p[p < 2.5 * np.median(p)]  # leave out pauses between strides
            per_animal.append(np.median(p))
    if per_animal:
        period = float(np.median(per_animal))
        return period, 'measured from the step tracking of ' + str(len(per_animal)) + ' animal' + \
            ('' if len(per_animal) == 1 else 's') + ('' if len(per_animal) >= 3 else ': track a few more to firm it up')
    speeds = np.array([v for v in bout_speeds if np.isfinite(v) and v > 0])
    if len(speeds):
        speed = float(np.median(speeds))
        return STRIDE_LENGTH / speed, 'estimated ({} body lengths per stride / cruise bout speed {:.3f} body lengths/s): ' \
            'no step tracking here yet'.format(STRIDE_LENGTH, speed)
    return np.nan, 'unknown: no cruise bouts'

def strideSeconds(min_strides=MIN_STRIDES, max_strides=MAX_STRIDES, movie_files=None):
    ''' (min seconds, max seconds, period, how the period was found) for a target in strides '''
    period, how = stridePeriod(movie_files)
    if not np.isfinite(period):
        return MIN_SECONDS, MAX_SECONDS, period, how
    return round(min_strides * period, 1), round(max_strides * period, 1), period, how

def strideText(min_strides, max_strides, period, how):
    return ('{}-{} strides per animal; stride period {:.2f} s ({})'.format(min_strides, max_strides, period, how)
            if np.isfinite(period) else 'stride period ' + how)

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
        for key in ['start', 'end', 'duration', SPEED]:
            row[key] = toFloat(row.get(key))
    return rows

def skippedBouts(file_name=PLAN_FILE):
    return {(row['clip'], round(row['start'], 3)) for row in loadPlan(file_name) if row['status'] == 'skipped'}

def skippedSheets(file_name=PLAN_FILE):
    ''' (clip, sheet) of skipped bouts that have a steptracking sheet '''
    return {(row['clip'], row['sheet']) for row in loadPlan(file_name)
            if row['status'] == 'skipped' and row.get('sheet')}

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
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

#### showing the plan ##########################################################

MARKS = {'done': '✓ done', 'started': '… started', 'to do': '▸ to do', 'skipped': '✗ skipped'}

def printPlan(plan, min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS):
    if len(plan) == 0:
        print('\nNo analyzed clips here: run autoTracker (and analyzeTrack) first')
        return
    print('\nStep tracking plan: ' + str(min_seconds) + '-' + str(max_seconds) + ' s of cruising for each animal,')
    print('choosing the bouts closest to each animal\'s average speed while moving')
    print(cruiseDefinition())
    width = max(len(os.path.basename(b['clip'])) for b in planRows(plan)) if planRows(plan) else 20
    enough, short, todo_bouts = 0, [], 0
    for animal, p in plan.items():
        tracked = sum(b['duration'] for b in p['bouts'] if b['status'] in ['done', 'started'])
        todo = [b for b in p['bouts'] if b['status'] == 'to do']
        todo_bouts += len(todo)
        print('\n  ' + animal + '   {:.1f} s planned ({:.1f} s tracked)   {:.1f} s of cruising in {} clip{},'
              ' average while moving {} body lengths/s'.format(p['total'], tracked, p['available'], p['clips'],
                                                 '' if p['clips'] == 1 else 's', speedText(p['speed'])))
        for b in p['bouts']:
            part = '' if b['cruise bout'] in ['not a cruise bout', boutText((b['start'], b['end']))] \
                else '   (part of ' + b['cruise bout'] + ')'
            if b['cruise bout'] == 'not a cruise bout':
                part = '   (not a cruise bout)'
            print('     ' + MARKS[b['status']].ljust(10) + '  ' + os.path.basename(b['clip']).ljust(width) + '  ' +
                  (str(b['start']) + '-' + str(b['end'])).ljust(15) + '{:5.1f} s'.format(b['duration']) +
                  speedText(b[SPEED]).rjust(8) + ' BL/s' + part)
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

def speedText(value):
    return '{:.2f}'.format(value) if np.isfinite(value) else '-'

def cruiseDefinition(folder='.'):
    ''' how cruising is defined for the clips in this folder '''
    path = os.path.join(folder, 'cruise_speed.txt')
    if os.path.exists(path):
        import analyzeTrack
        speed = analyzeTrack.loadCruiseSpeed(folder)
        stop = analyzeTrack.loadStopSpeed(folder)
        if speed is not None:
            return ('Cruising: group definition, at least ' + str(speed) + ' body lengths/s, stop speed ' +
                    str(stop if stop is not None else analyzeTrack.DEFAULT_STOP_SPEED) + ' (cruise_speed.txt)')
    return ('Cruising: standard definition (no stops, no turns). For the group definition, from the\n'
            'average speed of all the animals here: trackBatch step 5, then g')

def main(low=MIN_STRIDES, high=MAX_STRIDES, unit='strides', save=True):
    ''' plan for low-high strides (unit 'strides') or seconds (unit 's') per animal '''
    if unit == 'strides':
        min_seconds, max_seconds, period, how = strideSeconds(low, high)
        print('\n' + strideText(low, high, period, how))
    else:
        min_seconds, max_seconds = low, high
        period = None
    plan = makePlan(min_seconds=min_seconds, max_seconds=max_seconds, period=period)
    if SEGMENT_STRIDES > 0:
        print('Long bouts split into segments of about {} strides, {} strides apart'.format(SEGMENT_STRIDES, GAP_STRIDES))
    print('Pieces shorter than {:.1f} s ({} strides) left out'.format(minPiece(period), MIN_PIECE_STRIDES))
    printPlan(plan, min_seconds, max_seconds)
    if save and len(plan) > 0:
        savePlan(plan)
        print('Saved in ' + PLAN_FILE)
    return plan

if __name__ == "__main__":
    if len(sys.argv) > 2:
        unit = 's' if len(sys.argv) > 3 and sys.argv[3].startswith('s') and sys.argv[3] != 'strides' else 'strides'
        main(float(sys.argv[1]), float(sys.argv[2]), unit)
    else:
        main()
