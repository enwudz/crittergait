#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  8 18:44:02 2023
Rewritten Nov 2026

@author: iwoods

Choose the cruise bouts to track steps in (with frameStepper), so that each animal
gets up to MAX_STRIDES completed steps (at least MIN_STRIDES) during cruising.

usage:
    python cruiseSummaries.py               show the plan for the clips in this folder,
                                            and save it to step_tracking_plan.csv
    python cruiseSummaries.py 18 20         the same, aiming for 18-20 completed steps per animal
    python cruiseSummaries.py 18 20 s       the same, in seconds instead of steps
    python cruiseSummaries.py progress      the progress of step tracking: for each animal, the strides tracked so far,
                                            and those it could have (only reads the files; see below)

Completed steps, not seconds (Dec 21 2026): an animal's progress is the number of completed
cruising steps in its tracked sheets: for each of legs 1-3 (both sides), the whole step cycles (touch-down,
lift-off, next touch-down) whose stance is inside a cruise bout, added up over its sheets; then the median
of those six legs (animalSteps). This is the same rule as cruising_during_step in analyzeSteps. A tracked
piece starts and ends in the middle of a stride, so a piece N strides long gives only about
N - STEPS_LOST_PER_PIECE completed steps, and bouts to do are counted that way too (expectedSteps).
Before, cruising seconds / stride period was used, which overstated animals tracked in many short pieces.

Strides, not seconds (Dec 2026): slow species step slowly, so the same number of seconds
gives them fewer strides. Strides are turned into seconds for EACH ANIMAL:
seconds = strides x that animal's stride period (animalPeriods): measured from its own step
tracking (legs 1-3: median time from one touch-down to the next), or, before it has enough,
the group's stride length in body lengths / the animal's average speed. Slow animals of one
species step much more slowly than fast ones (new H. exemplaris: 1.0-1.8 s), so a single
group period gave slow animals pieces with only 1-2 strides per leg.

Cruise bouts come from the path_stats sheet of each clip (made by analyzeTrack).
Cruising itself is defined by analyzeTrack: best with the group definition for the
folder (trackBatch step 5, then g), so the speed threshold comes from the average
speed of all the animals in the folder.

Clips are pooled by animal (analyzeTrack.individualID: the part of the file name
before the underscore), so the steps add up across all of an animal's clips:
most clips have less than 10 s of cruising, and the plan usually combines bouts
from several clips. For each animal:
  1. bouts that already have step tracking (a steptracking sheet) count first, but only their
     completed steps inside cruise bouts (Dec 2026, Ian: only cruising counts, the same for every species;
     steps slower than the group cruise speed, or with stops or turns, count as 0). A bout with only
     some legs marked counts as what it should give when it is finished
  2. the other bouts are ranked by how close their speed is to the animal's
     average speed while moving (every frame of all its clips in which it is not
     stopped, in body lengths / sec: the speed the group cruise speed is based on),
     so the steps tracked are typical of how that animal walks
  3. in that order, whole bouts are added while their expected steps fit within MAX_STRIDES;
     a bout too long to fit gives just the part still needed (at least MIN_PIECE seconds)
     from the middle of the bout
Short pieces (Dec 2026): bouts, segments and gaps shorter than MIN_PIECE_STRIDES strides
(and MIN_PIECE seconds) are left out; already tracked bouts still count.
Segments (Dec 2026): a cruise bout longer than one segment plus one gap (SEGMENT_STRIDES +
GAP_STRIDES strides, using the animal's stride period) is split into segments of SEGMENT_STRIDES
strides (at least MIN_PIECE seconds, for fast steppers) with GAP_STRIDES strides between
them; the gaps are not tracked. Segments are chosen
one per bout first (the segment of each bout closest to the average speed, bouts in the order
above), then a second per bout, and so on, so the strides are spread over as many bouts and
clips as possible. Each segment is its own row in the plan (and its own steptracking sheet).
An animal with too little cruising for the target with gaps gets the gaps too (chosen last),
so segments never cost an animal strides it needs.
The rest of a partly tracked bout can still be planned (Dec 2026): segments GAP_STRIDES strides away
from the tracked part and EDGE_STRIDES from the ends of the bout, and, for animals that need them, the gaps.
So each animal gets MAX_STRIDES steps if its clips have that much cruising. Animals with less
cruising than their minimum (MIN_STRIDES x their stride period, in all their clips) get no step tracking planned (Dec 2026).
Bouts marked 'skipped' in step_tracking_plan.csv (e.g. the legs could not be seen)
are left out when the plan is made again, also when they already have step marks
(their steptracking sheet stays in the Excel file). They always stay in the plan as skipped,
and nothing else is offered from the same cruise bout unless part of that bout is tracked.

trackBatch runs this as step 6, and step 7 (frameStepper) works through the plan. When an animal has finished
its planned bouts but still has fewer than MIN_STRIDES steps, trackBatch adds more of its bouts (topUpPlan).

Progress (python cruiseSummaries.py progress) counts strides as the plan does, for each animal:
    tracked    completed strides while cruising (touch-down, lift-off, next touch-down, with the stance in a
               cruise bout), added up over the animal's clips for each leg; then the median of legs 1-3, both sides
    left       about how many more the parts of its cruise bouts without step tracking would give: seconds /
               the animal's stride period, minus the stride lost at the ends of each piece. Pieces shorter than
               3 strides (or 3 s) are left out, and so is the stride at each end of a partly
               tracked bout, because the plan does not offer them. If only some legs of a bout are marked, the
               strides expected from finishing it are here too
    potential  tracked + left
The table also shows each animal's cruise bouts, seconds of cruising, stride period and frame rate (fps).
Bouts marked skipped in the plan (e.g. the legs could not be seen) are not counted.
The plan leaves gaps between pieces of long bouts and stops at 20 strides per animal, so it
usually asks for much less than the potential.
"""

import csv
import glob
import os
import re
import sys
import zipfile

import numpy as np

import clipSummary

## PARAMETERS TO ADJUST
MIN_STRIDES = 18   # completed steps during cruising: the least that is enough for an animal ...
MAX_STRIDES = 20   # ... and the amount to aim for, when the cruising is there (Dec 13 2026: 20 for all taxa, from 5+ pieces of ~10 s)
STEPS_LOST_PER_PIECE = 1  # a tracked piece N strides long gives about N - 1 completed steps per leg: it starts
                          # and ends in the middle of a stride (Dec 21 2026)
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
EDGE_STRIDES = 1     # segments stay at least this many strides away from the start and end of a bout,
                     # and are centred in it (Dec 2026: animals are just starting, stopping or turning there)
PLAN_FILE = 'step_tracking_plan.csv'
NO_PLAN = 'not enough cruising'  # plan status of an animal left out on purpose (one row, no bout)
AUTO_PREFIX = 'autosteps_'     # sheets with steps tracked automatically (autoStepper), not used before they are approved
RANDOM_SHEET = 'random_marks'    # how the automatic marks picked at random did in the check (stepChecker)
COUNTED = 'cruising (sec)'  # the seconds of the bout that are cruising (what counts when a plan is made in seconds)
STEPS = 'steps'  # completed cruising steps in the bout (median of legs 1-3), or, for a bout to do, about how many to expect
WAVE_LEGS = ['L1', 'L2', 'L3', 'R1', 'R2', 'R3']  # the legs whose steps are counted
PLAN_COLUMNS = ['individual', 'clip', 'start', 'end', 'duration', 'speed (bodylengths/sec)', 'cruise bout', 'status', 'sheet', COUNTED, STEPS]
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

def readClip(movie_file):
    ''' what we need from a clip's excel file (clipInfo), or None. The file is only read again if it has changed '''
    summary = clipSummary.get(movie_file)
    if summary is None or summary['info'] is None:
        return None
    return dict(summary['info'], clip=movie_file)

def clipInfo(movie_file, book, path_stats, marks):
    '''
    {'clip', 'individual', 'bouts': [(start, end)], 'sheets': {sheet: legs marked}, 'num_legs',
     'auto': [steptracking sheet names of the bouts tracked by autoStepper],
     'checked': does it have automatic marks that were checked (stepChecker),
     'steps': {sheet: {leg: completed cruising steps}} for legs 1-3, 'times', 'speeds' (body lengths / sec in each frame, from the pathtracking sheet)}
    or None if the clip has no path_stats sheet (not analyzed yet)
    book: the clip's excel file (clipSummary.openBook), path_stats: {parameter: value}, marks: {sheet: {'L1_down': [times], ...}}
    '''
    if 'path_stats' not in book.sheetnames:
        return None
    bouts = []
    for bout in str(path_stats.get('cruise bout timing') or '').split(';'):
        try:
            start, end = [float(x) for x in bout.strip().split('-')]
            bouts.append((start, end))
        except ValueError:
            pass
    try:
        num_legs = int(float(clipSummary.pairs(book, 'identity').get('num_legs'))) or 8
    except (TypeError, ValueError):
        num_legs = 8
    times, speeds, moving = np.array([]), np.array([]), np.array([], dtype=bool)
    if 'pathtracking' in book.sheetnames:
        rows = book.rows('pathtracking')
        header = list(rows[0]) if rows else []
        if all(c in header for c in ['times', 'speed', 'lengths']):
            columns = [header.index(c) for c in ['times', 'speed', 'lengths']]
            columns.append(header.index('stops') if 'stops' in header else None)
            data = np.array([[toFloat(r[c]) if c is not None and c < len(r) else 0 for c in columns] for r in rows[1:] if r])
            if len(data) > 0:
                body_length = np.nanmedian(data[:, 2])
                times = data[:, 0]
                speeds = data[:, 1] / body_length if body_length > 0 else np.full(len(data), np.nan)
                # moving = not stopped (the last frame has no speed), as in analyzeTrack.movingSpeeds
                moving = data[:, 3] == 0
                moving[-1] = False
    sheets, step_periods, steps = {}, [], {}
    for sheet in book.sheetnames:
        if sheetRange(sheet) is None:
            continue
        for leg_state, downs in marks[sheet].items():
            if leg_state.endswith('_down') and leg_state[1:2] in ['1', '2', '3']:
                # only strides inside a cruise bout
                step_periods.extend(b - a for a, b in zip(downs, downs[1:])
                                    if any(s - 1e-3 <= a and b <= e + 1e-3 for s, e in bouts))
        sheets[sheet] = len(set(leg_state.split('_')[0] for leg_state, found in marks[sheet].items() if found))
        steps[sheet] = {leg: completedSteps(marks[sheet].get(leg + '_down', []), marks[sheet].get(leg + '_up', []), bouts)
                        for leg in WAVE_LEGS}
    return {'clip': movie_file, 'individual': individualID(movie_file), 'bouts': bouts,
            'sheets': sheets, 'num_legs': num_legs, 'times': times, 'speeds': speeds, 'moving': moving,
            'step_periods': np.array(step_periods, dtype=float), 'steps': steps,
            'auto': [s.replace(AUTO_PREFIX, 'steptracking_') for s in book.sheetnames if s.startswith(AUTO_PREFIX)],
            'checked': any(s in book.sheetnames for s in ['step_source', RANDOM_SHEET])}

def autoWaiting(info):
    '''
    the bouts of a clip (readClip) that autoStepper tracked and that wait for a check (stepChecker), as
    steptracking sheet names: those with no marks in use yet, in that sheet or in one that covers at least half of it
    '''
    waiting = []
    for sheet in info['auto']:
        low, high = sheetRange(sheet)
        ranges = [sheetRange(s) for s, legs_marked in info['sheets'].items() if legs_marked]
        if sheet not in [s for s, legs_marked in info['sheets'].items() if legs_marked] and not any(
                min(b, high) - max(a, low) >= 0.5 * (high - low) for a, b in ranges):
            waiting.append(sheet)
    return waiting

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

def cruisingSeconds(info, start, end):
    ''' how many seconds from start to end are inside the clip's cruise bouts '''
    return sum(max(0, min(e, end) - max(s, start)) for s, e in info['bouts'])

def completedSteps(downs, ups, bouts, tolerance=0.05):
    '''
    completed cruising steps of one leg in one sheet: touch-down, lift-off and the next touch-down are all
    marked, and the stance is inside one cruise bout (the rule of cruising_during_step in analyzeSteps;
    tolerance = about a frame, for a lift-off marked on the frame after the bout)
    '''
    n = 0
    for down, next_down in zip(downs, downs[1:]):
        lifts = [u for u in ups if down < u < next_down]
        if lifts and any(s - 1e-3 <= down and lifts[0] <= e + tolerance for s, e in bouts):
            n += 1
    return n

def medianSteps(counts):
    ''' [{leg: steps}] (one per sheet) -> steps added up for each leg, then the median of legs 1-3 '''
    return float(np.median([sum(c.get(leg, 0) for c in counts) for leg in WAVE_LEGS])) if counts else 0.0

def expectedSteps(seconds, period):
    ''' about how many completed steps a tracked piece of this many seconds gives '''
    return max(0.0, seconds / period - STEPS_LOST_PER_PIECE)

def counted(bout):
    ''' the seconds of a planned or tracked bout that count (all of it in plans saved before Dec 21 2026) '''
    value = toFloat(bout.get(COUNTED))
    return value if np.isfinite(value) else bout['duration']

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
            'cruise bout': bout, 'status': status, 'sheet': sheet or sheetName(start, end),
            COUNTED: round(cruisingSeconds(info, start, end), 3), 'info': info}

def boutText(bout):
    return str(bout[0]) + '-' + str(bout[1])

def minPiece(period=None):
    ''' shortest piece worth tracking, in seconds: MIN_PIECE, or MIN_PIECE_STRIDES strides if longer '''
    if period is not None and np.isfinite(period) and period > 0:
        return max(MIN_PIECE, MIN_PIECE_STRIDES * period)
    return MIN_PIECE

def segmentLength(period, segment_strides=SEGMENT_STRIDES):
    '''
    length of a segment in seconds: segment_strides strides, but at least minPiece(period). In fast steppers
    (4 strides in less than 3 s) the segments were shorter than the shortest piece worth tracking, so
    makePlan left them out, and with them most of the animal's long bouts (Dec 28 2026)
    '''
    return max(segment_strides * period, minPiece(period))

def segments(start, end, period, segment_strides=SEGMENT_STRIDES, gap_strides=GAP_STRIDES):
    '''
    a cruise bout as [(start, end)] segments of segment_strides strides with gap_strides strides
    between them; the whole bout if it is not longer than one segment plus one gap (or no period).
    A last segment shorter than a full one is kept if it is at least minPiece(period) seconds.
    The segments keep EDGE_STRIDES strides away from both ends of the bout and are centred in it.
    '''
    if period is None or not (np.isfinite(period) and period > 0) or segment_strides <= 0:
        return [(start, end)]
    length, gap = segmentLength(period, segment_strides), gap_strides * period
    if end - start <= length + gap:
        return [(start, end)]
    # Dec 2026: keep away from the ends of the bout (the animal is just starting, stopping or turning
    # there): leave at least EDGE_STRIDES strides at each end, then centre the segments in the bout
    edge = EDGE_STRIDES * period
    lo, hi = start + edge, end - edge
    if hi - lo < minPiece(period):
        lo, hi = start, end
    return layOut(lo, hi, period, length, gap)

def layOut(lo, hi, period, length, gap):
    ''' as many segments (length seconds, gap seconds apart) as fit between lo and hi, centred '''
    parts, t = [], lo
    while t + minPiece(period) <= hi + 1e-9:
        parts.append((t, min(t + length, hi)))
        t += length + gap
    shift = (hi - parts[-1][1]) / 2 if parts else 0  # split what is left over between the two ends
    return [(round(s + shift, 3), round(e + shift, 3)) for s, e in parts]

def restOfBout(start, end, period, taken, segment_strides=SEGMENT_STRIDES, gap_strides=GAP_STRIDES):
    '''
    what can still be tracked in a cruise bout that is partly tracked (or partly skipped) already.
    taken: [(start, end)] of those parts. Returns (segments, gaps), each a list of (start, end):
    segments: like segments(), and also gap_strides strides away from the parts already taken
    gaps: the other free stretches (for animals that need them), EDGE_STRIDES from the ends of the bout
    '''
    if period is None or not (np.isfinite(period) and period > 0) or segment_strides <= 0:
        return [], []
    length, gap, edge = segmentLength(period, segment_strides), gap_strides * period, EDGE_STRIDES * period
    parts, lo = [], start + edge
    for s, e in sorted(taken):
        parts.extend(layOut(lo, s - gap, period, length, gap))
        lo = max(lo, e + gap)
    parts.extend(layOut(lo, end - edge, period, length, gap))
    free = [(s, min(e, round(end - edge, 3))) for s, e in gaps(start + edge, end - edge, sorted(list(taken) + parts))]
    return parts, [(s, e) for s, e in free if e - s >= minPiece(period)]

def middlePart(start, end, length):
    ''' the middle length seconds of a bout '''
    mid = (start + end) / 2
    return round(max(start, mid - length / 2), 3), round(min(end, mid + length / 2), 3)

def gaps(start, end, parts, min_piece=MIN_PIECE):
    ''' the stretches of a bout between (and after) its segments, at least min_piece seconds long '''
    out, t = [], start
    for s, e in list(parts) + [(end, end)]:
        if s - t >= min_piece:
            out.append((round(t, 3), round(s, 3)))
        t = max(t, e)
    return out

def makePlan(movie_files=None, min_seconds=MIN_SECONDS, max_seconds=MAX_SECONDS, skipped=None, period=None,
             strides=None):
    '''
    returns {individual: {'bouts': [entries], 'total': seconds planned or tracked,
                          'steps': completed cruising steps so far, 'planned_steps': with the bouts to do
                          (both None for a plan in seconds),
                          'available': seconds of cruising in all clips, 'period': stride period used,
                          'min_seconds', 'max_seconds': the animal's target}}
    entries are dicts (PLAN_COLUMNS); status is done, started, to do or skipped
    skipped: set of (clip, start) to leave out (default: from the saved plan)
    period: group stride period in seconds, for splitting long bouts into segments
            (default: stridePeriod; nan = no segments)
    strides: (min, max) completed steps per animal. Progress is then counted in completed steps (animalSteps)
             and bouts to do in expected steps (expectedSteps). Each animal gets its own stride period
             (animalPeriods): its segments, its shortest piece and the cruising it needs in all its clips
             use it, so slow walkers get longer pieces (Dec 2026). min_seconds and max_seconds are then not used.
    '''
    if movie_files is None:
        movie_files = findClips()
    if period is None:
        period = stridePeriod(movie_files)[0] if SEGMENT_STRIDES > 0 else np.nan
    if skipped is None:
        skipped = skippedBouts()
    group_period = period
    skipped_sheets = skippedSheets()  # skipped bouts that already have step marks
    saved_plan = loadPlan()
    saved_times = {(row['clip'], row['sheet']): (row['start'], row['end']) for row in saved_plan}
    clips_by_animal = {}
    for f in movie_files:
        info = readClip(f)
        if info is not None:
            clips_by_animal.setdefault(info['individual'], []).append(info)

    speeds = {animal: averageMovingSpeed(infos) for animal, infos in clips_by_animal.items()}
    periods = animalPeriods(clips_by_animal, speeds, group_period) if strides else {}

    plan = {}
    for animal in sorted(clips_by_animal):
        average = speeds[animal]
        if strides:
            period = periods[animal][0]
            if np.isfinite(period):
                min_seconds, max_seconds = round(strides[0] * period, 1), round(strides[1] * period, 1)
        in_steps = bool(strides) and np.isfinite(period) and period > 0
        min_piece = minPiece(period)
        tracked, candidates, passed_over = [], [], []
        available = 0
        for info in clips_by_animal[animal]:
            available += sum(e - s for s, e in info['bouts'])
            # bouts with step tracking already
            tracked_ranges = []  # whole seconds, from the sheet names
            taken = []           # (start, end, skipped) of the same bouts, with their exact times if known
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
                is_skipped = (os.path.basename(info['clip']), sheet) in skipped_sheets or \
                    (os.path.basename(info['clip']), round(start, 3)) in skipped
                taken.append((start, end, is_skipped) if saved else (low, high + 1, is_skipped))
                if is_skipped:
                    # skipped after tracking: the sheet stays in the Excel file, but the bout is left out
                    passed_over.append(entry(info, start, end, bout, 'skipped', sheet))
                    continue
                status = 'done' if legs_marked >= info['num_legs'] else 'started'
                b = entry(info, start, end, bout, status, sheet)
                b[STEPS], b['leg_steps'] = medianSteps([info['steps'][sheet]]), info['steps'][sheet]
                tracked.append(b)
            # skipped bouts without step marks: always kept as they are in the saved plan, also when the
            # stride period (and so where segments start and end) has changed (Dec 2026)
            for row in saved_plan:
                if row['status'] == 'skipped' and row['clip'] == os.path.basename(info['clip']) \
                        and row['sheet'] not in info['sheets']:
                    passed_over.append(entry(info, row['start'], row['end'], row['cruise bout'], 'skipped', row['sheet']))
                    taken.append((row['start'], row['end'], True))
            # the other bouts
            for s, e in info['bouts']:
                taken_here = [t for t in taken if s < t[1] and e > t[0]]
                partly = len(taken_here) > 0
                if partly and all(is_skipped for _, _, is_skipped in taken_here):
                    continue  # skipped (e.g. the legs could not be seen): nothing else from this bout
                if partly:
                    # part of this bout is tracked already: the rest can still be tracked (Dec 2026)
                    parts, free = restOfBout(s, e, period, [t[:2] for t in taken_here])
                else:
                    parts = segments(s, e, period)
                    # also around a single segment in the middle of a long bout (Dec 22 2026)
                    free = gaps(s, e, parts, min_piece) if parts != [(s, e)] else []
                pieces = [(ps, pe, False) for ps, pe in parts] + [(ps, pe, True) for ps, pe in free]
                for ps, pe, is_gap in pieces:
                    if pe - ps < min_piece - .0015:  # the ends are rounded to .001 s
                        continue  # too short to be worth tracking (MIN_PIECE_STRIDES)
                    if not partly and any(ps < high and pe > low for low, high in tracked_ranges):
                        continue  # tracked already
                    if (os.path.basename(info['clip']), round(ps, 3)) in skipped:
                        passed_over.append(entry(info, ps, pe, boutText((s, e)), 'skipped'))
                        continue
                    c = entry(info, ps, pe, boutText((s, e)), 'to do')
                    c['segment_of'] = (info['clip'], s) if len(parts) > 1 or partly else None
                    c['gap'] = is_gap
                    candidates.append(c)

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
        # what counts toward the target: completed steps, or cruising seconds for a plan in seconds
        steps_now = medianSteps([b['leg_steps'] for b in tracked])
        if in_steps:
            low, high, least = strides[0], strides[1], expectedSteps(min_piece, period)
            worth = lambda c: expectedSteps(c['duration'], period)
            # bouts with only some legs marked: what they should give when they are finished
            total = medianSteps([b['leg_steps'] for b in tracked if b['status'] == 'done']) + \
                sum(max(b[STEPS], expectedSteps(counted(b), period)) for b in tracked if b['status'] == 'started')
        else:
            low, high, least = min_seconds, max_seconds, min_piece
            worth = lambda c: c['duration']
            total = sum(counted(b) for b in tracked)
        # gaps between segments only when the animal needs them: after every segment
        if total + sum(worth(c) for c in candidates if not c.get('gap')) >= low:
            candidates = [c for c in candidates if not c.get('gap')]
        candidates.sort(key=lambda c: (bool(c.get('gap')), c['round']))  # stable: speed order within a round

        # Dec 2026 (Ian): an animal with less cruising in all its clips than its minimum gets no
        # step tracking planned (bouts it already has step tracking in stay in the plan)
        not_enough = available < min_seconds - 1e-6
        if not_enough:
            candidates = []
        chosen = []
        for c in candidates:
            room = high - total
            # stop when no worthwhile piece fits any more (in steps: only once the minimum is reached)
            if room < least - 1e-6 and not (in_steps and total < low - 1e-6):
                break
            if worth(c) <= room:
                pick = c
            else:  # the middle part of the bout or segment (Dec 2026: not its start or end)
                length = max(min_piece, (room + STEPS_LOST_PER_PIECE) * period) if in_steps else room
                start, end = middlePart(c['start'], c['end'], length)
                pick = entry(c['info'], start, end, c['cruise bout'], 'to do')
            if in_steps:
                pick[STEPS] = round(worth(pick), 1)
            chosen.append(pick)
            total += worth(pick)

        bouts = sorted(tracked + chosen + passed_over, key=lambda b: (b['clip'], b['start']))
        for b in bouts:
            for key in ('info', 'segment_of', 'round', 'gap', 'leg_steps'):
                b.pop(key, None)
        seconds = sum(counted(b) for b in tracked) + sum(c['duration'] for c in chosen)
        plan[animal] = {'bouts': bouts, 'total': round(seconds, 2),
                        'steps': steps_now if in_steps else None,
                        'planned_steps': round(total, 1) if in_steps else None,
                        'min_steps': low if in_steps else None, 'max_steps': high if in_steps else None,
                        'available': round(available, 2), 'speed': average,
                        'clips': len(clips_by_animal[animal]), 'period': period,
                        'period_how': periods[animal][1] if strides else 'group',
                        'min_seconds': min_seconds, 'max_seconds': max_seconds, 'not_enough': not_enough}
    return plan

def averageMovingSpeed(infos):
    '''
    an animal's average speed while moving: every frame of all its clips in which it is
    not stopped (the speed the group cruise speed is based on, analyzeTrack.groupCruiseSpeed)
    '''
    moving_speeds = []
    for info in infos:
        if len(info['speeds']):
            moving_speeds.extend(info['speeds'][info['moving']])
    moving_speeds = np.array(moving_speeds, dtype=float)
    moving_speeds = moving_speeds[np.isfinite(moving_speeds)]
    return float(np.mean(moving_speeds)) if len(moving_speeds) else np.nan

def ownPeriod(step_periods):
    ''' median time from one touch-down to the next (legs 1-3), or nan if fewer than 10 '''
    p = np.array([x for x in step_periods if 0.1 < x < 20])
    if len(p) < 10:
        return np.nan
    p = p[p < 2.5 * np.median(p)]  # leave out pauses between strides
    return float(np.median(p))

def animalPeriods(clips_by_animal, speeds, group_period=np.nan):
    '''
    {animal: (stride period in seconds, how it was found)}, Dec 2026.
    Animals of one species can walk at very different speeds (new H. exemplaris: 0.07-0.3 body
    lengths/s), and slow animals take longer strides in time, so one group period gives them too
    few strides per piece. Each animal's period is
      1. measured from its own step tracking (10+ step periods), else
      2. the group's stride length (body lengths per stride: period x speed of the animals with
         step tracking, median) / the animal's average speed while moving, else
      3. STRIDE_LENGTH / its speed, else the group period
    '''
    measured = {a: ownPeriod(np.concatenate([i.get('step_periods', np.array([])) for i in infos]))
                for a, infos in clips_by_animal.items()}
    lengths = [measured[a] * speeds[a] for a in measured if np.isfinite(measured[a]) and np.isfinite(speeds[a])]
    stride_length = float(np.median(lengths)) if len(lengths) >= 3 else STRIDE_LENGTH
    out = {}
    for a in clips_by_animal:
        if np.isfinite(measured[a]):
            out[a] = (measured[a], 'measured')
        elif np.isfinite(speeds[a]) and speeds[a] > 0:
            out[a] = (stride_length / speeds[a], 'estimated from speed')
        else:
            out[a] = (group_period, 'group')
    return out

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
    return ('{}-{} completed steps per animal; stride period {:.2f} s ({})'.format(min_strides, max_strides, period, how)
            if np.isfinite(period) else 'stride period ' + how)

#### the saved plan ############################################################

def savePlan(plan, file_name=PLAN_FILE):
    with open(file_name, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PLAN_COLUMNS)
        writer.writeheader()
        for row in planRows(plan):
            writer.writerow(dict(row, clip=os.path.basename(row['clip'])))
        # animals with no bouts at all (not enough cruising, no step tracking yet) get one NO_PLAN row,
        # so trackBatch knows they were left out on purpose and does not count them as missing
        for animal in sorted(a for a, p in plan.items() if not p['bouts']):
            writer.writerow({'individual': animal, 'status': NO_PLAN})

def loadPlan(file_name=PLAN_FILE, all_rows=False):
    '''
    the saved plan as a list of rows (dicts), or []
    all_rows: also the NO_PLAN rows of animals left out on purpose (not bouts to track)
    '''
    if not os.path.exists(file_name):
        return []
    with open(file_name, newline='') as f:
        rows = list(csv.DictReader(f))
    if not all_rows:
        rows = [row for row in rows if row.get('status') != NO_PLAN]
    for row in rows:
        for key in ['start', 'end', 'duration', SPEED, STEPS]:
            row[key] = toFloat(row.get(key))
    return rows

def planAnimals(file_name=PLAN_FILE):
    ''' every animal in the saved plan, including those left out on purpose (NO_PLAN) '''
    return set(row['individual'] for row in loadPlan(file_name, all_rows=True))

def skippedBouts(file_name=PLAN_FILE):
    return {(row['clip'], round(row['start'], 3)) for row in loadPlan(file_name) if row['status'] == 'skipped'}

_skipped_cache = {}

def skippedSheets(file_name=PLAN_FILE):
    ''' (clip, sheet) of the skipped bouts in the plan; read again only when the plan changes '''
    path = os.path.abspath(file_name)
    changed = os.stat(path).st_mtime_ns if os.path.exists(path) else None
    if _skipped_cache.get(path, (0,))[0] != changed:
        _skipped_cache[path] = (changed, readSkippedSheets(file_name) if changed else set())
    return _skipped_cache[path][1]

def readSkippedSheets(file_name=PLAN_FILE):
    ''' (clip, sheet) of skipped bouts that have a steptracking sheet '''
    return {(row['clip'], row['sheet']) for row in loadPlan(file_name)
            if row['status'] == 'skipped' and row.get('sheet')}

def currentPlan(file_name=PLAN_FILE):
    '''
    the saved plan, with the status of each bout brought up to date from the
    steptracking sheets (done = every leg marked, started = some legs marked), and with the
    bouts that were tracked without being in the plan (addTrackedBouts).
    row['auto']: tracked automatically (autoStepper), waiting for a check; it stays 'to do' until approved
    '''
    rows = loadPlan(file_name)
    for row in rows:
        row['auto'] = False
        if row['status'] == 'skipped':
            continue
        info = readClip(row['clip'])
        legs_marked = info['sheets'].get(row['sheet'], 0) if info else 0
        if legs_marked == 0:
            row['status'] = 'to do'
            row['auto'] = bool(info) and row['sheet'] in autoWaiting(info)
        else:
            row['status'] = 'done' if legs_marked >= info['num_legs'] else 'started'
            row[STEPS] = medianSteps([info['steps'][row['sheet']]])
            row[COUNTED] = round(cruisingSeconds(info, row['start'], row['end']), 3)
    return addTrackedBouts(rows)

def addTrackedBouts(rows):
    '''
    add the bouts of the clips in this folder that have step marks but are not in the plan (e.g. a whole
    bout tracked instead of the piece in the plan, or a clip chosen with 'o'), so they count without making
    the plan again. A bout to do is replaced by such a bout if at least half of it is inside: the rule
    frameStepper uses to open an existing sheet (existingSheet). Dec 22 2026
    '''
    in_plan = {(row['clip'], row['sheet']) for row in rows}
    extra = []
    for f in findClips():
        info = readClip(f)
        for sheet, legs_marked in (info['sheets'] if info else {}).items():
            if legs_marked == 0 or (f, sheet) in in_plan:
                continue
            low, high = sheetRange(sheet)
            whole = [b for b in info['bouts'] if sheetName(*b) == sheet]
            start, end = whole[0] if whole else (low, high + 0.99)  # the sheet name only has whole seconds
            around = [b for b in info['bouts'] if min(b[1], end) - max(b[0], start) >= 0.5 * (end - start)]
            row = entry(info, start, end, boutText(around[0]) if around else 'not a cruise bout',
                        'done' if legs_marked >= info['num_legs'] else 'started', sheet)
            row.pop('info')
            row[STEPS] = medianSteps([info['steps'][sheet]])
            extra.append(row)
    def replaced(row):
        return row['status'] == 'to do' and any(
            x['clip'] == row['clip'] and min(x['end'], row['end']) - max(x['start'], row['start']) >=
            0.5 * (row['end'] - row['start']) for x in extra)
    rows = [row for row in rows if not replaced(row)] + extra
    return sorted(rows, key=lambda row: (row['individual'], row['clip'], row['start'])) if extra else rows

def topUpPlan(file_name=PLAN_FILE, min_strides=MIN_STRIDES, max_strides=MAX_STRIDES):
    '''
    add bouts to the saved plan for animals that finished all of their planned bouts but still have fewer than
    min_strides completed steps (a planned piece can give fewer steps than expected, or be skipped). The bouts
    are chosen as in step 6 (makePlan). Rows are only added: those already in the plan, also the skipped ones,
    stay as they are, and nothing else is offered in place of a skipped bout. Dec 22 2026
    returns (added, stuck):
    added: {animal: number of bouts added now}
    stuck: {animal: why} for the animals that need more steps but have no bouts left to add
    '''
    added, stuck = {}, {}
    rows = currentPlan(file_name)
    planned = set(row['individual'] for row in loadPlan(file_name))
    busy = set(row['individual'] for row in rows if row['status'] in ['to do', 'started'])
    finished = [a for a in sorted(planned - busy) if animalSteps(rows, a) < min_strides]
    if not finished:
        return added, stuck
    files = findClips()
    infos = [info for info in (readClip(f) for f in files) if info is not None]
    waiting = set(info['individual'] for info in infos if autoWaiting(info))  # check these first (stepChecker)
    finished = [a for a in finished if a not in waiting]
    if not finished:
        return added, stuck
    plan = makePlan(files, strides=(min_strides, max_strides))
    new = {}
    for animal in finished:
        p = plan.get(animal)
        if p is None or p['steps'] is None:
            continue  # its clips are not here, or its stride period is not known
        new[animal] = [b for b in p['bouts'] if b['status'] == 'to do']
        if new[animal]:
            added[animal] = len(new[animal])
        else:
            stuck[animal] = 'too little cruising in its clips' if p['not_enough'] else 'no cruise bouts left to track'
    if added:
        with open(file_name, newline='') as f:  # as text, so the rows already there do not change
            reader = csv.DictReader(f)
            columns, saved = reader.fieldnames, list(reader)
        for animal in added:
            last = max(i for i, row in enumerate(saved) if row['individual'] == animal)
            saved[last + 1:last + 1] = [dict(b, clip=os.path.basename(b['clip'])) for b in new[animal]]
        with open(file_name, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(saved)
    return added, stuck

def animalSteps(rows, animal):
    ''' completed cruising steps of an animal so far, in the bouts of the saved plan that are not skipped '''
    counts = []
    for row in rows:
        if row['individual'] == animal and row['status'] in ['done', 'started']:
            info = readClip(row['clip'])
            if info and row['sheet'] in info['steps']:
                counts.append(info['steps'][row['sheet']])
    return medianSteps(counts)

def setStatus(clip, start, status, file_name=PLAN_FILE, sheet=None):
    '''
    change the status of one bout in the saved plan (e.g. to skipped)
    sheet: also match the sheet name (a planned piece and the whole bout can start at the same time)
    '''
    rows = loadPlan(file_name, all_rows=True)
    same = lambda row: (row['clip'] == os.path.basename(clip) and abs(row['start'] - start) < 1e-3 and
                        (sheet is None or row['sheet'] == sheet))
    if not any(same(row) for row in rows):  # tracked without being in the plan: add it
        rows.extend(row for row in currentPlan(file_name) if same(row))
    for row in rows:
        if same(row):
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
    per_animal = any(p.get('period_how', 'group') != 'group' for p in plan.values())
    targets = [(p['min_steps'], p['max_steps']) for p in plan.values() if p.get('min_steps') is not None]
    print('\nStep tracking plan: ' + ('{:g}-{:g} completed steps while cruising'.format(*targets[0]) if targets else
          'each animal\'s own target (below)' if per_animal else
          str(min_seconds) + '-' + str(max_seconds) + ' s of cruising') + ' for each animal,')
    print('choosing the bouts closest to each animal\'s average speed while moving (middle parts of long bouts)')
    print(cruiseDefinition())
    width = max(len(os.path.basename(b['clip'])) for b in planRows(plan)) if planRows(plan) else 20
    enough, short, todo_bouts = 0, [], 0
    for animal, p in plan.items():
        tracked = sum(counted(b) for b in p['bouts'] if b['status'] in ['done', 'started'])
        todo = [b for b in p['bouts'] if b['status'] == 'to do']
        todo_bouts += len(todo)
        in_steps = p.get('steps') is not None
        if in_steps:
            reached = p['planned_steps'] >= p['min_steps'] - 1e-6
        else:
            reached = p['total'] >= p.get('min_seconds', min_seconds)
        print('\n  ' + animal + ('   {:g} completed steps'.format(p['steps']) +
              ('' if p['planned_steps'] <= p['steps'] + 0.05 else ', about {:.0f} with the bouts to do'.format(p['planned_steps']))
              if in_steps else '') + '   {:.1f} s planned ({:.1f} s of cruising tracked)   {:.1f} s of cruising in {} clip{},'
              ' average while moving {} body lengths/s'.format(p['total'], tracked, p['available'], p['clips'],
                                                 '' if p['clips'] == 1 else 's', speedText(p['speed'])))
        if p.get('period_how', 'group') != 'group':
            print('     stride period {:.2f} s ({}): needs at least {} s of cruising in its clips'.format(
                p['period'], p['period_how'], p['min_seconds']))
        for b in p['bouts']:
            part = '' if b['cruise bout'] in ['not a cruise bout', boutText((b['start'], b['end']))] \
                else '   (part of ' + b['cruise bout'] + ')'
            if b['cruise bout'] == 'not a cruise bout':
                part = '   (not a cruise bout)'
            part = cruisingText(b) or part
            print('     ' + MARKS[b['status']].ljust(10) + '  ' + os.path.basename(b['clip']).ljust(width) + '  ' +
                  (str(b['start']) + '-' + str(b['end'])).ljust(15) + '{:5.1f} s'.format(b['duration']) +
                  speedText(b[SPEED]).rjust(8) + ' BL/s' + (stepText(b) if in_steps else '') + part)
        if reached and len(todo) == 0:
            enough += 1
        if p.get('not_enough'):
            print('     not enough cruising ({:.1f} s, needs {} s): no step tracking planned'.format(
                p['available'], p.get('min_seconds', min_seconds)))
        if not reached:
            short.append(animal)
            if len(p['bouts']) == 0:
                print('     (no cruise bouts)')
    print('\n' + str(len(plan)) + (' animal: ' if len(plan) == 1 else ' animals: ') + str(enough) +
          ' with all planned bouts tracked, ' + str(todo_bouts) + ' bout' + ('' if todo_bouts == 1 else 's') + ' to do')
    if short:
        print('Not enough cruising for the target: ' + ', '.join(short))

def cruisingText(bout):
    ''' a note for a tracked bout that is not all cruising (e.g. tracked before the cruise speed changed), or '' '''
    if bout['status'] not in ['done', 'started'] or counted(bout) >= bout['duration'] - 0.5:
        return ''
    return '   ({:.1f} s of it is cruising)'.format(counted(bout)) if counted(bout) > 0 \
        else '   (not cruising: does not count)'

def stepText(bout):
    ''' the steps in a bout of the plan: completed, or about how many to expect '''
    value = toFloat(bout.get(STEPS))
    if not np.isfinite(value) or bout['status'] == 'skipped':
        return ''
    return ('about {:.0f}'.format(value) if bout['status'] == 'to do' else '{:g}'.format(value)).rjust(9) + ' steps'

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
    ''' plan for low-high completed steps (unit 'strides') or seconds (unit 's') per animal '''
    if unit == 'strides':
        min_seconds, max_seconds, period, how = strideSeconds(low, high)
        print('\n' + strideText(low, high, period, how))
    else:
        min_seconds, max_seconds = low, high
        period = None
    plan = makePlan(min_seconds=min_seconds, max_seconds=max_seconds, period=period,
                    strides=(low, high) if unit == 'strides' else None)
    if SEGMENT_STRIDES > 0:
        print('Long bouts split into segments of about {} strides, {} strides apart'.format(SEGMENT_STRIDES, GAP_STRIDES))
    print('Pieces shorter than {} strides left out; pieces of long bouts kept {} stride{} from the bout ends'.format(
        MIN_PIECE_STRIDES, EDGE_STRIDES, '' if EDGE_STRIDES == 1 else 's'))
    if unit == 'strides':
        print('Each animal uses its own stride period (measured, or estimated from its speed)')
    printPlan(plan, min_seconds, max_seconds)
    if save and len(plan) > 0:
        savePlan(plan)
        print('Saved in ' + PLAN_FILE)
    return plan

#### the progress of step tracking in a folder #############################

def takenParts(info, saved_times, skipped, skipped_sheets):
    '''
    the parts of a clip that have a steptracking sheet, or are skipped:
    [(start, end, sheet or None, is it skipped)]
    '''
    clip = os.path.basename(info['clip'])
    parts = []
    for sheet in info['sheets']:
        low, high = sheetRange(sheet)
        # exact times from the plan; otherwise the whole seconds in the sheet name
        start, end = saved_times.get((clip, sheet), (low, high + 1))
        is_skipped = (clip, sheet) in skipped_sheets or (clip, round(start, 3)) in skipped
        parts.append((start, end, sheet, is_skipped))
    for (row_clip, sheet), (start, end) in saved_times.items():
        if row_clip == clip and sheet not in info['sheets'] and (clip, round(start, 3)) in skipped:
            parts.append((start, end, None, True))
    return parts

def stridesLeft(info, parts, period):
    ''' about how many strides the untracked parts of this clip's cruise bouts would give '''
    left = 0
    for s, e in info['bouts']:
        here = [p for p in parts if s < p[1] and e > p[0]]
        if here and all(p[3] for p in here):
            continue  # skipped: nothing else is planned from this bout either
        # the rest of a partly tracked bout: not the stride at each end of the bout, as in the plan (restOfBout)
        edge = EDGE_STRIDES * period if here else 0
        for start, end in gaps(s + edge, e - edge, sorted((p[0], p[1]) for p in here), minPiece(period)):
            left += expectedSteps(end - start, period)
    return left

def animalProgress(infos, period, saved_times, skipped, skipped_sheets):
    ''' {'tracked', 'left', 'potential', ...} for one animal, from the clips read by cruiseSummaries.readClip '''
    counts, finishing, left, sheets = [], 0, 0, 0
    known_period = np.isfinite(period) and period > 0
    for info in infos:
        parts = takenParts(info, saved_times, skipped, skipped_sheets)
        for start, end, sheet, is_skipped in parts:
            if sheet is None or is_skipped or info['sheets'][sheet] == 0:
                continue
            sheets += 1
            counts.append(info['steps'][sheet])
            if info['sheets'][sheet] < info['num_legs'] and known_period:
                expected = expectedSteps(cruisingSeconds(info, start, end), period)
                finishing += max(0, expected - medianSteps([info['steps'][sheet]]))
        if known_period:
            left += stridesLeft(info, parts, period)
    tracked = medianSteps(counts)
    left += finishing
    return {'tracked': tracked, 'left': left, 'potential': tracked + left, 'sheets': sheets,
            'clips': len(infos), 'bouts': sum(len(i['bouts']) for i in infos),
            'cruising': sum(e - s for i in infos for s, e in i['bouts']),
            'period': period, 'fps': frameRates(infos)}

def frameRates(infos):
    ''' the frame rate(s) of an animal's clips, from the times in the pathtracking sheet, e.g. '22' or '20,22' '''
    rates = set()
    for info in infos:
        steps = np.diff(info['times'])
        steps = steps[np.isfinite(steps) & (steps > 0)]
        if len(steps):
            rates.add(int(round(1 / np.mean(steps))))
    return ','.join(str(r) for r in sorted(rates)) or '-'

def canRead(file_name):
    ''' False if a file cannot be opened as an Excel file, e.g. it is still only in the cloud (OneDrive) '''
    try:
        with open(file_name, 'rb') as f:
            return zipfile.is_zipfile(f)
    except OSError:
        return False

def folderProgress(movie_files=None):
    '''
    ({animal: animalProgress}, [clips not analyzed yet], [clips whose Excel file could not be read])
    for the clips in this folder
    '''
    if movie_files is None:
        movie_files = findClips()
    clips_by_animal, not_analyzed, unreadable = {}, [], []
    for f in movie_files:
        info = readClip(f)
        if info is None:
            (not_analyzed if canRead(os.path.splitext(f)[0] + '.xlsx') else unreadable).append(f)
        else:
            clips_by_animal.setdefault(info['individual'], []).append(info)
    saved_times = {(row['clip'], row['sheet']): (row['start'], row['end']) for row in loadPlan()}
    skipped, skipped_sheets = skippedBouts(), skippedSheets()
    speeds = {a: averageMovingSpeed(infos) for a, infos in clips_by_animal.items()}
    periods = animalPeriods(clips_by_animal, speeds, stridePeriod(movie_files)[0])
    progress = {a: animalProgress(clips_by_animal[a], periods[a][0], saved_times, skipped, skipped_sheets)
                for a in sorted(clips_by_animal)}
    return progress, not_analyzed, unreadable

def statusText(p, target=MIN_STRIDES):
    if p['tracked'] >= target:
        return '✓ enough'
    if p['potential'] < target:
        return '✗ too little cruising' if p['bouts'] else '✗ no cruising'
    return '… in progress' if p['sheets'] else '▸ not started'

def printProgress(progress, not_analyzed, unreadable, target=MIN_STRIDES):
    width = max([len(a) for a in progress] + [len('animal')])
    print('\nStep tracking progress in ' + os.path.basename(os.getcwd()) +
          ' (strides while cruising; at least ' + str(target) + ' per animal)\n')
    print('  ' + 'animal'.ljust(width) + '  tracked   left  potential   bouts  cruising  stride  fps    status')
    for animal, p in progress.items():
        period = '{:.2f} s'.format(p['period']) if np.isfinite(p['period']) else '-'
        print('  ' + animal.ljust(width) + '{:>9g}{:>7d}{:>11d}{:>8d}{:>8.0f} s'.format(
            p['tracked'], int(p['left'] + 0.5), int(p['potential'] + 0.5), p['bouts'], p['cruising']) +
            period.rjust(8) + '  ' + p['fps'].ljust(5) + '  ' + statusText(p, target))
    enough = sum(p['tracked'] >= target for p in progress.values())
    never = sum(p['potential'] < target and p['tracked'] < target for p in progress.values())
    print('\n{} animal{}: {} with enough strides, {} that can still get there, {} with too little cruising'.format(
        len(progress), '' if len(progress) == 1 else 's', enough, len(progress) - enough - never, never))
    print('{:g} strides tracked, of about {:.0f} possible'.format(
        sum(p['tracked'] for p in progress.values()), sum(p['potential'] for p in progress.values())))
    if not_analyzed:
        print('\nNot analyzed yet, so not counted (run trackBatch steps 3 and 5): ' + ', '.join(not_analyzed))
    if unreadable:
        print('\nCAREFUL: {} Excel file{} could not be read, so the numbers above are too low. If this is OneDrive,'
              '\nright-click the folder in Finder, choose "Always Keep on This Device", and run this again when it is done:'
              '\n  {}{}'.format(len(unreadable), '' if len(unreadable) == 1 else 's', ', '.join(unreadable[:10]),
                             ', ... and ' + str(len(unreadable) - 10) + ' more' if len(unreadable) > 10 else ''))

def showProgress():
    ''' print the progress of step tracking for the clips in this folder '''
    movie_files = findClips()
    if len(movie_files) == 0:
        print('\nNo clips with an Excel file in this folder. Go to the folder that has the clips, and try again.')
        return
    try:
        loadPlan()
    except OSError:
        print('\n' + PLAN_FILE + ' could not be read. If this is OneDrive, wait until it has downloaded, and try again.')
        return
    print('\nReading ' + str(len(movie_files)) + ' clips ...')
    printProgress(*folderProgress(movie_files))

if __name__ == "__main__":
    if len(sys.argv) > 2:
        unit = 's' if len(sys.argv) > 3 and sys.argv[3].startswith('s') and sys.argv[3] != 'strides' else 'strides'
        main(float(sys.argv[1]), float(sys.argv[2]), unit)
    elif sys.argv[1:] == ['progress']:
        showProgress()
    else:
        main()
