#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Does an animal use its rear legs (leg 4) for walking in a tracked bout, or do they float or drag?

usage:
    python leg4Engagement.py        the bouts of every clip in this folder, and the animals
combineClips uses it too: bouts where leg 4 is not engaged are left out of all leg 4 timing.

The rule (Dec 26 2026, the same for all species, for each bout):
    leg 4 is NOT ENGAGED if, for a third or more of the bout, it goes longer than one stride of legs 1-3
    without a real stance (a stance of more than 2 frames).
        floating    long swings alone (longer than one stride) already make up a third of the bout
        dragging    otherwise: there are stances, but too short ones
One stride = the median time from one touch-down to the next in legs 1-3, over all the bouts of the animal.
Strides are used, not seconds, because slow species have long swings in normal walking.
Left and right are added up. Legs 1-3 of these bouts are used as always.

One value for each animal: the share of its tracked time in bouts where leg 4 is not engaged.
"""

import os

import numpy as np

import clipSummary
import cruiseSummaries

SHARE = 1 / 3        # of the bout, at or above which leg 4 is not engaged
REAL_STANCE = 2.2    # frames: a stance has to be longer than this to be real (2 frames, and a bit for rounding)
MIN_MARKS = 4        # of legs 1-3: fewer than this and there is no bout to judge
COLUMNS = ['individual', 'clip', 'bout', 'start', 'end', 'seconds', 'share in long swings', 'share not engaged', 'leg 4']
NOT_ENGAGED = ['floating', 'dragging']
NO_MARKS = 'no leg 4 marks'

def strides(marks):
    ''' the time from each touch-down to the next, in legs 1-3 of one bout '''
    downs = [marks.get(side + leg + '_down', []) for side in 'LR' for leg in '123']
    return np.concatenate([np.diff(sorted(d)) for d in downs])

def boutRange(marks):
    ''' the first and last mark of legs 1-3, or None if there are too few '''
    times = [t for leg_state, found in marks.items() if leg_state[1:2] in '123' for t in found]
    return (min(times), max(times)) if len(times) >= MIN_MARKS else None

def markRange(marks):
    '''
    the first and last mark of all legs. Leg 4 can step just before the first or after the last mark of legs 1-3:
    those steps belong to the bout too, and have to be left out with it when leg 4 is not engaged (Dec 28 2026)
    '''
    times = [t for found in marks.values() for t in found]
    return min(times), max(times)

def legParts(marks, side, start, end):
    ''' stances and swings of one rear leg: [(seconds, is it a stance, is it whole)]. The first and last are cut off by the bout '''
    events = sorted([(t, True) for t in marks.get(side + '4_down', [])] + [(t, False) for t in marks.get(side + '4_up', [])])
    if not events:
        return []
    parts = [(events[0][0] - min(start, events[0][0]), not events[0][1], False)]
    parts += [(b - a, down, True) for (a, down), (b, _) in zip(events, events[1:])]
    parts += [(max(end, events[-1][0]) - events[-1][0], events[-1][1], False)]
    return [part for part in parts if part[0] > 0]

def judge(marks, stride, frame_time):
    '''
    one bout. marks: {'L4_down': [times], ...}, stride: of legs 1-3 of this animal (s), frame_time (s)
    Returns (seconds, share of the time in long swings, share not engaged, 'engaged', 'floating', 'dragging' or NO_MARKS)
    '''
    span = boutRange(marks)
    sides = [parts for parts in (legParts(marks, side, *span) for side in 'LR') if parts] if span else []
    if not sides or not stride > 0:
        return (round(span[1] - span[0], 3) if span else 0., np.nan, np.nan, NO_MARKS)
    total = sum(seconds for parts in sides for seconds, _, _ in parts)
    long_swings = sum(seconds for parts in sides for seconds, down, _ in parts if not down and seconds > stride)
    without = 0
    for parts in sides:
        waiting = 0   # seconds since the last real stance
        for seconds, down, whole in parts + [(0, True, False)]:
            if down and not (whole and seconds <= REAL_STANCE * frame_time):
                without += waiting if waiting > stride else 0
                waiting = 0
            else:
                waiting += seconds
    share, not_engaged = long_swings / total, without / total
    return (round(total / len(sides), 3), round(share, 3), round(not_engaged, 3),
            'engaged' if not_engaged < SHARE else 'floating' if share >= SHARE else 'dragging')

def boutTable(movies, animals=None):
    '''
    one row (dictionary, see COLUMNS) for each tracked bout of these clips (not the ones skipped in the plan)
    animals: {movie: name of the animal} if not the one from the file name
    '''
    bouts = {}   # animal: [(clip, sheet, marks, seconds between frames)]
    for movie in movies:
        summary = clipSummary.get(movie)
        if summary is None:
            if os.path.exists(os.path.splitext(movie)[0] + '.xlsx'):
                raise OSError('cannot read the excel file of ' + movie)
            continue
        if summary['info'] is None or len(summary['info']['times']) < 2:
            continue
        frame_time = float(np.median(np.diff(summary['info']['times'])))
        skipped = cruiseSummaries.skippedSheets(os.path.join(os.path.dirname(movie), cruiseSummaries.PLAN_FILE))
        for sheet, marks in summary['marks'].items():
            if (os.path.basename(movie), sheet) not in skipped and boutRange(marks):
                bouts.setdefault((animals or {}).get(movie) or summary['info']['individual'], []).append((movie, sheet, marks, frame_time))
    rows = []
    for animal in sorted(bouts):
        every = np.concatenate([strides(marks) for _, _, marks, _ in bouts[animal]])
        stride = float(np.median(every)) if len(every) else np.nan
        for movie, sheet, marks, frame_time in bouts[animal]:
            start, end = markRange(marks)
            rows.append(dict(zip(COLUMNS, [animal, os.path.splitext(os.path.basename(movie))[0], sheet, start, end,
                                           *judge(marks, stride, frame_time)])))
    return rows

def notEngagedShare(rows):
    ''' {animal: % of its tracked time (in bouts with leg 4 marks) in bouts where leg 4 is not engaged} '''
    shares = {}
    for animal in sorted(set(row['individual'] for row in rows)):
        marked = [row for row in rows if row['individual'] == animal and row['leg 4'] != NO_MARKS]
        total = sum(row['seconds'] for row in marked)
        shares[animal] = 100 * sum(row['seconds'] for row in marked if row['leg 4'] in NOT_ENGAGED) / total if total else np.nan
    return shares

def inside(times, rows):
    ''' True for each time that is in one of these bouts (of the same clip) '''
    times = np.asarray(times, dtype=float)
    found = np.zeros(len(times), dtype=bool)
    for row in rows:
        found |= (times >= row['start'] - 1e-3) & (times <= row['end'] + 1e-3)
    return found

def printTable(rows):
    out = [row for row in rows if row['leg 4'] in NOT_ENGAGED]
    judged = [row for row in rows if row['leg 4'] != NO_MARKS]
    print('\nLeg 4 is not engaged in {} of {} bouts'.format(len(out), len(judged)) +
          (', which are left out of leg 4 timing:' if out else ''))
    for row in out:
        print('  {}  {}: {}, not engaged {:.0f}% of the time'.format(row['clip'], row['bout'], row['leg 4'], 100 * row['share not engaged']))
    shares = {animal: share for animal, share in notEngagedShare(rows).items() if share > 0}
    for animal, share in shares.items():
        print('  ' + animal + ': {:.0f}% of its tracked time is in such bouts'.format(share))

if __name__ == '__main__':
    printTable(boutTable(cruiseSummaries.findClips()))
