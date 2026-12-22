#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created Dec 21 2026

@author: iwoods

Check the progress of step tracking for the clips in a folder. For each animal:
strides tracked so far, and strides it could have if all of its cruise bouts were tracked.

usage (in a folder with tracked clips):
    python stepProgress.py

It only reads the files (Excel files of the clips, and step_tracking_plan.csv if there is one);
nothing is changed or saved.

Strides are counted as in cruiseSummaries (trackBatch step 8), so the numbers agree with the plan:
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

import os
import zipfile

import numpy as np

import cruiseSummaries as cs

def takenParts(info, saved_times, skipped, skipped_sheets):
    '''
    the parts of a clip that have a steptracking sheet, or are skipped:
    [(start, end, sheet or None, is it skipped)]
    '''
    clip = os.path.basename(info['clip'])
    parts = []
    for sheet in info['sheets']:
        low, high = cs.sheetRange(sheet)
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
        edge = cs.EDGE_STRIDES * period if here else 0
        for start, end in cs.gaps(s + edge, e - edge, sorted((p[0], p[1]) for p in here), cs.minPiece(period)):
            left += cs.expectedSteps(end - start, period)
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
                expected = cs.expectedSteps(cs.cruisingSeconds(info, start, end), period)
                finishing += max(0, expected - cs.medianSteps([info['steps'][sheet]]))
        if known_period:
            left += stridesLeft(info, parts, period)
    tracked = cs.medianSteps(counts)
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
        movie_files = cs.findClips()
    clips_by_animal, not_analyzed, unreadable = {}, [], []
    for f in movie_files:
        info = cs.readClip(f)
        if info is None:
            (not_analyzed if canRead(os.path.splitext(f)[0] + '.xlsx') else unreadable).append(f)
        else:
            clips_by_animal.setdefault(info['individual'], []).append(info)
    saved_times = {(row['clip'], row['sheet']): (row['start'], row['end']) for row in cs.loadPlan()}
    skipped, skipped_sheets = cs.skippedBouts(), cs.skippedSheets()
    speeds = {a: cs.averageMovingSpeed(infos) for a, infos in clips_by_animal.items()}
    periods = cs.animalPeriods(clips_by_animal, speeds, cs.stridePeriod(movie_files)[0])
    progress = {a: animalProgress(clips_by_animal[a], periods[a][0], saved_times, skipped, skipped_sheets)
                for a in sorted(clips_by_animal)}
    return progress, not_analyzed, unreadable

def statusText(p, target=cs.MIN_STRIDES):
    if p['tracked'] >= target:
        return '✓ enough'
    if p['potential'] < target:
        return '✗ too little cruising' if p['bouts'] else '✗ no cruising'
    return '… in progress' if p['sheets'] else '▸ not started'

def printProgress(progress, not_analyzed, unreadable, target=cs.MIN_STRIDES):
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

def main():
    movie_files = cs.findClips()
    if len(movie_files) == 0:
        print('\nNo clips with an Excel file in this folder. Go to the folder that has the clips, and try again.')
        return
    try:
        cs.loadPlan()
    except OSError:
        print('\n' + cs.PLAN_FILE + ' could not be read. If this is OneDrive, wait until it has downloaded, and try again.')
        return
    print('\nReading ' + str(len(movie_files)) + ' clips ...')
    printProgress(*folderProgress(movie_files))

if __name__ == "__main__":
    main()
