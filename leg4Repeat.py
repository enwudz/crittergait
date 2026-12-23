#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Repeat trial for leg 4 lengths marked by hand (leg4Length.py): how closely do two rounds of
marking agree?

    round 1   mark the clips as usual (trackBatch step m)
    round 2   on another day: this script (trackBatch step m, then r)

usage (in the folder with the clips):
    python leg4Repeat.py                 the clips of the trial (TRIAL_CLIPS)
    python leg4Repeat.py clip.mp4 ...    other clips that were marked by hand

Round 2 shows the same legs in the same frames as round 1, with the clips and frames in another
order and without the marks of round 1. Mark them as in leg4Length: trace the crease, click the
tip, Return. m leaves a leg out if it cannot be marked, q stops; run it again to carry on.

Round 1 is copied to leg_measures/leg4_repeat_round1.csv the first time and never changed. Round 2 goes to
leg_measures/leg4_repeat_round2.csv. The excel files of the clips are not changed.

When all clips are done it compares the rounds:
    one marking     how much a single length varies from marking to marking:
                    the SD of (round 2 - round 1) / sqrt(2)
    one animal      the same for the length of an animal (each leg = the median of its steps, then
                    the mean of the two legs), which is what the analysis uses
    shift           is round 2 longer or shorter on the whole? (a rule that changed)
    base and tip    how far each of them moved along the leg: which one to define better
    animals         does the difference between animals stand out from the marking error?
Saved in leg_measures/: leg4_repeat_comparison.csv, leg4_repeat.png (the numbers) and
leg4_repeat_marks.jpg (both rounds drawn on each leg).
"""

import os
import random
import sys

import cv2
import numpy as np
import pandas as pd

import gaitFunctions
import leg4Length
from analyzeTrack import individualID

# Pseudechiniscus sp. a, December 2026: 5 animals
TRIAL_CLIPS = ['20260516-s01-t04_110-124.mp4', '20260516-s07-t04_040-092.mp4', '20260611-s03-t12_086-117.mp4',
               '20260626-s02-t09_028-056.mp4', '20260627-s08-t03_092-144.mp4']
ROUND_1 = os.path.join(leg4Length.FOLDER, 'leg4_repeat_round1.csv')
ROUND_2 = os.path.join(leg4Length.FOLDER, 'leg4_repeat_round2.csv')
LENGTH = 'beyond crease (pixels)'
KEY = ['clip', 'leg', 'frame']
COLORS = [(230, 120, 0), (0, 0, 230)]       # round 1 blue, round 2 red (BGR)


def clipsHere():
    ''' the clips of the trial that are in this folder '''
    return [m for m in TRIAL_CLIPS if os.path.exists(m)]


def readRound(file_name):
    return pd.read_csv(file_name) if os.path.exists(file_name) else pd.DataFrame(columns=KEY)


def addClip(file_name, clip, steps, length, date):
    ''' add the marks of one clip to the file of a round '''
    table = pd.DataFrame(steps)[['leg', 'bout', 'frame', LENGTH, 'base x', 'base y', 'tip x', 'tip y'] + leg4Length.CREASE_ENDS]
    table.insert(0, 'clip', clip)
    table['length (body lengths)'] = table[LENGTH] / length
    table['body length (pixels)'], table['measured on'] = length, date
    os.makedirs(leg4Length.FOLDER, exist_ok=True)
    before = readRound(file_name)
    (pd.concat([before, table]) if len(before) else table).to_csv(file_name, index=False)


def copyRound1(movies):
    ''' round 1: from the excel files to its own file, for clips not in there yet. Returns the clips without marks '''
    missing = []
    for m in movies:
        if m in set(readRound(ROUND_1)['clip']):
            continue
        hand = leg4Length.readLengths(os.path.splitext(m)[0] + '.xlsx')[0]
        if hand is None or LENGTH not in hand or hand[LENGTH].notna().sum() == 0:
            missing.append(m)
            continue
        values = dict(zip(hand['measure'], hand['value']))
        steps = hand[hand[LENGTH].notna()].astype({'frame': int})
        addClip(ROUND_1, m, steps, float(values['body length (pixels)']), str(values['measured on'])[:10])
    return missing


class RepeatMarker(leg4Length.LegMarker):
    ''' the frames of round 1, in another order; no other steps or frames '''

    def __init__(self, movie, info, first):
        super().__init__(movie, info)
        self.together = False
        self.steps = {leg: [(int(f), b) for f, b in zip(rows['frame'], rows['bout'])]
                      for leg, rows in ((leg, first[first['leg'] == leg].sample(frac=1)) for leg in ('L4', 'R4'))}
        self.leg, self.index, self.kept, self.result = 'L4', 0, 0, None
        self.goToStep() if self.steps['L4'] else self.nextLeg()

    def keep(self):
        ''' as in leg4Length, but always go on until every frame is done '''
        if self.line:
            self.kept = 0
        super().keep()

    def onKey(self, key):
        from legMeasure import ARROWS
        char = chr(key) if 0 < key < 256 else ''
        if char == 'n' or key in ARROWS['left'] + ARROWS['right']:
            self.message = 'round 2: same frames as round 1 (m = leave this one out)'
        elif char == 'm':
            self.nextStep()
        else:
            super().onKey(key)


def markRound2(movies):
    ''' returns the clips still to do '''
    first = readRound(ROUND_1)
    todo = [m for m in movies if m not in set(readRound(ROUND_2)['clip'])]
    random.shuffle(todo)
    for i, movie in enumerate(list(todo)):
        print('\nround 2, clip {} of {}'.format(i + 1, len(todo)))
        mine = first[first['clip'] == movie]
        marker = RepeatMarker(movie, leg4Length.readClip(movie, os.path.splitext(movie)[0] + '.xlsx'), mine)
        result = marker.run()
        if result == 'save':
            addClip(ROUND_2, movie, marker.done, mine['body length (pixels)'].iloc[0], pd.Timestamp.now().strftime('%Y-%m-%d'))
        elif result == 'quit':
            break
    done = set(readRound(ROUND_2)['clip'])
    return [m for m in movies if m not in done]


#### comparing the rounds ######################################################

def pairs(movies):
    ''' one row per leg and frame marked in both rounds, lengths in body lengths '''
    both = readRound(ROUND_1).merge(readRound(ROUND_2), on=KEY, suffixes=(' 1', ' 2'))
    both = both[both['clip'].isin(movies)].reset_index(drop=True)
    size = both['body length (pixels) 1']
    out = both[KEY].copy()
    out.insert(0, 'individual', [individualID(m) for m in both['clip']])
    out['round 1'], out['round 2'] = both['length (body lengths) 1'], both['length (body lengths) 2']
    out['difference'] = out['round 2'] - out['round 1']
    # how far the base and the tip moved along the leg; + makes the leg longer
    axis = both[['tip x 1', 'tip y 1']].values - both[['base x 1', 'base y 1']].values
    axis = axis / np.hypot(*axis.T)[:, None]
    for end, sign in (('base', -1), ('tip', 1)):
        moved = both[[end + ' x 2', end + ' y 2']].values - both[[end + ' x 1', end + ' y 1']].values
        out[end + ' moved'] = sign * (moved * axis).sum(axis=1) / size
    return out, both


def animalLengths(table):
    ''' the length of each animal in each round: the median of each leg's steps, then the mean of the legs '''
    legs = table.groupby(['individual', 'leg'])[['round 1', 'round 2']].median()
    return legs.groupby('individual').mean(), legs


def error(difference):
    ''' SD of one marking. No mean is taken off, so a shift between the rounds counts as error '''
    return float(np.sqrt(np.mean(np.square(difference)) / 2))


def compare(movies):
    table, both = pairs(movies)
    animals, legs = animalLengths(table)
    size = float(animals.values.mean())
    percent = lambda x: '{:.1f}%'.format(100 * x / size)
    shift = animals['round 2'] - animals['round 1']
    one_animal = error(shift)
    between = float(animals.mean(axis=1).std())
    lines = [
        '{} legs in {} animals marked twice; mean length {:.3f} body lengths'.format(len(table), len(animals), size),
        'one marking varies by   {:.4f} body lengths ({} of the length)'.format(error(table['difference']), percent(error(table['difference']))),
        'one animal varies by    {:.4f} body lengths ({})'.format(one_animal, percent(one_animal)),
        'shift, round 2 - 1      {:+.4f} body lengths ({}); longer in {} of {} animals'.format(
            shift.mean(), percent(shift.mean()), int((shift > 0).sum()), len(shift)),
        'typical move along leg  base {}, tip {}'.format(*[percent(table[c].abs().median()) for c in ('base moved', 'tip moved')]),
        'animals differ by (SD)  {:.4f} body lengths ({})'.format(between, percent(between))]
    sides = legs.unstack('leg')
    for r in ('round 1', 'round 2'):
        if {'L4', 'R4'} <= set(sides[r].columns):
            gap = (sides[r]['L4'] - sides[r]['R4']).abs() / sides[r].mean(axis=1)
            lines.append('left-right gap, {}  {:.0f}% (median)'.format(r, 100 * gap.median()))
    print('\n' + '\n'.join(lines) + '\n')
    print(animals.round(4).to_string())
    folder = leg4Length.FOLDER
    table.round(5).to_csv(os.path.join(folder, 'leg4_repeat_comparison.csv'), index=False)
    plot(table, animals, os.path.join(folder, 'leg4_repeat.png'))
    drawMarks(both, os.path.join(folder, 'leg4_repeat_marks.jpg'))
    print('\nSaved in {}: leg4_repeat_comparison.csv, leg4_repeat.png, leg4_repeat_marks.jpg'.format(folder))
    return lines


def plot(table, animals, file_name):
    from matplotlib.figure import Figure
    f = Figure(figsize=(9, 4.4))
    ax = f.subplots(1, 2)
    values = np.r_[table['round 1'], table['round 2']]
    low, high = values.min() - .01, values.max() + .01
    for i, (animal, rows) in enumerate(table.groupby('individual')):
        ax[0].plot(rows['round 1'], rows['round 2'], 'o', color='C' + str(i), label=animal, alpha=.8)
        ax[1].plot([1, 2], animals.loc[animal], 'o-', color='C' + str(i))
    ax[0].plot([low, high], [low, high], color='.6', lw=1, zorder=0)
    ax[0].set(xlim=(low, high), ylim=(low, high), aspect='equal', xlabel='round 1 (body lengths)',
              ylabel='round 2 (body lengths)', title='each leg')
    ax[1].set(xlim=(.7, 2.3), ylim=(low, high), xticks=[1, 2], xticklabels=['round 1', 'round 2'],
              ylabel='leg 4 length (body lengths)', title='each animal')
    ax[0].legend(frameon=False, fontsize=8)
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
    f.tight_layout()
    f.savefig(file_name, dpi=160)


def drawMarks(both, file_name, width=420):
    ''' both rounds on each leg: the line from base to tip and the two ends of the crease '''
    from legMeasure import LegMeasurer
    rows = []
    for clip, marks in both.groupby('clip'):
        info = leg4Length.readClip(clip, os.path.splitext(clip)[0] + '.xlsx')
        viewer = LegMeasurer(clip, None, [], info['path'], info['stats'])
        row = []
        for _, mark in marks.sort_values(['leg', 'frame']).iterrows():
            viewer.goTo(int(mark['frame']))
            view = viewer.view()
            k = max(1, view.shape[1] // 500)
            for r, color in zip((' 1', ' 2'), COLORS):
                at = lambda x, y: tuple(int(q) for q in np.round(viewer.matrix @ [mark[x + r], mark[y + r], 1.]))
                base, tip = at('base x', 'base y'), at('tip x', 'tip y')
                cv2.line(view, base, tip, color, k, cv2.LINE_AA)
                for point in (base, tip, at('crease x1', 'crease y1'), at('crease x2', 'crease y2')):
                    cv2.circle(view, point, 3 * k, color, -1, cv2.LINE_AA)
            view = cv2.resize(view, (width, int(width * view.shape[0] / view.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(view, '{} {} frame {}'.format(individualID(clip), mark['leg'], int(mark['frame']) + 1), (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(view)
        rows.append(row)
    widest, height = max(len(row) for row in rows), max(v.shape[0] for row in rows for v in row)
    canvas = np.full((height * len(rows), width * widest, 3), 255, np.uint8)
    for i, row in enumerate(rows):
        for j, view in enumerate(row):
            canvas[i * height:i * height + view.shape[0], j * width:(j + 1) * width] = view
    cv2.imwrite(file_name, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(movies=()):
    movies = list(movies) or clipsHere()
    if not movies:
        print('\nNone of the clips of the repeat trial are in this folder')
        return
    missing = copyRound1(movies)
    if missing:
        print('\nMark these clips first (round 1: trackBatch step m, then their numbers):')
        for m in missing:
            print('   ' + m)
        return
    first = readRound(ROUND_1)
    today = pd.Timestamp.now().strftime('%Y-%m-%d')
    if len(readRound(ROUND_2)) == 0 and today in set(first[first['clip'].isin(movies)]['measured on'].astype(str)):
        if not input('\nRound 1 was marked today. Round 2 is better on another day. Start it now? [y/N]: ').strip().lower().startswith('y'):
            return
    left = markRound2(movies)
    if left:
        print('\n{} of {} clips done. Start round 2 again to carry on'.format(len(movies) - len(left), len(movies)))
        return
    compare(movies)


if __name__ == '__main__':
    main(sys.argv[1:])
