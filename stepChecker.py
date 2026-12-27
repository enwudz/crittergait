#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick check of steps that were tracked automatically (autoStepper), then approve them.

usage:
    python stepChecker.py clip.mp4      the automatically tracked bouts of a clip
or step k in trackBatch, which does all bouts of an animal, one after the other.
    python stepChecker.py tally         how the marks picked at random did so far, for each taxon in this folder
                                        (trackBatch shows it in step k)

Each bout opens in the frameStepper window at the first thing to check, with the right leg selected. The
question is at the top, e.g. "foot up at 21.863 s: right frame?". The checks are the marks autoStepper was
unsure about, plus some picked at random (they are not labelled, so you look at all of them the same way).
The leg to check is also written beside the animal: left legs on its left, right legs on its right, at about the
height of that leg (L1 near the head, L4 at the rear). Green = foot down on this frame, orange = foot up. A purple dot beside it = you are on the frame to check (the
purple triangle in the step diagram); the dot goes away when you step off that frame, or when the check is cleared.

keys (all the other frameStepper keys work too):
    left / right arrow   look at the frames around the mark
    m                    move the nearest mark of this leg to the frame you are on (this also clears the check)
    k                    this one is right (or fixed now): go to the next check. Works from any frame:
                         no need to go back to the triangle
    a                    go back to the previous check
    c                    skip to the next check, without marking this one as done
    i, then u and d      add a step that was missed (in either order); at the start or end of a bout one mark can be enough
    x                    delete the mark on this frame
                         (adding or deleting marks also clears the check, once downs and ups alternate)
    o                    undo ("oops"): take back the last m, x, d, u, i, k, a or c, and go back to where you were.
                         Press it again to take back the one before, up to when this bout was opened
    q                    save and close this bout; if its checks are done, the next one opens
You can stop at any point: the next run carries on where you left off.

When every check of the animal (or clip) is done, you see what changed and are asked whether to use the marks:
    y       approve: they become normal steptracking sheets, which analyzeSteps uses. The sheet step_source
            says that they were tracked automatically and checked, and how much was corrected.
    Enter   not now: they keep waiting
    h       track these bouts by hand instead: the automatic marks are thrown away
A bout that has marks made by hand is never replaced.
The tracker's own marks stay in the sheet autosteps_<start>-<end>, to compare with later.

The tally: the marks picked at random stand for all the marks that were not checked, so together, over many
animals, they show how good those are. What happened to each one is saved in the sheet random_marks, also when
the bouts are tracked by hand instead (otherwise the worst bouts would be missing from the tally).
"""

import datetime
import os
import sys
import time

import numpy as np
import pandas as pd

import autoStepper
import cruiseSummaries
import frameStepper
import gaitFunctions
from autoStepper import autoSheet, checkedSheet

SOURCE_SHEET = 'step_source'
SOURCE_COLUMNS = ['bout', 'tracked by', 'marks', 'checks', 'moved', 'added', 'deleted', 'minutes checking', 'approved']
RANDOM_COLUMNS = ['bout', 'leg', 'mark', 'time', 'frames moved', 'result', 'date']  # sheet cruiseSummaries.RANDOM_SHEET
SAME_MARK = 6        # a mark moved by up to this many frames counts as moved; further = one deleted and one added
MANY_STEPS = 3       # this many marks added or deleted, or ...
BIG_MOVE = 2         # ... a mark picked at random that was more than this many frames off: maybe track by hand

#### the window ##############################################################

class StepChecker(frameStepper.FrameStepper):
    ''' frameStepper, going through the list of checks instead of its own quality-control flags '''

    HINT = ('left / right = look around   m = move the mark here   k = right (or fixed): next   '
            'a = previous check   x = delete   d = down   u = up   i = insert a step   o = undo   q = save and close')
    LEG_LABEL = True
    UNDO = {'m': 'moving a mark', 'x': 'deleting a mark', 'd': 'adding a foot down', 'u': 'adding a foot up',
            'i': 'i (insert a step)', 'k': 'k (next check)', 'a': 'a (previous check)', 'c': 'c (skip to the next check)'}

    def __init__(self, *args, **kwargs):
        self.checks = []       # rows of the auto_checks sheet for this bout (dicts), in order
        self.current = None    # the check we are at
        self.finished = False  # went past the last check
        self.history = []      # what o can undo: [(key, how things were before that key)]
        super().__init__(*args, **kwargs)

    def setChecks(self, checks):
        self.checks = checks
        self.updateFlags()

    def todo(self):
        return [c for c in self.checks if not c['done']]

    def updateFlags(self):
        ''' the triangles: checks still to do (filled) and done (open) '''
        flag = lambda c: (c['leg'], c['time'], c['question'])
        self.flags = [flag(c) for c in self.checks if not c['done']]
        self.checked = [flag(c) for c in self.checks if c['done']]

    def countTime(self):
        ''' add the time since the last call to the current check '''
        now = time.time()
        if self.current is not None:
            self.current['seconds'] = round(self.current['seconds'] + now - self.since, 1)
        self.since = now

    def goToCheck(self, check):
        self.save()
        self.current = check
        self.finished = False
        self.leg = check['leg']
        self.playing = False
        self.inserting = 0
        self.goTo(self.frameOf(check['time']))
        self.message = self.checkText()

    def checkText(self):
        check = self.current
        return 'check {} of {}{}: {}   {}'.format(check['number'], len(self.checks), ' (done already)' if check['done'] else '',
                                                  check['leg'], check['question'])

    def nextFlag(self):
        ''' c: the next check still to do, after the current one '''
        todo = self.todo()
        if not todo:
            self.save()
            self.finished = True
            self.message = 'all checks in this bout are done: q to go on   (a = back to the last one)'
            return
        later = [c for c in todo if self.current and c['number'] > self.current['number']]
        self.countTime()
        self.goToCheck((later or todo)[0])

    def previousCheck(self):
        ''' a: back to the check before this one, or to the last one if all are done '''
        if self.current is None:
            return
        before = [c for c in self.checks if c['number'] < self.current['number']]
        check = self.current if self.finished else before[-1] if before else None
        if check is None:
            self.message = 'this is the first check in this bout'
            return
        self.countTime()
        check['done'] = ''
        self.updateFlags()
        self.goToCheck(check)

    def toggleChecked(self):
        ''' k: done with this check, go to the next one '''
        if self.current is None:
            return
        if self.inserting:
            self.message = 'finish inserting the step first (or i to cancel)'
            return
        if not self.alternates(self.current['leg']):
            self.message = 'downs and ups no longer alternate in ' + self.current['leg'] + ': fix that before going on'
            return
        self.countTime()
        self.current['done'] = 'yes'
        self.updateFlags()
        self.nextFlag()

    def clearIfFixed(self):
        ''' after a mark of the current check's leg was moved, added or deleted: clear its triangle '''
        if self.current is not None and self.leg == self.current['leg'] and not self.inserting and self.alternates():
            self.current['done'] = 'yes'
            self.updateFlags()

    def mark(self, kind):
        ''' d, u: add a mark (also for a missed step, after i) '''
        before = len(self.marks())
        super().mark(kind)
        if len(self.marks()) > before:
            self.clearIfFixed()
            if self.current is not None and self.current['done']:
                self.message = self.message.split('      j = ')[0] + '   (k = next check, from here)'

    def moveMark(self):
        ''' m: move the nearest mark of this leg to this frame (as the nearest, it cannot pass another mark) '''
        marks = self.marks()
        if not marks:
            self.message = 'no marks in ' + self.leg
            return
        old = min(marks, key=lambda m: abs(self.frameOf(m[0]) - self.position))
        shift = abs(self.position - self.frameOf(old[0]))
        word = 'down' if old[1] == 'd' else 'up'
        if shift == 0:
            self.message = 'the {} is on this frame already: k if that is right, or go to the right frame and press m'.format(word)
            return
        new = (frameStepper.stepTime(self.times[self.position]), old[1])
        marks[marks.index(old)] = new
        marks.sort()
        self.unsaved = True
        self.clearIfFixed()
        self.message = 'moved the {} {} by {} frame{}, from {:.3f} to {:.3f} s   (k = next check, from here)'.format(
            self.leg, word, shift, '' if shift == 1 else 's', old[0], new[0])

    def deleteMark(self):
        ''' x: only the mark on this frame (never one that is out of sight) '''
        if any(self.frameOf(m[0]) == self.position for m in self.marks()):
            super().deleteMark()
            self.clearIfFixed()
        else:
            self.message = 'no mark on this frame'

    def snapshot(self):
        ''' the marks, the checks done and where we are, to go back to with o '''
        work = dict(feet={leg: list(marks) for leg, marks in self.feet.items() if marks}, done=[c['done'] for c in self.checks],
                    current=self.current, finished=self.finished, inserting=self.inserting)
        return work, dict(leg=self.leg, position=self.position, added=list(self.added))

    def undo(self):
        ''' o: take back the last key that changed a mark or a check, or went to another check '''
        if not self.history:
            self.message = 'nothing to undo in this bout'
            return
        self.countTime()   # the time spent stays with the check it was spent on
        key, (work, place) = self.history.pop()
        for name in ['current', 'finished', 'inserting']:
            setattr(self, name, work[name])
        for name in ['leg', 'position', 'added']:
            setattr(self, name, place[name])
        self.feet = work['feet']
        for check, done in zip(self.checks, work['done']):
            check['done'] = done
        self.playing = False
        self.unsaved = True   # the marks may have been saved since
        self.updateFlags()
        self.message = 'undone: ' + self.UNDO[key] + ('   ' + self.checkText() if self.current is not None else '')

    def draw(self):
        if self.current is None and self.checks:   # just opened: go to the first check
            self.since = time.time()
            self.nextFlag()
        super().draw()

    def onKey(self, key):
        if key == ord('o'):
            self.undo()
            return False
        before = self.snapshot()
        done = self.checkerKey(key)
        if 0 < key < 256 and chr(key) in self.UNDO and self.snapshot()[0] != before[0]:   # it did something
            self.history.append((chr(key), before))
        return done

    def checkerKey(self, key):
        if key == ord('m'):
            self.playing = False
            self.moveMark()
            return False
        if key == ord('a'):
            self.previousCheck()
            return False
        return super().onKey(key)

#### bouts waiting for a check ###############################################

def waitingBouts(movie_file):
    '''
    the automatically tracked bouts of this clip that are not approved and have no marks by hand:
    [{'clip', 'sheet', 'start', 'end', 'left': checks still to do}]
    '''
    info = cruiseSummaries.readClip(movie_file)
    if not info or not info['auto']:
        return []
    excel_file = gaitFunctions.checkForExcel(movie_file)[1]
    checks = autoStepper.loadChecks(excel_file)
    bouts = []
    for sheet in cruiseSummaries.autoWaiting(info):
        start, end = boutTimes(excel_file, sheet)
        left = int(((checks['bout'] == sheet) & (checks['done'] == '')).sum())
        bouts.append(dict(clip=movie_file, sheet=sheet, start=start, end=end, left=left))
    return sorted(bouts, key=lambda b: b['start'])

def boutTimes(excel_file, sheet):
    ''' start and end (s) of an automatically tracked bout, from the sheet auto_bouts '''
    bouts = gaitFunctions.readExcel(excel_file, sheet_name=autoStepper.BOUTS_SHEET)
    row = bouts[bouts['bout'] == sheet].iloc[-1]
    return float(row['start']), float(row['end'])

def trackedBy(excel_file, sheet):
    ''' the version of the tracker that made the marks of this bout, from the sheet auto_bouts '''
    bouts = gaitFunctions.readExcel(excel_file, sheet_name=autoStepper.BOUTS_SHEET)
    return str(bouts[bouts['bout'] == sheet].iloc[-1]['tracked by'])

def checkBout(bout):
    ''' open the window on one bout and save what was done. Returns the number of checks left '''
    movie_file, sheet = bout['clip'], bout['sheet']
    excel_file = gaitFunctions.checkForExcel(movie_file)[1]
    all_checks = autoStepper.loadChecks(excel_file)
    names = gaitFunctions.excelFile(excel_file).sheet_names
    if checkedSheet(sheet) not in names:   # corrections go in a copy
        autoStepper.writeSheets(excel_file, {checkedSheet(sheet): gaitFunctions.readExcel(excel_file, sheet_name=autoSheet(sheet))})
    stepper = frameStepper.openBout(movie_file, (bout['start'], bout['end']), checkedSheet(sheet), StepChecker)
    checks = all_checks[all_checks['bout'] == sheet].sort_values('number').to_dict('records')
    for c in checks:
        c['seconds'] = 0. if pd.isna(c['seconds']) else float(c['seconds'])
    stepper.setChecks(checks)
    stepper.run()
    stepper.countTime()
    others = all_checks[all_checks['bout'] != sheet]
    mine = pd.DataFrame(checks, columns=autoStepper.CHECK_COLUMNS)
    all_checks = pd.concat([others, mine], ignore_index=True) if len(others) else mine
    autoStepper.writeSheets(excel_file, {autoStepper.CHECKS_SHEET: all_checks})
    return len(stepper.todo())

#### what the check changed, and approving ###################################

def corrections(excel_file, sheet, checked=None):
    '''
    compare the tracker's marks with the checked ones: {'marks', 'checks', 'minutes', 'moved', 'added',
    'deleted', 'random_off': largest move of a mark that was picked at random, in frames,
    'random': [{'leg', 'mark', 'time', 'frames moved'}] for each of those: + = moved later, blank = deleted}
    checked: the sheet with the checked marks (default: the one waiting for approval)
    '''
    before = frameStepper.loadFootData(excel_file, autoSheet(sheet))
    after = frameStepper.loadFootData(excel_file, checked or checkedSheet(sheet))
    times = gaitFunctions.readExcel(excel_file, sheet_name='pathtracking')['times'].values.astype(float)
    frame_time = pd.Series(times).diff().median()
    checks = autoStepper.loadChecks(excel_file)
    checks = checks[checks['bout'] == sheet]
    random = [(c['leg'], c['time']) for _, c in checks.iterrows() if c['why'] == 'random']
    out = dict(marks=sum(len(m) for m in after.values()), checks=len(checks), minutes=checks['seconds'].fillna(0).sum() / 60,
               moved=0, added=0, deleted=0, random_off=0, random=[])
    for leg in sorted(set(before) | set(after)):
        old, new = before.get(leg, []), after.get(leg, [])
        pairs = sorted((abs(a[0] - b[0]), i, j) for i, a in enumerate(old) for j, b in enumerate(new)
                       if a[1] == b[1] and abs(a[0] - b[0]) < (SAME_MARK + 0.5) * frame_time)
        partner, taken = {}, set()
        for _, i, j in pairs:
            if i not in partner and j not in taken:
                partner[i] = j
                taken.add(j)
        for i, (t, kind) in enumerate(old):
            shift = abs(new[partner[i]][0] - t) / frame_time if i in partner else SAME_MARK
            out['moved'] += i in partner and shift > 0.5
            if any(leg == r_leg and abs(t - r_t) < 0.5 * frame_time for r_leg, r_t in random):
                out['random_off'] = max(out['random_off'], int(round(shift)))
                out['random'].append({'leg': leg, 'mark': 'down' if kind == 'd' else 'up', 'time': t, 'frames moved':
                                      int(round((new[partner[i]][0] - t) / frame_time)) if i in partner else None})
        out['deleted'] += len(old) - len(partner)
        out['added'] += len(new) - len(taken)
    return out

def randomRows(excel_file, sheet, result, checked=None, date=None):
    ''' rows for the sheet random_marks: what happened to the marks of this bout that were picked at random '''
    date = date or datetime.date.today().isoformat()
    return [dict(r, bout=sheet, result=result, date=date) for r in corrections(excel_file, sheet, checked)['random']]

def withRandomRows(excel_file, sheets, rows):
    ''' the sheet random_marks with these rows, instead of earlier ones of the same bouts (sheets) '''
    saved = frameStepper.loadSheet(excel_file, cruiseSummaries.RANDOM_SHEET)
    kept = saved[~saved['bout'].isin(sheets)].to_dict('records') if saved is not None else []
    return pd.DataFrame(kept + rows, columns=RANDOM_COLUMNS)

def approve(bouts):
    ''' the checked marks become normal steptracking sheets, except where there are marks made by hand '''
    today = datetime.date.today().isoformat()
    approved = 0
    for clip in sorted(set(b['clip'] for b in bouts)):
        excel_file = gaitFunctions.checkForExcel(clip)[1]
        tables, remove, rows, random = {}, [], [], []
        for bout in [b for b in bouts if b['clip'] == clip]:
            sheet = bout['sheet']
            by_hand = autoStepper.handMarks(excel_file, bout['start'], bout['end'], sheet)
            if by_hand:
                print('... ' + clip + ' ' + sheet + ': already has marks (' + by_hand + '), left alone')
                continue
            changed = corrections(excel_file, sheet)
            tables[sheet] = gaitFunctions.readExcel(excel_file, sheet_name=checkedSheet(sheet))
            remove.append(checkedSheet(sheet))
            random += randomRows(excel_file, sheet, 'approved')
            rows.append(dict(zip(SOURCE_COLUMNS, [sheet, trackedBy(excel_file, sheet) + ', checked', changed['marks'], changed['checks'], changed['moved'],
                                                  changed['added'], changed['deleted'], round(changed['minutes'], 1), today])))
        if not tables:
            continue
        source = frameStepper.loadSheet(excel_file, SOURCE_SHEET)
        new = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
        if source is not None:
            source = source[~source['bout'].isin(new['bout'])]
            new = pd.concat([source, new], ignore_index=True) if len(source) else new
        tables[cruiseSummaries.RANDOM_SHEET] = withRandomRows(excel_file, new['bout'][-len(rows):], random)
        autoStepper.writeSheets(excel_file, dict(tables, **{SOURCE_SHEET: new}), remove)
        approved += len(rows)
    return approved

def discard(bouts):
    ''' throw the automatic marks of these bouts away, so they are back to do (by hand) '''
    for clip in sorted(set(b['clip'] for b in bouts)):
        excel_file = gaitFunctions.checkForExcel(clip)[1]
        sheets = [b['sheet'] for b in bouts if b['clip'] == clip]
        checks = autoStepper.loadChecks(excel_file)
        tracked = gaitFunctions.readExcel(excel_file, sheet_name=autoStepper.BOUTS_SHEET)
        random = withRandomRows(excel_file, sheets, [r for s in sheets for r in randomRows(excel_file, s, 'tracked by hand instead')])
        autoStepper.writeSheets(excel_file, {cruiseSummaries.RANDOM_SHEET: random,
                                             autoStepper.CHECKS_SHEET: checks[~checks['bout'].isin(sheets)],
                                             autoStepper.BOUTS_SHEET: tracked[~tracked['bout'].isin(sheets)]},
                                [name(s) for s in sheets for name in [autoSheet, checkedSheet]])

#### the tally of the marks picked at random #################################

_random_cache = {}

def clipRandomMarks(movie_file):
    ''' (species, rows of random_marks) of the checked bouts in this clip; read again only if its excel file changed '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    mtime = os.stat(excel_file).st_mtime_ns
    if _random_cache.get(movie_file, (None,))[0] != mtime:
        saved = frameStepper.loadSheet(excel_file, cruiseSummaries.RANDOM_SHEET)
        rows = saved.to_dict('records') if saved is not None else []
        source = frameStepper.loadSheet(excel_file, SOURCE_SHEET)
        if source is not None:   # bouts approved before random_marks was saved (Dec 22 2026): from the marks themselves
            sheets = gaitFunctions.excelFile(excel_file).sheet_names
            for bout, date in zip(source['bout'], source['approved']):
                if bout not in [r['bout'] for r in rows] and bout in sheets and autoSheet(bout) in sheets:
                    rows += randomRows(excel_file, bout, 'approved', bout, date)
        _random_cache[movie_file] = (mtime, (str(gaitFunctions.getSpecies(excel_file)), rows))
    return _random_cache[movie_file][1]

def randomTally(movie_files):
    ''' {species: table of the marks picked at random in these clips, with a column 'individual'} '''
    tally = {}
    for f in movie_files:
        info = cruiseSummaries.readClip(f)
        if info and info['checked']:
            species, rows = clipRandomMarks(f)
            tally.setdefault(species, []).extend(dict(r, individual=info['individual']) for r in rows)
    return {species: pd.DataFrame(rows) for species, rows in sorted(tally.items()) if rows}

def shiftText(shifts):
    ''' average shift in words: + = the marks were moved later '''
    average = np.mean(shifts)
    return '{:.1f} frames {}'.format(abs(average), 'later' if average > 0 else 'earlier') if abs(average) >= 0.05 else 'no shift'

def steadyShift(shifts, individuals):
    ''' 'earlier' or 'later' if the moves go mostly one way (sign test, p < 0.05, in 3 or more animals), or None '''
    from scipy.stats import binomtest
    earlier, later = int(np.sum(shifts < 0)), int(np.sum(shifts > 0))
    if len(set(individuals[shifts != 0])) < 3 or binomtest(later, earlier + later).pvalue >= 0.05:
        return None
    return 'later' if later > earlier else 'earlier'

def printTally(movie_files):
    ''' how the marks picked at random did, for each taxon: they stand for all the marks that were not checked '''
    for species, marks in randomTally(movie_files).items():
        n = len(marks)
        kept = marks[marks['frames moved'].notna()]
        shifts = kept['frames moved'].values.astype(float)
        size = np.abs(shifts)
        part = lambda k: '{} ({:.0f}%)'.format(k, 100 * k / n)
        print('\nMarks picked at random so far, ' + species + ': {} mark{} in {} animal{}'.format(
            n, '' if n == 1 else 's', marks['individual'].nunique(), '' if marks['individual'].nunique() == 1 else 's'))
        print('  right frame ' + part(int((size == 0).sum())) + ',  within 1 frame ' + part(int((size <= 1).sum())) +
              ',  within 2 ' + part(int((size <= 2).sum())))
        print('  moved {}: {} earlier, {} later{}'.format(int((size > 0).sum()), int((shifts < 0).sum()), int((shifts > 0).sum()),
              ';  deleted {}'.format(n - len(kept)) if n > len(kept) else ''))
        averages = [(word, shifts[kept['mark'].values == word]) for word in ['down', 'up']]
        print('  average move: ' + ',  '.join('foot {} {} ({} mark{})'.format(word, shiftText(s), len(s), '' if len(s) == 1 else 's')
                                             for word, s in averages if len(s)))
        for word, s in averages:
            way = steadyShift(s, kept['individual'].values[kept['mark'].values == word])
            if way:
                print('  !!! foot {} marks are mostly moved {}: the tracker may need correcting'.format(word, way))

def main(bouts):
    ''' check these bouts (from waitingBouts) one after the other, then ask whether to use the marks '''
    if not bouts:
        print('No automatically tracked bouts waiting for a check')
        return
    print('\n{} bout{}, {} checks'.format(len(bouts), '' if len(bouts) == 1 else 's', sum(b['left'] for b in bouts)))
    for i, bout in enumerate(bouts):
        if bout['left'] == 0:
            continue
        print('\nbout {} of {}: {}  {:.1f}-{:.1f} s'.format(i + 1, len(bouts), bout['clip'], bout['start'], bout['end']))
        left = checkBout(bout)
        bout['left'] = left
        if left:
            print('{} check{} left here. Run this again to carry on.'.format(left, '' if left == 1 else 's'))
            return

    print('\nAll checks are done. What they changed:\n')
    width = max(len(b['clip']) for b in bouts)
    total = dict(marks=0, checks=0, minutes=0, moved=0, added=0, deleted=0, random_off=0)
    for bout in bouts:
        c = corrections(gaitFunctions.checkForExcel(bout['clip'])[1], bout['sheet'])
        print('  {}  {:>13}   {:3d} marks, {:2d} checks: {} moved, {} added, {} deleted'.format(
            bout['clip'].ljust(width), '{:.1f}-{:.1f} s'.format(bout['start'], bout['end']), c['marks'], c['checks'], c['moved'], c['added'], c['deleted']))
        for key in total:   # (not 'random')
            total[key] = max(total[key], c[key]) if key == 'random_off' else total[key] + c[key]
    print('\n  in all: {marks} marks, {checks} checks in {minutes:.1f} min: {moved} moved, {added} added, {deleted} deleted'.format(**total))
    if total['added'] + total['deleted'] >= MANY_STEPS:
        print('  !!! {} marks were missing or extra: there may be more that were not on the list. '
              'Consider tracking these bouts by hand (h)'.format(total['added'] + total['deleted']))
    if total['random_off'] > BIG_MOVE:
        print('  !!! a mark picked at random was {} or more frames off: others may be too. '
              'Consider tracking these bouts by hand (h)'.format(total['random_off']))
    answer = input('\nUse these marks?  y = yes,  Enter = not now,  h = no, track by hand instead: ').strip().lower()
    if answer.startswith('y'):
        n = approve(bouts)
        print('... approved {} bout{}. Next: 10 in trackBatch (analyzeSteps)'.format(n, '' if n == 1 else 's'))
    elif answer.startswith('h'):
        discard(bouts)
        print('... the automatic marks are gone. These bouts are back on the list for frameStepper (9)')
    else:
        print('... they keep waiting')

if __name__ == '__main__':
    if sys.argv[1:] == ['tally']:
        printTally(cruiseSummaries.findClips())
        sys.exit()
    main(waitingBouts(sys.argv[1] if len(sys.argv) > 1 else gaitFunctions.selectFile(['mp4', 'mov'])))
