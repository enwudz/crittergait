#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measure the rear (4th pair) legs: their length, how far apart they are inserted, and the
angle between them, from one to three still frames of each clip with step tracking.

How many frames: 3 when the animal (the clip name up to the first _, e.g. 20260627-s04-t04)
has fewer than 3 other clips with leg measures in this folder, else 1. A single frame is
noisy, so animals with few clips get more frames. If the clip has fewer frames with both
rear legs in stance, it stops when they run out.

usage:
    python legMeasure.py                 every clip here with step tracking and no leg measures yet
    python legMeasure.py clip.mp4        one clip (measure it again if it was done before)
    python legMeasure.py more            add frames to measured clips of animals with fewer than 3
                                         measured clips, until each such clip has 3 frames
                                         (the frames already there are kept)
    python legMeasure.py redo 2024       measure again, from scratch, every measured clip whose name starts
                                         with 2024 (any start works: a date, an animal ...), 3 frames each
                                         (redo 2024 2 = 2 frames). The old sheet is kept as
                                         leg_measures/<clip>_leg_measures_before_redo_<date>.csv and the old
                                         pictures are renamed ..._before_redo_<date>.png. Clips already redone
                                         are skipped, so you can quit (q) and pick up where you left off.
    python legMeasure.py flagged         measure again, from scratch, the clips that combineClips flags
                                         ("check ..." lines), 3 frames each (flagged 2 = 2 frames). Run it
                                         in the folder where you ran combineClips. The old sheet and pictures
                                         are kept as ..._before_flagfix_<date>. Clips already redone this way
                                         are skipped (and listed if still flagged), so you can quit (q) and
                                         pick up where you left off. Animals flagged against the other
                                         animals are listed too; flagged all also redoes all their clips.
    python legMeasure.py summary         collect the measures of all clips here -> leg_measures.csv

The frame: the animal is shown rotated head-up and zoomed in on its rear end. It starts
on the frame where both rear legs are most firmly in stance (from the step tracking:
both down, as far as possible from a lift-off or touch-down), when they are usually
stretched out and easy to see. n / p go to the next / previous such frame; arrow keys
move one frame.

In this order (the banner says which is next):
    1  left rear leg (L4): click where it joins the body (base) and drag to the tip of
       the leg (where the claws start, not the ends of the claws), then let go
    2  right rear leg (R4): the same
    3  click the rear end of the body, on the midline

keys:
    r  redo the last leg (or point)   m  this leg / point cannot be seen: skip it
    n / p   next / previous frame with both rear legs in stance
    right / left arrow   next / previous frame       z  zoom
    Return or space   keep this frame and go to the next one (or save, after the last frame)
    f  finish now: save the frames kept so far, go to the next clip
    k  skip this clip (nothing saved)      q / Esc  quit (frames kept so far are saved)

Saved in the clip's excel file, sheet leg_measures. Columns: measure; value = the median
over the frames (for the clicked points, frame and time: the first frame); frame 1, frame 2 ...
= each frame's own values. Older clips have only measure and value (one frame). Rows:
  frames measured
  the clicked points (movie pixels) and
  leg 4 length, left / right / mean (pixels, um, body lengths)
  base separation: distance between the two leg bases
  tip separation: distance between the two leg tips
  angle between legs (degrees, base -> tip of each leg)
  splay, left / right: angle of each leg from straight back (perpendicular to the line
      between the leg bases), degrees, outward positive
  base to rear end: how far in front of the rear end of the body the legs are inserted
      (from the midpoint of the two bases, along the body axis)
A picture of each frame with the clicks is saved in leg_measures/ for checking
(clip_legs.png, then clip_legs_f2.png ...).
Body length = the manual length if there is one, else the tracked length.
"""

import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

import gaitFunctions
from frameStepper import loadSheet, loadFootData, viewGeometry, rotationMatrix, OUTSIDE
from windowTools import windowSpace, placeWindow, uiScale, wrapText

POINTS = [('L4 base', 'LEFT rear leg (L4): drag from where it joins the body to its tip (not the claws)'),
          ('L4 tip', ''),
          ('R4 base', 'RIGHT rear leg (R4): drag from where it joins the body to its tip (not the claws)'),
          ('R4 tip', ''),
          ('rear end', 'click the REAR END of the body, on the midline')]
STEPS = [('L4 base', 'L4 tip'), ('R4 base', 'R4 tip'), ('rear end',)]  # what one drag / click sets
COLORS = [(0, 140, 255), (0, 140, 255), (200, 90, 0), (200, 90, 0), (40, 150, 40)]  # blue, green, red
ZOOMS = [0.5, 0.35, 0.25, 0.8]  # height of the view, in body lengths (z cycles through them)
SEPARATION = 0.5             # seconds between the frames n / p offer
REAR_SHIFT = 0.42             # view centre: this many body lengths behind the tracked centre
SHEET = 'leg_measures'
FEW_CLIPS = 3                 # an animal with fewer measured clips than this ...
FRAMES_FEW_CLIPS = 3          # ... gets this many frames per clip
FRAMES_OTHERWISE = 1
FOLDER = 'leg_measures'
FONT = cv2.FONT_HERSHEY_SIMPLEX
DARK = (40, 40, 40)
ARROWS = {'left': [63234, 65361, 2424832], 'right': [63235, 65363, 2555904]}

#### the frame to measure ######################################################

def stepSheets(excel_file):
    try:
        return sorted(s for s in gaitFunctions.excelFile(excel_file).sheet_names if s.startswith('steptracking'))
    except Exception:
        return []

def stanceFrames(excel_file, times, legs=('L4', 'R4')):
    '''
    frames (indices into times) in which both legs are down, best first: ranked by the
    time to the nearest touch-down or lift-off of either leg (the middle of a stance)
    '''
    score = np.full(len(times), -np.inf)
    for sheet in stepSheets(excel_file):
        feet = loadFootData(excel_file, sheet)
        if not all(feet.get(leg) for leg in legs):
            continue
        margin = np.full(len(times), np.inf)
        for leg in legs:
            marks = feet[leg]
            leg_margin = np.full(len(times), -np.inf)
            for (t1, k1), (t2, k2) in zip(marks[:-1], marks[1:]):
                if k1 == 'd' and k2 == 'u':
                    inside = (times > t1) & (times < t2)
                    leg_margin[inside] = np.minimum(times[inside] - t1, t2 - times[inside])
            margin = np.minimum(margin, leg_margin)
        score = np.maximum(score, margin)
    order = [int(k) for k in np.argsort(-score) if np.isfinite(score[k]) and score[k] > 0]
    chosen = []  # one frame per stance: the best, then others at least SEPARATION s away
    for k in order:
        if all(abs(times[k] - times[c]) >= SEPARATION for c in chosen):
            chosen.append(k)
    return chosen

def readFrame(movie_file, k):
    vid = cv2.VideoCapture(movie_file)
    vid.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, frame = vid.read()
    vid.release()
    return frame if ok else None

#### measures ##################################################################

def angleBetween(u, v):
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))) or np.linalg.norm(u) == 0 or np.linalg.norm(v) == 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))

def measures(points, bearing, body_length, scale):
    '''
    points: {name: (x, y) in movie pixels, or nan}; bearing: body bearing (degrees, 0 = up);
    body_length: pixels; scale: pixels per mm (or nan)
    '''
    p = {name: np.array(points.get(name, (np.nan, np.nan)), dtype=float) for name, _ in POINTS}
    th = np.deg2rad(bearing)
    ahead = np.array([np.sin(th), -np.cos(th)])  # image coordinates (y down)
    back = -ahead
    um = 1000 / scale if scale and np.isfinite(scale) and scale > 0 else np.nan
    out = {}

    def add(name, pixels):
        out[name + ' (pixels)'] = pixels
        out[name + ' (um)'] = pixels * um
        out[name + ' (body lengths)'] = pixels / body_length if body_length > 0 else np.nan

    left = np.linalg.norm(p['L4 tip'] - p['L4 base'])
    right = np.linalg.norm(p['R4 tip'] - p['R4 base'])
    add('L4 length', left)
    add('R4 length', right)
    add('leg 4 length, mean', np.nanmean([left, right]) if np.isfinite([left, right]).any() else np.nan)
    add('base separation', np.linalg.norm(p['R4 base'] - p['L4 base']))
    add('tip separation', np.linalg.norm(p['R4 tip'] - p['L4 tip']))
    out['angle between legs (degrees)'] = angleBetween(p['L4 tip'] - p['L4 base'], p['R4 tip'] - p['R4 base'])
    # splay: angle of each leg from straight back, outward (away from the other leg) positive.
    # 'Straight back' is perpendicular to the line between the two leg bases (the tracked heading
    # can be several degrees off the body axis); the tracked heading only says which way is back.
    middle = (p['L4 base'] + p['R4 base']) / 2
    across = p['R4 base'] - p['L4 base']
    if np.all(np.isfinite(across)) and np.linalg.norm(across) > 0:
        axis = np.array([across[1], -across[0]]) / np.linalg.norm(across)
        axis = axis if np.dot(axis, back) >= 0 else -axis
    else:
        axis = back
    for leg in ['L4', 'R4']:
        v = p[leg + ' tip'] - p[leg + ' base']
        a = angleBetween(v, axis)
        outward = p[leg + ' base'] - middle
        if not np.all(np.isfinite(outward)) or np.linalg.norm(outward) == 0:  # one base missing
            outward = np.array([-axis[1], axis[0]]) * (1 if leg == 'R4' else -1)
        out[leg + ' splay (degrees)'] = a * (1 if np.dot(v, outward) >= 0 else -1) if np.isfinite(a) else np.nan
    add('base to rear end', float(np.dot(middle - p['rear end'], ahead)))
    return out

#### the window ################################################################

class LegMeasurer:

    def __init__(self, movie_file, excel_file, candidates, pathtracking, path_stats, wanted=1, previous=()):
        self.movie_file = movie_file
        self.wanted = max(1, int(wanted))  # frames to measure in this clip
        self.kept = []          # frames done: (frame index, {name: (x, y)}, picture with the clicks)
        self.excel_file = excel_file
        self.candidates = candidates
        self.times = pathtracking['times'].values.astype(float)
        last = len(self.times) - 1
        self.centers, self.angles, self.body_length = viewGeometry(pathtracking, path_stats, 0, last)
        self.previous = [int(k) for k in previous]  # frames measured before (more): not offered again
        self.position = candidates[0] if candidates else 0
        self.candidate_index = 0
        if self.previous and candidates:
            fresh = [i for i, k in enumerate(candidates) if self.isFresh(k, [])]
            self.candidate_index = fresh[0] if fresh else 0
            self.position = candidates[self.candidate_index]
        self.zoom_index = 0
        self.clicks = {}        # name -> (x, y) in movie pixels, or (nan, nan) if it cannot be seen
        self.window = 'legMeasure: ' + os.path.basename(movie_file)
        space_width, space_height = windowSpace()
        self.ui = uiScale()
        self.width = max(700, int(min(space_width, space_height * 1.2)))
        self.banner_height = 150
        self.picture_height = max(400, space_height - self.banner_height)
        self.dragging = None    # [start, end] of a drag in view pixels
        self.frame = None
        self.frame_k = None
        self.matrix = None

    def nextPoint(self):
        for name, text in POINTS:
            if name not in self.clicks:
                return name, text
        return None, None

    def stepNumber(self):
        return sum(all(n in self.clicks for n in step) for step in STEPS) + 1

    def redo(self):
        ''' r: take back the last leg (base and tip) or point '''
        for step in reversed(STEPS):
            if any(n in self.clicks for n in step):
                for n in step:
                    self.clicks.pop(n, None)
                return

    def skipPoint(self):
        ''' m: the next leg (base and tip) or point cannot be seen '''
        for step in STEPS:
            if not all(n in self.clicks for n in step):
                for n in step:
                    self.clicks[n] = (np.nan, np.nan)
                return

    def view(self):
        if self.frame_k != self.position:
            self.frame = readFrame(self.movie_file, self.position)
            self.frame_k = self.position
            self.clicks = {}  # points belong to one frame
        width, height = int(self.width * self.ui), int(self.picture_height * self.ui)
        center = np.array(self.centers[self.position], dtype=float)
        angle = float(self.angles[self.position])
        th = np.deg2rad(angle)
        center = center - REAR_SHIFT * self.body_length * np.array([np.sin(th), -np.cos(th)])
        self.matrix = rotationMatrix(center, angle, ZOOMS[self.zoom_index], self.body_length, width, height)
        picture = cv2.warpAffine(self.frame, self.matrix, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE)
        self.drawPoints(picture, self.matrix, max(1, int(round(self.ui))))
        return picture

    def drawPoints(self, picture, matrix, k=1):
        shown = {}
        for i, (name, _) in enumerate(POINTS):
            if name in self.clicks and np.all(np.isfinite(self.clicks[name])):
                x, y = matrix @ np.array([*self.clicks[name], 1.0])
                shown[name] = (int(x), int(y))
                cv2.circle(picture, shown[name], 5 * k, COLORS[i], -1, cv2.LINE_AA)
        for leg, i in [('L4', 0), ('R4', 2)]:
            if leg + ' base' in shown and leg + ' tip' in shown:
                cv2.line(picture, shown[leg + ' base'], shown[leg + ' tip'], COLORS[i], 2 * k, cv2.LINE_AA)
        if self.dragging is not None:  # the leg being drawn
            name = self.nextPoint()[0]
            color = COLORS[[n for n, _ in POINTS].index(name)] if name else DARK
            start, end = [tuple(int(v) for v in p) for p in self.dragging]
            cv2.circle(picture, start, 5 * k, color, -1, cv2.LINE_AA)
            cv2.line(picture, start, end, color, 2 * k, cv2.LINE_AA)
            cv2.circle(picture, end, 5 * k, color, -1, cv2.LINE_AA)

    def toMovie(self, x, y):
        inverse = cv2.invertAffineTransform(self.matrix)
        return tuple(float(v) for v in inverse @ np.array([x, y, 1.0]))

    def draw(self):
        picture = self.view()
        w = picture.shape[1]
        k = self.ui
        banner = np.full((int(self.banner_height * k), w, 3), 255, np.uint8)
        name, text = self.nextPoint()
        last = len(self.kept) + 1 >= self.wanted or self.nextCandidate() is None
        title = ('{}: {}'.format(self.stepNumber(), text) if name else
                 'all done: Return / space = {}   (r = redo the last one)'.format(
                     'save and next clip' if last else 'keep this frame, go to the next one'))
        if self.wanted > 1 or self.previous:
            title = 'frame {} of {}{}   '.format(len(self.kept) + 1, self.wanted,
                                             ' more' if self.previous else '') + title
        color = COLORS[[n for n, _ in POINTS].index(name)] if name else DARK
        cv2.putText(banner, title, (int(14 * k), int(44 * k)), FONT, 0.9 * k, color,
                    max(1, int(2 * k)), cv2.LINE_AA)
        info = 'frame {}  {:.2f} s   ({} of {} frames with both rear legs in stance)'.format(
            self.position + 1, self.times[self.position], self.candidate_index + 1, len(self.candidates))
        keys = 'r redo   m cannot see it   n / p other frame   arrows 1 frame   z zoom   ' + \
            ('f finish now   ' if self.kept else '') + 'k skip clip   q quit'
        for i, line in enumerate([info, keys]):
            cv2.putText(banner, line, (int(14 * k), int((90 + 34 * i) * k)), FONT, 0.7 * k, DARK, max(1, int(2 * k)),
                        cv2.LINE_AA)
        cv2.imshow(self.window, np.vstack([banner, picture]))

    def onMouse(self, event, x, y, flags, param):
        y = y - int(self.banner_height * self.ui)
        name, _ = self.nextPoint()
        if name is None:
            return
        if name == 'rear end':  # a click
            if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
                self.clicks[name] = self.toMovie(x, y)
            return
        # a leg: drag from its base to its tip
        leg = name.split()[0]
        if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
            self.dragging = [(x, y), (x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            self.dragging[1] = (x, max(y, 0))
        elif event == cv2.EVENT_LBUTTONUP and self.dragging is not None:
            (x0, y0), (x1, y1) = self.dragging[0], (x, max(y, 0))
            self.dragging = None
            if np.hypot(x1 - x0, y1 - y0) >= 4:  # a click without a drag does nothing
                self.clicks[leg + ' base'] = self.toMovie(x0, y0)
                self.clicks[leg + ' tip'] = self.toMovie(x1, y1)

    def goTo(self, k):
        self.position = int(np.clip(k, 0, len(self.times) - 1))

    def nextCandidate(self):
        ''' index (into candidates) of the next stance frame not measured yet, or None '''
        for step in range(1, len(self.candidates) + 1):
            i = (self.candidate_index + step) % len(self.candidates)
            if self.isFresh(self.candidates[i], [self.position]):
                return i
        return None

    def isFresh(self, k, also):
        ''' frame k is at least SEPARATION s from the frames measured already '''
        used = [j for j, _, _ in self.kept] + self.previous + list(also)
        return all(0 <= j < len(self.times) and abs(self.times[k] - self.times[j]) >= SEPARATION
                   for j in used if 0 <= j < len(self.times))

    def keep(self):
        ''' keep the clicks of this frame '''
        self.kept.append((self.position, dict(self.clicks), self.view()))

    def run(self):
        ''' returns 'save', 'skip' or 'quit'; the frames done are in self.kept '''
        cv2.namedWindow(self.window)
        placeWindow(self.window)
        cv2.setMouseCallback(self.window, self.onMouse)
        while True:
            self.draw()
            key = cv2.waitKeyEx(30)
            if key == -1:
                continue
            char = chr(key) if 0 < key < 256 else ''
            if char in ['\r', '\n', ' '] and self.nextPoint()[0] is None:
                self.dragging = None
                self.keep()
                following = self.nextCandidate() if self.candidates else None
                if len(self.kept) >= self.wanted or following is None:
                    result = 'save'
                    break
                self.candidate_index = following
                self.goTo(self.candidates[following])
            elif char == 'f' and (self.kept or self.nextPoint()[0] is None):
                if self.nextPoint()[0] is None:  # this frame is done too
                    self.keep()
                result = 'save'
                break
            if char in ['r', 'x']:
                self.dragging = None
                self.redo()
            elif char == 'm' and self.nextPoint()[0]:
                self.skipPoint()
            elif char in ['n', 'p'] and self.candidates:
                self.dragging = None
                self.candidate_index = (self.candidate_index + (1 if char == 'n' else -1)) % len(self.candidates)
                self.goTo(self.candidates[self.candidate_index])
            elif key in ARROWS['right']:
                self.goTo(self.position + 1)
            elif key in ARROWS['left']:
                self.goTo(self.position - 1)
            elif char == 'z':
                self.zoom_index = (self.zoom_index + 1) % len(ZOOMS)
            elif char == 'k':
                result = 'skip'
                break
            elif char == 'q' or key == 27:
                result = 'quit'
                break
        cv2.destroyWindow(self.window)
        cv2.waitKey(1)
        return result

#### saving ####################################################################

def bodyLength(path_stats, pathtracking):
    for key in ['manual length (pixels)', 'body length (pixels)']:
        try:
            value = float(path_stats.get(key, 0) or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value, key.split(' (')[0]
    return float(np.nanmedian(pathtracking['lengths'].values)), 'tracked length'

def frameRows(k, clicks, stepper, body_length, source, scale):
    ''' [(measure, value)] for one frame '''
    bearing = float(stepper.angles[k])
    rows = [('frame', k), ('time (s)', round(float(stepper.times[k]), 3)),
            ('body length (pixels)', body_length), ('body length from', source),
            ('scale (pixels per mm)', scale), ('body bearing (degrees)', bearing)]
    for name, _ in POINTS:
        x, y = clicks.get(name, (np.nan, np.nan))
        rows += [(name + ' x', x), (name + ' y', y)]
    return rows + list(measures(clicks, bearing, body_length, scale).items())

def isMeasure(name):
    ''' a measure (its value column is the median over the frames), not a point or the frame '''
    return name.endswith(')') and not name.startswith(('frame', 'time', 'body length', 'scale', 'body bearing'))

def existingFrames(excel_file):
    ''' [[(measure, value)] for each frame] already in the clip's leg_measures sheet '''
    try:
        df = gaitFunctions.readExcel(excel_file, sheet_name=SHEET)
    except Exception:
        return []
    df = df[df['measure'] != 'frames measured']
    columns = [c for c in df.columns if str(c).startswith('frame ')] or ['value']
    return [list(zip(df['measure'], df[c])) for c in columns]

def save(movie_file, excel_file, stepper, path_stats, pathtracking, add=False):
    '''
    the frames in stepper.kept -> sheet leg_measures (see the top of this file); add: keep the
    frames already there (their old sheet is first copied to leg_measures/..._before_add_<date>.csv)
    '''
    body_length, source = bodyLength(path_stats, pathtracking)
    try:
        scale = float(path_stats.get('scale', np.nan))
    except (TypeError, ValueError):
        scale = np.nan
    frames = [frameRows(k, clicks, stepper, body_length, source, scale) for k, clicks, _ in stepper.kept]
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    os.makedirs(FOLDER, exist_ok=True)
    before = existingFrames(excel_file) if add else []
    if before:
        gaitFunctions.readExcel(excel_file, sheet_name=SHEET).to_csv(os.path.join(
            FOLDER, '{}_leg_measures_before_add_{}.csv'.format(stem, pd.Timestamp.now().strftime('%Y%m%d_%H%M'))),
            index=False)
        names = [name for name, _ in frames[0]]
        frames = [[(name, dict(rows).get(name, np.nan)) for name in names] for rows in before] + frames
    names = [name for name, _ in frames[0]]
    df = pd.DataFrame({'measure': ['frames measured'] + names})
    columns = {}
    for i, rows in enumerate(frames):
        columns['frame {}'.format(i + 1)] = [np.nan] + [value for _, value in rows]
    values = []
    for j, name in enumerate(names):
        here = [rows[j][1] for rows in frames]
        numbers = pd.to_numeric(pd.Series(here), errors='coerce').values.astype(float)
        if isMeasure(name) and np.isfinite(numbers).any():
            values.append(float(np.nanmedian(numbers)))
        else:
            values.append(here[0])
    df['value'] = [len(frames)] + values
    for column, column_values in columns.items():
        df[column] = column_values
    with gaitFunctions.excelWriter(excel_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df.to_excel(writer, index=False, sheet_name=SHEET)
    # a picture of each frame, for checking
    for i, (_, _, picture) in enumerate(stepper.kept, start=len(before)):
        if picture is not None:
            cv2.imwrite(os.path.join(FOLDER, stem + ('_legs.png' if i == 0 else '_legs_f{}.png'.format(i + 1))), picture)
    return df

def measured(excel_file):
    try:
        return SHEET in gaitFunctions.excelFile(excel_file).sheet_names
    except Exception:
        return False

def animalOf(path):
    ''' the animal: the clip name up to the first _ (e.g. 20260627-s04-t04) '''
    return os.path.splitext(os.path.basename(path))[0].split('_')[0]

def measuredClips(excel_file):
    ''' the other clips of this clip's animal, in the same folder, that have leg measures '''
    folder = os.path.dirname(excel_file) or '.'
    animal = animalOf(excel_file)
    return [f for f in sorted(glob.glob(os.path.join(folder, glob.escape(animal) + '*.xlsx')))
            if animalOf(f) == animal and os.path.basename(f) != os.path.basename(excel_file)
            and not os.path.basename(f).startswith('~$') and measured(f)]

def framesWanted(excel_file):
    ''' how many frames to measure in this clip, and how many other clips of the animal are measured '''
    others = len(measuredClips(excel_file))
    return (FRAMES_FEW_CLIPS if others < FEW_CLIPS else FRAMES_OTHERWISE), others

#### combining clips (combineClips) ############################################

# measures compared between clips and between animals: scaled to body length, or angles
SCALED = ['L4 length (body lengths)', 'R4 length (body lengths)', 'leg 4 length, mean (body lengths)',
          'base separation (body lengths)', 'tip separation (body lengths)', 'base to rear end (body lengths)']
ANGLES = ['angle between legs (degrees)', 'L4 splay (degrees)', 'R4 splay (degrees)']
CLIP_DIFFERENCE = 0.25     # a clip differs from the animal's other clips by more than this fraction ...
CLIP_ANGLE = 20            # ... or this many degrees,
MIN_PIXELS = 3             # ... by more than this many movie pixels (about how precise a click is),
CLIP_Z = 3                 # ... and by more than this many times the usual scatter between the clips of
                           #     one animal (robust SD over the animals with 2 or more clips)
SIDE_DIFFERENCE = 0.3      # left and right rear legs of one clip differ by more than this fraction
ANIMAL_Z = 3.5             # an animal this many robust SDs from the other animals (median, MAD) ...
ANIMAL_DIFFERENCE = 0.2    # ... and more than this fraction (scaled measures) ...
ANIMAL_ANGLE = 10          # ... or this many degrees from their median
MIN_ANIMALS = 5            # ... with at least this many animals measured

def readMeasures(excel_file):
    ''' {measure: value} from a clip's leg_measures sheet, or None '''
    try:
        if SHEET not in gaitFunctions.excelFile(excel_file).sheet_names:
            return None
        df = gaitFunctions.readExcel(excel_file, sheet_name=SHEET)
    except Exception:
        return None
    def value(v):
        number = pd.to_numeric(v, errors='coerce')
        return v if pd.isna(number) and isinstance(v, str) else number
    values = {m: value(v) for m, v in zip(df['measure'], df['value'])}
    # the measures again from the clicked points of each frame, so changes in how they are
    # calculated apply to old clips; then the median over the frames
    frame_columns = [c for c in df.columns if str(c).startswith('frame ')] or ['value']
    per_frame = []
    for column in frame_columns:
        here = {m: value(v) for m, v in zip(df['measure'], df[column])}
        points = {name: (here.get(name + ' x', np.nan), here.get(name + ' y', np.nan)) for name, _ in POINTS}
        try:
            per_frame.append(measures(points, float(here['body bearing (degrees)']),
                                      float(values['body length (pixels)']),
                                      float(values.get('scale (pixels per mm)', np.nan))))
        except (KeyError, TypeError, ValueError):
            pass
        for name, _ in POINTS:  # a point counts as measured if it was seen in any frame
            for xy in [' x', ' y']:
                if not np.isfinite(pd.to_numeric(values.get(name + xy), errors='coerce')):
                    values[name + xy] = here.get(name + xy, np.nan)
    if per_frame:
        for m in per_frame[0]:
            numbers = np.array([f[m] for f in per_frame], dtype=float)
            values[m] = float(np.nanmedian(numbers)) if np.isfinite(numbers).any() else np.nan
    values['frames measured'] = len(per_frame) if per_frame else 1
    return values

def combineMeasures(clips):
    '''
    clips: [(clip name, individual id, excel file)]. Returns (one row per clip, one row per
    individual: the mean over its clips), each with a 'flags' column of potential problems:
      clip: a leg or point not measured; left and right rear legs very different in length;
            a measure (scaled to body length, or an angle) far from the animal's other clips
      individual: a measure far from the other animals (robust z, scaled to body length)
    '''
    rows = []
    for clip, uid, excel_file in clips:
        values = readMeasures(excel_file)
        if values is not None:
            rows.append(dict({'clip': clip, 'individual': uid}, **values))
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    per_clip = pd.DataFrame(rows)
    measures_here = [c for c in SCALED + ANGLES if c in per_clip]
    for c in measures_here:
        per_clip[c] = pd.to_numeric(per_clip[c], errors='coerce')
    flags = [[] for _ in range(len(per_clip))]
    # the usual scatter between clips of one animal, for each measure: a robust SD (1.4826 x the
    # median distance of a clip from its animal's mean), so one odd clip does not inflate it
    scatter = {}
    for c in measures_here:
        groups = [g.dropna().values for _, g in per_clip.groupby('individual')[c] if g.notna().sum() >= 2]
        deviations = np.concatenate([np.abs(g - g.mean()) * np.sqrt(len(g) / (len(g) - 1)) for g in groups]) \
            if groups else np.array([])
        scatter[c] = 1.4826 * np.median(deviations) if len(deviations) >= 4 else 0.0
    for i, row in per_clip.iterrows():
        missing = [name for name, _ in POINTS if not np.isfinite(pd.to_numeric(row.get(name + ' x'), errors='coerce'))]
        if missing:
            flags[i].append('not measured: ' + ', '.join(missing))
        left, right = row.get('L4 length (body lengths)'), row.get('R4 length (body lengths)')
        if np.isfinite(left) and np.isfinite(right) and abs(left - right) / max(left, right) > SIDE_DIFFERENCE:
            flags[i].append('L4 and R4 lengths differ by {:.0f}%'.format(100 * abs(left - right) / max(left, right)))
        others = per_clip[(per_clip.individual == row.individual) & (per_clip.index != i)]
        if len(others):
            for c in measures_here:
                value, typical = row[c], others[c].mean()
                if not (np.isfinite(value) and np.isfinite(typical)):
                    continue
                if abs(value - typical) <= CLIP_Z * scatter[c] * np.sqrt(1 + 1 / others[c].notna().sum()):
                    continue  # within the usual scatter between clips
                if c in ANGLES and abs(value - typical) > CLIP_ANGLE:
                    flags[i].append('{} {:.0f} vs {:.0f} in its other clips'.format(c.split(' (')[0], value, typical))
                elif c in SCALED and typical != 0 and abs(value - typical) / abs(typical) > CLIP_DIFFERENCE and \
                        abs(value - typical) * float(row.get('body length (pixels)', np.inf)) > MIN_PIXELS:
                    flags[i].append('{} {:.3f} vs {:.3f} in its other clips'.format(c, value, typical))
    per_clip['flags'] = ['; '.join(f) for f in flags]
    per_clip['flags'] = per_clip['flags'].fillna('')

    numeric = [c for c in per_clip.columns if c.endswith(')') and pd.api.types.is_numeric_dtype(per_clip[c])
               and not c.startswith(('frame', 'time', 'scale', 'body bearing'))]
    per_animal = per_clip.groupby('individual')[numeric].mean().reset_index()
    per_animal.insert(1, 'clips measured', per_clip.groupby('individual').size().values)
    per_animal.insert(2, 'frames measured', per_clip.groupby('individual')['frames measured'].sum().values)
    clip_flags = per_clip[per_clip['flags'] != ''].groupby('individual').size()
    animal_flags = [[] for _ in range(len(per_animal))]
    for i, uid in enumerate(per_animal.individual):
        if uid in clip_flags:
            animal_flags[i].append('{} clip{} flagged'.format(clip_flags[uid], '' if clip_flags[uid] == 1 else 's'))
    if len(per_animal) >= MIN_ANIMALS:
        for c in [c for c in SCALED + ANGLES if c in per_animal]:
            values = per_animal[c].values.astype(float)
            ok = np.isfinite(values)
            median = np.median(values[ok]) if ok.any() else np.nan
            spread = 1.4826 * np.median(np.abs(values[ok] - median)) if ok.any() else np.nan
            if not spread > 0:
                continue
            pixels = per_animal['body length (pixels)'].values.astype(float) if 'body length (pixels)' in per_animal \
                else np.full(len(values), np.inf)
            big = (np.abs(values - median) > ANIMAL_ANGLE if c in ANGLES else
                   (np.abs(values - median) > ANIMAL_DIFFERENCE * abs(median)) &
                   (np.abs(values - median) * pixels > MIN_PIXELS))
            for i in np.where(ok & (np.abs(values - median) / spread > ANIMAL_Z) & big)[0]:
                animal_flags[i].append('{} {:.3g} vs {:.3g} (median of the animals)'.format(c, values[i], median))
    per_animal['flags'] = ['; '.join(f) for f in animal_flags]
    return per_clip, per_animal

#### main ######################################################################

def setAsideOld(movie_file, excel_file, label='before_redo'):
    ''' before a redo: the old sheet -> leg_measures/<clip>_leg_measures_<label>_<date>.csv,
    the old pictures -> ..._<label>_<date>.png '''
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    tag = label + '_' + pd.Timestamp.now().strftime('%Y%m%d_%H%M')
    os.makedirs(FOLDER, exist_ok=True)
    if measured(excel_file):
        gaitFunctions.readExcel(excel_file, sheet_name=SHEET).to_csv(
            os.path.join(FOLDER, '{}_leg_measures_{}.csv'.format(stem, tag)), index=False)
    for picture in glob.glob(os.path.join(FOLDER, glob.escape(stem) + '_legs*.png')):
        name = os.path.basename(picture)
        if 'before_redo' not in name and 'before_flagfix' not in name:
            os.rename(picture, os.path.join(FOLDER, name[:-4] + '_' + tag + '.png'))

def redone(movie_file, label='before_redo'):
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    return bool(glob.glob(os.path.join(FOLDER, glob.escape(stem) + '_leg_measures_' + label + '_*.csv')))

def measureClip(movie_file, add=False, frames=None, label='before_redo'):
    '''
    returns 'save', 'skip', 'quit' or 'no data'. add: keep the frames already measured and
    add frames until the clip has FRAMES_FEW_CLIPS. frames: a redo, from scratch, with this
    many frames (the old sheet and pictures are set aside first, only if something is saved)
    '''
    excel_exists, excel_file = gaitFunctions.checkForExcel(movie_file)
    if not excel_exists:
        return 'no data'
    path_stats = gaitFunctions.loadPathStats(movie_file)
    pathtracking = loadSheet(excel_file, 'pathtracking')
    if pathtracking is None or not stepSheets(excel_file):
        print(movie_file + ': no path tracking or no step tracking, skipped')
        return 'no data'
    times = pathtracking['times'].values.astype(float)
    candidates = stanceFrames(excel_file, times)
    if not candidates:
        print(movie_file + ': no frame with both rear legs in stance in the step tracking; starting at the first frame')
    previous = []
    if add:
        before = existingFrames(excel_file)
        previous = [int(f) for f in (pd.to_numeric(dict(rows).get('frame'), errors='coerce') for rows in before)
                    if np.isfinite(f)]
        wanted = FRAMES_FEW_CLIPS - len(before)
        if wanted <= 0:
            print('{}: {} frames measured already'.format(os.path.basename(movie_file), len(before)))
            return 'no data'
        print('{}: {} frame{} measured already, adding {}'.format(
            os.path.basename(movie_file), len(before), '' if len(before) == 1 else 's', wanted))
    elif frames:
        wanted = frames
        print('{}: measuring again from scratch, {} frame{}'.format(
            os.path.basename(movie_file), wanted, '' if wanted == 1 else 's'))
    else:
        wanted, others = framesWanted(excel_file)
        print('{}: {} other clip{} of this animal measured, so {} frame{} here'.format(
            os.path.basename(movie_file), others, '' if others == 1 else 's', wanted, '' if wanted == 1 else 's'))
    stepper = LegMeasurer(movie_file, excel_file, candidates, pathtracking, path_stats, wanted, previous)
    if stepper.centers is None:
        print(movie_file + ': no tracked position, skipped')
        return 'no data'
    result = stepper.run()
    if result in ['save', 'quit'] and stepper.kept:
        if frames:
            setAsideOld(movie_file, excel_file, label)
        df = save(movie_file, excel_file, stepper, path_stats, pathtracking, add)
        values = dict(zip(df.measure, df.value))
        print('{}: {} new frame{}; L4 {:.0f} um, R4 {:.0f} um, bases {:.0f} um apart, {:.0f} degrees between the legs'
              .format(os.path.basename(movie_file), len(stepper.kept), '' if len(stepper.kept) == 1 else 's',
                      values['L4 length (um)'], values['R4 length (um)'], values['base separation (um)'],
                      values['angle between legs (degrees)']))
    return result

def clipsWithSteps():
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob('*.' + ext))
    out = []
    for m in sorted(set(movies)):
        excel_file = os.path.splitext(m)[0] + '.xlsx'
        if os.path.exists(excel_file) and stepSheets(excel_file):
            out.append(m)
    return out

def summary(file_name='leg_measures.csv'):
    rows = []
    for excel_file in sorted(glob.glob('*.xlsx')):
        if not measured(excel_file):
            continue
        df = gaitFunctions.readExcel(excel_file, sheet_name=SHEET)
        row = {'clip': os.path.splitext(excel_file)[0]}
        row['individual'] = row['clip'].split('_')[0]
        row.update(dict(zip(df.measure, df.value)))
        rows.append(row)
    if not rows:
        print('No leg measures here yet')
        return None
    table = pd.DataFrame(rows)
    table.to_csv(file_name, index=False)
    columns = ['L4 length (um)', 'R4 length (um)', 'leg 4 length, mean (body lengths)', 'base separation (um)',
               'tip separation (um)', 'angle between legs (degrees)', 'base to rear end (um)']
    print(table[['clip'] + [c for c in columns if c in table]].round(2).to_string(index=False))
    print('Saved in ' + file_name)
    return table

def clipsNeedingMore():
    ''' measured clips (with step tracking) of animals with fewer than FEW_CLIPS measured clips,
    that have fewer than FRAMES_FEW_CLIPS frames '''
    measured_clips = [m for m in clipsWithSteps() if measured(os.path.splitext(m)[0] + '.xlsx')]
    per_animal = {}
    for m in measured_clips:
        per_animal.setdefault(animalOf(m), []).append(m)
    out = []
    for animal, clips in sorted(per_animal.items()):
        if len(clips) < FEW_CLIPS:
            out += [(m, len(existingFrames(os.path.splitext(m)[0] + '.xlsx'))) for m in clips]
    return [(m, n) for m, n in out if n < FRAMES_FEW_CLIPS]

def more():
    clips = clipsNeedingMore()
    print('{} clips of animals with fewer than {} measured clips need more frames:'.format(len(clips), FEW_CLIPS))
    for m, n in clips:
        print('  {}  ({} frame{} now)'.format(m, n, '' if n == 1 else 's'))
    for m, _ in clips:
        if measureClip(m, add=True) == 'quit':
            break

def redo(prefix, frames=FRAMES_FEW_CLIPS):
    clips = [m for m in clipsWithSteps() if os.path.basename(m).startswith(prefix)
             and measured(os.path.splitext(m)[0] + '.xlsx')]
    todo = [m for m in clips if not redone(m)]
    print('{} measured clips start with {}: {} redone already, {} to do ({} frame{} each)'.format(
        len(clips), prefix, len(clips) - len(todo), len(todo), frames, '' if frames == 1 else 's'))
    print('Pick frames where both rear legs are stretched out and clearly visible (n / p to look).')
    for m in todo:
        if measureClip(m, frames=frames) == 'quit':
            break

def flaggedClips():
    '''
    the leg measure flags that combineClips prints ("check ..."), for the clips in this folder.
    Returns (flagged clips: [(movie, flags)], flagged animals: [(animal, flags, [movies])]);
    animals are only listed for flags against the other animals, not for 'n clips flagged'
    '''
    import combineClips
    clips, movie_of = [], {}
    for movie, excel in combineClips.findClips():
        if not (stepSheets(excel) and measured(excel)):
            continue
        identity = combineClips.clipIdentity(movie, excel)
        clips.append((identity['clip'], identity['uniq_id'], excel))
        movie_of[identity['clip']] = movie
    per_clip, per_animal = combineMeasures(clips)
    if not len(per_clip):
        return [], []
    flagged = [(movie_of[r.clip], r.flags) for r in per_clip.itertuples() if r.flags]
    animals = []
    for r in per_animal.itertuples():
        own = [f for f in r.flags.split('; ') if f and not f.endswith(('clip flagged', 'clips flagged'))]
        if own:
            movies = [movie_of[c] for c in per_clip.loc[per_clip.individual == r.individual, 'clip']]
            animals.append((r.individual, '; '.join(own), movies))
    return flagged, animals

def flagged(frames=FRAMES_FEW_CLIPS, with_animals=False):
    label = 'before_flagfix'
    clips, animals = flaggedClips()
    print('{} clip{} flagged:'.format(len(clips), '' if len(clips) == 1 else 's'))
    for m, flags in clips:
        print('  {}{}: {}'.format(m, '  (redone already, still flagged)' if redone(m, label) else '', flags))
    if animals:
        print('{} animal{} flagged against the other animals{}:'.format(
            len(animals), '' if len(animals) == 1 else 's',
            ' (all their clips are redone too)' if with_animals else
            ' (to redo all their clips too: python legMeasure.py flagged all)'))
        for animal, flags, movies in animals:
            print('  {} ({} clip{}): {}'.format(animal, len(movies), '' if len(movies) == 1 else 's', flags))
    todo = [m for m, _ in clips]
    if with_animals:
        todo += [m for _, _, movies in animals for m in movies if m not in todo]
    still = [m for m in todo if redone(m, label)]
    todo = [m for m in todo if not redone(m, label)]
    print('{} to redo ({} frame{} each){}'.format(len(todo), frames, '' if frames == 1 else 's',
          '; {} redone already (to redo one again: python legMeasure.py <clip>)'.format(len(still)) if still else ''))
    if not todo:
        return
    print('Pick frames where both rear legs are stretched out and clearly visible (n / p to look).')
    for m in todo:
        if measureClip(m, frames=frames, label=label) == 'quit':
            break
    print('Run combineClips again to see which flags are left.')

def main(args):
    if args and args[0] == 'summary':
        summary()
        return
    if args and args[0] == 'more':
        more()
        return
    if args and args[0] == 'flagged':
        rest = args[1:]
        with_animals = 'all' in rest
        numbers = [int(a) for a in rest if a.isdigit()]
        flagged(numbers[0] if numbers else FRAMES_FEW_CLIPS, with_animals)
        return
    if args and args[0] == 'redo':
        if len(args) < 2:
            print('usage: python legMeasure.py redo <start of the clip names, e.g. 2024> [frames]')
            return
        redo(args[1], int(args[2]) if len(args) > 2 else FRAMES_FEW_CLIPS)
        return
    if args:
        measureClip(args[0])
        return
    clips = [m for m in clipsWithSteps() if not measured(os.path.splitext(m)[0] + '.xlsx')]
    print(str(len(clips)) + ' clips with step tracking and no leg measures yet')
    for m in clips:
        if measureClip(m) == 'quit':
            break

if __name__ == '__main__':
    main(sys.argv[1:])
