#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Record when each leg goes down (stance starts) and up (swing starts).

usage:
    python frameStepper.py                  choose a clip
    python frameStepper.py clip.mp4

Frames are read straight from the movie (no folder of saved frames) and kept in
memory, so moving back and forth is quick, and holding a key down scrolls.
The animal is shown rotated head-up and zoomed in, using the tracking data
(autoTracker / analyzeTrack); v switches to the whole frame. Grey areas are outside
the video (e.g. the rear end before the animal has fully entered the field of view).

Track one leg at a time:
  - step through the frames, press d when the foot goes down and u when it comes up
  - j jumps ahead to just before the next expected event, predicted from the
    stance and swing durations marked so far (this leg, or other legs at first)
  - 1-8 or Tab switch to another leg (Tab = next leg not done). Data are saved
    whenever you switch legs, and when you quit.
  - i inserts a step that was missed in a leg already tracked: press i, then mark the
    missed up and down (in either order) where they belong. Normally a down must follow
    an up; for these two marks that check is off. i again cancels.

keys in the window:
    n  .  right arrow    next frame (hold down to scroll)
    p  ,  left arrow     previous frame
    f / up arrow         forward 5 frames      down arrow   back 5 frames
    b / e                beginning / end
    space                play / pause          [  ]   slower / faster
    d / u                foot down / foot up at this frame
    x                    delete the mark at this frame (or the last one added)
    i                    insert a missed step (an up and a down) between marks already made
    j                    jump to just before the next expected event
    c                    go to the next thing to check (see below)
    k                    the flagged marks here are right: stop flagging them (k again undoes)
    1-8 / Tab            choose a leg: L4 L3 L2 L1 R1 R2 R3 R4 (Tab = next leg not done)
    v                    rotated view / whole frame      z   zoom
    click on the step diagram to go to that time
    s  save now        h  help        q / Esc   save and quit

Quality control: things worth a second look are marked with magenta triangles on the
step diagram, and c goes to each one in turn (switching legs as needed):
  - downs and ups that don't alternate, and marks outside the bout (all legs)
  - for the coordinated legs (all but the rear legs of tardigrades, which often
    just touch down briefly): a stance or swing of 2 frames or less, or much
    shorter than usual; a step cycle (down to down) much shorter than usual for
    that leg (extra or misplaced mark?) or much longer (missed step?); and no
    marks for more than about a step cycle at the start or end of the bout
These are hints, not errors: a real stumble will be flagged too. When the marks
are right, k marks the flag as checked: it becomes an open triangle, c skips it,
and it stays checked next time (saved in the sheet step_checks). If the marks
there change, the check runs again. The thresholds are the QC_ settings below.

Saved in the clip's excel file, sheet steptracking_<bout start>-<bout end>:
one row per leg and state (e.g. L1_down, L1_up), times in seconds.

When all legs of the clip are tracked and its rear legs have not been measured yet,
leg4Length.py starts right away (by hand, k skips it for now; automatic for H. exemplaris and
Ramazzottius, where trackBatch step m then offers one clip per animal to mark by hand;
MEASURE_LEGS = False turns this off).
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import gaitFunctions
from windowTools import windowSpace, placeWindow, uiScale, fitWidth, wrapText

# colors (blue, green, red)
DARK = (40, 40, 40)
BLUE = (200, 90, 0)
RED = (0, 0, 220)
GREEN = (40, 150, 40)
ORANGE = (0, 140, 255)
SWING = (70, 70, 70)
OUTSIDE = (150, 150, 150)  # parts of the rotated view that are outside the video
CHECK = (200, 0, 200)      # things to check (quality control): magenta
FONT = cv2.FONT_HERSHEY_SIMPLEX

ARROWS = {  # arrow key codes differ between Mac, Linux and Windows
    'left': [63234, 65361, 2424832], 'right': [63235, 65363, 2555904],
    'up': [63232, 65362, 2490368], 'down': [63233, 65364, 2621440]}
SPEEDS = [0.1, 0.25, 0.5, 1]
MEASURE_LEGS = True   # after tracking all legs of a clip, measure its rear legs (leg4Length) if not done yet
LEG_HEIGHTS = {1: 0.27, 2: 0.08, 3: -0.13, 4: -0.42}   # leg label: body lengths ahead of the animal's centre, for each leg pair
LEG_LABEL_SIDE = 0.28   # ... and from its midline to the near edge of the label (just beyond the feet)
ZOOMS = [1.4, 1.0, 1.8, 2.6]   # height of the rotated view, in body lengths (z cycles through them)

HELP = ['MARKING STEPS (one leg at a time)',
        '  d   foot DOWN here (stance starts)     u   foot UP here (swing starts)',
        '  x   delete the mark at this frame (or the last one added)',
        '  i   insert a missed step: i, then mark its up and down (either order)',
        '  j   jump to just before the next expected down / up',
        '  1-8 or Tab   choose a leg (Tab = next leg not done yet)',
        'CHECKING',
        '  c   go to the next thing to check (magenta triangles on the step diagram)',
        '  k   it is right: stop flagging it (open triangle; k again un-marks it)',
        'MOVING AROUND',
        '  n  .  right   next frame (hold to scroll)     p  ,  left   previous frame',
        '  f  up   forward 5 frames     down   back 5 frames     b / e   beginning / end',
        '  space   play / pause     [  ]   slower / faster',
        '  click on the step diagram to go there',
        'VIEW',
        '  v   rotated (head up) / whole frame      z   zoom (1.4, 1.0, 1.8, 2.6 body lengths)',
        '  s   save now     q / Esc   save and quit     h   hide this help',
        'A leg on the ground that never moves: d on the first frame, u on the last.',
        'A leg held up or tucked in for the whole bout: only u, on the first frame.']

#### loading and saving ######################################################

def stepTime(t):
    ''' times are saved as whole milliseconds (as from the old frame file names) '''
    return int(round(t, 4) * 1000) / 1000

def loadSheet(excel_file, sheet):
    '''
    a sheet as a dataframe, or None if there is no such file or sheet. A file that is there but cannot be opened
    now (OneDrive) is an error, not None: its marks must not be mistaken for no marks, and then be replaced
    '''
    try:
        return gaitFunctions.readExcel(excel_file, sheet_name=sheet, index_col=None)
    except (FileNotFoundError, ValueError):
        return None

def loadFootData(excel_file, sheet):
    ''' {leg: [(time, 'd' or 'u'), ...]} from a steptracking sheet '''
    feet = {}
    df = loadSheet(excel_file, sheet)
    if df is None or 'leg_state' not in df.columns:
        return feet
    for leg_state, times in zip(df['leg_state'].values, df['times'].values):
        leg, state = str(leg_state).split('_')
        kind = 'd' if state == 'down' else 'u'
        values = [float(x) for x in str(times).split()] if pd.notna(times) else []
        feet.setdefault(leg, [])
        feet[leg].extend((t, kind) for t in values)
    for leg in feet:
        feet[leg].sort()
    return feet

def saveFootData(excel_file, sheet, feet, legs, attempts=6):
    keys, values = [], []
    for leg in legs:
        marks = feet.get(leg, [])
        if not marks:
            continue
        downs = [t for t, k in marks if k == 'd']
        ups = [t for t, k in marks if k == 'u']
        keys.extend([leg + '_down', leg + '_up'])
        values.extend([' '.join(str(t) for t in downs), ' '.join(str(t) for t in ups)])
    df = pd.DataFrame({'leg_state': keys, 'times': values})
    with gaitFunctions.excelWriter(excel_file, attempts, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name=sheet)

SAVE_ATTEMPTS = 3   # in the window, which waits meanwhile: 2 + 4 s, then it says that the marks are not saved yet

CHECKS_SHEET = 'step_checks'  # flags marked as checked (k), so they don't come back

def checkLabel(message):
    ''' the kind of check a flag message is about, e.g. 'very short stance' '''
    return message.split('(')[0].split(':')[0].strip()

def loadAccepted(excel_file, sheet):
    ''' [(leg, time, check label)] marked as checked for this bout '''
    df = loadSheet(excel_file, CHECKS_SHEET)
    if df is None or not {'bout', 'leg', 'time', 'check'} <= set(df.columns):
        return []
    df = df[df['bout'] == sheet]
    return [(str(leg), float(t), str(check)) for leg, t, check in zip(df['leg'], df['time'], df['check'])]

def saveAccepted(excel_file, sheet, accepted, attempts=6):
    ''' replace this bout's rows in the step_checks sheet (rows for other bouts are kept) '''
    df = loadSheet(excel_file, CHECKS_SHEET)
    if df is None or 'bout' not in df.columns:
        df = pd.DataFrame(columns=['bout', 'leg', 'time', 'check'])
    df = df[df['bout'] != sheet]
    rows = pd.DataFrame([{'bout': sheet, 'leg': leg, 'time': t, 'check': check} for leg, t, check in accepted],
                        columns=['bout', 'leg', 'time', 'check'])
    df = rows if len(df) == 0 else (pd.concat([df, rows], ignore_index=True) if len(rows) else df)
    with gaitFunctions.excelWriter(excel_file, attempts, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name=CHECKS_SHEET)

def chooseBout(path_stats, frame_times):
    ''' the cruise bout to track (asks if more than one), or the whole clip '''
    whole = str(frame_times[0]) + '-' + str(frame_times[-1])
    bouts = []
    if path_stats.get('# cruise bouts', 0) and isinstance(path_stats.get('cruise bout timing'), str):
        bouts = [b.strip() for b in path_stats['cruise bout timing'].split(';') if '-' in b]
    if len(bouts) == 0:
        print('No cruise bouts in this clip: tracking the whole clip')
        return frame_times[0], frame_times[-1]
    if len(bouts) == 1:
        print('Tracking the cruise bout ' + bouts[0])
        choice = bouts[0]
    else:
        print('This clip has ' + str(len(bouts)) + ' cruise bouts. Which one?')
        choice = gaitFunctions.selectOneFromList(bouts + ['whole clip ' + whole])
        if choice.startswith('whole'):
            choice = whole
    start, end = [float(x) for x in choice.split('-')]
    return start, end

def smooth(values, window):
    ''' moving average, filling in missing values '''
    v = np.array(values, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return np.zeros(len(v))
    idx = np.arange(len(v))
    v = np.interp(idx, idx[ok], v[ok])
    window = max(1, int(window) | 1)
    padded = np.pad(v, window // 2, mode='edge')
    return np.convolve(padded, np.ones(window) / window, mode='valid')

def smoothAngles(angles, window):
    ''' smooth angles (degrees), handling missing values and wrapping around 360 '''
    a = np.array(angles, dtype=float)
    ok = np.isfinite(a)
    if ok.sum() == 0:
        return np.zeros(len(a))
    unwrapped = np.full(len(a), np.nan)
    unwrapped[ok] = np.rad2deg(np.unwrap(np.deg2rad(a[ok])))
    return smooth(unwrapped, window)

def viewGeometry(pathtracking, path_stats, first, last):
    '''
    For frames first..last: where the animal is (smoothed x, y), which way it faces
    (smoothed body bearing, 0 = up), and its body length in pixels; used to show it
    rotated head-up. centers and angles are None if there is no tracking data.
    '''
    all_times = pathtracking['times'].values.astype(float)
    fps = 1 / np.median(np.diff(all_times))
    # a manual measurement is more reliable than the tracked length (which can miss
    # parts of the animal, making the view too small and cutting off the ends)
    body_length = 0
    for key in ['manual length (pixels)', 'body length (pixels)']:
        try:
            body_length = float(path_stats.get(key, 0) or 0)
        except (TypeError, ValueError):
            body_length = 0
        if body_length > 0:
            break
    if not body_length > 0 and 'lengths' in pathtracking.columns:
        body_length = float(np.nanmedian(pathtracking['lengths'].values))
    x_column = 'smoothed_x' if 'smoothed_x' in pathtracking.columns else 'xcoords'
    y_column = 'smoothed_y' if 'smoothed_y' in pathtracking.columns else 'ycoords'
    if x_column not in pathtracking.columns or y_column not in pathtracking.columns or not body_length > 0:
        return None, None, body_length
    bearing = None
    for column in ['body_bearing', 'filtered_bearings', 'bearings']:
        if column in pathtracking.columns and np.isfinite(pathtracking[column].values.astype(float)).any():
            bearing = pathtracking[column].values.astype(float)
            break
    window = int(round(0.4 * fps))
    cx = smooth(pathtracking[x_column].values, window)[first:last + 1]
    cy = smooth(pathtracking[y_column].values, window)[first:last + 1]
    angles = (smoothAngles(bearing, int(round(0.6 * fps)))[first:last + 1]
              if bearing is not None else np.zeros(last - first + 1))
    return np.column_stack([cx, cy]), angles, body_length

def rotationMatrix(center, angle, body_lengths_tall, body_length, width, height):
    ''' movie frame -> rotated view (animal centred, head up, body_lengths_tall body lengths top to bottom) '''
    box = max(150, body_lengths_tall * body_length)
    cx, cy = center
    matrix = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), height / box)
    matrix[0, 2] += width / 2 - cx
    matrix[1, 2] += height / 2 - cy
    return matrix

def rotatedView(frame, center, angle, body_lengths_tall, body_length, width, height):
    ''' the animal centred, head up; anything outside the video is grey '''
    matrix = rotationMatrix(center, angle, body_lengths_tall, body_length, width, height)
    return cv2.warpAffine(frame, matrix, (int(width), int(height)), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=OUTSIDE)

def endsOutsideVideo(frame_shape, center, angle, body_length, reach=0.55):
    '''
    which ends of the animal ('front', 'rear') may be outside the video: checks points
    reach body lengths ahead of and behind the tracked centre, and to either side of them
    '''
    rows, cols = frame_shape[:2]
    th = np.deg2rad(angle)
    ahead = np.array([np.sin(th), -np.cos(th)])  # bearing 0 = up, in image coordinates
    side = np.array([-ahead[1], ahead[0]])
    ends = []
    for name, sign in [('front', 1), ('rear', -1)]:
        tip = np.array(center) + sign * reach * body_length * ahead
        for p in [tip, tip + 0.2 * body_length * side, tip - 0.2 * body_length * side]:
            if not (0 <= p[0] < cols and 0 <= p[1] < rows):
                ends.append(name)
                break
    return ends

#### quality control #######################################################

# quality-control thresholds (see stepChecks)
QC_SHORT_FRAMES = 2       # a stance or swing this many frames or fewer is suspicious
QC_SHORT_PHASE = 0.35     # ... or shorter than this fraction of the usual stance / swing
QC_SHORT_CYCLE = 0.6      # step cycle (down to down) shorter than this fraction of the usual one
QC_LONG_CYCLE = 1.6       # ... or longer than this
QC_EDGE_CYCLES = 1.2      # no marks for this many usual cycles at the start or end of the bout

def phases(marks):
    ''' [(start time, 'stance' or 'swing', duration)] between consecutive down/up marks '''
    out = []
    for (t1, k1), (t2, k2) in zip(marks[:-1], marks[1:]):
        if k1 != k2:
            out.append((t1, 'stance' if k1 == 'd' else 'swing', t2 - t1))
    return out

def stepChecks(feet, legs, coordinated_legs, start, end, frame_time):
    '''
    Things worth a second look in the step tracking of a bout.
    feet : {leg: [(time, 'd' or 'u'), ...]} sorted by time
    coordinated_legs : legs that get all the checks; the others (e.g. tardigrade
        rear legs, which often just touch down briefly) only get the alternation check
    start, end : bout start and end (s);  frame_time : seconds per frame
    Returns [(leg, time, message)], sorted by leg (in the order of legs) and time.
    '''
    flags = []
    marked = {leg: feet.get(leg, []) for leg in legs if feet.get(leg)}

    # usual stance, swing and cycle durations, pooled over the coordinated legs
    pooled = {'stance': [], 'swing': [], 'cycle': []}
    per_leg_cycles = {}
    for leg in coordinated_legs:
        marks = marked.get(leg, [])
        for _, kind, duration in phases(marks):
            pooled[kind].append(duration)
        downs = [t for t, k in marks if k == 'd']
        per_leg_cycles[leg] = np.diff(downs)
        pooled['cycle'].extend(per_leg_cycles[leg])
    usual = {key: np.median(v) if len(v) >= 3 else None for key, v in pooled.items()}

    # marks outside the bout (e.g. tracked before the cruise bout was redefined) can't be seen
    # here: one flag for the whole bout, on the first leg that has them
    outside = {leg: [t for t, _ in marks if t < start - frame_time / 2 or t > end + frame_time / 2]
               for leg, marks in marked.items()}
    outside = {leg: ts for leg, ts in outside.items() if ts}
    if outside:
        first_leg = [leg for leg in legs if leg in outside][0]
        t = float(min(max(outside[first_leg][0], start), end))
        flags.append((first_leg, t, 'marks outside this bout ({:.3f}-{:.3f} s), which this window cannot show: {}'.format(
            start, end, ', '.join('{} {}'.format(leg, ' '.join('{:.3f}'.format(x) for x in outside[leg]))
                                  for leg in legs if leg in outside))))

    for leg, marks in marked.items():
        # downs and ups should alternate (all legs)
        for (t1, k1), (t2, k2) in zip(marks[:-1], marks[1:]):
            if k1 == k2:
                word = 'downs' if k1 == 'd' else 'ups'
                flags.append((leg, t2, 'two {} in a row ({:.3f} and {:.3f} s): delete one, or add the missing {}'.format(
                    word, t1, t2, 'up' if k1 == 'd' else 'down')))
        if leg not in coordinated_legs:
            continue

        # very short stance or swing
        for t, kind, duration in phases(marks):
            short = duration <= QC_SHORT_FRAMES * frame_time + 1e-6
            if usual[kind] is not None and duration < QC_SHORT_PHASE * usual[kind]:
                short = True
            if short:
                flags.append((leg, t, 'very short {} ({:.3f} s{}): extra or misplaced mark?'.format(
                    kind, duration, '; usual {:.2f} s'.format(usual[kind]) if usual[kind] else '')))

        # step cycles (down to down) much shorter or longer than usual for this leg
        downs = [t for t, k in marks if k == 'd']
        cycles = per_leg_cycles[leg]
        typical = np.median(cycles) if len(cycles) >= 3 else usual['cycle']
        if typical:
            for t, cycle in zip(downs[:-1], cycles):
                if cycle < QC_SHORT_CYCLE * typical:
                    flags.append((leg, t, 'short step cycle ({:.2f} s; usual {:.2f} s): extra or misplaced mark?'.format(cycle, typical)))
                elif cycle > QC_LONG_CYCLE * typical:
                    flags.append((leg, t, 'long step cycle ({:.2f} s; usual {:.2f} s): missed a step?'.format(cycle, typical)))

        # stretches with no marks at the start or end of the bout
        if usual['cycle']:
            edge = QC_EDGE_CYCLES * usual['cycle']
            if marks[0][0] - start > edge:
                flags.append((leg, start, 'no marks for the first {:.2f} s of the bout: missed steps at the start?'.format(marks[0][0] - start)))
            if end - marks[-1][0] > edge:
                flags.append((leg, marks[-1][0], 'no marks for the last {:.2f} s of the bout: missed steps at the end?'.format(end - marks[-1][0])))

    merged = {}  # one flag per leg and time (e.g. a short stance that also makes a short cycle)
    for leg, t, message in flags:
        key = (leg, round(t, 4))
        if message not in merged.get(key, []):
            merged.setdefault(key, []).append(message)
    order = {leg: i for i, leg in enumerate(legs)}
    return sorted([(leg, t, '; '.join(messages)) for (leg, t), messages in merged.items()],
                  key=lambda f: (order.get(f[0], 99), f[1]))

#### frames from the movie, kept in memory ###################################

class Frames:
    ''' the frames of the bout, read once from the movie and kept (as jpg) in memory '''

    def __init__(self, movie_file, first, last):
        self.jpgs = []
        vid = cv2.VideoCapture(movie_file)
        vid.set(cv2.CAP_PROP_POS_FRAMES, first)
        total = last - first + 1
        print('Reading ' + str(total) + ' frames from ' + movie_file + ' ...', end='', flush=True)
        for i in range(total):
            ok, frame = vid.read()
            if not ok:
                break
            self.jpgs.append(cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 93])[1])
            if (i + 1) % 100 == 0:
                print(' ' + str(i + 1), end='', flush=True)
        vid.release()
        print(' done')
        self.cached = (None, None)

    def __len__(self):
        return len(self.jpgs)

    def get(self, k):
        if self.cached[0] != k:
            self.cached = (k, cv2.imdecode(self.jpgs[k], cv2.IMREAD_COLOR))
        return self.cached[1]

#### the stepping window #####################################################

class FrameStepper:

    HINT = 'd = down   u = up   x = delete   j = jump to next   c = next thing to check   n / p = frame   Tab = next leg   h = all keys   q = save and quit'
    ROW = 26          # height of each leg's row in the step diagram
    LEFT = 70         # room for the leg names
    LEG_LABEL = False # write the current leg beside the animal, too (stepChecker)

    def __init__(self, movie_file, excel_file, sheet, legs, times, frames, centers, angles, body_length,
                 coordinated_legs=None):
        self.excel_file = excel_file
        self.sheet = sheet
        self.legs = legs
        # outside to inside to outside (L4 L3 L2 L1 R1 R2 R3 R4), so keys 1-8 match the legs left to right
        number = lambda leg: int(leg[1:])
        self.order = (sorted([leg for leg in legs if leg.startswith('L')], key=number, reverse=True) +
                      sorted([leg for leg in legs if leg.startswith('R')], key=number))
        self.times = times                 # time of each frame in the bout
        self.frames = frames
        self.centers = centers             # smoothed animal position, for each frame
        self.angles = angles               # smoothed body bearing (0 = up), for each frame
        self.body_length = body_length     # pixels
        self.fps = 1 / np.median(np.diff(times)) if len(times) > 1 else 30
        self.feet = loadFootData(excel_file, sheet)
        # legs that get all the quality-control checks (the others only the down / up alternation)
        self.coordinated = [leg for leg in (coordinated_legs if coordinated_legs is not None else legs) if leg in legs]
        self.flags = []                    # things to check: [(leg, time, message)]
        self.last_flag = None              # (leg, time) of the flag c went to last
        self.accepted = loadAccepted(excel_file, sheet)  # flags marked as checked: [(leg, time, label)]
        self.checked = []                  # flags (as in self.flags) that have been marked as checked
        self.updateFlags()
        self.leg = self.nextLegToDo() or self.order[0]
        self.position = 0
        self.playing = False
        self.speed_index = 1
        self.rotated = centers is not None
        self.zoom_index = 0
        self.show_help = False
        self.message = ''
        self.unsaved = False
        self.unsaved_checks = False
        self.save_problem = ''   # why the marks could not be saved
        self.added = []                    # marks in the order they were added (for x)
        self.inserting = 0                 # marks still to make for a missed step (i): 2, 1 or 0
        self.outside = []                  # ends of the animal outside the video in this frame
        self.window = 'frameStepper: ' + os.path.basename(movie_file)
        # fill the screen: banner on top, picture, step diagram below
        space_width, space_height = windowSpace()  # the screen less the menu bar, Dock and title bar
        self.ui = uiScale()  # pixels per point: the picture is drawn at full screen resolution
        self.width = max(800, space_width)
        self.hint_lines = wrapText(self.HINT, self.width - 28, 0.8, 2)
        self.banner_height = 56 + 34 * len(self.hint_lines) + 34 * 2 + 10
        diagram_height = self.ROW * len(self.order) + 50
        self.picture_height = max(360, space_height - self.banner_height - diagram_height)

    # ---- marks
    def marks(self, leg=None):
        return self.feet.setdefault(leg or self.leg, [])

    def frameOf(self, t):
        return int(np.argmin(np.abs(self.times - t)))

    def nextLegToDo(self):
        for leg in self.order:
            if not self.feet.get(leg):
                return leg
        return None

    def stateAt(self, k):
        ''' the leg's last mark at or before frame k: (time, kind), or None '''
        before = [m for m in self.marks() if self.frameOf(m[0]) <= k]
        return before[-1] if before else None

    def mark(self, kind):
        t = stepTime(self.times[self.position])
        marks = self.marks()
        if any(self.frameOf(m[0]) == self.position for m in marks):
            self.message = 'there is already a mark on this frame (x deletes it)'
            return
        before = [m for m in marks if m[0] < t]
        after = [m for m in marks if m[0] > t]
        word = 'down' if kind == 'd' else 'up'
        if self.inserting:  # a missed step: the down / up alternation is checked after both marks
            marks.append((t, kind))
            marks.sort()
            self.added.append((self.leg, t, kind))
            self.unsaved = True
            # one mark can be enough, e.g. a foot up missed before the first foot down of the bout
            self.inserting = 0 if self.alternates() else self.inserting - 1
            self.updateFlags()
            if self.inserting:
                self.message = 'inserting a step in {}: {} at {:.3f} s; now mark the {}'.format(
                    self.leg, word, t, 'up' if kind == 'd' else 'down')
            elif self.alternates():
                self.message = 'inserted a step in {}: {} at {:.3f} s'.format(self.leg, word, t)
            else:
                self.message = ('{} {} at {:.3f} s, but downs and ups no longer alternate in {}: '
                                'c shows where (x deletes a mark)').format(self.leg, word, t, self.leg)
            return
        if before and before[-1][1] == kind:
            self.message = '{} is already {} since {:.3f} s (x there deletes it)'.format(self.leg, word, before[-1][0])
            return
        if after and after[0][1] == kind:
            self.message = '{} goes {} later, at {:.3f} s (x there deletes it)'.format(self.leg, word, after[0][0])
            return
        marks.append((t, kind))
        marks.sort()
        self.added.append((self.leg, t, kind))
        self.unsaved = True
        self.updateFlags()
        self.message = '{} {} at {:.3f} s'.format(self.leg, word, t)
        nxt = self.predictNext()
        if nxt is not None:
            self.message += '      j = jump to the next {} (expected about {:.2f} s)'.format(
                'up' if nxt[1] == 'u' else 'down', self.times[nxt[0]])

    def alternates(self, leg=None):
        kinds = [k for t, k in self.marks(leg)]
        return all(a != b for a, b in zip(kinds[:-1], kinds[1:]))

    def startInsert(self):
        ''' i: the next two marks of this leg are a missed step (an up and a down) '''
        if self.inserting:
            self.inserting = 0
            self.message = 'inserting cancelled' + ('' if self.alternates() else
                                                    ': downs and ups do not alternate in ' + self.leg + ' (c shows where)')
            return
        if not self.marks():
            self.message = self.leg + ' has no marks yet: just mark d and u'
            return
        self.playing = False
        self.inserting = 2
        self.message = 'insert a missed step in {}: mark its up (u) and down (d), in either order   (i = cancel)'.format(self.leg)

    def deleteMark(self):
        marks = self.marks()
        here = [m for m in marks if self.frameOf(m[0]) == self.position]
        if here:
            target = here[0]
        else:
            mine = [(t, k) for leg, t, k in self.added if leg == self.leg and (t, k) in marks]
            if not mine:
                self.message = 'no mark on this frame'
                return
            target = mine[-1]
        marks.remove(target)
        self.unsaved = True
        self.updateFlags()
        self.message = 'deleted {} {} at {:.3f} s'.format(self.leg, 'down' if target[1] == 'd' else 'up', target[0])
        self.goTo(self.frameOf(target[0]))

    # ---- predicting the next event
    def durations(self, marks):
        ''' stance (down to up) and swing (up to down) durations '''
        stance, swing = [], []
        for (t1, k1), (t2, k2) in zip(marks[:-1], marks[1:]):
            if k1 == 'd' and k2 == 'u':
                stance.append(t2 - t1)
            elif k1 == 'u' and k2 == 'd':
                swing.append(t2 - t1)
        return stance, swing

    def predictNext(self):
        ''' (frame, kind) where this leg's next event should be, or None '''
        last = self.stateAt(self.position)
        if last is None:
            return None
        kind = 'u' if last[1] == 'd' else 'd'
        stance, swing = self.durations(self.marks())
        guesses = stance if kind == 'u' else swing
        if len(guesses) == 0:  # use the other legs until this leg has its own
            for leg in self.legs:
                if leg != self.leg:
                    s, w = self.durations(self.feet.get(leg, []))
                    guesses += s if kind == 'u' else w
        if len(guesses) == 0:
            return None
        predicted = last[0] + np.median(guesses)
        if predicted > self.times[-1]:
            return None
        return max(self.frameOf(predicted), self.frameOf(last[0]) + 1), kind

    def jump(self):
        nxt = self.predictNext()
        if nxt is None:
            if self.stateAt(self.position) is None:
                self.message = 'mark a down or an up first; then j jumps ahead to the next one'
            else:
                self.message = 'cannot predict the next one yet (mark a few steps first), or it is past the end'
            return
        frame, kind = nxt
        start = self.frameOf(self.stateAt(self.position)[0])
        lead = max(2, int(round(0.2 * (frame - start))))  # land a little early
        self.goTo(max(start + 1, frame - lead))
        self.message = 'next {} expected about {:.2f} s (dashed line): step forward with n'.format(
            'up' if kind == 'u' else 'down', self.times[frame])

    # ---- moving around
    def goTo(self, k):
        self.position = int(min(max(k, 0), len(self.frames) - 1))

    def chooseLeg(self, leg):
        if leg == self.leg:
            return
        self.save()
        self.leg = leg
        self.inserting = 0
        marks = self.marks()
        self.message = 'now tracking ' + leg + ('  (' + str(len(marks)) + ' marks so far)' if marks else '')
        self.goTo(self.frameOf(marks[-1][0]) if marks else 0)

    # ---- quality control
    def updateFlags(self):
        ''' run the checks; flags marked as checked (same leg, frame and kind of check) go to self.checked '''
        frame_time = 1 / self.fps
        flags = stepChecks(self.feet, self.order, self.coordinated, self.times[0], self.times[-1], frame_time)
        isChecked = lambda f: any(leg == f[0] and abs(t - f[1]) < frame_time / 2 and label == checkLabel(f[2])
                                  for leg, t, label in self.accepted)
        self.flags = [f for f in flags if not isChecked(f)]
        self.checked = [f for f in flags if isChecked(f)]

    def toggleChecked(self):
        ''' k: mark the flag at this frame (this leg) as checked, or un-mark it '''
        here = lambda f: f[0] == self.leg and self.frameOf(f[1]) == self.position
        active, done = [f for f in self.flags if here(f)], [f for f in self.checked if here(f)]
        if active:
            for leg, t, text in active:
                self.accepted.append((leg, stepTime(t), checkLabel(text)))
            self.message = 'marked as checked: {} {:.3f} s ({} left to check: c)'.format(
                self.leg, active[0][1], len(self.flags) - len(active))
        elif done:
            frame_time = 1 / self.fps
            self.accepted = [a for a in self.accepted if not any(
                a[0] == leg and abs(a[1] - t) < frame_time / 2 and a[2] == checkLabel(text) for leg, t, text in done)]
            self.message = 'un-marked: {} {:.3f} s is back on the list to check'.format(self.leg, done[0][1])
        else:
            self.message = 'nothing to check on this frame for ' + self.leg + ' (c goes to the next one)'
            return
        self.updateFlags()
        self.unsaved_checks = True
        self.save()

    def flagFrame(self, flag):
        return self.frameOf(flag[1])

    def nextFlag(self):
        ''' go to the next thing to check (this leg first, then the legs after it), switching legs if needed '''
        if not self.flags:
            self.message = 'nothing to check' + ('' if all(self.feet.get(leg) for leg in self.order)
                                                  else ' so far (the checks cover the legs marked so far)')
            return
        keyed = [((self.order.index(leg), self.frameOf(t), i), (leg, t, text))
                 for i, (leg, t, text) in enumerate(self.flags)]
        # where we are; if we're on the flag visited last, count from that flag (several can share a frame)
        here = (self.order.index(self.leg), self.position, -1)
        for k, f in keyed:
            if f[:2] == self.last_flag and k[:2] == here[:2]:
                here = k
        later = [f for k, f in keyed if k > here]
        leg, t, text = later[0] if later else keyed[0][1]
        self.last_flag = (leg, t)
        number = [f for _, f in keyed].index((leg, t, text)) + 1
        if leg != self.leg:
            self.save()
            self.leg = leg
        self.playing = False
        self.goTo(self.frameOf(t))
        self.message = 'check {} of {}: {} {:.3f} s: {}   (k = it is right, stop flagging it)'.format(
            number, len(self.flags), leg, t, text)

    def save(self):
        '''
        save the marks (and the flags marked as checked). Returns False if that is not possible now, e.g. because
        OneDrive is busy: the window then stays open and says so, until saving works (save_problem)
        '''
        if not self.unsaved and not self.unsaved_checks:
            return True
        marks = self.unsaved
        try:
            if self.unsaved:
                saveFootData(self.excel_file, self.sheet, self.feet, self.legs, attempts=SAVE_ATTEMPTS)
                self.unsaved = False
            if self.unsaved_checks:
                saveAccepted(self.excel_file, self.sheet, self.accepted, attempts=SAVE_ATTEMPTS)
                self.unsaved_checks = False
        except Exception as problem:
            print('\n!!! NOT SAVED YET: ' + type(problem).__name__ + ': ' + str(problem))
            self.save_problem = 'NOT SAVED YET (' + type(problem).__name__ + '): OneDrive may be busy. Your marks are safe ' \
                                'while this window is open: press s to try again'
            return False
        self.save_problem = ''
        if not marks:
            return True
        n = len(self.flags)
        self.message = 'saved' + ('  ({} thing{} to check: c jumps to {})'.format(
            n, 's' if n > 1 else '', 'them' if n > 1 else 'it') if n else '')
        return True

    # ---- drawing
    def view(self):
        frame = self.frames.get(self.position)
        width, height = int(round(self.width * self.ui)), int(round(self.picture_height * self.ui))
        if self.rotated:  # the zoom sets how many body lengths fit top to bottom
            self.outside = endsOutsideVideo(frame.shape, self.centers[self.position],
                                            self.angles[self.position], self.body_length)
            return rotatedView(frame, self.centers[self.position], self.angles[self.position],
                               ZOOMS[self.zoom_index], self.body_length, width, height)
        self.outside = []
        scale = min(width / frame.shape[1], height / frame.shape[0])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        left = (width - small.shape[1]) // 2
        top = (height - small.shape[0]) // 2
        return cv2.copyMakeBorder(small, top, height - small.shape[0] - top, left, width - small.shape[1] - left,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def stateColor(self):
        ''' green = foot down, orange = foot up, dark = not marked yet '''
        last = self.stateAt(self.position)
        return DARK if last is None else GREEN if last[1] == 'd' else ORANGE

    def drawLegLabel(self, picture):
        ''' the current leg's name beside the animal, on that leg's side and at about its height.
        With a dot (the color of the triangles in the step diagram) on a frame with something to check in this leg:
        to the left of the name for left legs, to the right for right legs '''
        if self.centers is None or not self.body_length > 0:
            return
        height, width = picture.shape[:2]
        pairs = max(int(leg[1:]) for leg in self.order)
        number, side = int(self.leg[1:]), -1 if self.leg.startswith('L') else 1
        ahead = LEG_HEIGHTS[number] if pairs == len(LEG_HEIGHTS) else np.linspace(0.3, -0.4, pairs)[number - 1]
        center, angle = self.centers[self.position], self.angles[self.position]
        if self.rotated:
            matrix = rotationMatrix(center, angle, ZOOMS[self.zoom_index], self.body_length, width, height)
        else:   # as in view: the whole frame, centred
            rows, cols = self.frames.get(self.position).shape[:2]
            scale = min(width / cols, height / rows)
            matrix = np.array([[scale, 0, (width - cols * scale) / 2], [0, scale, (height - rows * scale) / 2]])
        th = np.deg2rad(angle)   # bearing 0 = up, in image coordinates
        forward, right = np.array([np.sin(th), -np.cos(th)]), np.array([np.cos(th), np.sin(th)])
        spot = np.array(center) + self.body_length * (ahead * forward + side * LEG_LABEL_SIDE * right)
        x, y = matrix @ np.append(spot, 1)
        out = matrix[:, :2] @ (side * right)   # away from the animal, in the picture
        out = out / np.linalg.norm(out)
        size, thick = 1.5 * self.ui, int(round(4 * self.ui))
        w, h = cv2.getTextSize(self.leg, FONT, size, thick)[0]
        x, y = x + out[0] * w / 2, y + out[1] * h / 2   # centre of the label: its near edge is at the spot
        radius = int(round(7 * self.ui))
        gap = int(round(18 * self.ui))   # from the letters to the centre of the dot
        edge = 2 * thick
        room = edge + gap + radius   # beside the label, for the dot
        x = int(min(max(x - w / 2, room), width - w - room))
        y = int(min(max(y + h / 2, h + edge), height - edge))
        if any(leg == self.leg and self.frameOf(t) == self.position for leg, t, _ in self.flags):
            cv2.circle(picture, (x - gap if side < 0 else x + w + gap, y - h // 2), radius, CHECK, -1, cv2.LINE_AA)
        cv2.putText(picture, self.leg, (x, y), FONT, size, (255, 255, 255), 3 * thick, cv2.LINE_AA)
        cv2.putText(picture, self.leg, (x, y), FONT, size, self.stateColor(), thick, cv2.LINE_AA)

    def draw(self):
        picture = self.view()
        width = self.width
        if self.LEG_LABEL:
            self.drawLegLabel(picture)
        pixels = picture.shape[1]
        whole = np.vstack([fitWidth(self.drawBanner(width), pixels, self.ui), picture,
                           fitWidth(self.drawDiagram(width), pixels, self.ui)])
        if self.show_help:
            self.drawHelp(whole, self.ui)
        cv2.imshow(self.window, whole)

    def drawBanner(self, width):
        banner = np.full((self.banner_height, width, 3), 255, np.uint8)
        last = self.stateAt(self.position)
        if last is None:
            state = 'not marked yet'
        elif last[1] == 'd':
            state = 'DOWN (stance)'
        else:
            state = 'UP (swing)'
        if self.inserting:
            state += '   INSERTING A STEP: mark ' + ('its up and down' if self.inserting == 2 else 'the other end')
        cv2.putText(banner, self.leg + ': ' + state, (14, 44), FONT, 1.3, self.stateColor(), 3, cv2.LINE_AA)
        info = 'frame {} of {}   {:.3f} s'.format(self.position + 1, len(self.frames), self.times[self.position])
        info += ('   playing ' + str(SPEEDS[self.speed_index]) + 'x') if self.playing else ''
        info = ('{} to check (c)   '.format(len(self.flags)) if self.flags else '') + info
        size = cv2.getTextSize(info, FONT, 0.85, 2)[0][0]
        cv2.putText(banner, info, (width - size - 14, 42), FONT, 0.85, DARK, 2, cv2.LINE_AA)
        y = 58
        for line in self.hint_lines:
            y += 34
            cv2.putText(banner, line, (14, y), FONT, 0.8, DARK, 2, cv2.LINE_AA)
        message = self.message
        if self.outside:
            message = ('the ' + ' and '.join(self.outside) + ' of the animal may be outside the video (grey) here'
                       + ('      ' + message if message else ''))
        if self.save_problem:
            message = self.save_problem
        for line in wrapText(message, width - 28, 0.8, 2)[:2]:
            y += 34
            cv2.putText(banner, line, (14, y), FONT, 0.8, RED if self.save_problem else BLUE, 2, cv2.LINE_AA)
        return banner

    def drawHelp(self, picture, k=1):
        ''' on the whole window (picture). k = pixels per point '''
        line, size, margin = 29, 0.58, 14
        # the box fits the longest line; smaller text if the picture is too narrow for it
        widest = max(cv2.getTextSize(text, FONT, size, 2)[0][0] for text in HELP)  # in points
        room = picture.shape[1] / k - 16 - 16 - 2 * margin
        if widest > room:
            line, size, widest = line * room / widest, size * room / widest, room
        # just below the banner, or higher up if the last lines would not fit in the window
        top = max(4, min(self.banner_height + 20, picture.shape[0] / k - line * len(HELP) - 22))
        right = (16 + 2 * margin + widest) * k
        cv2.rectangle(picture, (int(16 * k), int(top * k)), (int(right), int((top + line * len(HELP) + 18) * k)), DARK, -1)
        for i, text in enumerate(HELP):
            bold = not text.startswith(' ')
            cv2.putText(picture, text, (int((16 + margin) * k), int((top + 28 + line * i) * k)), FONT, size * k,
                        (120, 220, 255) if bold else (255, 255, 255), max(1, int((2 if bold else 1) * k)), cv2.LINE_AA)

    def frameToX(self, k, width):
        return int(self.LEFT + (width - self.LEFT - 10) * k / max(len(self.frames) - 1, 1))

    def xToFrame(self, x, width):
        return int(round((x - self.LEFT) / max(width - self.LEFT - 10, 1) * (len(self.frames) - 1)))

    def drawDiagram(self, width):
        ''' step diagram: one row per leg (number = key), dark = swing (up), white = stance (down) '''
        height = self.ROW * len(self.order) + 50
        bar = np.full((height, width, 3), 235, np.uint8)
        end_x = self.frameToX(len(self.frames) - 1, width)
        for row, leg in enumerate(self.order):
            y = 6 + row * self.ROW
            current = leg == self.leg
            cv2.putText(bar, str(row + 1) + ' ' + leg, (6, y + 18), FONT, 0.65, BLUE if current else DARK,
                        2 if current else 1, cv2.LINE_AA)
            marks = self.feet.get(leg, [])
            cv2.rectangle(bar, (self.LEFT, y), (end_x, y + self.ROW - 4),
                          (255, 255, 255) if marks else (215, 215, 215), -1)
            for i, (t, kind) in enumerate(marks):  # swing = from an up to the next down
                if kind == 'u':
                    following = [m for m in marks[i + 1:] if m[1] == 'd']
                    a = self.frameToX(self.frameOf(t), width)
                    b = self.frameToX(self.frameOf(following[0][0]), width) if following else end_x
                    cv2.rectangle(bar, (a, y), (max(b, a + 1), y + self.ROW - 4), SWING, -1)
            if current:
                for t, kind in marks:
                    x = self.frameToX(self.frameOf(t), width)
                    cv2.line(bar, (x, y - 2), (x, y + self.ROW - 2), GREEN if kind == 'd' else ORANGE, 3)
                cv2.rectangle(bar, (self.LEFT - 2, y - 2), (end_x + 2, y + self.ROW - 2), BLUE, 3)
                nxt = self.predictNext()
                if nxt is not None:
                    x = self.frameToX(nxt[0], width)
                    for yy in range(y - 2, y + self.ROW - 2, 6):
                        cv2.line(bar, (x, yy), (x, yy + 3), BLUE, 3)
        for leg, t, _ in self.flags:  # things to check: a magenta triangle at the top of the leg's row
            if leg in self.order:
                y = 6 + self.order.index(leg) * self.ROW
                x = self.frameToX(self.frameOf(t), width)
                cv2.fillPoly(bar, [np.array([(x - 9, y - 4), (x + 9, y - 4), (x, y + 11)], np.int32)], CHECK)
                cv2.polylines(bar, [np.array([(x - 9, y - 4), (x + 9, y - 4), (x, y + 11)], np.int32)], True, DARK, 1)
        for leg, t, _ in self.checked:  # checked (k): just the outline
            if leg in self.order:
                y = 6 + self.order.index(leg) * self.ROW
                x = self.frameToX(self.frameOf(t), width)
                cv2.polylines(bar, [np.array([(x - 9, y - 4), (x + 9, y - 4), (x, y + 11)], np.int32)], True, CHECK, 2)
        x = self.frameToX(self.position, width)
        cv2.line(bar, (x, 2), (x, height - 40), RED, 3)
        y, x = height - 12, 10
        for color, text in [(SWING, 'swing'), ((255, 255, 255), 'stance'), (GREEN, 'down'),
                            (ORANGE, 'up'), (BLUE, 'next expected'), (RED, 'now'), (CHECK, 'check (c)'),
                            ((215, 215, 215), 'not tracked')]:
            cv2.rectangle(bar, (x, y - 17), (x + 22, y + 1), color, -1)
            cv2.rectangle(bar, (x, y - 17), (x + 22, y + 1), (150, 150, 150), 1)
            cv2.putText(bar, text, (x + 28, y), FONT, 0.6, DARK, 1, cv2.LINE_AA)
            x += 28 + cv2.getTextSize(text, FONT, 0.6, 1)[0][0] + 24
        return bar

    # ---- input
    def onMouse(self, event, x, y, flags, param):
        x, y = x / self.ui, y / self.ui  # screen pixels to points
        if event == cv2.EVENT_LBUTTONDOWN or (event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON):
            if y >= self.banner_height + self.picture_height:
                self.playing = False
                self.goTo(self.xToFrame(x, self.width))

    def onKey(self, key):
        ''' returns True to quit '''
        char = chr(key) if 0 < key < 256 else ''
        if key in ARROWS['right'] or char in ['n', '.']:
            self.playing = False
            self.goTo(self.position + 1)
        elif key in ARROWS['left'] or char in ['p', ',']:
            self.playing = False
            self.goTo(self.position - 1)
        elif key in ARROWS['up'] or char == 'f':
            self.goTo(self.position + 5)
        elif key in ARROWS['down']:
            self.goTo(self.position - 5)
        elif char == 'b':
            self.goTo(0)
        elif char == 'e':
            self.goTo(len(self.frames) - 1)
        elif char == ' ':
            self.playing = not self.playing
        elif char == '[':
            self.speed_index = max(0, self.speed_index - 1)
        elif char == ']':
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
        elif char in ['d', 'u']:
            self.playing = False
            self.mark(char)
        elif char == 'x':
            self.deleteMark()
        elif char == 'i':
            self.startInsert()
        elif char == 'j':
            self.playing = False
            self.jump()
        elif char == 'c':
            self.nextFlag()
        elif char == 'k':
            self.toggleChecked()
        elif char.isdigit() and 1 <= int(char) <= len(self.order):
            self.chooseLeg(self.order[int(char) - 1])
        elif key == 9:  # Tab
            todo = [leg for leg in self.order if not self.feet.get(leg) and leg != self.leg]
            i = self.order.index(self.leg)
            self.chooseLeg(todo[0] if todo else self.order[(i + 1) % len(self.order)])
        elif char == 'v':
            if self.centers is None:
                self.message = 'no tracking data for this clip, so no rotated view'
            else:
                self.rotated = not self.rotated
        elif char == 'z':
            self.zoom_index = (self.zoom_index + 1) % len(ZOOMS)
        elif char == 's':
            self.unsaved = True
            self.save()
        elif char == 'h':
            self.show_help = not self.show_help
        elif char == 'q' or key == 27:
            return True
        return False

    def run(self):
        cv2.namedWindow(self.window)
        placeWindow(self.window)
        cv2.setMouseCallback(self.window, self.onMouse)
        marks = self.marks()
        self.goTo(self.frameOf(marks[-1][0]) if marks else 0)
        self.message = 'tracking ' + self.leg + ('  (' + str(len(marks)) + ' marks so far)' if marks else '') + \
                       '      h = all keys'
        while True:
            self.draw()
            delay = max(1, int(1000 / (self.fps * SPEEDS[self.speed_index]))) if self.playing else 0
            key = cv2.waitKeyEx(delay)
            if key == -1:
                if self.playing:
                    if self.position >= len(self.frames) - 1:
                        self.playing = False
                    else:
                        self.goTo(self.position + 1)
                continue
            if self.onKey(key) and self.save():   # not saved: the window stays open
                break
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        return self.feet

def sheetSpan(excel_file, name):
    '''
    (first, last) time of the marks in a steptracking sheet; if it has no marks yet,
    the whole seconds in its name. None if neither can be read.
    '''
    df = loadSheet(excel_file, name)
    marks = []
    if df is not None and 'times' in df.columns:
        marks = [float(x) for t in df['times'].dropna() for x in str(t).split()]
    if marks:
        return min(marks), max(marks)
    try:
        a, b = [float(x) for x in name.split('_', 1)[1].split('-')]
    except ValueError:
        return None
    return a, b

def existingSheet(excel_file, start, end, sheet):
    '''
    If this bout has no sheet yet but an existing steptracking sheet covers it (for example
    after the cruise bouts were redefined, which can change the whole seconds in the name),
    use that sheet, and widen the window so all of its marks can be seen.
    "Covers" is judged from the times of the marks in the sheet, not from its name: at least
    half of this bout must lie within the marked span. A sheet for a neighbouring bout (e.g.
    steptracking_0-3 when this bout is 3.7-7.0 s) is not reused.
    Returns (start, end, sheet).
    '''
    try:
        names = gaitFunctions.excelFile(excel_file).sheet_names
    except (FileNotFoundError, ValueError):
        return start, end, sheet
    if sheet in names:
        return start, end, sheet
    best, best_overlap, best_span = None, 0, None
    for name in names:
        if not name.startswith('steptracking_'):
            continue
        span = sheetSpan(excel_file, name)
        if span is None:
            continue
        overlap = min(end, span[1]) - max(start, span[0])
        if overlap > best_overlap:
            best, best_overlap, best_span = name, overlap, span
    if best is None or best_overlap < 0.5 * (end - start):
        return start, end, sheet
    start, end = min(start, best_span[0]), max(end, best_span[1])
    print('... using the existing sheet ' + best + ' (it covers this bout); window ' +
          str(round(start, 3)) + '-' + str(round(end, 3)) + ' s')
    return start, end, best

#### main ####################################################################

def openBout(movie_file, bout=None, sheet=None, stepperClass=FrameStepper):
    '''
    Read a bout of a clip and make its stepping window: a stepperClass, ready to run; None if the clip has no path yet.
    bout : (start, end) in seconds;  None = choose a cruise bout here
    sheet : the sheet with the marks;  None = the bout's steptracking sheet
    '''
    excel_exists, excel_file = gaitFunctions.checkForExcel(movie_file)
    path_stats = gaitFunctions.loadPathStats(movie_file) if excel_exists else {}
    pathtracking = loadSheet(excel_file, 'pathtracking') if excel_exists else None
    if pathtracking is None or len(path_stats) == 0:
        print('No path data for ' + movie_file + ': run autoTracker.py (and analyzeTrack.py) first')
        return None

    all_times = pathtracking['times'].values.astype(float)
    if bout is None:
        start, end = chooseBout(path_stats, all_times)
    else:
        start, end = float(bout[0]), float(bout[1])
        print('Tracking ' + str(start) + '-' + str(end) + ' s')
    if sheet is None:
        sheet = 'steptracking_' + str(int(start)) + '-' + str(int(end))
        start, end, sheet = existingSheet(excel_file, start, end, sheet)
    in_bout = np.where((all_times >= start - 1e-6) & (all_times <= end + 1e-6))[0]
    first, last = int(in_bout[0]), int(in_bout[-1])
    times = all_times[first:last + 1]

    centers, angles, body_length = viewGeometry(pathtracking, path_stats, first, last)

    legs = gaitFunctions.getLegNames(gaitFunctions.getNumFeet(movie_file, excel_file))
    frames = Frames(movie_file, first, last)
    if len(frames) < len(times):
        times = times[:len(frames)]
        if centers is not None:
            centers, angles = centers[:len(frames)], angles[:len(frames)]

    species = (gaitFunctions.loadIdentityInfo(movie_file, excel_file) or {}).get('species', 'tardigrade')
    coordinated_legs, _ = gaitFunctions.getLegLists(species)
    coordinated_legs = [leg for leg in coordinated_legs if leg in legs] or legs
    return stepperClass(movie_file, excel_file, sheet, legs, times, frames, centers, angles, body_length,
                        coordinated_legs)

def main(movie_file, resize=100, bout=None):
    '''
    Track the steps of the legs in a clip. (resize is no longer used: it is kept so
    scripts that call main(movie_file, resize) still work.)
    bout : (start, end) in seconds, e.g. from the step tracking plan (cruiseSummaries);
           None = choose a cruise bout here
    '''
    stepper = openBout(movie_file, bout)
    if stepper is None:
        return
    excel_file, sheet = stepper.excel_file, stepper.sheet
    feet = stepper.run()

    done = [leg for leg in stepper.order if feet.get(leg)]
    todo = [leg for leg in stepper.order if leg not in done]
    print('\nLegs tracked: ' + (', '.join(done) if done else 'none'))
    print(('Still to do:  ' + ', '.join(todo)) if todo else 'All legs tracked: run analyzeSteps.py next')
    if stepper.flags:
        print('To check (c in frameStepper goes to each one):')
        for leg, t, text in stepper.flags:
            print('  {:3s} {:7.3f} s  {}'.format(leg, t, text))
    print('Saved in ' + excel_file + ', sheet ' + sheet)

    # length of the rear legs (leg4Length.py): once all legs are tracked, if this clip has none yet
    if not todo and MEASURE_LEGS:
        try:
            import leg4Length
            automatic = leg4Length.isAutomatic(movie_file)   # these are marked in one clip per animal: trackBatch step m
            if not leg4Length.measured(excel_file, automatic):
                print('\nNo leg 4 length for this clip yet: starting leg4Length')
                leg4Length.measureClips([movie_file], 'auto' if automatic else 'hand')
        except Exception as problem:  # the step tracking is saved already
            print('(leg4Length did not run: ' + str(problem) + ')')

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        main(gaitFunctions.selectFile(['mp4', 'mov']))
