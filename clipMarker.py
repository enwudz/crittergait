#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created Nov 2026

@author: iwoods

Mark where the clips are in an original video, by watching it, then cut the clips.
Replaces timeStamper + typing clip times into the excel file.

usage:
    python clipMarker.py                 choose an original video in this folder
    python clipMarker.py movie.mp4       this video

1. The video is analyzed once (about 20 s per minute of video; saved in clip_marker_cache/
   so opening it again is quick), and clips are SUGGESTED:
     - a clip starts when the background is still again after the stage was moved
       (or the focus changed), with the animal fully in view
     - a clip ends when the animal first touches an edge of the picture,
       or when the background starts moving again
2. Check the clips one at a time. Each clip plays from its start to its end.
     Enter    the clip is OK: mark it checked, go to the next clip that is not checked
     [ ]      move the start / end of this clip to here
     j        jump to the end of this clip (paused), to check that the background has not
              moved and the animal is fully in view; j again jumps back to its start
     x        delete this clip (u = undo)        a   add a clip here (between clips)
3. c cuts the clips (splitMovie): the video and its excel file go to original_videos/
   and then video_archive/, the clips go to tracking_in_progress/.
   w saves the clip times only (cut later with splitMovie). q quits without saving.

other keys:
    space        play / pause              + / -    faster / slower playback
    left right   back / forward 1 frame    down up  back / forward 1 second  (or , .  b f)
    n / p        next / previous clip      r        replay this clip
    h            show all the keys
    click or drag on the timeline to go to that time (clicking a clip picks it)
"""

import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
from windowTools import windowSpace, placeWindow, uiScale, fitWidth, wrapText

CACHE_FOLDER = 'clip_marker_cache'
CACHE_VERSION = 2            # change when the suggestions change, so old caches are not used
MIN_CLIP_SECONDS = 2.5       # shorter clips are not suggested (splitMovie drops them too)
ANALYSIS_WIDTH = 300         # frames are analyzed at about this width (pixels)

#### analysis: suggest clips #################################################

def analyzeVideo(movie_file):
    '''
    One pass through the video, keeping small grayscale frames (about 300 pixels wide).
    Returns frames, fps
    '''
    vid = cv2.VideoCapture(movie_file)
    fps = vid.get(cv2.CAP_PROP_FPS)
    total = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = min(1.0, ANALYSIS_WIDTH / vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    frames = []
    report_every = max(1, total // 10)
    while True:
        ok, frame = vid.read()
        if not ok:
            break
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if len(frames) % report_every == 0:
            print('    analyzing: frame ' + str(len(frames)) + ' of ' + str(total), flush=True)
    vid.release()
    return np.array(frames), fps

def backgroundChange(frames, window=10, gap=3):
    '''
    For each frame: how different the background is AFTER this moment compared to BEFORE it.
    Average picture over `window` frames before vs. after (skipping `gap` frames each side),
    brightness matched; 75th percentile of the difference (a walking animal changes only a
    small part of the picture, so it hardly counts; a stage move or refocus changes most of it).
    '''
    f = frames.astype(np.float32)
    levels = np.median(f[:, ::4, ::4].reshape(len(f), -1), axis=1)
    f = f - levels[:, None, None]
    n = len(f)
    cumulative = np.cumsum(np.concatenate([np.zeros((1,) + f.shape[1:], np.float32), f]), axis=0)
    out = np.zeros(n)
    for t in range(window + gap, n - window - gap):
        before = (cumulative[t - gap] - cumulative[t - gap - window]) / window
        after = (cumulative[t + gap + window] - cumulative[t + gap]) / window
        out[t] = np.percentile(np.abs(after - before)[::2, ::2], 75)
    return out

def backgroundMotion(frames, lag=3):
    '''
    For each frame: how much the background moved since `lag` frames before.
    Mean of the smallest 70% of the pixel differences (blurred, brightness matched),
    so a walking animal hardly counts. About 0.05 to 0.07 when the stage is still.
    '''
    motion = np.zeros(len(frames))
    previous = []
    for t, frame in enumerate(frames):
        f = cv2.GaussianBlur(frame.astype(np.float32), (5, 5), 0)
        f -= f[::4, ::4].mean()
        if t >= lag:
            d = np.sort(np.abs(f - previous[t - lag])[::2, ::2].ravel())
            motion[t] = d[:int(0.7 * len(d))].mean()
        previous.append(f)
    return motion

def movingFrames(change, motion, change_threshold=1.3, min_frames=8, join_gap=3):
    '''
    frames when the background is moving or changing: a big change (stage moved, refocus),
    or drift (still settling after a move) lasting at least `min_frames` frames.
    Shorter blips are flicker or the video compression, not movement.
    '''
    motion_threshold = max(0.1, 2 * np.median(motion))
    drifting = np.zeros(len(motion), bool)
    for start, end in findEvents(motion > motion_threshold, min_frames=min_frames, join_gap=join_gap):
        drifting[start:end + 1] = True
    return (change > change_threshold) | drifting

def findEvents(moving, min_frames=3, join_gap=6):
    '''
    runs of True in `moving` (joining runs less than join_gap frames apart),
    at least min_frames long: (first frame, last frame) pairs
    '''
    events = []
    frames = np.where(moving)[0]
    if len(frames) == 0:
        return events
    start = previous = frames[0]
    for i in list(frames[1:]) + [None]:
        if i is not None and i - previous <= join_gap:
            previous = i
            continue
        if previous - start + 1 >= min_frames:
            events.append((int(start), int(previous)))
        if i is not None:
            start = previous = i
    return events

def stillStretches(events, num_frames, settle=5, min_frames=22):
    ''' stretches of frames between background changes (after `settle` frames to let it settle) '''
    stretches = []
    start = 0
    for a, b in events:
        if a - settle - start >= min_frames:
            stretches.append((start, a - settle))
        start = b + settle
    if num_frames - 1 - start >= min_frames:
        stretches.append((start, num_frames - 1))
    return stretches

def animalInView(frames, start, end, threshold=14):
    '''
    For each frame of a still stretch: is the animal there, and is it touching an edge?
    Background = median of the stretch; animal = largest object that differs from it.
    '''
    stretch = frames[start:end + 1].astype(np.float32)
    levels = np.median(stretch[:, ::4, ::4].reshape(len(stretch), -1), axis=1)
    stretch = stretch - levels[:, None, None]
    background = np.median(stretch[::max(1, len(stretch) // 60)], axis=0)
    height, width = background.shape
    areas, touching = np.zeros(len(stretch)), np.zeros(len(stretch), bool)
    for k, frame in enumerate(stretch):
        mask = cv2.medianBlur((np.abs(frame - background) > threshold).astype(np.uint8) * 255, 5)
        n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            continue
        j = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h, area = stats[j]
        areas[k] = area
        touching[k] = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
    # animal present = largest object at least 0.4% of the picture
    present = areas >= 0.004 * height * width
    return present & ~touching

def suggestClips(frames, change, motion, fps):
    '''
    suggested clips: in each still stretch, each run of frames with the animal fully
    in view and the background not moving, at least MIN_CLIP_SECONDS long.
    Returns events and clips as frame numbers (from 0).
    '''
    moving = movingFrames(change, motion)
    events = findEvents(moving)
    clips = []
    for start, end in stillStretches(events, len(frames)):
        in_view = animalInView(frames, start, end) & ~moving[start:end + 1]
        k = 0
        while k < len(in_view):
            if in_view[k]:
                j = k
                while j < len(in_view) and in_view[j]:
                    j += 1
                if (j - 1 - k) / fps >= MIN_CLIP_SECONDS:
                    clips.append([start + k, start + j - 1])
                k = j
            else:
                k += 1
    return events, clips

def loadOrAnalyze(movie_file):
    ''' suggestions from the cache, or analyze the video (and save to the cache) '''
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    cache = os.path.join(CACHE_FOLDER, stem + '_v' + str(CACHE_VERSION) + '.npz')
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(movie_file):
        data = np.load(cache)
        return [tuple(e) for e in data['events']], [list(c) for c in data['clips']], float(data['fps'])
    print('Analyzing ' + movie_file + ' to suggest clips ...')
    frames, fps = analyzeVideo(movie_file)
    change = backgroundChange(frames)
    motion = backgroundMotion(frames)
    events, clips = suggestClips(frames, change, motion, fps)
    os.makedirs(CACHE_FOLDER, exist_ok=True)
    np.savez(cache, events=np.array(events).reshape(-1, 2), clips=np.array(clips).reshape(-1, 2), fps=fps)
    print('... ' + str(len(clips)) + ' clips suggested')
    return events, clips, fps

#### clip times in the excel file ############################################

def frameToTime(frame_index, fps):
    ''' same timing as splitMovie: the first frame (index 0) is at 1/fps seconds '''
    return round((frame_index + 1) / fps, 3)

def timeToFrame(seconds, fps):
    return max(0, int(round(seconds * fps)) - 1)

def excelFor(movie_file):
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    return os.path.join('original_videos', stem + '.xlsx')

def savedClips(movie_file, fps):
    ''' clips already saved for this video (in original_videos/<video>.xlsx), or None '''
    excel_file = excelFor(movie_file)
    if not os.path.exists(excel_file):
        return None
    try:
        times = pd.read_excel(excel_file, sheet_name='clip times')
    except Exception:
        return None
    clips = [[timeToFrame(s, fps), timeToFrame(e, fps)]
             for s, e in zip(times['Clip Starts'].values, times['Clip Ends'].values)]
    return clips

def saveClipTimes(movie_file, clips, fps):
    '''
    write the clips to the 'clip times' sheet of original_videos/<video>.xlsx
    (making the excel file with its identity sheet, and moving the video to
    original_videos/, the first time). Returns the excel file name (no folder).
    '''
    import timeStamper
    import gaitFunctions
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    excel_name = stem + '.xlsx'
    if not os.path.exists(os.path.join('original_videos', excel_name)):
        if not os.path.exists(excel_name):
            timeStamper.setup_movie(movie_file)  # identity sheet (and default clip times, replaced below)
        gaitFunctions.moveFile(excel_name, 'original_videos')
    if os.path.dirname(movie_file) == '' and os.path.exists(movie_file):
        gaitFunctions.moveFile(movie_file, 'original_videos')
    clips = sorted(clips)
    df = pd.DataFrame({'Clip Starts': [frameToTime(s, fps) for s, e in clips],
                       'Clip Ends': [frameToTime(e, fps) for s, e in clips]})
    with gaitFunctions.excelWriter(os.path.join('original_videos', excel_name), engine='openpyxl',
                        mode='a', if_sheet_exists='replace') as writer:
        df.to_excel(writer, index=False, sheet_name='clip times')
    print('Saved ' + str(len(clips)) + ' clip times in original_videos/' + excel_name)
    return excel_name

#### the video window ########################################################

ARROWS = {  # arrow key codes differ between Mac, Linux and Windows
    'left': [63234, 65361, 2424832], 'right': [63235, 65363, 2555904],
    'up': [63232, 65362, 2490368], 'down': [63233, 65364, 2621440]}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8]

# colors (blue, green, red)
GREEN = (60, 170, 60)
ORANGE = (0, 150, 255)
LIGHT_ORANGE = (150, 210, 255)
GRAY = (150, 150, 150)
DARK = (40, 40, 40)
BLUE = (200, 90, 0)
RED = (0, 0, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX

HELP = ['CHECKING CLIPS',
        '  Enter     clip is OK: mark it checked, play the next clip not checked yet',
        '  j         jump to the end of this clip (j again = back to its start)',
        '  [  ]      move the start / end of this clip to here',
        '  x         delete this clip          u   undo the last delete',
        '  a         add a clip starting here (between clips)',
        '  n  p      next / previous clip      r   replay this clip',
        'MOVING AROUND',
        '  space     play / pause              +  -   faster / slower',
        '  left right   1 frame back / forward (or  ,  . )',
        '  down up      1 second back / forward (or  b  f )',
        '  click or drag on the timeline to go there',
        'WHEN DONE',
        '  c   cut the clips      w   save clip times only      q   quit without saving',
        '                                             h   hide this help']

class ClipMarker:

    BANNER_HEIGHT = 48 + 26 * 4 + 6  # title, 2 lines of keys, 2 lines of messages
    TIMELINE_HEIGHT = 128
    LEFT = 90  # room for the row labels on the timeline

    def __init__(self, movie_file, events, clips, fps, checked=False):
        self.movie_file = movie_file
        self.events = events
        self.clips = [[int(s), int(e), checked] for s, e in sorted(clips)]  # start, end, checked
        self.fps = fps
        self.vid = cv2.VideoCapture(movie_file)
        self.num_frames = int(self.vid.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = self.vid.get(cv2.CAP_PROP_FRAME_WIDTH), self.vid.get(cv2.CAP_PROP_FRAME_HEIGHT)
        # fill the screen: banner on top, video, timeline below
        space_width, space_height = windowSpace()  # the screen less the menu bar, Dock and title bar
        self.ui = uiScale()  # pixels per point: the video is drawn at full screen resolution
        self.width = max(800, space_width)
        max_height = max(300, space_height - self.BANNER_HEIGHT - self.TIMELINE_HEIGHT)
        scale = min(self.width / width, max_height / height)
        self.display_size = (int(width * scale), int(height * scale))
        self.position = 0          # current frame index
        self.read_position = -1    # index of the last frame read from the video
        self.frame = None
        self.playing = False
        self.stop_at = None        # pause when playback reaches this frame (end of a clip)
        self.speed_index = SPEEDS.index(1)
        self.current = 0 if self.clips else None  # the clip being checked
        self.deleted = []          # for undo
        self.show_help = False
        self.message = ''
        self.changed = False
        self.dragging = False
        self.window = 'clipMarker: ' + os.path.basename(movie_file)

    # ---- reading frames
    def readFrame(self, index):
        index = int(min(max(index, 0), self.num_frames - 1))
        if index != self.read_position + 1:
            self.vid.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.vid.read()
        if ok:
            self.frame = frame
            self.read_position = index
        self.position = index
        here = self.clipAt(index)
        if here is not None:
            self.current = here

    def goTo(self, index):
        ''' jump somewhere (stops playback) '''
        self.playing = False
        self.stop_at = None
        self.readFrame(index)

    def skipTo(self, index):
        ''' for fast playback: skip frames without decoding them into pictures '''
        index = int(min(index, self.num_frames - 1))
        while self.read_position + 1 < index:
            if not self.vid.grab():
                break
            self.read_position += 1
        self.readFrame(index)

    def playClip(self, k):
        ''' play clip k from its start, pausing at its end '''
        self.current = k
        self.readFrame(self.clips[k][0])
        self.playing = True
        self.stop_at = self.clips[k][1]

    # ---- clips
    def time(self, index):
        return frameToTime(index, self.fps)

    def clipAt(self, index):
        for k, (s, e, checked) in enumerate(self.clips):
            if s <= index <= e:
                return k
        return None

    def numChecked(self):
        return sum(c[2] for c in self.clips)

    def limits(self, k):
        ''' how far clip k can stretch: from just after the previous clip to just before the next '''
        s, e = self.clips[k][:2]
        before = [c[1] for j, c in enumerate(self.clips) if j != k and c[1] < s]
        after = [c[0] for j, c in enumerate(self.clips) if j != k and c[0] > e]
        return (max(before) + 1 if before else 0), (min(after) - 1 if after else self.num_frames - 1)

    # ---- drawing
    def draw(self):
        k = self.ui
        size = (int(round(self.display_size[0] * k)), int(round(self.display_size[1] * k)))
        picture = cv2.resize(self.frame, size, interpolation=cv2.INTER_AREA)
        here = self.clipAt(self.position)
        if here is not None:  # border: orange = clip not checked yet, green = checked
            cv2.rectangle(picture, (0, 0), (picture.shape[1] - 1, picture.shape[0] - 1),
                          GREEN if self.clips[here][2] else ORANGE, int(10 * k))
        pixels = int(round(self.width * k))
        left = (pixels - picture.shape[1]) // 2
        picture = cv2.copyMakeBorder(picture, 0, 0, left, pixels - picture.shape[1] - left,
                                     cv2.BORDER_CONSTANT, value=(255, 255, 255))
        if self.show_help:
            self.drawHelp(picture, k)
        width = self.width
        screen = np.vstack([fitWidth(self.drawBanner(width, here), pixels, k), picture,
                            fitWidth(self.drawTimeline(width), pixels, k)])
        cv2.imshow(self.window, screen)

    def drawBanner(self, width, here):
        banner = np.full((self.BANNER_HEIGHT, width, 3), 255, np.uint8)
        n = len(self.clips)
        if here is not None:
            s, e, checked = self.clips[here]
            title = 'CLIP ' + str(here + 1) + ' of ' + str(n) + ':  ' + ('checked' if checked else 'NOT CHECKED YET')
            color = GREEN if checked else ORANGE
            hint = ('Enter = OK, go to next     j = jump to end / start     [ ] = move start / end here     x = delete     h = all keys     q = quit'
                    if not checked else 'n = next clip     [ ] = move start / end here     x = delete     c = cut clips     h = all keys     q = quit')
        else:
            title = 'between clips'
            color = GRAY
            hint = 'a = add a clip starting here     n / p = next / previous clip     h = all keys     q = quit'
            if self.current is not None and self.current < n:
                hint = '[ ] = move clip ' + str(self.current + 1) + "'s start / end here     " + hint
        if n and self.numChecked() == n:
            hint = 'All clips checked!   c = cut the clips     w = save clip times only     q = quit'
        cv2.putText(banner, title, (14, 36), FONT, 1.0, color, 2, cv2.LINE_AA)
        status = '{:.2f} s'.format(self.time(self.position))
        status += ('   playing ' + str(SPEEDS[self.speed_index]) + 'x') if self.playing else '   paused'
        status += '      checked ' + str(self.numChecked()) + ' of ' + str(n)
        size = cv2.getTextSize(status, FONT, 0.65, 2)[0][0]
        cv2.putText(banner, status, (width - size - 14, 34), FONT, 0.65, DARK, 2, cv2.LINE_AA)
        y = 48
        for line in wrapText(hint, width - 28, 0.62)[:2]:
            y += 26
            cv2.putText(banner, line, (14, y), FONT, 0.62, DARK, 1, cv2.LINE_AA)
        for line in wrapText(self.message, width - 28, 0.62, 2)[:2]:
            y += 26
            cv2.putText(banner, line, (14, y), FONT, 0.62, BLUE, 2, cv2.LINE_AA)
        return banner

    def drawHelp(self, picture, k=1):
        ''' k = pixels per point '''
        top, line = 20, 30
        right = min(picture.shape[1] - 20 * k, 900 * k)
        cv2.rectangle(picture, (int(20 * k), int(top * k)), (int(right), int((top + line * len(HELP) + 20) * k)), DARK, -1)
        for i, text in enumerate(HELP):
            bold = not text.startswith(' ')
            cv2.putText(picture, text, (int(40 * k), int((top + 30 + line * i) * k)), FONT, 0.68 * k,
                        (120, 220, 255) if bold else (255, 255, 255), int((2 if bold else 1) * k), cv2.LINE_AA)

    def frameToX(self, index, width):
        return int(self.LEFT + (width - self.LEFT - 12) * index / max(self.num_frames - 1, 1))

    def xToFrame(self, x, width):
        return int(round((x - self.LEFT) / max(width - self.LEFT - 12, 1) * (self.num_frames - 1)))

    def drawTimeline(self, width):
        bar = np.full((self.TIMELINE_HEIGHT, width, 3), 240, np.uint8)
        x0, x1 = self.frameToX(0, width), self.frameToX(self.num_frames - 1, width)
        # row 1: when the background is moving (stage moved)
        cv2.putText(bar, 'stage', (10, 22), FONT, 0.5, DARK, 1, cv2.LINE_AA)
        cv2.rectangle(bar, (x0, 10), (x1, 24), (255, 255, 255), -1)
        for a, b in self.events:
            cv2.rectangle(bar, (self.frameToX(a, width), 10), (self.frameToX(b, width) + 1, 24), GRAY, -1)
        # row 2: the clips, numbered
        cv2.putText(bar, 'clips', (10, 54), FONT, 0.5, DARK, 1, cv2.LINE_AA)
        cv2.rectangle(bar, (x0, 32), (x1, 70), (255, 255, 255), -1)
        for k, (s, e, checked) in enumerate(self.clips):
            a, b = self.frameToX(s, width), max(self.frameToX(e, width), self.frameToX(s, width) + 2)
            cv2.rectangle(bar, (a, 34), (b, 68), GREEN if checked else LIGHT_ORANGE, -1)
            label = str(k + 1)
            size = cv2.getTextSize(label, FONT, 0.5, 1)[0]
            if b - a > size[0] + 4:
                cv2.putText(bar, label, ((a + b - size[0]) // 2, 57), FONT, 0.5,
                            (255, 255, 255) if checked else DARK, 1, cv2.LINE_AA)
            if k == self.current:
                cv2.rectangle(bar, (a - 2, 31), (b + 2, 71), BLUE, 3)
        # time ticks (seconds)
        duration = self.num_frames / self.fps
        step = 5 if duration <= 120 else 10 if duration <= 300 else 30
        for t in np.arange(0, duration + 0.001, step):
            x = self.frameToX(timeToFrame(t, self.fps) if t > 0 else 0, width)
            cv2.line(bar, (x, 70), (x, 76), (90, 90, 90), 1)
            cv2.putText(bar, str(int(t)), (x - 8, 90), FONT, 0.42, (60, 60, 60), 1, cv2.LINE_AA)
        # where we are
        x = self.frameToX(self.position, width)
        cv2.line(bar, (x, 4), (x, 78), RED, 2)
        # legend
        y = 116
        x = 10
        for color, text, outline in [(LIGHT_ORANGE, 'not checked', False), (GREEN, 'checked', False),
                                     (None, 'clip you are on', True), (GRAY, 'stage moving', False),
                                     (RED, 'now', False)]:
            if outline:
                cv2.rectangle(bar, (x, y - 11), (x + 18, y + 1), BLUE, 2)
            else:
                cv2.rectangle(bar, (x, y - 11), (x + 18, y + 1), color, -1)
            cv2.putText(bar, text, (x + 24, y), FONT, 0.48, DARK, 1, cv2.LINE_AA)
            x += 24 + cv2.getTextSize(text, FONT, 0.48, 1)[0][0] + 28
        return bar

    # ---- mouse
    def onMouse(self, event, x, y, flags, param):
        x, y = x / self.ui, y / self.ui  # screen pixels to points
        timeline_top = self.BANNER_HEIGHT + self.display_size[1]
        if event == cv2.EVENT_LBUTTONDOWN and y >= timeline_top:
            self.dragging = True
            self.goTo(self.xToFrame(x, self.width))
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.goTo(self.xToFrame(x, self.width))
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False

    # ---- keys
    def onKey(self, key):
        ''' returns 'quit', 'cut', 'save' or None '''
        char = chr(key) if 0 < key < 256 else ''
        fps = int(round(self.fps))
        if key in ARROWS['left'] or char == ',':
            self.goTo(self.position - 1)
        elif key in ARROWS['right'] or char == '.':
            self.goTo(self.position + 1)
        elif key in ARROWS['down'] or char == 'b':
            self.goTo(self.position - fps)
        elif key in ARROWS['up'] or char == 'f':
            self.goTo(self.position + fps)
        elif char == ' ':
            self.playing = not self.playing
            self.stop_at = None
            if self.playing and self.position >= self.num_frames - 1:
                self.readFrame(0)
        elif char in ['+', '=']:
            self.speed_index = min(self.speed_index + 1, len(SPEEDS) - 1)
        elif char in ['-', '_']:
            self.speed_index = max(self.speed_index - 1, 0)
        elif key in [13, 10]:
            self.clipOK()
        elif char in ['n', 'p']:
            self.nextClip(1 if char == 'n' else -1)
        elif char == 'r' and self.current is not None:
            self.playClip(self.current)
        elif char == 'j':
            self.jumpStartEnd()
        elif char in ['[', ']']:
            self.moveEdge(char)
        elif char == 'x':
            self.deleteClip()
        elif char == 'u':
            self.undoDelete()
        elif char == 'a':
            self.addClip()
        elif char == 'h':
            self.show_help = not self.show_help
        elif char == 'c':
            return 'cut'
        elif char == 'w':
            return 'save'
        elif char == 'q' or key == 27:
            return 'quit'
        return None

    def clipOK(self):
        k = self.clipAt(self.position)
        if k is None:
            k = self.current
        if k is None:
            self.message = 'no clip here: n / p go to a clip, a adds one'
            return
        self.clips[k][2] = True
        self.changed = True
        not_checked = [j for j in range(len(self.clips)) if not self.clips[j][2]]
        if not not_checked:
            self.goTo(self.clips[k][1])
            self.message = 'clip ' + str(k + 1) + ' OK. All clips checked: c = cut them, w = save clip times only'
            return
        following = [j for j in not_checked if j > k] or not_checked
        self.message = 'clip ' + str(k + 1) + ' OK. Playing clip ' + str(following[0] + 1)
        self.playClip(following[0])

    def jumpStartEnd(self):
        '''
        jump (paused) to the end of the clip, to check that the background has not moved
        and the animal is still fully in view; if already at its end, jump back to its start
        '''
        k = self.clipAt(self.position)
        if k is None:
            k = self.current
        if k is None or k >= len(self.clips):
            self.message = 'no clip here: n / p go to a clip'
            return
        s, e = self.clips[k][:2]
        if self.position == e:
            self.goTo(s)
            self.message = ('start of clip ' + str(k + 1) +
                            ': j = end, space = play, r = replay, Enter = OK')
        else:
            self.goTo(e)
            self.message = ('end of clip ' + str(k + 1) + ': background still? animal fully in view?' +
                            '   j = back to start, Enter = OK, [ ] = move start / end, x = delete')
        self.current = k

    def nextClip(self, direction):
        if not self.clips:
            self.message = 'no clips: a adds one'
            return
        if direction > 0:
            later = [k for k, c in enumerate(self.clips) if c[0] > self.position]
            k = later[0] if later else 0
        else:
            earlier = [k for k, c in enumerate(self.clips) if c[1] < self.position]
            k = earlier[-1] if earlier else len(self.clips) - 1
        self.message = 'playing clip ' + str(k + 1)
        self.playClip(k)

    def moveEdge(self, char):
        k = self.clipAt(self.position)
        if k is None:
            k = self.current
        if k is None:
            self.message = 'no clip to change: a adds a clip here'
            return
        low, high = self.limits(k)
        s, e = self.clips[k][:2]
        if not low <= self.position <= high:
            self.message = 'that would overlap another clip'
            return
        if char == '[':
            if self.position >= e:
                self.message = 'the start has to be before the end of the clip'
                return
            self.clips[k][0] = self.position
            self.message = 'clip ' + str(k + 1) + ' now starts at {:.2f} s'.format(self.time(self.position))
        else:
            if self.position <= s:
                self.message = 'the end has to be after the start of the clip'
                return
            self.clips[k][1] = self.position
            self.message = 'clip ' + str(k + 1) + ' now ends at {:.2f} s'.format(self.time(self.position))
        self.current = k
        self.changed = True

    def deleteClip(self):
        k = self.clipAt(self.position)
        if k is None:
            k = self.current
        if k is None or not self.clips:
            self.message = 'no clip to delete'
            return
        self.deleted.append(self.clips.pop(k))
        s, e = self.deleted[-1][:2]
        self.message = 'deleted the clip {:.2f} - {:.2f} s   (u = undo)'.format(self.time(s), self.time(e))
        self.current = None
        self.playing = False
        self.changed = True

    def undoDelete(self):
        if not self.deleted:
            self.message = 'nothing to undo'
            return
        clip = self.deleted.pop()
        if any(c[0] <= clip[1] and clip[0] <= c[1] for c in self.clips):
            self.message = 'cannot undo: another clip is there now'
            self.deleted.append(clip)
            return
        self.clips.append(clip)
        self.clips.sort()
        self.current = self.clips.index(clip)
        self.message = 'brought back clip ' + str(self.current + 1)
        self.goTo(clip[0])

    def addClip(self):
        if self.clipAt(self.position) is not None:
            self.message = 'already in clip ' + str(self.clipAt(self.position) + 1) + ': use [ ] to change it'
            return
        start = self.position
        # until the next stage movement or the next clip, or for 5 s
        ends = [a - 1 for a, b in self.events if a > start] + [c[0] - 1 for c in self.clips if c[0] > start]
        end = min(ends + [self.num_frames - 1, start + int(5 * self.fps)])
        if end <= start:
            self.message = 'no room for a clip here'
            return
        clip = [start, end, False]
        self.clips.append(clip)
        self.clips.sort()
        self.current = self.clips.index(clip)
        self.changed = True
        self.message = 'added clip ' + str(self.current + 1) + ': go to where it should end and press ]'

    def confirm(self, question):
        ''' ask in the message line; y or Enter = yes '''
        self.message = question + '   (y = yes, any other key = no)'
        self.playing = False
        self.draw()
        key = cv2.waitKeyEx(0)
        return key in [13, 10, ord('y'), ord('Y')]

    # ---- main loop
    def run(self):
        ''' returns ('cut' or 'save', clips), or (None, None) if quit '''
        cv2.namedWindow(self.window)
        placeWindow(self.window)
        cv2.setMouseCallback(self.window, self.onMouse)
        if self.clips:
            k = next((j for j, c in enumerate(self.clips) if not c[2]), 0)
            self.playClip(k)
        else:
            self.readFrame(0)
            self.message = 'no clips found: a adds a clip'
        while True:
            self.draw()
            delay = max(1, int(1000 / (self.fps * SPEEDS[self.speed_index]))) if self.playing else 30
            key = cv2.waitKeyEx(delay)
            if key != -1:
                action = self.onKey(key)
                if action == 'quit':
                    if not self.changed or self.confirm('Quit without saving?'):
                        break
                    self.message = ''
                elif action in ['cut', 'save']:
                    result = self.finish(action)
                    if result:
                        return result
            if self.playing:
                speed = SPEEDS[self.speed_index]
                step = int(round(speed)) if speed >= 1 else 1
                target = self.position + step
                if self.stop_at is not None and target >= self.stop_at:
                    self.readFrame(self.stop_at)
                    self.playing = False
                    self.stop_at = None
                    k = self.clipAt(self.position)
                    if k is not None and not self.clips[k][2]:
                        self.message = ('end of clip ' + str(k + 1) +
                                        ': Enter = OK, r = replay, j = jump to start, [ ] = move start / end, x = delete')
                elif target >= self.num_frames:
                    self.playing = False
                else:
                    self.skipTo(target)
        self.close()
        return None, None

    def finish(self, action):
        ''' confirm, then return (action, clips) or None to keep going '''
        clips = [c for c in self.clips if (c[1] - c[0]) / self.fps >= MIN_CLIP_SECONDS]
        short = len(self.clips) - len(clips)
        unchecked = sum(not c[2] for c in clips)
        question = ('Cut ' if action == 'cut' else 'Save the times of ') + str(len(clips)) + ' clips'
        notes = []
        if unchecked:
            notes.append(str(unchecked) + ' not checked yet')
        if short:
            notes.append(str(short) + ' shorter than ' + str(MIN_CLIP_SECONDS) + ' s left out')
        question += (' (' + ', '.join(notes) + ')' if notes else '') + '?'
        if not clips:
            self.message = 'no clips to ' + ('cut' if action == 'cut' else 'save')
            return None
        if self.confirm(question):
            self.close()
            return action, [c[:2] for c in clips]
        self.message = ''
        return None

    def close(self):
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        self.vid.release()

#### starting up #############################################################

def rawVideos():
    ''' movies here that are not clips (no _start-end at the end of the name) '''
    import re
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob('*.' + ext))
    return sorted(m for m in set(movies) if not re.search(r'_[0-9.]+-[0-9.]+$', os.path.splitext(m)[0])
                  and '_timestamps' not in m)

def main(movie_file):
    '''
    Mark the clips in one original video, then cut them. Returns the number of clips cut
    (or saved), or 0 if you quit.
    '''
    if not os.path.exists(movie_file):
        alternative = os.path.join('original_videos', os.path.basename(movie_file))
        if os.path.exists(alternative):
            movie_file = alternative
        else:
            print('Cannot find ' + movie_file)
            return 0
    events, suggested, fps = loadOrAnalyze(movie_file)
    saved = savedClips(movie_file, fps)
    clips = saved if saved else suggested

    marker = ClipMarker(movie_file, events, clips, fps, checked=bool(saved))
    if saved:
        print(str(len(saved)) + ' clips were saved earlier for this video: showing those')
    action, clips = marker.run()
    if action is None:
        print('Quit without saving')
        return 0

    excel_name = saveClipTimes(movie_file, clips, fps)
    if action == 'cut':
        import splitMovie
        splitMovie.main(excel_name, checkClips=False, allow_one_clip=True)
    else:
        print('Cut the clips later with: python splitMovie.py ' + excel_name)
    return len(clips)

if __name__ == "__main__":
    import gaitFunctions
    if len(sys.argv) > 1:
        sys.argv[1] = os.path.abspath(sys.argv[1])  # still found after switching folders
    if not gaitFunctions.checkWorkingFolder():
        sys.exit()
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        videos = rawVideos()
        if len(videos) == 0:
            sys.exit('No original videos here (names without _start-end)')
        main(gaitFunctions.selectOneFromList(videos))
