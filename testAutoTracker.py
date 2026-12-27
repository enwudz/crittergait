#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created Nov 2026

@author: iwoods

Regression test for autoTracker.py

usage: python testAutoTracker.py clip.mp4 [keep]

Give it a clip with ONE animal that tracks cleanly (a few seconds is plenty).
It tracks that clip, then makes harder versions of it and checks that
autoTracker still follows the same path:

    original        the clip as it is
    specks          small debris drifting around, one piece crossing the animal
    lookalike_far   animal-sized debris drifting sideways, away from the animal
    lookalike_cross animal-sized debris drifting across the animal mid-clip
    low_contrast    animal 35% as different from the background
    high_contrast   animal twice as different from the background
    noisy           random pixel noise added to every frame
    flicker         overall brightness dims by up to 20% and back, once per second
                    (dimming only: brightening a nearly white background just saturates it)
    edge            picture cropped so the animal walks out of view at the end of the clip
                    (through the top, bottom, left or right: whichever way its head moves most)

A version PASSES if no frame marked 'ok' is more than 0.1 body lengths away
from the original track, and the median distance over ALL frames is under
0.05 body lengths (so the track is on the animal even where frames are flagged)
(for 'edge': frames where the animal is partly out of view must be flagged).

Everything happens in a temporary folder that is deleted at the end
(add 'keep' to keep it and look at the videos and excel files).
Takes about 15 seconds per version for a 5-second clip.

Note: 'truth' is autoTracker's own track of the original clip, so this checks
that the tracker is CONSISTENT when the video gets harder, and catches changes
that break it. It does not check that the original track is right; look at that
one yourself (playback, or plotClip).
"""

import sys
import os
import io
import shutil
import tempfile
import contextlib
import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import autoTracker

MAX_SECONDS = 10  # only use the first 10 seconds of the clip

def main(clip, keep=False):
    clip = os.path.abspath(clip)
    workdir = tempfile.mkdtemp(prefix='autoTracker_test_')
    print('Testing autoTracker with ' + os.path.basename(clip))
    print('... working in ' + workdir)
    start_dir = os.getcwd()
    try:
        os.chdir(workdir)
        writeClip(clip, 'original.mp4')
        truth, log = runTracker('original.mp4')
        if truth is None:
            print(log)
            sys.exit('Tracking failed on the original clip, so there is nothing to compare to')
        body_length = np.median(truth['lengths'])
        print('... original: ' + str(len(truth)) + ' frames, animal ' + str(int(body_length)) + ' pixels long, ' +
              'confidence ' + str(confidence(truth)) + '%\n')

        results = []
        for name, make in versions(clip, truth).items():
            make(name + '.mp4')
            tracked, log = runTracker(name + '.mp4')
            results.append(score(name, tracked, truth, body_length, log))
            print(results[-1]['line'], flush=True)

        n_pass = sum(r['pass'] for r in results)
        print('\n' + str(n_pass) + ' of ' + str(len(results)) + ' versions passed')
        if keep:
            print('... files kept in ' + workdir)
    finally:
        os.chdir(start_dir)
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)

def runTracker(movie):
    ''' run autoTracker quietly; return the pathtracking dataframe (or None) and the printed log '''
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        df = autoTracker.main(movie, showTracking=False, ask_if_unsure=False, analyze=False, redo='always')
    return df, log.getvalue()

def confidence(df):
    return round(100 * np.mean(df['tracking_status'] == 'ok'), 1)

def score(name, df, truth, body_length, log):
    threshold = ''
    for line in log.splitlines():
        if '-> using' in line:
            threshold = line.split('-> using')[1].strip()
    if df is None:
        return {'pass': False, 'line': name.ljust(16) + ' FAIL: tracking failed'}
    tx, ty = truth['xcoords'].values, truth['ycoords'].values
    if name == 'edge':  # the crop moves the picture's origin
        tx, ty = tx - EDGE['dx'], ty - EDGE['dy']
    err = np.hypot(df['xcoords'].values - tx, df['ycoords'].values - ty) / body_length
    ok = (df['tracking_status'] == 'ok').values
    bad_but_ok = int(np.sum(ok & (err > 0.1)))
    median_err = np.median(err)
    passed = bad_but_ok == 0 and median_err < 0.05
    extra = ''
    if name == 'edge':
        # frames where the original animal outline would reach past the crop line must be flagged
        # head and tail are estimated (centroid +- half the body length along the body axis), so they
        # must be past the crop line by more than EDGE_TOLERANCE body lengths to count as out of view
        head_x, head_y = truth['head_x'].values - EDGE['dx'], truth['head_y'].values - EDGE['dy']
        tail_x, tail_y = 2 * tx - head_x, 2 * ty - head_y
        margin = EDGE_TOLERANCE * body_length
        out_of_view = ((np.minimum(head_x, tail_x) < -margin) | (np.minimum(head_y, tail_y) < -margin) |
                       (np.maximum(head_x, tail_x) > EDGE['width'] + margin) |
                       (np.maximum(head_y, tail_y) > EDGE['height'] + margin))
        missed = int(np.sum(out_of_view & ok))
        passed = passed and missed == 0 and np.sum(out_of_view) > 0
        extra = ', partly out of view ' + str(int(np.sum(out_of_view))) + ' (flagged ' + str(int(np.sum(out_of_view & ~ok))) + ')'
    statuses = df['tracking_status'].value_counts()
    flagged = ', '.join(s + ' ' + str(c) for s, c in statuses.items() if s != 'ok')
    line = (name.ljust(16) + (' PASS ' if passed else ' FAIL ') +
            'threshold ' + str(threshold).rjust(2) + ', confidence ' + str(confidence(df)).rjust(5) + '%' +
            ', median error ' + str(round(median_err, 3)) + ' BL' +
            ', ok frames >0.1 BL off: ' + str(bad_but_ok) + extra +
            ('  [' + flagged + ']' if flagged else ''))
    return {'pass': passed, 'line': line}

#### making the test videos ##################################################

def readFrames(clip):
    vid = cv2.VideoCapture(clip)
    fps = vid.get(5)
    frames = []
    while len(frames) < MAX_SECONDS * fps:
        ret, frame = vid.read()
        if not ret:
            break
        frames.append(frame)
    vid.release()
    return frames, fps

def writeFrames(name, frames, fps):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        out.write(f)
    out.release()

def writeClip(clip, name, change=None):
    frames, fps = readFrames(clip)
    if change is not None:
        frames = [change(f, i) for i, f in enumerate(frames)]
    writeFrames(name, frames, fps)

def drawBlob(img, cx, cy, half_length, half_width, angle, rng, shade=60):
    ''' irregular, textured dark blob (fake debris) '''
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = 1 + 0.15 * np.sin(3 * t + half_length)
    x, y = half_length * r * np.cos(t), half_width * r * np.sin(t)
    c, s = np.cos(angle), np.sin(angle)
    pts = np.column_stack([cx + x * c - y * s, cy + x * s + y * c]).astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    texture = rng.integers(-25, 25, img.shape[:2]).astype(np.int16)
    dark = (img.astype(np.int16) - shade + texture[..., None]).clip(0, 255).astype(np.uint8)
    img[mask > 0] = dark[mask > 0]
    return img

EDGE = {'dx': 0, 'dy': 0, 'width': 0, 'height': 0}  # the edge crop: origin shift and size, set in versions()
EDGE_TOLERANCE = 0.02  # body lengths: how far past the crop line the estimated head or tail must be to count

def versions(clip, truth):
    rng = np.random.default_rng(1)
    frames, fps = readFrames(clip)
    n = len(frames)
    height, width = frames[0].shape[:2]
    background = autoTracker.makeBackground('original.mp4').astype(np.float32)[..., None]

    xy = truth[['xcoords', 'ycoords']].values.astype(float)
    L = np.median(truth['lengths'])
    W = np.median(truth['widths'])
    step = np.median(np.linalg.norm(np.diff(xy, axis=0), axis=1)) + 1  # animal speed, pixels / frame
    path = xy[-1] - xy[0]
    path_dir = path / (np.linalg.norm(path) + 1e-9)
    across = np.array([-path_dir[1], path_dir[0]])  # perpendicular to the animal's path
    mid = n // 2

    # far corner for the far lookalike
    corners = np.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]) * [width, height]
    far_corner = corners[np.argmax([np.min(np.linalg.norm(xy - c, axis=1)) for c in corners])]
    to_center = np.array([width / 2, height / 2]) - far_corner
    drift = to_center / (np.linalg.norm(to_center) + 1e-9)
    far_angle = np.arctan2(drift[1], drift[0]) + np.pi / 2  # long axis sideways to its drift

    speck_size = np.sqrt(0.08) * np.array([L / 2, W / 2]) * 1.5
    specks = [(rng.uniform(0, width), rng.uniform(0, height), rng.uniform(-1, 1, 2) * step * 1.5) for _ in range(4)]

    # crop for the edge test: the animal's front end walks off the side of the picture that its
    # head moves toward most (top, bottom, left or right), a quarter body length before the end
    head_x, head_y = truth['head_x'].values.astype(float), truth['head_y'].values.astype(float)
    top, bottom, left, right = 0, height, 0, width
    if abs(head_y[-1] - head_y[0]) >= abs(head_x[-1] - head_x[0]):
        if head_y[-1] < head_y[0]:
            top = int(min(head_y[-1] + 0.25 * L, height - 10))      # walking up
        else:
            bottom = int(max(head_y[-1] - 0.25 * L, 10))            # walking down
    else:
        if head_x[-1] < head_x[0]:
            left = int(min(head_x[-1] + 0.25 * L, width - 10))      # walking left
        else:
            right = int(max(head_x[-1] - 0.25 * L, 10))             # walking right
    EDGE.update(dx=left, dy=top, width=right - left, height=bottom - top)
    crop = lambda f: f[top:bottom, left:right]

    def specks_fn(f, i):
        for x0, y0, v in specks:
            f = drawBlob(f, x0 + v[0] * i, y0 + v[1] * i, speck_size[0], speck_size[1], 0.5, rng)
        cx, cy = xy[mid] + across * step * 1.5 * (i - mid)
        return drawBlob(f, cx, cy, speck_size[0], speck_size[1], 0.3, rng)

    def far_fn(f, i):
        cx, cy = far_corner + drift * step * i
        return drawBlob(f, cx, cy, L / 2 * 0.95, W / 2, far_angle, rng)

    def cross_fn(f, i):
        cx, cy = xy[mid] + across * step * 1.5 * (i - mid)
        return drawBlob(f, cx, cy, L / 2 * 0.95, W / 2, np.arctan2(path_dir[1], path_dir[0]), rng)

    def contrast(k):
        return lambda f, i: (background + k * (f.astype(np.float32) - background)).clip(0, 255).astype(np.uint8)

    def noisy_fn(f, i):
        return (f.astype(np.float32) + rng.normal(0, 8, f.shape[:2])[..., None]).clip(0, 255).astype(np.uint8)

    def flicker_fn(f, i):
        return (f.astype(np.float32) * (1 - 0.1 * (1 - np.cos(2 * np.pi * i / fps)))).clip(0, 255).astype(np.uint8)

    def edge_maker(name):
        writeFrames(name, [crop(f) for f in frames], fps)

    return {'original': lambda name: writeClip(clip, name),
            'specks': lambda name: writeClip(clip, name, specks_fn),
            'lookalike_far': lambda name: writeClip(clip, name, far_fn),
            'lookalike_cross': lambda name: writeClip(clip, name, cross_fn),
            'low_contrast': lambda name: writeClip(clip, name, contrast(0.35)),
            'high_contrast': lambda name: writeClip(clip, name, contrast(2.0)),
            'noisy': lambda name: writeClip(clip, name, noisy_fn),
            'flicker': lambda name: writeClip(clip, name, flicker_fn),
            'edge': edge_maker}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python testAutoTracker.py clip.mp4 [keep]')
    main(sys.argv[1], keep=(len(sys.argv) > 2 and sys.argv[2] == 'keep'))
