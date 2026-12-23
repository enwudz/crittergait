#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leg 4 length: the length of each rear (4th pair) leg at full stretch, without its claws.
One measurement per clip, saved in the clip's excel file (sheet leg4_length); combineClips
averages the clips of each animal.

usage (in the folder with the clips; trackBatch step m does the same):
    python leg4Length.py                 every clip here with step tracking and no leg4_length yet
    python leg4Length.py clip.mp4 ...    these clips (measured again if they were done before)
    options:  auto    measure automatically, whatever the taxon
              hand    mark the legs by hand, whatever the taxon

Without an option: automatic for the taxa it was tested on (AUTO_TAXA: H. exemplaris and
Ramazzottius; found in the folder name, clip name or species), by hand for all others.

What is measured (December 2026):
    when    just before the leg lifts off, when it is stretched out the most. Each leg is measured
            on its own, at its own steps
    tip     the end of the leg, where the claws start
    base    three ways:
      beyond the trunk   where the line along the leg meets the still part of the body: the area the
                         animal covers in (nearly) every frame while the trunk is held still, however
                         the legs move. Only automatic, and only for taxa that pull their rear legs
                         in: in Pseudechiniscus the still part covers most of the leg
      beyond the gap     level with the end of the gap between the two rear legs, measured along the
                         leg. Automatic and by hand, so it can be compared between all taxa
      beyond the crease  where the line along the leg crosses the crease between the leg and the body,
                         which often slants up from the gap. Only by hand
    Compare taxa only with the same kind of length.

Automatic: the median over all the steps of each leg in the tracked bouts (3 frames before each
lift-off). Needs clips of about 22 frames per second. A bout in which the body bends too much is
left out.

By hand: up to 3 steps of the left leg, then of the right leg, one leg at a time. For each step:
    1  click where the two rear legs meet: the end of the gap between them. Pseudechiniscus: ignore the
       see-through flap across the gap, and click where the edges of the legs meet behind it
    2  trace the crease where the leg joins the body, across the whole leg. It is often a curve that
       bends in towards the body: follow it with the button held down. No crease to see: just click
    3  drag along the leg, ending where the claws start. Only the tip and the direction count: the
       red dot shows the base, on the crease. The purple dot is level with where the legs meet: that
       length (beyond the gap) is saved too
    Milnesium: the legs lie against each other, so there is no step 1. Start the crease at the inner
    end of the crack between the legs (not the open gap, which ends almost at the claws), and drag
    straight across the leg
    Return   keep it, go to the next step     r  do this one again
    n  another step of this leg               m  this leg cannot be seen: go on with the other leg
    left / right arrow  one frame back / on   z  zoom
    k  skip this clip                         q  quit

Milnesium (HOP_TAXA) often hops: both rear legs lift off together, so just before that both are
stretched. There you mark the left and then the right leg in the same picture, for up to 3 hops
(n = another hop, for both legs). In a clip with fewer hops, the steps with the smallest time between
the two lift-offs come next; the window says so.

Saved in leg4_length: the length of each leg and their mean, in pixels, um and body lengths
(body length = the manual length if there is one, else the tracked length), how it was measured,
and anything to check. The measured steps are listed next to it. A picture for checking is saved
as leg_measures/<clip>_leg4_length.jpg. Measuring a clip again first copies the old sheet to
leg_measures/<clip>_leg4_length_before_<date>.csv.

legMeasure.py is still there for how far apart the legs are and the angle between them.
"""

import glob
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import gaitFunctions

SHEET = 'leg4_length'
FOLDER = 'leg_measures'
AUTO_TAXA = ['exemplaris', 'ramazzottius']   # the automatic measurement was tested on these
AUTO_FPS = (20, 24)         # frames per second it was tested at
HAND_STEPS = 3              # steps of each leg to mark by hand
PURPLE = (255, 43, 123)     # by hand: color of where the legs meet
MIN_CREASE = 12             # by hand: a shorter drag (screen pixels) is a click: no crease to see
MIN_CREASE_SINE = .35       # by hand: the leg must cross the crease at more than about 20 degrees
HOP_TAXA = ['milnesium']    # by hand: both legs in the same picture, just before a hop
HOP_TIME = .1               # both rear legs lift off within this many seconds (2 frames at 22 fps): a hop
HAND_TIME = .09             # seconds before lift-off (2 frames at 22 frames per second)
FEW_STEPS = 3               # fewer steps than this: check
SIDE_DIFFERENCE = .25       # left and right differ by more than this fraction: check

PX = 600                    # pixels per body length in the working pictures
BEFORE = (-3, -2, -1)       # frames before lift-off to measure
MAX_FRAMES = 700            # longer bouts are cut here
STILL = .95                 # the still part = covered by the animal in at least this share of the frames
CLAW = 21                   # parts of the leg end narrower than this (pixels) are claws
MAX_LOST = .15              # if the still part misses more of the trunk than this, the body moved too much

#### reading a clip ############################################################

def fillGaps(a):
    a = np.array(a, float)
    i = np.arange(len(a))
    for j in range(a.shape[1]):
        ok = np.isfinite(a[:, j])
        a[:, j] = np.interp(i, i[ok], a[ok, j])
    return a


def readClip(movie, excel):
    ''' path, body length and rear-leg steps of each bout (not the bouts skipped in the plan) '''
    path = gaitFunctions.readSheet(excel, 'pathtracking')
    stats = gaitFunctions.loadPathStats(movie)
    if path is None or 'xcoords' not in path or not stats:
        raise ValueError('no tracked path, or path not analyzed')
    bouts = {}
    for name in gaitFunctions.stepTrackingSheets(excel, movie)[0]:
        sheet = gaitFunctions.readSheet(excel, name)
        if sheet is None or len(sheet.columns) < 2:
            continue
        marks = {str(a): np.array([float(v) for v in str(b).split() if v != 'nan'])
                 for a, b in zip(sheet.iloc[:, 0], sheet.iloc[:, 1])}
        ups = {leg: marks.get(leg + '_up', np.array([])) for leg in ('L4', 'R4')}
        if len(ups['L4']) + len(ups['R4']):
            bouts[name.replace('steptracking_', '')] = ups
    if not bouts:
        raise ValueError('no rear-leg steps')
    times = path['times'].values.astype(float)
    from legMeasure import bodyLength
    length, source = bodyLength(stats, path)
    return dict(times=times, fps=1 / np.median(np.diff(times)), xy=fillGaps(path[['xcoords', 'ycoords']].values),
                BL=float(stats['body length (pixels)']), length=length, length_from=source,
                scale=float(pd.to_numeric(stats.get('scale'), errors='coerce')), bouts=bouts, path=path, stats=stats)


def boutRange(ups, times):
    ''' frames to use for a bout: from 1 s before the first lift-off to 0.6 s after the last '''
    every = np.concatenate(list(ups.values()))
    a = max(0, np.searchsorted(times, every.min() - 1.))
    return int(a), int(min(len(times) - 1, a + MAX_FRAMES, np.searchsorted(times, every.max() + .6)))


#### holding the trunk still, finding the legs #################################

def cropsOf(movie, info, ranges):
    ''' for each range of frames: pictures around the animal, and the same places in the empty background '''
    xy, BL, n = info['xy'], info['BL'], len(info['times'])
    h = int(BL)
    sample = set(np.linspace(0, n - 1, 40).astype(int))
    stack, crops = [], [[] for _ in ranges]
    corner = xy.astype(int) - h
    cut = lambda im, i: im[corner[i, 1] + h:corner[i, 1] + 3 * h, corner[i, 0] + h:corner[i, 0] + 3 * h]
    cap = cv2.VideoCapture(movie)
    i = 0
    while i < n and cap.grab():
        inside = [r for r, (a, b) in enumerate(ranges) if a <= i <= b]
        if i in sample or inside:
            gray = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            if inside:
                c = cut(np.pad(gray, h, mode='edge'), i).copy()
                for r in inside:
                    crops[r].append(c)
            if i in sample and gray.mean() > 5:      # not a blank frame. 0 = hidden by the animal
                gray = np.maximum(gray, 1)
                cv2.circle(gray, (int(xy[i, 0]), int(xy[i, 1])), int(.8 * BL), 0, -1)
                stack.append(gray)
        i += 1
    if not stack:
        raise IOError('cannot read the movie (is it downloaded from OneDrive?)')
    stack = np.array(stack)
    typical = int(np.median(stack[stack > 0][::997]))
    background = np.empty(stack.shape[1:], np.uint8)
    for y in range(0, len(background), 128):         # median over the frames where the animal is elsewhere
        s = np.sort(stack[:, y:y + 128], 0)
        seen = (s > 0).sum(0)
        middle = np.clip(len(s) - seen + seen // 2, 0, len(s) - 1)
        background[y:y + 128] = np.where(seen > 2, np.take_along_axis(s, middle[None], 0)[0], typical)
    background = np.pad(background, h, mode='edge')
    out = []
    for (a, b), c in zip(ranges, crops):
        c = np.array(c)
        out.append((c, [cut(background, a + k) for k in range(len(c))], corner[a:a + len(c)]))
    return out


def outline(crop, background, BL):
    d = cv2.GaussianBlur(cv2.absdiff(crop, background), (0, 0), 1.2)
    r = max(3, int(.022 * BL)) | 1
    m = cv2.morphologyEx((d > 9).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not found:
        raise ValueError('animal not found')
    half = len(crop) / 2
    best = max(found, key=lambda k: cv2.contourArea(k) * np.exp(-np.hypot(*(k[:, 0].mean(0) - half)) / (.4 * BL)))
    m[:] = 0
    cv2.drawContours(m, [best], -1, 1, -1)
    return m


def headRight(crops, backgrounds, corner, BL):
    ''' rear part of the animal, head to the right: pictures, outlines, and picture -> movie transforms '''
    T = len(crops)
    masks = [outline(c, b, BL) for c, b in zip(crops, backgrounds)]
    cen, ax, length = np.zeros((T, 2)), np.zeros((T, 2)), np.zeros(T)
    r = int(.05 * BL) | 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
    for t, m in enumerate(masks):
        ys, xs = np.nonzero(cv2.morphologyEx(m, cv2.MORPH_OPEN, disk))
        if len(xs) < 50:
            raise ValueError('animal not found')
        p = np.c_[xs, ys]
        cen[t] = p.mean(0)
        ax[t] = np.linalg.eigh(np.cov((p - cen[t]).T))[1][:, 1]
        length[t] = np.ptp(np.percentile((p - cen[t]) @ ax[t], [.5, 99.5]))
        if t and ax[t] @ ax[t - 1] < 0:
            ax[t] *= -1
    where = cen + corner
    if (ax * np.gradient(gaussian_filter1d(where, 5, axis=0), axis=0)).sum() < 0:
        ax *= -1                                       # it walks head first
    angle = gaussian_filter1d(np.unwrap(np.arctan2(ax[:, 1], ax[:, 0])), 2)
    where = gaussian_filter1d(where, 2, axis=0) - corner
    z = PX / np.median(length)
    W, H = int(.62 * PX), int(.6 * PX)
    pics, outs, moves = [], [], []
    for t in range(T):
        c, s = np.cos(angle[t]) * z, np.sin(angle[t]) * z
        X, Y = where[t]
        A = np.array([[c, s, .65 * PX - c * X - s * Y], [-s, c, H / 2 + s * X - c * Y]])
        pics.append(cv2.warpAffine(crops[t], A, (W, H), borderMode=cv2.BORDER_REPLICATE))
        outs.append((cv2.warpAffine(masks[t] * 255, A, (W, H)) > 127).astype(np.uint8))
        full = np.vstack([A, [0, 0, 1]]) @ np.array([[1, 0, -corner[t, 0]], [0, 1, -corner[t, 1]], [0, 0, 1.]])
        moves.append(full)                             # movie -> picture
    return pics, outs, moves, z


def holdTrunk(pics, outs, moves):
    ''' shift and turn every picture so that the rear trunk (just in front of the legs) stays put '''
    T, (H, W) = len(pics), pics[0].shape
    # found at half size (much faster), used at full size
    blur = [cv2.GaussianBlur(p, (0, 0), 2.5)[::2, ::2].astype(np.float32) for p in pics]
    mid = T // 2
    trunk = np.zeros((H, W), np.uint8)
    trunk[:, int(.25 * PX):int(.5 * PX)] = outs[mid][:, int(.25 * PX):int(.5 * PX)]
    trunk = trunk[::2, ::2].copy()
    apply = lambda im, w, f=cv2.INTER_LINEAR: cv2.warpAffine(im, w, im.shape[::-1], flags=f | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def fit(ref, im, start):
        try:
            return cv2.findTransformECC(ref, im, start.copy(), cv2.MOTION_EUCLIDEAN,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), trunk, 3)
        except cv2.error:
            return 0., start

    warps, match = [None] * T, np.ones(T)
    warps[mid] = np.float32([[1, 0, 0], [0, 1, 0]])
    for step in (1, -1):
        recent = [blur[mid]]
        for t in range(mid + step, T if step > 0 else -1, step):
            match[t], warps[t] = fit(np.mean(recent[-8:], 0).astype(np.float32), blur[t], warps[t - step])
            recent.append(apply(blur[t], warps[t]))
    ref = np.median([apply(blur[t], warps[t]) for t in range(0, T, 1 + T // 150)], 0).astype(np.float32)
    for t in range(T):
        match[t], warps[t] = fit(ref, blur[t], warps[t])
    warps = [w * np.float32([[1, 1, 2], [1, 1, 2]]) for w in warps]
    pics = [apply(p, w) for p, w in zip(pics, warps)]
    outs = [apply(o, w, cv2.INTER_NEAREST) for o, w in zip(outs, warps)]
    moves = [np.linalg.inv(np.vstack([w, [0, 0, 1]])) @ m for w, m in zip(warps, moves)]
    return pics, outs, moves, match


def legs(outs):
    ''' tip and direction of both rear legs in every frame. The two sides share only the line that parts them '''
    rear, middle = rearEnd(outs)
    outs = [np.ascontiguousarray(o[:, :rear + 110]) for o in outs]                  # only the rear is needed from here on
    yy, xx = np.mgrid[:outs[0].shape[0], :outs[0].shape[1]].astype(np.float32)
    trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))                    # wider than a claw
    hub = np.array([rear + 60., middle])
    tips, axes = np.full((2, len(outs), 2), np.nan), np.full((2, len(outs), 2), np.nan)
    for t, o in enumerate(outs):
        body = cv2.morphologyEx(o, cv2.MORPH_OPEN, trim).astype(bool)
        # the notch between the legs parts left from right
        notch = deepestNotch(o, rear, middle)
        if notch is None:
            notch = np.array([rear, middle])
        u = (notch - hub) / np.hypot(*(notch - hub))
        side = (xx - hub[0]) * -u[1] + (yy - hub[1]) * u[0]                          # + is up in the picture = left
        for s, sign in ((0, 1), (1, -1)):
            mine = body & (side * sign > 0)
            start = np.array([rear + 30., middle - sign * 30])
            reach = np.hypot(xx - start[0], yy - start[1]) * (mine & (xx < start[0] + 25))
            if reach.max() < 10:
                continue
            far = reach >= reach.max() - 4
            tip = np.array([xx[far].mean(), yy[far].mean()])
            d = np.hypot(xx - tip[0], yy - tip[1])
            near = mine & (d > 22) & (d < 58)
            if near.sum() < 50:
                continue
            v = tip - np.array([xx[near].mean(), yy[near].mean()])
            tips[s, t], axes[s, t] = tip, v / max(np.hypot(*v), 1e-6)
    return tips, axes


def leanOutline(pic, out):
    ''' outline of the animal without the filling that outline() does, so that claws stay separate (None if not found) '''
    disk = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    away = cv2.dilate(out, disk(31)) == 0
    background = int(np.median(pic[away])) if away.any() else 230
    m = (np.abs(cv2.GaussianBlur(pic, (0, 0), 1.2).astype(np.int16) - background) > 9).astype(np.uint8)
    m = cv2.morphologyEx(m & cv2.dilate(out, disk(5)), cv2.MORPH_CLOSE, disk(3))
    found = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not found:
        return None
    full = np.zeros_like(m)
    cv2.drawContours(full, [max(found, key=cv2.contourArea)], -1, 1, -1)
    return full


def deepestNotch(o, rear, middle):
    ''' the end of the gap between the rear legs: the deepest dent in the rear of an outline (None if there is none) '''
    c = max(cv2.findContours(np.ascontiguousarray(o), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    c = c.reshape(-1, 1, 2)
    try:
        dents = cv2.convexityDefects(c, cv2.convexHull(c, returnPoints=False))
    except cv2.error:
        dents = None
    if dents is None:
        return None
    deep = [(depth / 256., c[far, 0]) for _, _, far, depth in dents.reshape(-1, 4)]
    deep = [(depth, p) for depth, p in deep if depth > 5 and p[0] < rear + 25 and abs(p[1] - middle) < 45]
    return max(deep, key=lambda q: q[0])[1].astype(float) if deep else None


def rearEnd(outs):
    ''' (x of the rear end of the still part, y of the middle of the body) '''
    always = np.mean(outs, 0) > .97
    columns = [x for x in range(int(.28 * PX), int(.4 * PX)) if always[:, x].any()]
    if not columns:
        raise ValueError('the body does not hold still enough')
    middle = np.mean([np.nonzero(always[:, x])[0].mean() for x in columns])
    x = np.nonzero(always[int(middle) - 3:int(middle) + 4].all(0))[0]
    if not len(x):
        raise ValueError('the body does not hold still enough')
    return x.min(), middle


def withoutClaws(pics, outs, tips, axes, frames):
    ''' move the tips back to where the claws start. The outline from legs() fills the space between
    spread claws, so here the leg is outlined again without filling, and narrow parts are removed '''
    disk = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    H, W = outs[0].shape
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    newTips, newAxes = np.full_like(tips, np.nan), np.full_like(axes, np.nan)
    for t in frames:
        full = leanOutline(pics[t], outs[t])
        if full is None:
            continue
        _, parts = cv2.connectedComponents(cv2.morphologyEx(full, cv2.MORPH_OPEN, disk(CLAW)))
        if parts[H // 2, W - 60] == 0:
            continue
        body = parts == parts[H // 2, W - 60]
        for s in (0, 1):
            tip, axis = tips[s, t], axes[s, t]
            if not np.isfinite(tip[0]):
                continue
            along = (xx - tip[0]) * axis[0] + (yy - tip[1]) * axis[1]
            across = (yy - tip[1]) * axis[0] - (xx - tip[0]) * axis[1]
            leg = body & (np.abs(across) < 32) & (along > -90) & (along < 25)
            if leg.sum() < 50:
                continue
            end = leg & (along >= along[leg].max() - 3)
            new = np.array([xx[end].mean(), yy[end].mean()])
            d = np.hypot(xx - new[0], yy - new[1])
            near = leg & (d > 15) & (d < 50)
            v = new - np.array([xx[near].mean(), yy[near].mean()]) if near.sum() > 50 else axis
            newTips[s, t], newAxes[s, t] = new, v / np.hypot(*v)
    return newTips, newAxes


def reach(still, tip, axis):
    ''' from the tip, back along the leg, to the edge of the still part (in pixels) '''
    if not np.isfinite(tip[0]):
        return np.nan
    line = np.round(tip - axis * np.arange(0, 150)[:, None]).astype(int)
    line = np.clip(line, 0, [still.shape[1] - 1, still.shape[0] - 1])
    hit = np.nonzero(still[line[:, 1], line[:, 0]])[0]
    return float(hit[0]) if len(hit) else np.nan


class Bout:
    ''' the pictures of a bout with the trunk held still, and the still part of the body '''

    def __init__(self, name, ups, first, crops, backgrounds, corner, info):
        self.name, self.first = name, first
        pics, outs, moves, self.z = headRight(crops, backgrounds, corner, info['BL'])
        self.pics, self.outs, self.moves, _ = holdTrunk(pics, outs, moves)
        self.still = np.mean(self.outs, 0) > STILL
        trunk = np.array(self.outs)[:, :, 170:260]
        self.lost = 1 - self.still[:, 170:260].sum() / np.median(trunk.sum((1, 2)))
        self.ups = {leg: np.searchsorted(info['times'], t - 1e-3) - first for leg, t in ups.items()}   # frames in this bout

    def toMovie(self, p, j):
        return (np.linalg.inv(self.moves[j]) @ [*p, 1])[:2]


def getBouts(movie, info):
    ''' ([Bout ...], [problems]) '''
    names = list(info['bouts'])
    ranges = [boutRange(info['bouts'][b], info['times']) for b in names]
    bouts, problems = [], []
    for name, (a, _), part in zip(names, ranges, cropsOf(movie, info, ranges)):
        try:
            bout = Bout(name, info['bouts'][name], a, *part, info)
            if bout.lost > MAX_LOST:
                raise ValueError('the body bends too much')
            bouts.append(bout)
        except Exception as problem:
            problems.append('bout ' + name + ' left out: ' + str(problem))
    return bouts, problems


#### automatic #################################################################

def measureAuto(movie):
    ''' ('save' or 'no data', message) for one clip '''
    cv2.setNumThreads(1)
    excel = os.path.splitext(movie)[0] + '.xlsx'
    try:
        info = readClip(movie, excel)
        if not AUTO_FPS[0] <= info['fps'] <= AUTO_FPS[1]:
            raise ValueError('{:.0f} frames per second; the automatic measurement needs about 22'.format(info['fps']))
        bouts, problems = getBouts(movie, info)
        steps, tiles = [], []
        for bout in bouts:
            try:
                tips, axes = legs(bout.outs)
                rear, middle = rearEnd(bout.outs)
            except ValueError as problem:
                problems.append('bout ' + bout.name + ' left out: ' + str(problem))
                continue
            wanted = sorted({u + k for ups in bout.ups.values() for u in ups for k in BEFORE if 0 <= u + k < len(bout.pics)})
            tips, axes = withoutClaws(bout.pics, bout.outs, tips, axes, wanted)
            for s, leg in enumerate(('L4', 'R4')):
                for u in bout.ups[leg]:
                    frames = [u + k for k in BEFORE]
                    if frames[0] < 0 or frames[-1] >= len(bout.pics):
                        continue
                    lengths = [reach(bout.still, tips[s, j], axes[s, j]) for j in frames]
                    if not np.isfinite(lengths).all():
                        continue
                    n = int(np.argsort(lengths)[1])          # the middle one of the three
                    j = frames[n]
                    beyond = [beyondGap(bout, i, tips[s, i], axes[s, i], rear, middle) for i in frames]
                    beyond = np.nanmedian(beyond) if np.isfinite(beyond).any() else np.nan
                    steps.append(oneStep(bout, leg, j, tips[s, j], axes[s, j], lengths[n], beyond))
                    tiles.append((leg, bout, j, tips[s, j], axes[s, j], lengths[n]))
        if not steps:       # saved without lengths, so that it is not tried again every time
            problems.append('no step could be measured')
        save(movie, excel, info, steps, 'automatic', problems)
        picture(movie, tiles)
        return 'save', '; '.join(problems)
    except Exception as problem:
        return 'no data', str(problem)


def beyondGap(bout, j, tip, axis, rear, middle):
    ''' length of the leg from the tip to the level of the end of the gap between the legs '''
    full = leanOutline(bout.pics[j], bout.outs[j])
    notch = None if full is None else deepestNotch(full[:, :rear + 110], rear, middle)
    return np.nan if notch is None else float((tip - notch) @ axis)


def oneStep(bout, leg, j, tip, axis, length, beyond):
    ''' a row for the list of measured steps (positions in movie pixels) '''
    (x1, y1), (x0, y0) = bout.toMovie(tip, j), bout.toMovie(tip - axis * length, j)
    return {'leg': leg, 'bout': bout.name, 'frame': bout.first + j, 'beyond trunk (pixels)': length / bout.z,
            'beyond gap (pixels)': beyond / bout.z, 'base x': x0, 'base y': y0, 'tip x': x1, 'tip y': y1}


def picture(movie, tiles, each=4):
    ''' leg_measures/<clip>_leg4_length.jpg: up to 4 steps of each leg, with the measured line '''
    rows = []
    for leg in ('L4', 'R4'):
        mine = [t for t in tiles if t[0] == leg]
        mine = [mine[i] for i in sorted(set(np.linspace(0, len(mine) - 1, min(each, len(mine))).astype(int)))] if mine else []
        row = []
        for _, bout, j, tip, axis, length in mine:
            im = cv2.cvtColor(bout.pics[j], cv2.COLOR_GRAY2BGR)
            edge = cv2.findContours(bout.still.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cv2.drawContours(im, edge, -1, (200, 140, 0), 1, cv2.LINE_AA)
            a, b = [tuple(int(v) for v in np.round(p)) for p in (tip, tip - axis * length)]
            cv2.line(im, a, b, (0, 0, 230), 2, cv2.LINE_AA)
            cv2.circle(im, b, 4, (0, 0, 230), -1, cv2.LINE_AA)
            cv2.putText(im, '{} frame {}'.format(leg, bout.first + j + 1), (170, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(im)
        rows.append(row)
    savePicture(movie, rows)


def savePicture(movie, rows):
    ''' rows: a list of pictures of the same size for each leg '''
    rows = [row for row in rows if row]
    if not rows:
        return
    widest = max(len(row) for row in rows)
    folder = os.path.join(os.path.dirname(movie), FOLDER)
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(os.path.join(folder, gaitFunctions.fileStem(os.path.basename(movie)) + '_leg4_length.jpg'),
                np.vstack([np.hstack(row + [np.full_like(row[0], 255)] * (widest - len(row))) for row in rows]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


#### saving and reading ########################################################

def measured(excel):
    try:
        return SHEET in pd.ExcelFile(excel).sheet_names
    except Exception:
        return False


KINDS = ['beyond trunk', 'beyond gap', 'beyond crease']
UNITS = ['body lengths', 'um', 'pixels']


def lengthName(leg, kind, unit):
    return {'mean': 'leg 4 mean'}.get(leg, leg) + ' ' + kind + ' (' + unit + ')'


def sideCheck(left, right, kind):
    ''' a message if the two legs differ too much '''
    difference = abs(left - right) / ((left + right) / 2) if left + right > 0 else 0
    return ['L4 and R4 differ by {:.0f}% ({})'.format(100 * difference, kind)] if difference > SIDE_DIFFERENCE else []


def save(movie, excel, info, steps, method, problems=()):
    ''' the measured steps -> sheet leg4_length (the length of a leg = the median over its steps) '''
    columns = ['leg', 'bout', 'frame'] + [kind + ' (pixels)' for kind in KINDS] + ['base x', 'base y', 'tip x', 'tip y']
    table = pd.DataFrame(steps, columns=columns).sort_values(['leg', 'frame']).reset_index(drop=True)
    factor = {'body lengths': 1 / info['length'], 'um': 1000 / info['scale'] if info['scale'] > 0 else np.nan, 'pixels': 1}
    count = {leg: int((table.leg == leg).sum()) for leg in ('L4', 'R4')}
    check, rows = list(problems), []
    for leg in ('L4', 'R4') if steps else ():
        if count[leg] < FEW_STEPS:
            check.append(leg + ': {} step{}'.format(count[leg], '' if count[leg] == 1 else 's') if count[leg] else leg + ' not measured')
    for kind in [k for k in KINDS if not steps or table[k + ' (pixels)'].notna().any()]:
        pixels = {leg: float(pd.to_numeric(table.loc[table.leg == leg, kind + ' (pixels)']).median()) for leg in ('L4', 'R4')}
        check += sideCheck(pixels['L4'], pixels['R4'], kind)
        pixels['mean'] = (pixels['L4'] + pixels['R4']) / 2       # nan if a leg was not measured
        rows += [(lengthName(leg, kind, unit), pixels[leg] * factor[unit]) for unit in UNITS for leg in ('L4', 'R4', 'mean')]
    rows += [('L4 steps', count['L4']), ('R4 steps', count['R4']), ('method', method), ('check', '; '.join(check)),
             ('body length (pixels)', info['length']), ('body length from', info['length_from']),
             ('scale (pixels per mm)', info['scale']), ('measured on', pd.Timestamp.now().strftime('%Y-%m-%d'))]
    df = pd.concat([pd.DataFrame(rows, columns=['measure', 'value']), pd.DataFrame({' ': []}), table], axis=1)
    if measured(excel):                                      # keep the old measurement
        folder = os.path.join(os.path.dirname(movie), FOLDER)
        os.makedirs(folder, exist_ok=True)
        stem = gaitFunctions.fileStem(os.path.basename(movie))
        pd.read_excel(excel, sheet_name=SHEET).to_csv(os.path.join(folder, '{}_{}_before_{}.csv'.format(
            stem, SHEET, pd.Timestamp.now().strftime('%Y%m%d_%H%M%S'))), index=False)
    with gaitFunctions.excelWriter(excel, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        df.to_excel(writer, index=False, sheet_name=SHEET)
    return df


def combineLengths(clips):
    '''
    for combineClips. clips: [(clip name, individual id, excel file)]. Returns one row per clip and one
    row per individual: each leg's mean over the clips, and the mean of the two legs
    '''
    lengths = [lengthName(leg, kind, unit) for kind in KINDS for unit in UNITS[:2] for leg in ('L4', 'R4', 'mean')]
    rows = []
    for clip, uid, excel in clips:
        df = gaitFunctions.readSheet(excel, SHEET)
        if df is None or 'measure' not in df:
            continue
        values = {m: v for m, v in zip(df['measure'], df['value']) if isinstance(m, str)}
        row = {'clip': clip, 'individual': uid}
        row.update({c: pd.to_numeric(values.get(c), errors='coerce') for c in lengths + ['L4 steps', 'R4 steps']})
        row.update({c: values.get(c) if isinstance(values.get(c), str) else '' for c in ('method', 'check')})
        rows.append(row)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    per_clip = pd.DataFrame(rows)
    groups = per_clip.groupby('individual')
    per_animal = groups[lengths].mean()
    for kind in KINDS:
        for unit in UNITS[:2]:
            left, right, mean = [lengthName(leg, kind, unit) for leg in ('L4', 'R4', 'mean')]
            per_animal[mean] = (per_animal[left] + per_animal[right]) / 2
    per_animal['clips measured'] = groups[lengths].count().max(axis=1)      # clips with a length
    per_animal[['L4 steps', 'R4 steps']] = groups[['L4 steps', 'R4 steps']].sum()
    per_animal['method'] = groups['method'].agg(lambda m: ' + '.join(sorted(set(m))))
    checks = []
    for _, row in per_animal.iterrows():
        found = []
        for kind in KINDS:
            found += sideCheck(row[lengthName('L4', kind, 'um')], row[lengthName('R4', kind, 'um')], kind)
        if not np.isfinite(row[[lengthName('mean', kind, 'um') for kind in KINDS]].astype(float)).any():
            found.append('not measured on both sides')
        checks.append('; '.join(found))
    per_animal['check'] = checks
    return per_clip, per_animal.reset_index()


#### by hand ###################################################################

def toCrease(tip, axis, crease, straight):
    '''
    distance from the tip, back along the leg, to where it crosses the crease (nan if it does not).
    crease: points along a traced curve; straight: a line through its two ends, which can be longer
    '''
    crease = np.array(crease, float)
    a, along = crease[:-1], np.diff(crease, axis=0)
    across = axis[0] * along[:, 1] - axis[1] * along[:, 0]
    offset = tip - a
    with np.errstate(divide='ignore', invalid='ignore'):
        lengths = (offset[:, 0] * along[:, 1] - offset[:, 1] * along[:, 0]) / across
        where = (offset[:, 0] * axis[1] - offset[:, 1] * axis[0]) / -across      # 0 to 1: within this piece
    if straight:
        found = np.abs(across) > MIN_CREASE_SINE * np.hypot(*along.T)
    else:
        found = (where >= 0) & (where <= 1)
    lengths = lengths[found & (lengths > 0)]
    return float(lengths.min()) if len(lengths) else np.nan


class LegMarker:
    ''' one stretched leg at a time: mark where the legs meet, the crease where it joins the body, and the leg to its tip '''

    def __init__(self, movie, info):
        from legMeasure import LegMeasurer
        # the head-up view of the rear end, as in legMeasure
        self.viewer = LegMeasurer(movie, None, [], info['path'], info['stats'])
        self.info = info
        ups = {leg: sorted({(float(t), bout) for bout, u in info['bouts'].items() for t in u[leg]}) for leg in ('L4', 'R4')}
        self.together = isTaxon(movie, HOP_TAXA) and bool(ups['L4'] and ups['R4'])      # both legs before a hop
        self.apart = {}                                      # frame: seconds between the two lift-offs
        self.steps = {leg: self.spread(ups[leg]) for leg in ups} if not self.together else \
            dict.fromkeys(('L4', 'R4'), self.hops(ups))
        self.done, self.pictures = [], []
        self.before_hop = 0                                  # marks kept before this hop
        self.leg, self.index, self.kept = 'L4', 0, 0
        self.message, self.result = '', None
        self.window = 'leg4Length: ' + os.path.basename(movie)
        self.goToStep() if self.steps['L4'] else self.nextLeg()

    def spread(self, steps):
        ''' (frame just before lift-off, bout) of each step, in an order that starts with 3 spread over the clip '''
        times = self.info['times']
        steps = [(int(np.abs(times - (t - HAND_TIME)).argmin()), bout) for t, bout in steps]
        n = len(steps)
        first = sorted({int((i + .5) * n / HAND_STEPS) for i in range(HAND_STEPS)}) if n > HAND_STEPS else list(range(n))
        return [steps[i] for i in first] + [steps[i] for i in range(n) if i not in first]

    def hops(self, ups):
        ''' (frame just before both legs lift off, bout): first the hops, then the other steps, the closest first '''
        pairs = []
        for left, bout in ups['L4']:
            right = min([t for t, b in ups['R4'] if b == bout], key=lambda t: abs(t - left), default=None)
            if right is not None:
                pairs.append((min(left, right), bout, abs(left - right)))
        limit = HOP_TIME + .25 * np.median(np.diff(self.info['times']))
        found = self.spread([p[:2] for p in pairs if p[2] <= limit])
        others = [self.spread([p[:2]])[0] for p in sorted(pairs, key=lambda p: p[2]) if p[2] > limit]
        for first, bout, apart in pairs:
            frame = self.spread([(first, bout)])[0][0]
            self.apart[frame] = min(apart if apart > limit else 0, self.apart.get(frame, np.inf))
        return list(dict.fromkeys(found + others))

    def nextHop(self):
        if len(self.done) > self.before_hop:
            self.kept += 1
        if self.kept >= HAND_STEPS or self.index + 1 >= len(self.steps['L4']):
            self.result = 'save' if self.done else 'skip'
            return
        self.leg, self.index, self.before_hop = 'L4', self.index + 1, len(self.done)
        self.goToStep()

    def otherHop(self):
        ''' n: leave this hop out for both legs '''
        if self.index + 1 >= len(self.steps['L4']):
            self.message = 'no other hop (m = go on without this leg)'
            return
        del self.done[self.before_hop:], self.pictures[self.before_hop:]
        self.leg, self.index = 'L4', self.index + 1
        self.goToStep()

    def goToStep(self):
        self.frame, self.bout = self.steps[self.leg][self.index]
        self.clear()

    def clear(self):
        self.gap, self.crease, self.drag = None, None, None    # gap: where the legs meet
                                                             # crease: points along it (() if there is none to see)
        self.line, self.level = None, None      # line: (tip, base), level: the base level with the gap (movie pixels)

    def nextStep(self):
        self.index += 1
        if self.index >= len(self.steps[self.leg]):
            self.nextLeg()
        else:
            self.goToStep()

    def nextLeg(self):
        if self.together:
            if self.leg == 'L4':
                self.leg = 'R4'                              # the other leg in the same picture
                self.clear()
            else:
                self.nextHop()
            return
        if self.leg == 'R4' or not self.steps['R4']:
            self.result = 'save' if self.done else 'skip'
            return
        self.leg, self.index, self.kept = 'R4', 0, 0
        self.goToStep()

    def picture(self):
        v = self.viewer
        v.goTo(self.frame)
        view = v.view()
        k = max(1, int(round(v.ui)))
        point = lambda p: tuple(int(q) for q in np.round(v.matrix @ [*p, 1.]))
        if self.gap is not None:
            cv2.drawMarker(view, point(self.gap), PURPLE, cv2.MARKER_CROSS, 22 * k, 2 * k, cv2.LINE_AA)
        if self.crease:
            cv2.polylines(view, [np.array([point(p) for p in self.crease])], False, (40, 150, 40), 2 * k, cv2.LINE_AA)
        if self.drag:
            path = self.drag if self.tracing() else [self.drag[0], self.drag[-1]]
            cv2.polylines(view, [np.array(path, int)], False, (0, 140, 255), 2 * k, cv2.LINE_AA)
        if self.line:
            tip, base = [point(p) for p in self.line]
            cv2.line(view, tip, base, (0, 0, 230), 2 * k, cv2.LINE_AA)
            cv2.circle(view, base, 5 * k, (0, 0, 230), -1, cv2.LINE_AA)
            if self.crease:
                cv2.circle(view, point(self.level), 4 * k, PURPLE, -1, cv2.LINE_AA)
        return view

    def setLine(self, start, end):
        ''' the drag (view pixels) gives the tip and the direction; the base is on the crease (none: level with the gap) '''
        a, tip = [np.array(self.viewer.toMovie(*p)) for p in (start, end)]
        axis = (tip - a) / np.hypot(*(tip - a))
        length = float((tip - self.gap) @ axis)
        self.line, self.level, self.message = None, tip - axis * length, ''
        if length <= 0:
            self.message = 'the tip is not beyond where the legs meet: drag from the body to the claws'
        elif not self.crease:
            self.line = (tip, self.level)
        else:
            length = toCrease(tip, axis, self.crease, straight=self.together)
            if length > 0:
                self.line = (tip, tip - axis * length)
            else:
                self.message = 'the leg does not cross the crease: r = again'

    def tracing(self):
        ''' True if the next drag is a curved crease, traced freehand '''
        return self.gap is not None and self.crease is None and not self.together

    def keep(self):
        if not self.line:
            return
        tip, base = self.line
        self.done.append({'leg': self.leg, 'bout': self.bout, 'frame': self.frame, 'beyond trunk (pixels)': np.nan,
                          'beyond gap (pixels)': float(np.hypot(*(tip - self.level))),
                          'beyond crease (pixels)': np.nan if not self.crease else float(np.hypot(*(tip - base))),
                          'base x': base[0], 'base y': base[1], 'tip x': tip[0], 'tip y': tip[1]})
        view = self.picture()
        height = 360
        view = cv2.resize(view, (int(view.shape[1] * height / view.shape[0]), height), interpolation=cv2.INTER_AREA)
        cv2.putText(view, '{} frame {}'.format(self.leg, self.frame + 1), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 1, cv2.LINE_AA)
        self.pictures.append((self.leg, view))
        if self.together:
            self.nextLeg()
            return
        self.kept += 1
        if self.kept >= HAND_STEPS:
            self.nextLeg()
        else:
            self.nextStep()

    def draw(self):
        view, v = self.picture(), self.viewer
        banner = np.full((int(v.banner_height * v.ui), view.shape[1], 3), 255, np.uint8)
        side = 'LEFT' if self.leg == 'L4' else 'RIGHT'
        if self.line:
            title, color = 'Return = keep it   (r = again)', (0, 0, 200)
        elif self.gap is None:
            title, color = ('{} rear leg ({}): drag along the CREASE from the end of the crack', (40, 150, 40)) if self.together \
                else ('{} rear leg ({}): click where the two legs MEET', PURPLE)
            title = title.format(side, self.leg)
        elif self.crease is None:
            title, color = '{} rear leg ({}): trace the CREASE, across the whole leg'.format(side, self.leg), (40, 150, 40)
        else:
            title, color = '{} rear leg ({}): drag along the leg to where the claws start'.format(side, self.leg), (0, 110, 220)
        when = 'just before this leg lifts off'
        if self.together:
            apart = self.apart.get(self.steps[self.leg][self.index][0], 0)
            when = 'just before a hop' if not apart else 'NOT a hop: the legs lift off {:.2f} s apart'.format(apart)
        what = 'hop' if self.together else 'step'
        info = '{} {} {} of {}   frame {}, {}   {}'.format(
            self.leg, what, self.kept + 1, min(HAND_STEPS, len(self.steps[self.leg])), self.frame + 1, when, self.message)
        if self.crease is None and (self.together or self.gap is not None) and not self.message:
            info += '(no crease to see: just click)'
        keys = 'r again   n other {}   m cannot see this leg   arrows 1 frame   z zoom   k skip clip   q quit'.format(what)
        for text, y, size, c in [(title, 44, .9, color), (info, 90, .7, (40, 40, 40)), (keys, 124, .7, (40, 40, 40))]:
            cv2.putText(banner, text, (int(14 * v.ui), int(y * v.ui)), cv2.FONT_HERSHEY_SIMPLEX, size * v.ui, c, max(1, int(2 * v.ui)), cv2.LINE_AA)
        return np.vstack([banner, view])

    def onMouse(self, event, x, y, flags=0, param=None):
        y -= int(self.viewer.banner_height * self.viewer.ui)
        if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
            self.message = ''
            self.drag, self.line = [(x, y)], None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.drag.append((x, max(y, 0)))
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            path, self.drag = self.drag + [(x, max(y, 0))], None
            start, end = path[0], path[-1]
            moved = np.hypot(end[0] - start[0], end[1] - start[1]) / self.viewer.ui
            if self.crease is None and (self.together or self.gap is not None):
                points = [np.array(self.viewer.toMovie(*p)) for p in ([start, end] if self.together else path)]
                self.crease = points if moved >= MIN_CREASE else ()
                if self.together:                            # the crease starts where the legs meet
                    self.gap = points[0]
            elif self.gap is None:
                self.gap = np.array(self.viewer.toMovie(*start))
            elif moved >= 4:
                self.setLine(start, end)

    def onKey(self, key):
        from legMeasure import ARROWS, ZOOMS
        char = chr(key) if 0 < key < 256 else ''
        if char in ('\r', '\n', ' '):
            self.keep()
        elif char in ('r', 'x'):
            self.clear()
        elif char == 'n':
            if self.together:
                self.otherHop()
            elif self.index + 1 < len(self.steps[self.leg]):
                self.nextStep()
            else:
                self.message = 'no other step of this leg (m = go on without it)'
        elif char == 'm':
            self.nextLeg()
        elif key in ARROWS['left'] + ARROWS['right']:
            self.frame = int(np.clip(self.frame + (1 if key in ARROWS['right'] else -1), 0, len(self.info['times']) - 1))
            self.clear()
        elif char == 'z':
            self.viewer.zoom_index = (self.viewer.zoom_index + 1) % len(ZOOMS)
        elif char == 'k':
            self.result = 'skip'
        elif char == 'q' or key == 27:
            self.result = 'quit'

    def run(self):
        from windowTools import placeWindow
        cv2.namedWindow(self.window)
        placeWindow(self.window)
        cv2.setMouseCallback(self.window, self.onMouse)
        while self.result is None:
            cv2.imshow(self.window, self.draw())
            key = cv2.waitKeyEx(30)
            if key != -1:
                self.onKey(key)
        cv2.destroyWindow(self.window)
        cv2.waitKey(1)
        return self.result


def measureHand(movie):
    ''' ('save', 'skip', 'quit' or 'no data', message) for one clip. Nothing is saved after skip or quit '''
    excel = os.path.splitext(movie)[0] + '.xlsx'
    try:
        info = readClip(movie, excel)
        marker = LegMarker(movie, info)
    except Exception as problem:
        return 'no data', str(problem)
    result = marker.run()
    if result == 'save':
        save(movie, excel, info, marker.done, 'by hand, both legs before a hop' if marker.together else 'by hand')
        savePicture(movie, [[im for leg, im in marker.pictures if leg == side] for side in ('L4', 'R4')])
    return result, ''


#### many clips ################################################################

def isTaxon(movie, taxa):
    ''' True if one of taxa is in the folder name, the clip name or the species of this clip '''
    names = [os.path.basename(os.path.dirname(os.path.abspath(movie))), os.path.basename(movie)]
    try:
        info = gaitFunctions.loadIdentityInfo(movie, os.path.splitext(movie)[0] + '.xlsx') or {}
        names.append(str(info.get('species', '')))
    except Exception:
        pass
    return any(taxon in name.lower() for taxon in taxa for name in names)


def isAutomatic(movie):
    ''' True if the automatic measurement was tested on this clip's taxon '''
    return isTaxon(movie, AUTO_TAXA)


def measureClips(movies, how=None, jobs=4):
    ''' how: 'auto', 'hand' or None (depends on the taxon). Returns {movie: (result, message)} '''
    automatic = [m for m in movies if how == 'auto' or (how is None and isAutomatic(m))]
    by_hand = [m for m in movies if m not in automatic]
    results = {}

    def report(movie, result):
        results[movie] = result
        text = {'save': 'measured', 'skip': 'skipped', 'quit': 'stopped', 'no data': 'not measured'}[result[0]]
        if result[0] == 'save':
            df = gaitFunctions.readSheet(os.path.splitext(movie)[0] + '.xlsx', SHEET)
            v = dict(zip(df['measure'], df['value']))
            kinds = [k for k in ('beyond trunk', 'beyond crease', 'beyond gap') if any(
                np.isfinite(float(v.get(lengthName(leg, k, 'um'), np.nan))) for leg in ('L4', 'R4'))]
            kind = kinds[0] if kinds else KINDS[0]
            text = 'L4 {:.3f}, R4 {:.3f} body lengths {}'.format(*[float(v[lengthName(leg, kind, 'body lengths')]) for leg in ('L4', 'R4')], kind) \
                if v['L4 steps'] or v['R4 steps'] else 'no length'
            if isinstance(v.get('check'), str) and v['check']:
                text += '   check: ' + v['check']
        elif result[1]:
            text += ': ' + result[1]
        print('{} of {}  {}: {}'.format(len(results), len(movies), os.path.basename(movie), text), flush=True)

    if automatic:
        print('\nMeasuring leg 4 automatically in {} clip{}'.format(len(automatic), '' if len(automatic) == 1 else 's'))
        if len(automatic) == 1:
            report(automatic[0], measureAuto(automatic[0]))
        else:
            with Pool(min(jobs, len(automatic))) as pool:
                for movie, result in pool.imap_unordered(_auto, automatic):
                    report(movie, result)
    if by_hand:
        print('\nMarking leg 4 by hand in {} clip{}: follow the text at the top of the window'.format(
            len(by_hand), '' if len(by_hand) == 1 else 's'))
    for movie in by_hand:
        print('\n' + movie)
        report(movie, measureHand(movie))
        if results[movie][0] == 'quit':
            break
    return results


def _auto(movie):
    return movie, measureAuto(movie)


def main(args):
    how = next((a for a in args if a in ('auto', 'hand')), None)
    movies = [a for a in args if a not in ('auto', 'hand')]
    if not movies:
        from legMeasure import clipsWithSteps
        movies = [m for m in clipsWithSteps() if not measured(os.path.splitext(m)[0] + '.xlsx')]
        print('{} clips with step tracking and no leg 4 length yet'.format(len(movies)))
    results = measureClips(movies, how)
    print('\n{} of {} clips done'.format(sum(r[0] == 'save' for r in results.values()), len(movies)))


if __name__ == '__main__':
    main(sys.argv[1:])
