#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leg 4 length: the length of each rear (4th pair) leg at full stretch, without its claws.
Marked by hand the same way in every taxon, so that taxa can be compared (sheet leg4_length in the
clip's excel file). H. exemplaris and Ramazzottius also have automatic lengths, a different kind of
length, in their own sheet (leg4_length_auto). combineClips averages the clips of each animal.

usage (in the folder with the clips; trackBatch step m does the same):
    python leg4Length.py                 mark the clips here that still need it (see below)
    python leg4Length.py clip.mp4 ...    mark these clips (again if they were done before)
    python leg4Length.py auto            automatic lengths, for the clips here that have none yet
    python leg4Length.py auto clip.mp4   automatic lengths for these clips, whatever the taxon
    python leg4Length.py repeat          round 2 of the repeat trial (see below), for the clips of the trial (TRIAL_CLIPS)
    python leg4Length.py repeat clip.mp4 ...   for other clips that were marked by hand

Which clips still need marking: every clip with step tracking, but only one clip per animal in
AUTO_TAXA (H. exemplaris and Ramazzottius; found in the folder name, clip name or species). That is
the clip with the most rear-leg steps, among those of about 22 frames per second. Once any clip of
an animal is marked, the animal is done.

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
                         leg. Only automatic
      beyond the crease  the middle of the crease between the leg and the body. Only by hand
    Compare taxa only with the same kind of length: beyond the crease.

Automatic: the median over all the steps of each leg in the tracked bouts (3 frames before each
lift-off). Needs clips of about 22 frames per second. A bout in which the body bends too much is
left out.

By hand: up to 3 steps of the left leg, then of the right leg, one leg at a time. An
arrow at the left or right edge of the picture points at the leg to mark. For each step:
    1  trace the crease where the leg joins the body, from one edge of the leg to the other, with the
       button held down. It is often a curve that bends in towards the body. The red dot is the base:
       halfway along what you traced, so trace the whole width of the leg.
       Pseudechiniscus: ignore the see-through flap across the gap between the legs. Milnesium: the
       crease runs straight across, from the inner end of the crack between the legs
    2  click the tip of the leg, where the claws start (click again to move it)
    Return   keep it, go to the next step     r  do this one again
    n  another step of this leg               m  this leg cannot be seen: go on with the other leg
    left / right arrow  one frame back / on   z  zoom
    k  skip this clip                         q  quit

Milnesium (HOP_TAXA) often hops: both rear legs lift off together, so just before that both are
stretched. There you mark the left and then the right leg in the same picture, for up to 3 hops
(n = another hop, for both legs). In a clip with fewer hops, the steps with the smallest time between
the two lift-offs come next; the window says so.

Saved in leg4_length (by hand) or leg4_length_auto: the length of each leg and their mean, in pixels, um and body lengths
(body length by hand = the one in sheet body_length (trackBatch step b), else the manual length in path_stats, else the
tracked length; automatic: never the one in body_length), how it was measured,
and anything to check. The measured steps are listed next to it. A picture for checking is saved
as leg_measures/<clip>_leg4_length.jpg (or _leg4_length_auto.jpg). Measuring a clip again first copies
the old sheet to leg_measures/<clip>_leg4_length_before_<date>.csv. Automatic lengths that an older
version saved in leg4_length are moved to leg4_length_auto when the clip is marked.

Repeat trial: how closely do two rounds of marking agree?
    round 1   mark the clips as usual (trackBatch step m)
    round 2   on another day: python leg4Length.py repeat (or trackBatch step m, then r)

Round 2 shows the same legs in the same frames as round 1, with the clips and frames in another
order and without the marks of round 1. Mark them as usual: trace the crease, click the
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

legMeasure.py is still there for how far apart the legs are and the angle between them.
"""

import glob
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

import clipSummary
import cruiseSummaries
import gaitFunctions
from gaitFunctions import Later

cv2, pd, ndimage = Later('cv2'), Later('pandas'), Later('scipy.ndimage')   # not needed for the menu of trackBatch

SHEET = 'leg4_length'            # marked by hand
AUTO_SHEET = 'leg4_length_auto'  # automatic
FOLDER = 'leg_measures'
AUTO_TAXA = ['exemplaris', 'ramazzottius']   # the automatic measurement was tested on these. By hand: one clip per animal
AUTO_FPS = (20, 24)         # frames per second it was tested at
HAND_STEPS = 3              # steps of each leg to mark by hand
MIN_CREASE = 12             # by hand: a shorter trace (screen pixels) is not a crease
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
    if (ax * np.gradient(ndimage.gaussian_filter1d(where, 5, axis=0), axis=0)).sum() < 0:
        ax *= -1                                       # it walks head first
    angle = ndimage.gaussian_filter1d(np.unwrap(np.arctan2(ax[:, 1], ax[:, 0])), 2)
    where = ndimage.gaussian_filter1d(where, 2, axis=0) - corner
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
        save(movie, excel, info, steps, 'automatic', problems, AUTO_SHEET)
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
    ''' leg_measures/<clip>_leg4_length_auto.jpg: up to 4 steps of each leg, with the measured line '''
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
    savePicture(movie, rows, AUTO_SHEET)


def pictureName(movie, sheet):
    return os.path.join(os.path.dirname(movie), FOLDER, gaitFunctions.fileStem(os.path.basename(movie)) + '_' + sheet + '.jpg')


def savePicture(movie, rows, sheet=SHEET):
    ''' rows: a list of pictures of the same size for each leg '''
    rows = [row for row in rows if row]
    if not rows:
        return
    widest = max(len(row) for row in rows)
    os.makedirs(os.path.join(os.path.dirname(movie), FOLDER), exist_ok=True)
    cv2.imwrite(pictureName(movie, sheet),
                np.vstack([np.hstack(row + [np.full_like(row[0], 255)] * (widest - len(row))) for row in rows]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


#### saving and reading ########################################################

def isAutoTable(df):
    ''' True if these are automatic lengths (older versions saved them in leg4_length too) '''
    return df is not None and 'measure' in df and 'automatic' in df.loc[df['measure'] == 'method', 'value'].values


def readLengths(excel):
    ''' (lengths marked by hand, automatic lengths): two tables, None if not there '''
    hand, auto = gaitFunctions.readSheet(excel, SHEET), gaitFunctions.readSheet(excel, AUTO_SHEET)
    if isAutoTable(hand):
        return None, hand if auto is None else auto
    return hand, auto


def measured(excel, automatic=False):
    ''' True if this clip was marked by hand (or: has automatic lengths) '''
    try:
        return readLengths(excel)[1 if automatic else 0] is not None
    except Exception:
        return False


KINDS = ['beyond trunk', 'beyond gap', 'beyond crease']
CREASE_ENDS = ['crease x1', 'crease y1', 'crease x2', 'crease y2']
UNITS = ['body lengths', 'um', 'pixels']
BODY = 'body length (um)'


def lengthName(leg, kind, unit):
    return {'mean': 'leg 4 mean'}.get(leg, leg) + ' ' + kind + ' (' + unit + ')'


def sideCheck(left, right, kind):
    ''' a message if the two legs differ too much '''
    difference = abs(left - right) / ((left + right) / 2) if left + right > 0 else 0
    return ['L4 and R4 differ by {:.0f}% ({})'.format(100 * difference, kind)] if difference > SIDE_DIFFERENCE else []


def save(movie, excel, info, steps, method, problems=(), sheet=SHEET):
    ''' the measured steps -> sheet leg4_length or leg4_length_auto (the length of a leg = the median over its steps) '''
    columns = ['leg', 'bout', 'frame'] + [kind + ' (pixels)' for kind in KINDS] + ['base x', 'base y', 'tip x', 'tip y']
    columns += [c for c in CREASE_ENDS if any(c in step for step in steps)]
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
    old = dict(zip((SHEET, AUTO_SHEET), readLengths(excel)))
    if old[sheet] is not None:                               # keep the old measurement
        folder = os.path.join(os.path.dirname(movie), FOLDER)
        os.makedirs(folder, exist_ok=True)
        stem = gaitFunctions.fileStem(os.path.basename(movie))
        old[sheet].to_csv(os.path.join(folder, '{}_{}_before_{}.csv'.format(
            stem, sheet, pd.Timestamp.now().strftime('%Y%m%d_%H%M%S'))), index=False)
    moved = old[AUTO_SHEET] is not None and isAutoTable(gaitFunctions.readSheet(excel, SHEET))
    with gaitFunctions.excelWriter(excel, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        if moved:                                            # automatic lengths of an older version, in leg4_length
            if AUTO_SHEET in writer.book.sheetnames:
                del writer.book[SHEET]
            else:
                writer.book[SHEET].title = AUTO_SHEET
        df.to_excel(writer, index=False, sheet_name=sheet)
    if moved and os.path.exists(pictureName(movie, SHEET)):
        os.replace(pictureName(movie, SHEET), pictureName(movie, AUTO_SHEET))
    return df


def rescale(book, length, source):
    '''
    a new body length (pixels) for the lengths marked by hand, in an open workbook (openpyxl): works out the
    rows in body lengths again from the rows in pixels. The marks do not change. False if there are none
    '''
    if SHEET not in book.sheetnames:
        return False
    page = book[SHEET]
    header = [cell.value for cell in page[1]]
    if 'measure' not in header or 'value' not in header:
        return False
    name, value = header.index('measure') + 1, header.index('value') + 1
    cells = {page.cell(r, name).value: page.cell(r, value) for r in range(2, page.max_row + 1) if page.cell(r, name).value}
    if cells.get('method') is not None and cells['method'].value == 'automatic':   # from an older version
        return False
    for measure, cell in cells.items():
        pixels = cells.get(measure.replace('(body lengths)', '(pixels)'))
        if measure.endswith('(body lengths)') and pixels is not None and pixels.value is not None:
            cell.value = float(pixels.value) / length
    if 'body length (pixels)' in cells:
        cells['body length (pixels)'].value = length
    if 'body length from' in cells:
        cells['body length from'].value = source
    return True


def combineLengths(clips):
    '''
    for combineClips. clips: [(clip name, individual id, excel file)]. Returns one row per clip and one
    row per individual: each leg's mean over the clips, and the mean of the two legs, and the body length
    that goes with the lengths marked by hand. Lengths marked by
    hand (beyond crease) and automatic lengths (beyond trunk, beyond gap) are in their own columns
    '''
    lengths = [lengthName(leg, kind, unit) for kind in reversed(KINDS) for unit in UNITS[:2] for leg in ('L4', 'R4', 'mean')]
    steps = [leg + ' steps ' + how for how in ('by hand', 'automatic') for leg in ('L4', 'R4')]
    rows = []
    for clip, uid, excel in clips:
        row, methods, checks = {'clip': clip, 'individual': uid}, [], []
        for how, df in zip(('by hand', 'automatic'), readLengths(excel)):
            if df is None or 'measure' not in df:
                continue
            values = {m: v for m, v in zip(df['measure'], df['value']) if isinstance(m, str)}
            found = {c: pd.to_numeric(values[c], errors='coerce') for c in lengths if c in values}
            row.update({c: v for c, v in found.items() if np.isfinite(v)})
            row.update({leg + ' steps ' + how: pd.to_numeric(values.get(leg + ' steps'), errors='coerce') for leg in ('L4', 'R4')})
            if how == 'by hand':
                pixels, scale = [pd.to_numeric(values.get(c), errors='coerce') for c in ('body length (pixels)', 'scale (pixels per mm)')]
                row.update({BODY: 1000 * pixels / scale if scale > 0 else np.nan, 'body length from': values.get('body length from')})
            methods.append(str(values.get('method')))
            if isinstance(values.get('check'), str) and values['check']:
                checks.append(how + ': ' + values['check'])
        if methods:
            rows.append({**row, 'method': ' + '.join(methods), 'check': '; '.join(checks)})
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    per_clip = pd.DataFrame(rows, columns=['clip', 'individual'] + lengths + steps + [BODY, 'body length from', 'method', 'check'])
    groups = per_clip.groupby('individual')
    per_animal = groups[lengths].mean()
    for kind in KINDS:
        for unit in UNITS[:2]:
            left, right, mean = [lengthName(leg, kind, unit) for leg in ('L4', 'R4', 'mean')]
            per_animal[mean] = (per_animal[left] + per_animal[right]) / 2
    for how in ('by hand', 'automatic'):
        legs = [leg + ' steps ' + how for leg in ('L4', 'R4')]
        per_animal['clips ' + how] = (per_clip[legs].fillna(0).sum(axis=1) > 0).groupby(per_clip['individual']).sum()
        per_animal[legs] = groups[legs].sum()
    per_animal[BODY] = groups[BODY].mean()
    per_animal['body length from'] = groups['body length from'].agg(lambda x: ' + '.join(sorted(set(x.dropna().astype(str)))))
    checks = []
    for _, row in per_animal.iterrows():
        found = []
        for kind in KINDS:
            found += sideCheck(row[lengthName('L4', kind, 'um')], row[lengthName('R4', kind, 'um')], kind)
        if not np.isfinite(row[[lengthName('mean', kind, 'um') for kind in KINDS]].astype(float)).any():
            found.append('not measured on both sides')
        checks.append('; '.join(found))
    per_animal['check'] = checks
    return per_clip.dropna(axis=1, how='all'), per_animal.dropna(axis=1, how='all').reset_index()


#### by hand ###################################################################

def middleOf(path):
    ''' the point halfway along a traced line '''
    path = np.array(path, float)
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    return np.array([np.interp(along[-1] / 2, along, path[:, i]) for i in (0, 1)])


class LegMarker:
    ''' one stretched leg at a time: trace the crease where it joins the body, then click its tip '''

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
        self.trace, self.crease = None, None    # trace: view pixels, while the button is down; crease: movie pixels
        self.line = None                        # (tip, base) in movie pixels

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
        if self.crease:
            cv2.polylines(view, [np.array([point(p) for p in self.crease])], False, (40, 150, 40), 2 * k, cv2.LINE_AA)
        if self.trace:
            cv2.polylines(view, [np.array(self.trace, int)], False, (0, 140, 255), 2 * k, cv2.LINE_AA)
        if self.line:
            tip, base = [point(p) for p in self.line]
            cv2.line(view, tip, base, (0, 0, 230), 2 * k, cv2.LINE_AA)
            cv2.circle(view, tip, 4 * k, (0, 0, 230), k, cv2.LINE_AA)
        if self.crease:
            cv2.circle(view, point(middleOf(self.crease)), 5 * k, (0, 0, 230), -1, cv2.LINE_AA)
        return view

    def keep(self):
        if not self.line:
            return
        tip, base = self.line
        self.done.append({'leg': self.leg, 'bout': self.bout, 'frame': self.frame, 'beyond trunk (pixels)': np.nan,
                          'beyond gap (pixels)': np.nan, 'beyond crease (pixels)': float(np.hypot(*(tip - base))),
                          'base x': base[0], 'base y': base[1], 'tip x': tip[0], 'tip y': tip[1],
                          **dict(zip(CREASE_ENDS, [*self.crease[0], *self.crease[-1]]))})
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

    def arrow(self, view, color):
        ''' an arrow at the left or right edge, pointing at the leg to mark (on the screen only, not in the saved picture) '''
        h, w = view.shape[:2]
        ui = self.viewer.ui
        edge, inward = (0, 1) if self.leg == 'L4' else (w - 1, -1)
        shape = np.array([(15, -14), (75, -14), (75, -40), (130, 0), (75, 40), (75, 14), (15, 14)]) * ui     # from the edge inwards
        points = np.int32(np.round(np.c_[edge + inward * shape[:, 0], .6 * h + shape[:, 1]]))
        cv2.fillPoly(view, [points], color, cv2.LINE_AA)
        cv2.polylines(view, [points], True, (255, 255, 255), max(1, int(2 * ui)), cv2.LINE_AA)
        size, thick = 1.1 * ui, max(1, int(3 * ui))
        text = 'LEFT' if self.leg == 'L4' else 'RIGHT'
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
        at = (int(15 * ui) if self.leg == 'L4' else int(w - 15 * ui - tw), int(.6 * h + 80 * ui))
        cv2.putText(view, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick + max(2, int(4 * ui)), cv2.LINE_AA)
        cv2.putText(view, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)

    def draw(self):
        view, v = self.picture(), self.viewer
        banner = np.full((int(v.banner_height * v.ui), view.shape[1], 3), 255, np.uint8)
        side = 'LEFT' if self.leg == 'L4' else 'RIGHT'
        if self.line:
            title, color = 'Return = keep it   (r = again)', (0, 0, 200)
        elif not self.crease:
            title, color = '{} rear leg ({}): trace the CREASE, from edge to edge of the leg'.format(side, self.leg), (40, 150, 40)
        else:
            title, color = '{} rear leg ({}): click the TIP, where the claws start'.format(side, self.leg), (0, 110, 220)
        self.arrow(view, color)
        when = 'just before this leg lifts off'
        if self.together:
            apart = self.apart.get(self.steps[self.leg][self.index][0], 0)
            when = 'just before a hop' if not apart else 'NOT a hop: the legs lift off {:.2f} s apart'.format(apart)
        what = 'hop' if self.together else 'step'
        info = '{} {} {} of {}   frame {}, {}   {}'.format(
            self.leg, what, self.kept + 1, min(HAND_STEPS, len(self.steps[self.leg])), self.frame + 1, when, self.message)
        keys = 'r again   n other {}   m cannot see this leg   arrows 1 frame   z zoom   k skip clip   q quit'.format(what)
        for text, y, size, c in [(title, 44, .9, color), (info, 90, .7, (40, 40, 40)), (keys, 124, .7, (40, 40, 40))]:
            cv2.putText(banner, text, (int(14 * v.ui), int(y * v.ui)), cv2.FONT_HERSHEY_SIMPLEX, size * v.ui, c, max(1, int(2 * v.ui)), cv2.LINE_AA)
        return np.vstack([banner, view])

    def onMouse(self, event, x, y, flags=0, param=None):
        y -= int(self.viewer.banner_height * self.viewer.ui)
        if event == cv2.EVENT_LBUTTONDOWN and y >= 0:
            self.message = ''
            if self.crease:
                self.line = (np.array(self.viewer.toMovie(x, y)), middleOf(self.crease))
            else:
                self.trace = [(x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and self.trace:
            self.trace.append((x, max(y, 0)))
        elif event == cv2.EVENT_LBUTTONUP and self.trace:
            path, self.trace = self.trace + [(x, max(y, 0))], None
            if np.hypot(path[-1][0] - path[0][0], path[-1][1] - path[0][1]) >= MIN_CREASE * self.viewer.ui:
                self.crease = [np.array(self.viewer.toMovie(*p)) for p in path]
            else:
                self.message = 'hold the button down and trace the crease'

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
        from manualCritterMeasurement import handBodyLength, BODY_SHEET
        body = handBodyLength(excel)
        if body is not None:
            info.update(length=body, length_from='hand (' + BODY_SHEET + ' sheet)')
        save(movie, excel, info, marker.done, 'by hand, both legs before a hop' if marker.together else 'by hand')
        savePicture(movie, [[im for leg, im in marker.pictures if leg == side] for side in ('L4', 'R4')])
    return result, ''


#### many clips ################################################################

def isTaxon(movie, taxa):
    ''' True if one of taxa is in the folder name, the clip name or the species of this clip '''
    names = [os.path.basename(os.path.dirname(os.path.abspath(movie))), os.path.basename(movie)]
    if any(taxon in name.lower() for taxon in taxa for name in names):
        return True
    names.append((clipSummary.get(movie) or {}).get('species', ''))
    return any(taxon in name.lower() for taxon in taxa for name in names)


def isAutomatic(movie):
    ''' True if the automatic measurement was tested on this clip's taxon '''
    return isTaxon(movie, AUTO_TAXA)


def rearSteps(movie):
    ''' (steps of the rear leg with the fewest, steps of both, frames per second); not the bouts skipped in the plan '''
    summary = clipSummary.get(movie)
    if summary is None or summary['info'] is None or not summary['status']['tracked'] or len(summary['info']['times']) < 2:
        return 0, 0, 0      # no path
    skipped = cruiseSummaries.skippedSheets(os.path.join(os.path.dirname(movie), cruiseSummaries.PLAN_FILE))
    bouts = [marks for sheet, marks in summary['marks'].items() if (os.path.basename(movie), sheet) not in skipped]
    n = [sum(len(marks.get(leg + '_up', [])) for marks in bouts) for leg in ('L4', 'R4')]
    return (min(n), sum(n), 1 / np.median(np.diff(summary['info']['times']))) if sum(n) else (0, 0, 0)


def goodRate(movie):
    return AUTO_FPS[0] <= rearSteps(movie)[2] <= AUTO_FPS[1]


def toMark(movies, marked=None):
    '''
    the clips that still need marking by hand: each clip, but one clip per animal in AUTO_TAXA (the one
    with the most steps of both rear legs). marked: the clips marked already, if known
    '''
    from cruiseSummaries import individualID
    if marked is None:
        marked = [m for m in movies if measured(os.path.splitext(m)[0] + '.xlsx')]
    one = [m for m in movies if isAutomatic(m)]
    done = {individualID(m) for m in one if m in marked}
    best = {}
    for m in one:
        animal = individualID(m)
        if animal not in done and goodRate(m) and (animal not in best or rearSteps(m)[:2] > rearSteps(best[animal])[:2]):
            best[animal] = m
    return [m for m in movies if (m in best.values() if m in one else m not in marked)]


def toMeasure(movies, done=None):
    '''
    the clips that still need automatic lengths: of AUTO_TAXA, at about 22 frames per second.
    done: the clips that have them, if known
    '''
    if done is None:
        done = [m for m in movies if measured(os.path.splitext(m)[0] + '.xlsx', automatic=True)]
    return [m for m in movies if m not in done and isAutomatic(m) and goodRate(m)]


def measureClips(movies, how='hand', jobs=4):
    ''' how: 'hand' or 'auto'. Returns {movie: (result, message)} '''
    automatic, by_hand = (movies, []) if how == 'auto' else ([], movies)
    results = {}

    def report(movie, result):
        results[movie] = result
        text = {'save': 'measured', 'skip': 'skipped', 'quit': 'stopped', 'no data': 'not measured'}[result[0]]
        if result[0] == 'save':
            df = gaitFunctions.readSheet(os.path.splitext(movie)[0] + '.xlsx', AUTO_SHEET if how == 'auto' else SHEET)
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


#### repeat trial: do two rounds of marking by hand agree? ####################

# Pseudechiniscus sp. a, December 2026: 5 animals
TRIAL_CLIPS = ['20260516-s01-t04_110-124.mp4', '20260516-s07-t04_040-092.mp4', '20260611-s03-t12_086-117.mp4',
               '20260626-s02-t09_028-056.mp4', '20260627-s08-t03_092-144.mp4']
ROUND_1 = os.path.join(FOLDER, 'leg4_repeat_round1.csv')
ROUND_2 = os.path.join(FOLDER, 'leg4_repeat_round2.csv')
LENGTH = 'beyond crease (pixels)'
KEY = ['clip', 'leg', 'frame']
COLORS = [(230, 120, 0), (0, 0, 230)]       # round 1 blue, round 2 red (BGR)


def trialClips():
    ''' the clips of the trial that are in this folder '''
    return [m for m in TRIAL_CLIPS if os.path.exists(m)]


def readRound(file_name):
    return pd.read_csv(file_name) if os.path.exists(file_name) else pd.DataFrame(columns=KEY)


def addClip(file_name, clip, steps, length, date):
    ''' add the marks of one clip to the file of a round '''
    table = pd.DataFrame(steps)[['leg', 'bout', 'frame', LENGTH, 'base x', 'base y', 'tip x', 'tip y'] + CREASE_ENDS]
    table.insert(0, 'clip', clip)
    table['length (body lengths)'] = table[LENGTH] / length
    table['body length (pixels)'], table['measured on'] = length, date
    os.makedirs(FOLDER, exist_ok=True)
    before = readRound(file_name)
    (pd.concat([before, table]) if len(before) else table).to_csv(file_name, index=False)


def copyRound1(movies):
    ''' round 1: from the excel files to its own file, for clips not in there yet. Returns the clips without marks '''
    missing = []
    for m in movies:
        if m in set(readRound(ROUND_1)['clip']):
            continue
        hand = readLengths(os.path.splitext(m)[0] + '.xlsx')[0]
        if hand is None or LENGTH not in hand or hand[LENGTH].notna().sum() == 0:
            missing.append(m)
            continue
        values = dict(zip(hand['measure'], hand['value']))
        steps = hand[hand[LENGTH].notna()].astype({'frame': int})
        addClip(ROUND_1, m, steps, float(values['body length (pixels)']), str(values['measured on'])[:10])
    return missing


class RepeatMarker(LegMarker):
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
        marker = RepeatMarker(movie, readClip(movie, os.path.splitext(movie)[0] + '.xlsx'), mine)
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
    out.insert(0, 'individual', [cruiseSummaries.individualID(m) for m in both['clip']])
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
    folder = FOLDER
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
        info = readClip(clip, os.path.splitext(clip)[0] + '.xlsx')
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
            cv2.putText(view, '{} {} frame {}'.format(cruiseSummaries.individualID(clip), mark['leg'], int(mark['frame']) + 1), (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(view)
        rows.append(row)
    widest, height = max(len(row) for row in rows), max(v.shape[0] for row in rows for v in row)
    canvas = np.full((height * len(rows), width * widest, 3), 255, np.uint8)
    for i, row in enumerate(rows):
        for j, view in enumerate(row):
            canvas[i * height:i * height + view.shape[0], j * width:(j + 1) * width] = view
    cv2.imwrite(file_name, canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])


def repeatTrial(movies=()):
    ''' the next part of the repeat trial: round 2, or the comparison when both rounds are done '''
    movies = list(movies) or trialClips()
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


#### running it ##############################################################

def main(args):
    if args[:1] == ['repeat']:
        repeatTrial(args[1:])
        return
    how = 'auto' if 'auto' in args else 'hand'
    movies = [a for a in args if a not in ('auto', 'hand')]
    if not movies:
        from legMeasure import clipsWithSteps
        movies = (toMeasure if how == 'auto' else toMark)(clipsWithSteps())
        print('{} clip{} to {}'.format(len(movies), '' if len(movies) == 1 else 's', 'measure' if how == 'auto' else 'mark'))
    results = measureClips(movies, how)
    print('\n{} of {} clips done'.format(sum(r[0] == 'save' for r in results.values()), len(movies)))


if __name__ == '__main__':
    main(sys.argv[1:])
