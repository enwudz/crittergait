#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Track steps automatically: when each leg goes down (stance starts) and up (swing starts).

usage:
    python autoStepper.py clip.mp4              every cruise bout of the clip
    python autoStepper.py clip.mp4 12.5 21      from 12.5 to 21 s
or step a in trackBatch, which does the bouts in the step tracking plan.

The marks are NOT used by analyzeSteps yet. They wait in their own sheets until they have
been checked and approved with stepChecker.py (step k in trackBatch):
    autosteps_<start>-<end>   the marks, same layout as a steptracking sheet
    auto_checks               the marks to look at: the doubtful ones, and some picked at random
    auto_bouts                start and end of each bout, and when it was tracked
A bout that already has marks made by hand is left alone.

Needs the clip's tracked path (autoTracker, analyzeTrack), and autoStepper_model.npz next to this script.

How it works: remove the background, turn the animal head-right, straighten its bend along the
midline and scale it to body length. A small neural network then reads each side of the body (right side
mirrored) and gives, for every frame, the chance that each leg is on the ground. Downs and ups are where
that chance switches. It learned from hand-tracked H. exemplaris, Milnesium, Ramazzottius b1 and
Pseudechiniscus, filmed at 22 frames per second.

Each mark, and each stretch between marks, also gets a doubt score: the chance that the mark is more than
2 frames off, or that a step was missed there, learned by comparing the tracker with marks made by hand in
animals it had not seen. Those at DOUBT or above go on the list to check.

The rear legs (leg 4) of Milnesium are not reliable, so they are left out: track those by hand (frameStepper).
"""

import datetime
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

import cruiseSummaries
import gaitFunctions

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'autoStepper_model.npz')
VERSION = 'autoStepper 3'

DOUBT = 0.073         # check marks and gaps with at least this doubt score (Dec 2026: about 10% of the marks,
                      # which is enough for 97-98% within 2 frames in all taxa but Pseudechiniscus)
MARKS_PER_SPOT = 80   # also check one mark picked at random for every this many marks (at least one per bout)
SAME_LOOK = 8         # doubtful places this many frames apart or closer, in the same leg, are one check
TRAINED_FPS = 22

AUTO = cruiseSummaries.AUTO_PREFIX   # autosteps_: sheet with the marks of the tracker, never changed afterwards
CHECKED = 'autochecked_'     # the same marks with the corrections made so far (stepChecker)
CHECKS_SHEET = 'auto_checks'
BOUTS_SHEET = 'auto_bouts'
BOUT_COLUMNS = ['bout', 'start', 'end', 'tracked by', 'date']
CHECK_COLUMNS = ['bout', 'number', 'leg', 'time', 'question', 'why', 'done', 'seconds']

PX, LW, WW, PAD = 160, 240, 128, 1.5   # first crop: 160 px per body length; seconds of extra video each side
SL, SH, SPX = 152, 44, 120.            # straightened strip

#### the picture of the animal ###############################################

def _smooth(a, w):
    w = max(1, int(w)) | 1
    if w == 1:
        return a
    k = np.ones(w) / w
    return np.stack([np.convolve(np.pad(c, w // 2, mode='edge'), k, 'valid') for c in a.T], 1)


def _fill(a):
    a = a.copy(); i = np.arange(len(a))
    for j in range(a.shape[1]):
        ok = np.isfinite(a[:, j])
        if ok.any():
            a[:, j] = np.interp(i, i[ok], a[ok, j])
    return a


def readInfo(movie_file):
    ''' what we need from the clip's excel file, or None if its path has not been tracked and analyzed '''
    excel_exists, excel_file = gaitFunctions.checkForExcel(movie_file)
    if not excel_exists:
        return None
    sheets = pd.read_excel(excel_file, sheet_name=None)
    if not {'pathtracking', 'path_stats'} <= set(sheets) or 'xcoords' not in sheets['pathtracking'].columns:
        return None
    two = lambda name: dict(zip(sheets[name].iloc[:, 0], sheets[name].iloc[:, 1])) if name in sheets else {}
    path, stats = sheets['pathtracking'], two('path_stats')
    times = path['times'].values.astype(float)
    return dict(excel=excel_file, sheets=list(sheets), times=times, fps=1 / np.median(np.diff(times)),
                BL=float(stats['body length (pixels)']), x=path['xcoords'].values.astype(float),
                y=path['ycoords'].values.astype(float), species=str(two('identity').get('species', '')))

def background(movie, n=36):
    cap = cv2.VideoCapture(movie); N = int(cap.get(7)); want = set(np.linspace(0, max(N - 1, 1), n).astype(int))
    S, i = [], 0
    while cap.grab():
        if i in want:
            S.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY))
        i += 1
    if not S:
        raise IOError('cannot read ' + movie + ' (is it downloaded from OneDrive?)')
    S = np.array(S); bg = np.empty(S.shape[1:], np.float32)
    for y in range(0, S.shape[1], 128):
        bg[y:y + 128] = np.percentile(S[:, y:y + 128], 80, axis=0)
    return cv2.GaussianBlur(bg, (0, 0), 1)


def head_right(movie, info, bg, a, b):
    """Frames a..b: background removed, animal centred, head to the right, 160 px per body length."""
    BLx, fps, half = info['BL'], info['fps'], int(1.15 * info['BL'])
    xy = _fill(np.c_[info['x'], info['y']]); cap = cv2.VideoCapture(movie); keep = []; i = 0
    while i <= b and cap.grab():
        if i >= a:
            f = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            x0, y0 = int(xy[min(i, len(xy) - 1), 0]) - half, int(xy[min(i, len(xy) - 1), 1]) - half
            c = cv2.warpAffine(cv2.subtract(bg, f.astype(np.float32)), np.float32([[1, 0, -x0], [0, 1, -y0]]), (2 * half, 2 * half), borderValue=0)
            keep.append((np.clip(c, 0, 255).astype(np.uint8), x0, y0))
        i += 1
    T = len(keep); C = np.full((T, 2), np.nan); AX = C.copy(); LN = np.full(T, np.nan); lev = []
    q4 = slice(half - half // 4, half + half // 4)
    for t, (c, x0, y0) in enumerate(keep):
        g = cv2.GaussianBlur(c, (0, 0), 2); th = max(12, .25 * np.percentile(g[q4, q4], 90))
        m = cv2.morphologyEx((g > th).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n < 2:
            continue
        k = 1 + np.argmax(st[1:, 4] * np.exp(-np.hypot(*(cen[1:] - half).T) / (.4 * BLx))); ys, xs = np.nonzero(lab == k)
        if len(xs) < 200:
            continue
        cx, cy = xs.mean(), ys.mean(); v = np.linalg.eigh(np.cov(np.vstack([xs - cx, ys - cy])))[1]
        C[t] = cx + x0, cy + y0; AX[t] = v[:, 1]; pr = (xs - cx) * v[0, 1] + (ys - cy) * v[1, 1]
        LN[t] = np.percentile(pr, 99.5) - np.percentile(pr, .5); lev.append(np.percentile(c[lab == k], 80))
    if T < 20 or np.isfinite(C[:, 0]).mean() < .7:
        raise ValueError('animal not found in this stretch')
    C, AX, BL = _fill(C), _fill(AX), np.nanmedian(LN)
    for t in range(1, T):
        if (AX[t] * AX[t - 1]).sum() < 0:
            AX[t] *= -1
    w = round(.3 * fps); cs = _smooth(C, w)
    if (AX * _smooth(np.gradient(cs, axis=0), fps)).sum() < 0:
        AX *= -1
    ang = _smooth(np.unwrap(np.arctan2(AX[:, 1], AX[:, 0]))[:, None], w)[:, 0]
    z, gain = PX / BL, 170 / max(15, np.median(lev)); B = np.empty((T, WW, LW), np.uint8)
    for t, (c, x0, y0) in enumerate(keep):
        X, Y = cs[t, 0] - x0, cs[t, 1] - y0; ca, sa = np.cos(ang[t]) * z, np.sin(ang[t]) * z
        M = np.float32([[ca, sa, LW / 2 - ca * X - sa * Y], [-sa, ca, WW / 2 + sa * X - ca * Y]])
        B[t] = np.clip(cv2.warpAffine(c.astype(np.float32) * gain, M, (LW, WW), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR), 0, 255)
    return B, np.hypot(*np.gradient(cs, axis=0).T) / BL          # pictures, speed in body lengths per frame


def straighten(B, fps):
    """(T, 2 sides, 44, 152): distance along the body x distance from the midline; side 0 = left."""
    T, W, Lw = B.shape; K, E = np.full((T, 4), np.nan), np.full((T, 2), np.nan)
    for t in range(T):
        m = cv2.morphologyEx((cv2.GaussianBlur(B[t], (0, 0), 2.) > 45).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cn = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not cn:
            continue
        q = max(cn, key=lambda c: cv2.contourArea(c) * np.exp(-np.hypot(c[:, 0, 0].mean() - Lw / 2, c[:, 0, 1].mean() - W / 2) / 40))
        m[:] = 0; cv2.drawContours(m, [q], -1, 1, -1); d = distance_transform_edt(m); r = np.percentile(d[m > 0], 98)
        o = cv2.dilate((d > .45 * r).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(.45 * r) + 1,) * 2)) & m
        n, lab, st, _ = cv2.connectedComponentsWithStats(o); o = lab == 1 + np.argmax(st[1:, 4])
        a = o.sum(0); cols = np.where(a > 2)[0]
        if len(cols) < 40:
            continue
        yc = (o * np.arange(W)[:, None]).sum(0)[cols] / a[cols]
        K[t] = np.polyfit((cols - Lw / 2) / 80., yc - W / 2, 3, w=np.sqrt(a[cols])); E[t] = cols[0], cols[-1]
    s = max(1, .12 * fps); K = gaussian_filter1d(_fill(K), s, axis=0, mode='nearest'); E = gaussian_filter1d(_fill(E), 2 * s, axis=0, mode='nearest')
    x = np.linspace(-20, Lw + 20, 560); u = (x - Lw / 2) / 80.; A = []
    for t in range(T):
        uc = np.clip(u, (E[t, 0] - Lw / 2) / 80., (E[t, 1] - Lw / 2) / 80.)
        y = np.polyval(K[t], uc) + np.polyval(np.polyder(K[t]), uc) * (u - uc) + W / 2
        s_ = np.cumsum(np.hypot(np.gradient(x), np.gradient(y))); A.append((*np.interp(E[t], x, s_), y, s_))
    ln = np.median([a[1] - a[0] for a in A]); out = np.empty((T, 2, SH, SL), np.uint8); r = (np.arange(SH) + .5) * ln / SPX
    for t, (s0, s1, y, s_) in enumerate(A):
        q = (s0 + s1) / 2 + (np.arange(SL) - SL / 2) * ln / SPX; mx, my = np.interp(q, s_, x), np.interp(q, s_, y)
        tx, ty = np.gradient(mx), np.gradient(my); nn = np.hypot(tx, ty); tx, ty = tx / nn, ty / nn
        for side, sg in ((0, -1), (1, 1)):
            out[t, side] = cv2.remap(B[t], (mx[None] - sg * ty[None] * r[:, None]).astype(np.float32),
                                     (my[None] + sg * tx[None] * r[:, None]).astype(np.float32), cv2.INTER_LINEAR)
    return out


#### the network (plain numpy) ##############################################

def _conv2(x, w, b, st):
    N, C, H, W = x.shape; o, _, k, _ = w.shape; x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    v = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))[:, :, ::st[0], ::st[1]]      # N C h w 3 3
    h, q = v.shape[2:4]; v = v.transpose(0, 2, 3, 1, 4, 5).reshape(N * h * q, -1)
    return np.maximum(v @ w.reshape(o, -1).T + b, 0).reshape(N, h, q, o).transpose(0, 3, 1, 2)


def _conv1(z, w, b, d=1):                                    # z: channels x T
    k = w.shape[2]
    if k == 1:
        return w[:, :, 0] @ z + b[:, None]
    p = np.pad(z, ((0, 0), (d, d))); T = z.shape[1]
    return sum(w[:, :, i] @ p[:, i * d:i * d + T] for i in range(3)) + b[:, None]


def _net(W, k, x, v):
    g = lambda s: W[f'{k}.{s}']; T = len(x)
    p, n = np.concatenate([x[:1], x[:-1]]), np.concatenate([x[1:], x[-1:]]); z = np.stack([x, x - p, n - x], 1); Z = []
    for i in range(0, T, 64):
        q = z[i:i + 64]
        for c in range(4):
            q = _conv2(q, g(f'c{c}.w'), g(f'c{c}.b'), g(f'c{c}.s'))
        q = np.maximum(np.einsum('nchw,oc->nohw', q, g('pj.w')[:, :, 0, 0]) + g('pj.b')[None, :, None, None], 0)
        Z.append(np.maximum(q.reshape(len(q), -1) @ g('lin.w').T + g('lin.b'), 0))
    z = _conv1(np.vstack([np.concatenate(Z).T, v[None]]), g('inp.w'), g('inp.b'))
    for i in range(7):
        q = _conv1(z, g(f't{i}.w'), g(f't{i}.b'), int(g(f't{i}.d'))); r = q.reshape(8, -1, T)
        q = ((r - r.mean((1, 2), keepdims=True)) / np.sqrt(r.var((1, 2), keepdims=True) + 1e-5)).reshape(q.shape) * g(f't{i}.gw')[:, None] + g(f't{i}.gb')[:, None]
        z = z + _conv1(np.maximum(q, 0), g(f't{i}.ow'), g(f't{i}.ob'))
    return 1 / (1 + np.exp(-_conv1(np.maximum(z, 0), g('out.w'), g('out.b')).T))


def stance_chance(W, S, v, stretch=1.):
    T = len(v); t = np.arange(0, T - 1 + 1e-6, stretch); i = np.floor(t).astype(int); j = np.minimum(i + 1, T - 1)
    f = (t - i).astype(np.float32)[:, None, None]; P = np.zeros((T, 2, 4)); K = int(W['n_models'])
    for s in (0, 1):
        q = S[:, s, 2:42, 4:148].astype(np.float32) / 128; x = q[i] * (1 - f) + q[j] * f
        p = np.mean([_net(W, k, x, (v[i] * stretch * 20).astype(np.float32)) for k in range(K)], 0)
        for l in range(4):
            P[:, s, l] = np.interp(np.arange(T), t, p[:, l])
    return P


#### from stance chance to downs and ups ####################################

def _path(p, pen=3.):
    """Most likely stance/swing sequence, with a cost for every switch."""
    p = np.clip(p, 1e-3, 1 - 1e-3); l = np.log(p / (1 - p)); T = len(l); b, c = np.zeros(T, bool), np.zeros(T, bool); s0, s1 = 0., l[0]
    for t in range(1, T):
        b[t] = s1 - pen > s0; c[t] = s0 - pen > s1
        s0, s1 = max(s0, s1 - pen), max(s1, s0 - pen) + l[t]
    st = np.zeros(T, int); st[-1] = s1 > s0
    for t in range(T - 1, 0, -1):
        st[t - 1] = (1 - st[t]) if (c[t] if st[t] else b[t]) else st[t]
    return st


def marks(P, fps):
    out = {}
    for s in (0, 1):
        for l in range(4):
            st = _path(P[:, s, l])
            for val, mn in ((0, round(.09 * fps)), (1, round(.12 * fps))):            # shortest swing, stance
                ch = np.r_[0, np.where(np.diff(st))[0] + 1, len(st)]
                for a, b in zip(ch[1:-2], ch[2:-1]):
                    if st[a] == val and b - a < mn:
                        st[a:b] = 1 - val
            d = np.diff(st); out[s, l] = np.where(d == 1)[0] + 1, np.where(d == -1)[0] + 1
    return out

#### which marks to check ####################################################

def taxonOf(species):
    ''' the group the doubt score knows this species as (anything else is scored like H. exemplaris) '''
    for start, name in [('mil', 'Milnesium'), ('ram', 'Ramazzottius b1'), ('pse', 'Pseudechiniscus')]:
        if species.lower().startswith(start):
            return name
    return 'H. exemplaris'

def doubtScore(W, kind, features):
    ''' the doubt score (0-1) of a mark (kind 'mark') or of a stretch between marks (kind 'gap'): boosted trees '''
    tree = {k: W['doubt.' + kind + '.' + k] for k in ['feature', 'threshold', 'left', 'right', 'value', 'leaf']}
    x = np.array([features.get(name, 0.) for name in W['doubt.' + kind + '.names']], float)
    rows = np.arange(len(tree['leaf']))
    node = np.zeros(len(rows), int)
    while not tree['leaf'][rows, node].all():
        below = x[tree['feature'][rows, node]] <= tree['threshold'][rows, node]
        node = np.where(tree['leaf'][rows, node], node, np.where(below, tree['left'][rows, node], tree['right'][rows, node]))
    return 1 / (1 + np.exp(-(W['doubt.' + kind + '.base'] + tree['value'][rows, node].sum())))

def markFeatures(p, i, kind):
    ''' how sharp and how sure one switch in the stance chance p is '''
    q = p if kind == 'down' else 1 - p   # chance of the new state
    n = len(q)
    at = lambda j: q[min(max(j, 0), n - 1)]
    before, after = q[max(i - 8, 0):i], q[i:min(i + 8, n)]
    rise = np.clip(np.diff(q[max(i - 6, 0):min(i + 7, n)]), 0, None)
    c = i - max(i - 6, 0) - 1
    return dict(jump=at(i) - at(i - 1), jump3=at(i + 1) - at(i - 2), jump5=at(i + 2) - at(i - 3),
                near=rise[max(c - 1, 0):c + 2].sum() / (rise.sum() + 1e-6),
                unsure_b=np.minimum(before, 1 - before).mean() if len(before) else .5,
                unsure_a=np.minimum(after, 1 - after).mean(),
                peak_b=1 - before.min() if len(before) else 0, peak_a=after.max(), up=float(kind == 'up'))

def legDoubts(W, p, downs, ups, j0, j1, leg, taxon):
    '''
    the marks of one leg and the stretches between them, with their doubt scores.
    p: chance of stance in each frame;  downs, ups: frames;  j0, j1: the bout is frames j0 to j1 - 1
    Returns [{'frame', 'kind': 'down', 'up', 'stance' or 'swing', 'a', 'b', 'doubt'}]; frame = where to look
    '''
    events = np.sort(np.r_[downs, ups]).astype(int)
    usual = np.median(np.diff(events)) if len(events) > 1 else 20
    same = {'L4': float(leg[1] == '4'), 'taxon ' + taxon: 1.}
    found = []
    for kind, frames in [('down', downs), ('up', ups)]:
        for i in frames:
            if j0 <= i < j1:
                others = np.abs(events - i)
                gap = others[others > 0].min() if (others > 0).any() else 20
                doubt = doubtScore(W, 'mark', dict(markFeatures(p, i, kind), gap=gap, rel=gap / usual, **same))
                found.append(dict(frame=int(i), kind=kind, a=int(i), b=int(i), doubt=doubt))
    # stretches that start before the bout or end after it are scored whole (the video around it was read too)
    cuts = np.r_[0, events, len(p)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        first, last = max(a, j0), min(b, j1)   # the part inside the bout
        if last - first < 2:
            continue
        stance = np.median(p[a:b]) > .5
        other = (1 - p[a:b]) if stance else p[a:b]   # chance of the opposite state
        inner = 2 if len(other) > 6 else 0           # leave out the switches themselves
        core = other[inner:len(other) - inner]
        alike = [y - x for x, y in zip(events[:-1], events[1:]) if (np.median(p[x:y]) > .5) == stance]
        doubt = doubtScore(W, 'gap', dict(len=b - a, rl=(b - a) / (np.median(alike) if alike else usual), mx=core.max(),
                                          mean=other.mean(), area=np.clip(core - .05, 0, None).sum(), st=float(stance), **same))
        worst = int(a + np.argmax(core) + inner)
        if first <= worst < last:
            found.append(dict(frame=worst, kind='stance' if stance else 'swing', a=int(first), b=int(last), doubt=doubt))
    return found

def chooseChecks(doubts, order, rng):
    '''
    the places to look at in one bout: the doubtful ones (those close together in one leg are one check), and
    some marks picked at random among the others.  doubts: {leg: [...] from legDoubts}
    Returns [(leg, [places], 'doubt' or 'random')], leg by leg and in order of time
    '''
    checks, others, number = [], [], 0
    for leg in order:
        places = sorted(doubts.get(leg, []), key=lambda d: d['frame'])
        number += sum(d['kind'] in ['down', 'up'] for d in places)
        groups = []
        for d in places:
            if d['doubt'] < DOUBT:
                continue
            if groups and d['frame'] - groups[-1][-1]['frame'] <= SAME_LOOK:
                groups[-1].append(d)
            else:
                groups.append([d])
        checks += [(leg, g, 'doubt') for g in groups]
        seen = [d['frame'] for g in groups for d in g]
        others += [(leg, d) for d in places if d['kind'] in ['down', 'up'] and d['doubt'] < DOUBT and
                   all(abs(d['frame'] - f) > SAME_LOOK for f in seen)]
    if others:
        some = rng.choice(len(others), min(len(others), max(1, int(round(number / MARKS_PER_SPOT)))), replace=False)
        checks += [(others[i][0], [others[i][1]], 'random') for i in some]
    return sorted(checks, key=lambda c: (order.index(c[0]), c[1][0]['frame']))

def question(places, timeOf):
    ''' what to look at, e.g. 'foot up at 21.863 s: right frame?' '''
    parts = []
    for d in places:
        if d['kind'] in ['down', 'up']:
            parts.append('foot {} at {:.3f} s: right frame?'.format(d['kind'], timeOf(d['frame'])))
        else:
            parts.append('{} from {:.3f} to {:.3f} s: any step missed?'.format(
                'on the ground' if d['kind'] == 'stance' else 'in the air', timeOf(d['a']), timeOf(d['b'])))
    return '  Also: '.join(parts)

#### tracking a bout, and saving it ##########################################

LEGS = ['L4', 'L3', 'L2', 'L1', 'R1', 'R2', 'R3', 'R4']   # outside to inside to outside, as in frameStepper

def autoSheet(sheet):
    ''' steptracking_8-17 -> autosteps_8-17 '''
    return sheet.replace('steptracking_', AUTO)

def checkedSheet(sheet):
    ''' steptracking_8-17 -> autochecked_8-17 '''
    return sheet.replace('steptracking_', CHECKED)

def loadModel():
    if not os.path.exists(MODEL_FILE):
        sys.exit('Cannot find ' + MODEL_FILE)
    with np.load(MODEL_FILE) as f:
        return {k: (f[k].astype(np.float32) if f[k].dtype == np.float16 else f[k]) for k in f.files}

def trackBout(W, movie_file, info, bg, start, end, rng=None):
    '''
    the marks and the list of checks for start to end (s):
    ({'L1_down': [times], ...}, [rows for CHECKS_SHEET, without bout], (time of the first frame, of the last frame))
    '''
    from frameStepper import stepTime
    times, fps = info['times'], info['fps']
    inside = np.where((times >= start - 1e-3) & (times <= end + 1e-3))[0]
    if len(inside) < 2:
        raise ValueError('no frames between {} and {} s'.format(start, end))
    pad = int(round(PAD * fps))
    f0, f1 = max(0, inside[0] - pad), min(len(times) - 1, inside[-1] + pad)
    pictures, speed = head_right(movie_file, info, bg, f0, f1)
    chance = stance_chance(W, straighten(pictures, fps), speed)
    found = marks(chance, fps)
    timeOf = lambda j: stepTime(times[min(f0 + j, len(times) - 1)])
    j0, j1 = inside[0] - f0, min(inside[-1] - f0 + 1, len(chance))
    taxon = taxonOf(info['species'])

    feet, doubts = {}, {}
    for leg in LEGS:
        if taxon == 'Milnesium' and leg[1] == '4':
            continue
        side, number = 'LR'.index(leg[0]), int(leg[1]) - 1
        downs, ups = found[side, number]
        for kind, frames in [('down', downs), ('up', ups)]:
            feet[leg + '_' + kind] = [timeOf(j) for j in frames if j0 <= j < j1]
        doubts[leg] = legDoubts(W, chance[:, side, number], downs, ups, j0, j1, leg, taxon)
    rng = rng or np.random.default_rng()
    checks = [dict(number=i + 1, leg=leg, time=timeOf(places[0]['frame']), question=question(places, timeOf),
                   why=why, done='', seconds=None)
              for i, (leg, places, why) in enumerate(chooseChecks(doubts, LEGS, rng))]
    return feet, checks, (float(times[inside[0]]), float(times[inside[-1]]))

def loadChecks(excel_file):
    ''' the auto_checks sheet, or an empty table '''
    try:
        checks = pd.read_excel(excel_file, sheet_name=CHECKS_SHEET)
    except Exception:   # no such sheet
        return pd.DataFrame(columns=CHECK_COLUMNS)
    checks['done'] = ['' if pd.isna(x) else str(x) for x in checks['done']]
    return checks

def writeSheets(excel_file, tables, remove=()):
    ''' write these sheets ({name: table}) and remove others, in one go '''
    with gaitFunctions.excelWriter(excel_file, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        for name in remove:
            if name in writer.book.sheetnames:
                del writer.book[name]
        for name, table in tables.items():
            table.to_excel(writer, index=False, sheet_name=name)

def handMarks(excel_file, start, end, sheet):
    ''' the steptracking sheet that already covers this bout (frameStepper's rule), or None '''
    import frameStepper
    covering = frameStepper.existingSheet(excel_file, start, end, sheet)[2]
    return covering if frameStepper.loadFootData(excel_file, covering) else None

def trackClip(movie_file, bouts=None, W=None):
    '''
    track the steps in these bouts of a clip and save them, with the list of checks, in its excel file.
    bouts: [(start, end, steptracking sheet name)], e.g. from the step tracking plan; None = its cruise bouts
    Returns the number of bouts tracked.
    '''
    info = readInfo(movie_file)
    if info is None:
        print('No analyzed path for ' + movie_file + ': run autoTracker.py (and analyzeTrack.py) first')
        return 0
    if bouts is None:
        clip = cruiseSummaries.readClip(movie_file)
        bouts = [(a, b, cruiseSummaries.sheetName(a, b)) for a, b in clip['bouts']]
        if not bouts:
            print('No cruise bouts in ' + movie_file)
            return 0
    if abs(info['fps'] - TRAINED_FPS) > 1:
        print('!!! {} has {:.1f} frames per second. autoStepper learned from {} fps videos: expect more mistakes'.format(
            movie_file, info['fps'], TRAINED_FPS))
    todo = []
    for start, end, sheet in bouts:
        by_hand = handMarks(info['excel'], start, end, sheet)
        if by_hand:
            print('... {:.1f}-{:.1f} s already has marks ({}): left alone'.format(start, end, by_hand))
        else:
            todo.append((start, end, sheet))
    if not todo:
        return 0
    W = W or loadModel()
    print('... reading the background of ' + movie_file, flush=True)
    bg = background(movie_file)
    checks, tables, remove, done = loadChecks(info['excel']), {}, [], []
    today = datetime.date.today().isoformat()
    for start, end, sheet in todo:
        try:
            feet, new, span = trackBout(W, movie_file, info, bg, start, end)
        except ValueError as problem:
            print('... {:.1f}-{:.1f} s: {}'.format(start, end, problem))
            continue
        tables[autoSheet(sheet)] = pd.DataFrame({'leg_state': list(feet), 'times': [' '.join(str(t) for t in v) for v in feet.values()]})
        done.append([sheet, *span, VERSION, today])
        remove.append(checkedSheet(sheet))   # corrections made to an earlier run no longer apply
        rows = pd.DataFrame([dict(row, bout=sheet) for row in new], columns=CHECK_COLUMNS)
        kept = checks[checks['bout'] != sheet]
        checks = pd.concat([kept, rows], ignore_index=True) if len(kept) else rows
        print('... {:.1f}-{:.1f} s: {} marks, {} to check'.format(start, end, sum(len(v) for v in feet.values()), len(new)), flush=True)
    if tables:
        table = pd.DataFrame(done, columns=BOUT_COLUMNS)
        if BOUTS_SHEET in info['sheets']:
            old = pd.read_excel(info['excel'], sheet_name=BOUTS_SHEET)
            table = pd.concat([old[~old['bout'].isin(table['bout'])], table], ignore_index=True)
        writeSheets(info['excel'], dict(tables, **{CHECKS_SHEET: checks, BOUTS_SHEET: table}), remove)
        if taxonOf(info['species']) == 'Milnesium':
            print('... legs 1-3 only: track the rear legs of Milnesium by hand after the check')
    return len(tables)

#### main ####################################################################

def main(args):
    movie_file = args[0]
    bouts = None
    if len(args) >= 3:
        start, end = float(args[1]), float(args[2])
        bouts = [(start, end, cruiseSummaries.sheetName(start, end))]
    if trackClip(movie_file, bouts):
        print('Next: python stepChecker.py ' + movie_file)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1:])
    else:
        main([gaitFunctions.selectFile(['mp4', 'mov'])])
