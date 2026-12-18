#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created Dec 2026

@author: iwoods

One picture ('portrait') of each animal, to see its appearance and morphology at a glance.

usage:
    python critterPortraits.py      every animal in this folder that has no portrait yet
(combineClips.py runs this automatically, after it makes the combined file.)

For each animal (all of its clips together), the portrait is the frame where the animal is:
    - stretched out : its length is near the longest it gets
    - in focus      : the image of the animal is sharp
    - not bent      : its midline is straight
    - on a clean background : no debris or other objects around it
The animal is turned head-up and cropped to the SAME SIZE for every animal, of every species
and in every folder, so their sizes can be compared: 1.3 x the length of the biggest Milnesium
(0.78 x 0.33 mm), saved as a 684 x 1596 pixel picture (the size of the old 'nice image' crops).

An animal that already has a portrait is skipped: delete its picture to make a new one.

Saves in critter_portraits/:
    <animal>_portrait.png   the portrait (<animal> is the individual's id, as in combineClips)
    portrait_info.csv       for each portrait: clip, frame, time, and the score of each criterion
    all_portraits.png       every portrait in this folder, side by side

How the frame is chosen:
1. From the tracking data (autoTracker), keep frames where tracking is ok, the crop fits
   inside the picture, and the tracked length is within 10% of the animal's 95th percentile
   length. Of those, look closely at the CANDIDATES frames that are longest and fill their
   outline best (straight animals fill it; curled ones do not).
2. In each of those frames, find the animal by subtracting the background (as autoTracker
   does), turn it head-up along its long axis, and measure:
     length    : top to bottom of the animal, in mm
     sharpness : variance of the Laplacian over the animal (higher = more in focus)
     bend      : how far the midline wanders from a straight line (RMS, as a fraction of length)
     clutter   : fraction of the background around the animal with other objects on it
                 (anything that stands out from its surroundings, whether it moves or not)
3. Each is turned into a score from 0 to 1:
     extension = length / the animal's longest of these frames
     focus     = sharpness / the animal's sharpest of these frames
     straight  = 1 - bend / BEND_LIMIT          (0 if bend >= BEND_LIMIT)
     clean     = 1 - clutter / CLUTTER_LIMIT    (0 if clutter >= CLUTTER_LIMIT)
   Among frames with extension >= MIN_EXTENSION, the portrait is the one with the highest
   extension + focus + straight + clean.
"""

import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import gaitFunctions
import autoTracker

PORTRAIT_FOLDER = 'critter_portraits'
INFO_FILE = 'portrait_info.csv'
SHEET_FILE = 'all_portraits.png'

SIZE_SPECIES = 'Milnesium'  # the crop fits the biggest animal of this species (grabCritter.getMeasurements)
LENGTH_MARGIN = 1.3   # crop height = 1.3 x the length of the biggest Milnesium (0.598 mm): 0.78 mm
PORTRAIT_HEIGHT = 1596  # every portrait is this many pixels tall and wide,
PORTRAIT_WIDTH = 684    # as the old 'nice image' crops (grabCritter, manual crop option)
CANDIDATES = 40       # frames per animal that are looked at closely
MIN_GAP = 3           # candidate frames from one clip are at least this many frames apart
MIN_EXTENSION = 0.95  # the portrait is at least this fraction of the longest candidate
BEND_LIMIT = 0.05     # midline wobble (RMS, fraction of body length) that scores 0 for straight
CLUTTER_LIMIT = 0.02  # fraction of the background with objects on it that scores 0 for clean

def main():
    makePortraits()

#### which clips belong to which animal ######################################

def animalClips(clips=None):
    '''
    {animal id: [movie files]}. clips = [(movie file, animal id)] (from combineClips),
    or None to find the clips in this folder and their ids, as combineClips does.
    '''
    if clips is None:
        import combineClips
        clips = [(movie, combineClips.clipIdentity(movie, excel)['uniq_id'])
                 for movie, excel in combineClips.findClips()]
    animals = {}
    for movie, uid in clips:
        animals.setdefault(uid, []).append(movie)
    return animals

def portraitFile(uid):
    return os.path.join(PORTRAIT_FOLDER, uid + '_portrait.png')

#### tracking data for a clip ################################################

def clipTracking(movie_file):
    '''
    Tracking data for one clip: the pathtracking sheet, the scale (pixels per mm),
    the pixel threshold autoTracker used, and the size of the picture.
    None if the clip is not tracked yet, or has no scale.
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    df = gaitFunctions.readSheet(excel_file, 'pathtracking')
    stats = gaitFunctions.loadPathStats(movie_file)
    scale = pd.to_numeric(stats.get('scale', np.nan), errors='coerce')
    if df is None or 'xcoords' not in df.columns or not scale > 0:
        return None
    thresholds = [c.split('_')[-1] for c in df.columns if c.startswith('tracking_uncertainty_')]
    threshold = int(thresholds[0]) if thresholds and thresholds[0].isdigit() else 12
    vid = cv2.VideoCapture(movie_file)
    width, height = int(vid.get(3)), int(vid.get(4))
    vid.release()

    ok = np.ones(len(df), bool)
    if 'tracking_status' in df.columns:
        ok = df['tracking_status'].values == 'ok'
    elif 'path_status' in df.columns:  # older clips
        ok = df['path_status'].values == 'ok'
    if not ok.any():
        ok = np.ones(len(df), bool)
    return {'movie': movie_file, 'df': df, 'scale': float(scale), 'threshold': threshold,
            'width': width, 'height': height, 'ok': ok}

def lengthsMm(track):
    ''' tracked length (mm) in each frame where tracking is ok '''
    return track['df']['lengths'].values.astype(float)[track['ok']] / track['scale']

def headBearing(track, row):
    ''' direction of the head in this frame (degrees: 0 = up in the picture, 90 = right) '''
    df = track['df']
    for column in ['body_bearing', 'filtered_bearings', 'bearings']:
        if column in df.columns and np.isfinite(pd.to_numeric(df[column].values[row], errors='coerce')):
            return float(df[column].values[row])
    return 0.0

#### the size of the crop ####################################################

def cropSize(tracks):
    '''
    (height mm, width mm, height pixels, width pixels) of every portrait: the same for every
    animal of every species, so sizes can be compared. The crop is LENGTH_MARGIN x the length
    of the biggest Milnesium (grabCritter's table of maximum lengths), and the picture is
    PORTRAIT_WIDTH x PORTRAIT_HEIGHT pixels, the size of the old 'nice image' crops.
    tracks = {animal id: [tracking data for each of its clips]}, to warn about animals that do not fit.
    '''
    import grabCritter
    max_lengths, _ = grabCritter.getMeasurements()  # micrometers
    height_mm = LENGTH_MARGIN * max_lengths[SIZE_SPECIES] / 1000
    width_mm = height_mm * PORTRAIT_WIDTH / PORTRAIT_HEIGHT
    for uid, ts in tracks.items():
        length = np.percentile(np.concatenate([lengthsMm(t) for t in ts]), 95)
        if length > height_mm / 1.1:
            print(' ---> ' + uid + ' (' + str(np.round(length, 3)) + ' mm) is too long for the portrait ' +
                  'size (' + str(np.round(height_mm, 3)) + ' mm): its head or tail may be cut off')
    return height_mm, width_mm, PORTRAIT_HEIGHT, PORTRAIT_WIDTH

#### step 1: candidate frames from the tracking data #########################

def candidateFrames(tracks, height_mm, width_mm):
    '''
    [(track, row)] for the frames worth a close look: tracking ok, the crop fits inside the
    picture, stretched out (length within 10% of the 95th percentile), and the best
    stretched + straight score from the tracking data.
    '''
    rows = []
    for t in tracks:
        df = t['df']
        lengths = df['lengths'].values.astype(float) / t['scale']
        fill = df['areas'].values.astype(float) / np.maximum(df['lengths'].values * df['widths'].values, 1)
        bearing = np.radians([headBearing(t, r) for r in range(len(df))])
        half_h, half_w = height_mm * t['scale'] / 2, width_mm * t['scale'] / 2
        reach_x = half_w * np.abs(np.cos(bearing)) + half_h * np.abs(np.sin(bearing))
        reach_y = half_w * np.abs(np.sin(bearing)) + half_h * np.abs(np.cos(bearing))
        x, y = df['xcoords'].values.astype(float), df['ycoords'].values.astype(float)
        fits = (x - reach_x >= 0) & (x + reach_x < t['width']) & (y - reach_y >= 0) & (y + reach_y < t['height'])
        for r in range(len(df)):
            rows.append((t, r, lengths[r], fill[r], t['ok'][r], fits[r]))

    usable = [row for row in rows if row[4] and row[5]] or [row for row in rows if row[4]]
    p95 = np.percentile([row[2] for row in usable], 95)
    stretched = [row for row in usable if 0.9 * p95 <= row[2] <= 1.1 * p95] or usable
    best_fill = max(row[3] for row in stretched)
    stretched.sort(key=lambda row: min(row[2] / p95, 1) + row[3] / best_fill, reverse=True)

    chosen = []
    for t, r, *_ in stretched:
        if all(t is not t2 or abs(r - r2) >= MIN_GAP for t2, r2 in chosen):
            chosen.append((t, r))
        if len(chosen) == CANDIDATES:
            break
    return chosen

def readFrames(movie_file, frame_numbers):
    ''' {frame number: frame}, reading the movie from the start (exact frames, unlike seeking) '''
    wanted = set(frame_numbers)
    frames = {}
    vid = cv2.VideoCapture(movie_file)
    number = 0
    while wanted - set(frames) and number <= max(wanted):
        if not vid.grab():
            break
        if number in wanted:
            ret, frame = vid.retrieve()
            if ret:
                frames[number] = frame
        number += 1
    vid.release()
    return frames

#### step 2: measure each candidate frame ####################################

def portraitCrop(frame, background, track, row, height_px, width_px):
    '''
    Find the animal near its tracked position, turn it head-up along its long axis and crop it.
    Returns (color crop, gray crop, animal mask, mask of pixels inside the picture), all
    height_px x width_px at the clip's own scale, or None if the animal is not found.
    '''
    df = track['df']
    x, y = float(df['xcoords'].values[row]), float(df['ycoords'].values[row])
    reach = int(np.hypot(height_px, width_px) / 2) + 1
    x0, y0 = max(int(x) - reach, 0), max(int(y) - reach, 0)
    x1, y1 = min(int(x) + reach, frame.shape[1]), min(int(y) + reach, frame.shape[0])
    window, window_bg = frame[y0:y1, x0:x1], background[y0:y1, x0:x1]

    # the animal: what differs from the background, the piece nearest the tracked position
    diff = autoTracker.differenceFromBackground(window, window_bg, 1)
    binary = autoTracker.binaryFromDifference(diff, track['threshold'], 1)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None
    big = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= 0.2 * stats[1:, cv2.CC_STAT_AREA].max()]
    animal = min(big, key=lambda k: np.hypot(centroids[k][0] - (x - x0), centroids[k][1] - (y - y0)))
    ys, xs = np.nonzero(labels == animal)
    cx, cy = xs.mean(), ys.mean()

    # long axis of the animal, pointing toward the head (tracked head position or bearing)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(np.vstack([xs - cx, ys - cy])))
    axis = eigenvectors[:, np.argmax(eigenvalues)]
    if 'head_x' in df.columns and np.isfinite(pd.to_numeric(df['head_x'].values[row], errors='coerce')):
        toward_head = np.array([df['head_x'].values[row] - x, df['head_y'].values[row] - y], float)
    else:
        b = np.radians(headBearing(track, row))
        toward_head = np.array([np.sin(b), -np.cos(b)])
    if np.dot(axis, toward_head) < 0:
        axis = -axis
    bearing = np.degrees(np.arctan2(axis[0], -axis[1]))  # 0 = up, 90 = right

    # turn the head up (rotate counterclockwise by the bearing), centered on the animal
    M = cv2.getRotationMatrix2D((x0 + cx, y0 + cy), bearing, 1.0)
    M[0, 2] += width_px / 2 - (x0 + cx)
    M[1, 2] += height_px / 2 - (y0 + cy)
    size = (width_px, height_px)
    fill_color = tuple(int(v) for v in np.median(frame[::8, ::8].reshape(-1, 3), axis=0))
    color = cv2.warpAffine(frame, M, size, flags=cv2.INTER_LINEAR, borderValue=fill_color)
    full_mask = np.zeros(frame.shape[:2], np.uint8)
    full_mask[y0:y1, x0:x1] = (labels == animal).astype(np.uint8) * 255
    mask = cv2.warpAffine(full_mask, M, size, flags=cv2.INTER_NEAREST) > 0
    inside = cv2.warpAffine(np.full(frame.shape[:2], 255, np.uint8), M, size, flags=cv2.INTER_NEAREST) > 0
    return color, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), mask, inside

def measureCrop(gray, mask, inside):
    ''' length (pixels), sharpness, bend and clutter of the animal in a head-up crop '''
    rows = np.nonzero(mask.any(axis=1))[0]
    length = rows[-1] - rows[0] + 1

    # sharpness: variance of the Laplacian over the animal and its outline
    outline = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    laplacian = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_64F)
    sharpness = laplacian[outline].var()

    # bend: the midline (middle of the animal in each row, middle 80% of the body),
    # RMS distance from a straight line, as a fraction of length
    body = rows[(rows >= rows[0] + 0.1 * length) & (rows <= rows[-1] - 0.1 * length)]
    midline = np.array([np.median(np.nonzero(mask[r])[0]) for r in body])
    if len(body) > 10:
        midline = np.convolve(midline, np.ones(5) / 5, mode='valid')
        body = body[2:-2]
        residuals = midline - np.polyval(np.polyfit(body, midline, 1), body)
        bend = np.sqrt(np.mean(residuals ** 2)) / length
    else:
        bend = np.nan

    # clutter: around the animal (well away from its legs), pixels that stand out from
    # their surroundings, or that are outside the picture
    away = cv2.dilate(mask.astype(np.uint8), np.ones((int(0.15 * length) | 1,) * 2, np.uint8)) == 0
    sigma = max(0.05 * length, 3)
    contrast = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), sigma)).astype(float)
    around = away & inside
    if around.sum() == 0:
        return length, sharpness, bend, 1.0
    noise = np.median(np.abs(contrast[around] - np.median(contrast[around])))
    standout = ((contrast > max(12, 6 * noise)) & around).astype(np.uint8)
    standout = cv2.morphologyEx(standout, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    clutter = (standout.sum() + (away & ~inside).sum()) / away.sum()
    return length, sharpness, bend, clutter

#### one animal ##############################################################

def animalPortrait(uid, tracks, height_mm, width_mm, height_px, width_px):
    '''
    Choose and save the portrait of one animal. Returns its row for portrait_info.csv,
    or None if no frame could be used.
    '''
    candidates = candidateFrames(tracks, height_mm, width_mm)
    measured = []
    for track in tracks:
        rows = [r for t, r in candidates if t is track]
        if not rows:
            continue
        background = autoTracker.makeBackground(track['movie'])
        crop_h = int(round(height_mm * track['scale'] / 2)) * 2
        crop_w = int(round(width_mm * track['scale'] / 2)) * 2
        frames = readFrames(track['movie'], rows)
        for r in rows:
            if r not in frames:
                continue
            crop = portraitCrop(frames[r], background, track, r, crop_h, crop_w)
            if crop is None:
                continue
            color, gray, mask, inside = crop
            length, sharpness, bend, clutter = measureCrop(gray, mask, inside)
            measured.append({'track': track, 'row': r, 'color': color, 'length (mm)': length / track['scale'],
                             'sharpness': sharpness, 'bend': bend, 'clutter': clutter})
    if not measured:
        return None

    m = pd.DataFrame(measured)
    m['extension'] = m['length (mm)'] / m['length (mm)'].max()
    m['focus'] = m['sharpness'] / m['sharpness'].max()
    m['straight'] = 1 - np.clip(m['bend'].fillna(BEND_LIMIT) / BEND_LIMIT, 0, 1)
    m['clean'] = 1 - np.clip(m['clutter'] / CLUTTER_LIMIT, 0, 1)
    m['score'] = m['extension'] + m['focus'] + m['straight'] + m['clean']
    m.loc[m['extension'] < MIN_EXTENSION, 'score'] = -np.inf
    best = m.loc[m['score'].idxmax()]

    portrait = cv2.resize(best['color'], (width_px, height_px), interpolation=cv2.INTER_AREA)
    cv2.imwrite(portraitFile(uid), portrait)
    track, row = best['track'], int(best['row'])
    info = {'animal': uid, 'clip': os.path.splitext(os.path.basename(track['movie']))[0], 'frame': row,
            'time (s)': float(track['df']['times'].values[row]), 'frames looked at': len(m)}
    for key in ['length (mm)', 'bend', 'clutter', 'extension', 'focus', 'straight', 'clean', 'score']:
        info[key] = np.round(float(best[key]), 4)
    print('   ' + uid + ': ' + info['clip'] + ' frame ' + str(row) + ' (extension ' + str(info['extension']) +
          ', focus ' + str(info['focus']) + ', straight ' + str(info['straight']) + ', clean ' + str(info['clean']) + ')')
    return info

#### all animals #############################################################

def makePortraits(clips=None):
    '''
    A portrait of every animal here that does not have one yet.
    clips = [(movie file, animal id)] (from combineClips), or None to find them.
    Returns the number of new portraits.
    '''
    animals = animalClips(clips)
    os.makedirs(PORTRAIT_FOLDER, exist_ok=True)
    tracks = {}
    for uid, movies in animals.items():
        found = [t for t in (clipTracking(m) for m in movies) if t is not None]
        if found:
            tracks[uid] = found
    if not tracks:
        print('(no portraits: no tracked clips with a scale here)')
        return 0

    height_mm, width_mm, height_px, width_px = cropSize(tracks)
    todo = [uid for uid in sorted(tracks) if not os.path.exists(portraitFile(uid))]
    print('\nPortraits: ' + str(len(tracks) - len(todo)) + ' animals have one already, ' + str(len(todo)) + ' to make')

    info_file = os.path.join(PORTRAIT_FOLDER, INFO_FILE)
    rows = []
    for uid in todo:
        try:
            info = animalPortrait(uid, tracks[uid], height_mm, width_mm, height_px, width_px)
        except Exception as problem:  # one animal never stops the others
            print('   ' + uid + ': no portrait (' + str(problem) + ')')
            continue
        if info is None:
            print('   ' + uid + ': no portrait (animal not found in its frames)')
        else:
            rows.append(info)
    if rows:
        old = pd.read_csv(info_file) if os.path.exists(info_file) else pd.DataFrame()
        old = old[~old['animal'].isin([r['animal'] for r in rows])] if len(old) else old
        pd.concat([old, pd.DataFrame(rows)]).sort_values('animal').to_csv(info_file, index=False)
    portraitSheet()
    return len(rows)

def portraitSheet(per_row=10, shrink=2):
    ''' every portrait in the folder side by side (at 1/shrink size), with its name, in all_portraits.png '''
    files = sorted(glob.glob(os.path.join(PORTRAIT_FOLDER, '*_portrait.png')))
    if not files:
        return
    width, height = PORTRAIT_WIDTH // shrink, PORTRAIT_HEIGHT // shrink
    names = [os.path.basename(f).replace('_portrait.png', '') for f in files]
    label = max(int(height * 0.06), 20)
    font_scale = 0.9 * label / 30  # one size for every name, small enough for the longest
    while font_scale > 0.2 and max(cv2.getTextSize(n, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0]
                                   for n in names) > width - 10:
        font_scale *= 0.9
    tiles = []
    for f, name in zip(files, names):
        image = cv2.resize(cv2.imread(f), (width, height), interpolation=cv2.INTER_AREA)
        banner = np.full((label, width, 3), 255, np.uint8)
        cv2.putText(banner, name, (5, int(label * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([banner, image]))
    blank = np.full_like(tiles[0], 255)
    rows = [tiles[i:i + per_row] for i in range(0, len(tiles), per_row)]
    rows[-1] = rows[-1] + [blank] * (len(rows[0]) - len(rows[-1]))
    cv2.imwrite(os.path.join(PORTRAIT_FOLDER, SHEET_FILE), np.vstack([np.hstack(r) for r in rows]))

if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(__doc__)
    else:
        main()
