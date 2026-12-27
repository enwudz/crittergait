#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Box walker: a schematic movie of the legs, one box per leg, laid out like the animal
seen from above (head up: L1 R1 at the top, ... ). In each frame, a leg's box is
gray while the leg is down (stance) and colored while it is up (swing), in the color
of the gait style (ICP) of that frame, which is also written underneath.

Needs the gait_styles sheet (from frameStepper.py, then analyzeSteps.py).

usage:
    python boxWalker.py clip.mp4                  coordinated legs (e.g. tardigrade legs 1-3)
    python boxWalker.py clip.mp4 special          special legs (e.g. tardigrade 4th legs)
    python boxWalker.py clip.mp4 coordinated 10   ... at 10 frames per second

Makes <clip>_boxwalker_<legs>.mp4 (played at the clip's frame rate unless you give one).
walkaPalooza.py puts this next to the walking animal and its step diagram.
"""

import os
import sys
import cv2
import numpy as np
import gaitFunctions
import plotStyles

FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND = (0, 0, 0)
STANCE = (105, 105, 105)       # dim gray
NOT_IN_SET = (45, 45, 45)      # legs that are not in the leg set being shown

def hexToBGR(color):
    ''' '#d22d7b' or a matplotlib color name -> (blue, green, red) for OpenCV '''
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(color)
    return (int(b * 255), int(g * 255), int(r * 255))

def icpColors():
    ''' {gait style: BGR color} '''
    patterns, colors = plotStyles.swingPatternColors()
    return {p: hexToBGR(c) for p, c in zip(patterns, colors)}

def loadGaits(movie_file, leg_set='coordinated'):
    '''
    From the gait_styles sheet: frame times, the legs swinging in each frame (list of sets),
    the gait style of each frame for this leg set, the species, and the legs in the set.
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    gaits = gaitFunctions.loadGaitData(movie_file, excel_file)
    if gaits is None:
        return None
    info = gaitFunctions.loadIdentityInfo(movie_file, excel_file) or {}
    species = info.get('species', 'tardigrade')
    coordinated_legs, special_legs = gaitFunctions.getLegLists(species, printreport=False)
    legs = special_legs if leg_set == 'special' else coordinated_legs
    if not legs:
        sys.exit('No ' + leg_set + ' legs for a ' + species)
    swinging = [set(str(s).split('_')) if isinstance(s, str) else set() for s in gaits['swinging_leg'].values]
    styles = gaits[leg_set + '_icps'].fillna('no data').astype(str).values
    return gaits['frametimes'].values.astype(float), swinging, styles, species, legs

#### drawing #################################################################

def legGrid(species):
    ''' rows of [left leg, right leg], front to back '''
    all_legs = gaitFunctions.getLegNames(gaitFunctions.getFeetFromSpecies(species))
    return [[all_legs[i], all_legs[i + 1]] for i in range(0, len(all_legs), 2)]

def boxPanel(grid, legs, swinging, style, colors, height=720):
    '''
    one frame of the box walker: an image (height tall). grid = rows of [left, right] legs,
    legs = the leg set shown, swinging = legs up in this frame, style = gait style (ICP)
    '''
    rows = len(grid)
    text_height = int(height * 0.22)
    box = int((height - text_height) / rows)
    gap = int(0.6 * box)  # down the middle, like a body
    width = 2 * box + gap
    panel = np.full((height, width, 3), BACKGROUND, np.uint8)
    style_color = colors.get(style, (255, 255, 255))
    margin = int(box * 0.06)
    for r, pair in enumerate(grid):
        for c, leg in enumerate(pair):
            x, y = c * (box + gap), r * box
            if leg not in legs:
                color = NOT_IN_SET
            elif leg in swinging:
                color = style_color
            else:
                color = STANCE
            cv2.rectangle(panel, (x + margin, y + margin), (x + box - margin, y + box - margin), color, -1)
            cv2.putText(panel, leg, (x + 2 * margin, y + 6 * margin), FONT, box / 260, (230, 230, 230), 1, cv2.LINE_AA)
    # the gait style underneath, as big as fits (two words per line at most)
    words = style.split(' ')
    lines = [' '.join(words[:2]), ' '.join(words[2:])] if len(words) > 2 else [style]
    if len(words) == 2:
        lines = words
    scale = min(box / 70, 2.2)
    while max(cv2.getTextSize(line, FONT, scale, 3)[0][0] for line in lines) > width - 10 and scale > 0.3:
        scale *= 0.9
    for k, line in enumerate(lines):
        size = cv2.getTextSize(line, FONT, scale, 3)[0]
        y = rows * box + int(text_height * (0.4 + 0.42 * k))
        cv2.putText(panel, line, ((width - size[0]) // 2, y), FONT, scale, style_color, 3, cv2.LINE_AA)
    return panel

#### writing a movie #########################################################

def videoWriter(out_file, fps, size):
    ''' an mp4 writer (H.264 if this OpenCV can write it, otherwise mp4v) '''
    for codec in ['avc1', 'mp4v']:
        writer = cv2.VideoWriter(out_file, cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    sys.exit('Cannot write ' + out_file)

def trackedRange(styles):
    ''' first and last frame with gait data '''
    have = np.where(styles != 'no data')[0]
    return (int(have[0]), int(have[-1])) if len(have) else (None, None)

def main(movie_file, leg_set='coordinated', fps=None):
    loaded = loadGaits(movie_file, leg_set)
    if loaded is None:
        print('No gait_styles for ' + movie_file + ': run frameStepper.py, then analyzeSteps.py')
        return None
    times, swinging, styles, species, legs = loaded
    first, last = trackedRange(styles)
    if first is None:
        print('No gait data for ' + movie_file)
        return None
    fps = fps or 1 / np.median(np.diff(times))
    grid, colors = legGrid(species), icpColors()
    out_file = os.path.splitext(movie_file)[0] + '_boxwalker_' + leg_set + '.mp4'
    writer = None
    for i in range(first, last + 1):
        panel = boxPanel(grid, legs, swinging[i], styles[i], colors)
        if writer is None:
            writer = videoWriter(out_file, fps, (panel.shape[1], panel.shape[0]))
        writer.write(panel)
    writer.release()
    print('Saved ' + out_file + ' (' + str(last - first + 1) + ' frames, ' + str(round(fps, 1)) + ' fps)')
    return out_file

if __name__ == "__main__":
    movie = sys.argv[1] if len(sys.argv) > 1 else gaitFunctions.selectFile(['mp4', 'mov'])
    legset = sys.argv[2] if len(sys.argv) > 2 else 'coordinated'
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else None
    main(movie, legset, rate)
