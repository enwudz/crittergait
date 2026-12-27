#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 17 11:25:57 2023, rewritten Nov 2026

@author: iwoods

A movie of a walking animal with its steps, three panels side by side:
    left:   step diagram: one column per leg (outside to inside to outside, e.g.
            L3 L2 L1 R1 R2 R3), dark while the leg is up (swing), white while it is down
            (stance), plus a column for the gait style (ICP), colored as in plotClip.
            Now is at the top; the last few seconds scroll down below it.
    middle: the animal, rotated head-up and zoomed in (from the tracking data)
    right:  box walker (boxWalker.py): the legs as boxes, colored when swinging

Needs: tracking (autoTracker.py + analyzeTrack.py) and steps (frameStepper.py +
analyzeSteps.py). Only the frames with step data are shown.

usage:
    python walkaPalooza.py clip.mp4                  coordinated legs
    python walkaPalooza.py clip.mp4 special          special legs (e.g. tardigrade 4th legs)
    python walkaPalooza.py clip.mp4 coordinated 5,10 movies at 5 and 10 frames per second

Makes <clip>_walkapalooza_<legs>_<fps>fps.mp4 (default: 5, 10 and 30 fps)
"""

import os
import sys
import cv2
import numpy as np
import pandas as pd
import gaitFunctions
import boxWalker
import frameStepper

FONT = cv2.FONT_HERSHEY_SIMPLEX
SWING = (60, 60, 60)
STANCE = (255, 255, 255)
TIME_WINDOW = 5     # seconds of steps shown in the step diagram
HEIGHT = 720        # height of the movie (pixels)
ZOOM = 1.4          # body lengths from top to bottom in the animal panel

def legOrder(legs):
    ''' outside to inside to outside: L3 L2 L1 R1 R2 R3 '''
    number = lambda leg: int(leg[1:])
    return (sorted([leg for leg in legs if leg.startswith('L')], key=number, reverse=True) +
            sorted([leg for leg in legs if leg.startswith('R')], key=number))

def stepStrip(legs, swinging, styles, colors, first, last, column=40, gap=6):
    '''
    the whole step diagram: one row per frame (first..last), one column per leg, then the
    gait style column. Row k is frame first + k.
    '''
    rows = last - first + 1
    width = (len(legs) + 1) * column + gap
    strip = np.full((rows, width, 3), 235, np.uint8)
    for k in range(rows):
        i = first + k
        for c, leg in enumerate(legs):
            strip[k, c * column + 2:(c + 1) * column - 2] = SWING if leg in swinging[i] else STANCE
        x = len(legs) * column + gap
        strip[k, x + 2:x + column - 2] = colors.get(styles[i], (255, 255, 255))
    return strip

def stepPanel(strip, k, window_rows, legs, fps, column=40, gap=6, height=HEIGHT):
    '''
    the step diagram at frame k (row k of the strip): now at the top, older steps below.
    '''
    top_margin, left_margin, bottom_margin = 50, 50, 10
    plot_height = height - top_margin - bottom_margin
    rows = strip[max(0, k - window_rows + 1):k + 1][::-1]  # newest first
    window = np.full((window_rows, strip.shape[1], 3), 235, np.uint8)
    window[:len(rows)] = rows
    window = cv2.resize(window, (strip.shape[1], plot_height), interpolation=cv2.INTER_NEAREST)
    panel = np.full((height, left_margin + strip.shape[1] + 10, 3), 235, np.uint8)
    panel[top_margin:top_margin + plot_height, left_margin:left_margin + strip.shape[1]] = window
    for c, name in enumerate(legs + ['gait']):
        x = left_margin + c * column + (gap if name == 'gait' else 0)
        size = cv2.getTextSize(name, FONT, 0.5, 1)[0][0]
        cv2.putText(panel, name, (x + (column - size) // 2, top_margin - 12), FONT, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    # seconds before now, down the left side
    seconds = window_rows / fps
    for s in range(0, int(seconds) + 1):
        y = top_margin + int(s / seconds * plot_height)
        cv2.line(panel, (left_margin - 6, y), (left_margin - 1, y), (40, 40, 40), 1)
        cv2.putText(panel, ('-' if s else '') + str(s) + 's', (4, y + 5), FONT, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
    return panel

def main(movie_file, leg_set='coordinated', fps_list=(5, 10, 30)):
    loaded = boxWalker.loadGaits(movie_file, leg_set)
    if loaded is None:
        print('No gait_styles for ' + movie_file + ': run frameStepper.py, then analyzeSteps.py')
        return []
    times, swinging, styles, species, legs = loaded
    first, last = boxWalker.trackedRange(styles)
    if first is None:
        print('No gait data for ' + movie_file)
        return []

    # where the animal is and which way it faces (from the tracking data)
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    pathtracking = gaitFunctions.readExcel(excel_file, sheet_name='pathtracking')
    path_stats = gaitFunctions.loadPathStats(movie_file)
    centers, angles, body_length = frameStepper.viewGeometry(pathtracking, path_stats, first, last)
    if centers is None:
        print('No tracking data for ' + movie_file + ': run autoTracker.py first')
        return []

    clip_fps = 1 / np.median(np.diff(times))
    legs = legOrder(legs)
    colors = boxWalker.icpColors()
    grid = boxWalker.legGrid(species)
    strip = stepStrip(legs, swinging, styles, colors, first, last)
    window_rows = int(round(TIME_WINDOW * clip_fps))
    animal_width = int(HEIGHT * 0.6)

    stem = os.path.splitext(movie_file)[0]
    out_files = [stem + '_walkapalooza_' + leg_set + '_' + str(f) + 'fps.mp4' for f in fps_list]
    writers = []
    vid = cv2.VideoCapture(movie_file)
    vid.set(cv2.CAP_PROP_POS_FRAMES, first)
    print('Making ' + ', '.join(out_files) + ' (' + str(last - first + 1) + ' frames) ...')
    for k in range(last - first + 1):
        ok, frame = vid.read()
        if not ok:
            break
        animal = frameStepper.rotatedView(frame, centers[k], angles[k], ZOOM, body_length, animal_width, HEIGHT)
        cv2.putText(animal, '{:.2f} s'.format(times[first + k]), (12, 32), FONT, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
        screen = np.hstack([stepPanel(strip, k, window_rows, legs, clip_fps), animal,
                            boxWalker.boxPanel(grid, legs, swinging[first + k], styles[first + k], colors, HEIGHT)])
        if not writers:
            writers = [boxWalker.videoWriter(f, rate, (screen.shape[1], screen.shape[0]))
                       for f, rate in zip(out_files, fps_list)]
        for writer in writers:
            writer.write(screen)
    vid.release()
    for writer in writers:
        writer.release()
    print('Saved ' + ', '.join(out_files))
    return out_files

if __name__ == "__main__":
    movie = sys.argv[1] if len(sys.argv) > 1 else gaitFunctions.selectFile(['mp4', 'mov'])
    legset = sys.argv[2] if len(sys.argv) > 2 else 'coordinated'
    rates = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (5, 10, 30)
    main(movie, legset, rates)
