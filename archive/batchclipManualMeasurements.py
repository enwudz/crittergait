#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rewritten Nov 2026

@author: iwoods

Measure the length and width of the animal by hand, on one frame of each clip.

usage:
    python batchclipManualMeasurements.py              clips here that are not measured yet
    python batchclipManualMeasurements.py clip.mp4     one clip (measure again if already done)

The frame is chosen automatically from the tracking data (autoTracker), as the frame where:
    - tracking is ok (not merged with debris, not at the edge of the picture)
    - the animal is stretched out: length near its longest in the clip (95th percentile)
    - the animal is straight: its outline fills its bounding box (not curled)
    - the animal is near the center of the picture
That frame is shown zoomed in on the animal. Drag a line for the LENGTH, then for the WIDTH.
(The work is done by manualCritterMeasurement.measureClip, which also runs on its own.)

The measurements (in full-size pixels) go into the 'manual length (pixels)' and
'manual width (pixels)' rows of the path_stats sheet, and the frame number into
'manual measurement frame' (measuring again uses the same frame). The frame is saved in measured_frames/:
    <clip>_measured_frame.png     the frame as it is (grabCritter can crop it)
    <clip>_measured_lines.png     a close-up with the measurement lines drawn on it
"""

import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import gaitFunctions
import manualCritterMeasurement
from manualCritterMeasurement import (chooseMeasurementFrame, getFrame, loadPathStats,
                                      savePathStats, MEASURED_FOLDER)

def main():
    if len(sys.argv) > 1:
        doMeasurements([sys.argv[1]], redo=True)
        return
    clips = [m for m in movieFiles() if hasTracking(m) and not isMeasured(m)]
    if len(clips) == 0:
        print('No tracked clips here that still need measuring')
        return
    print(str(len(clips)) + ' clips to measure')
    doMeasurements(clips)

def movieFiles(folder='.'):
    movies = []
    for ext in ['mp4', 'mov', 'MP4', 'MOV']:
        movies.extend(glob.glob(os.path.join(folder, '*.' + ext)))
    return sorted(set(os.path.normpath(m) for m in movies))

def excelFor(clip_file):
    return os.path.splitext(clip_file)[0] + '.xlsx'

def movieFor(clip_file):
    ''' the movie for a clip, given the movie or its excel file '''
    if os.path.splitext(clip_file)[1].lower() in ['.mp4', '.mov']:
        return clip_file
    found = [m for m in glob.glob(os.path.splitext(clip_file)[0] + '.*')
             if os.path.splitext(m)[1].lower() in ['.mp4', '.mov']]
    return found[0] if found else None

def hasTracking(clip_file):
    try:
        return 'xcoords' in gaitFunctions.readExcel(excelFor(clip_file), sheet_name='pathtracking', nrows=0).columns
    except Exception:
        return False

def isMeasured(clip_file):
    try:
        value = loadPathStats(excelFor(clip_file)).get('manual length (pixels)', np.nan)
        return float(value) > 0
    except Exception:
        return False

def doMeasurements(selected_files, redo=False):
    '''
    Measure each clip (movie or excel file names). Clips already measured are
    skipped unless redo is True. Returns the number of clips measured.
    '''
    measured = 0
    for clip_file in selected_files:
        movie_file = movieFor(clip_file)
        excel_file = excelFor(clip_file)
        clip_name = os.path.basename(os.path.splitext(clip_file)[0])
        print()
        if movie_file is None or not os.path.exists(excel_file):
            print('No movie or excel file for ' + clip_name)
            continue
        path_stats = loadPathStats(excel_file)
        if not path_stats:
            print('No path_stats for ' + clip_name + ': run autoTracker (and analyzeTrack) first')
            continue
        if isMeasured(clip_file) and not redo:
            print('Already measured: ' + clip_name)
            continue

        pathtracking = gaitFunctions.readExcel(excel_file, sheet_name='pathtracking')
        lengths, widths = pathtracking['lengths'].values, pathtracking['widths'].values

        # tracked by clicking (clickerTracker): it measured the animal already, same size in every frame
        if np.all(lengths == lengths[0]) and lengths[0] > 0:
            print(clip_name + ' was tracked by clicking: using its measurements')
            path_stats['manual length (pixels)'] = lengths[0]
            path_stats['manual width (pixels)'] = widths[0]
            savePathStats(excel_file, path_stats)
            measured += 1
            continue

        print('Measuring ' + clip_name)
        if manualCritterMeasurement.measureClip(movie_file, save=True) is not None:
            measured += 1
    return measured

if __name__ == "__main__":
    main()
