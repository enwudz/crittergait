#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  7 21:02:29 2022
Rewritten Nov 2026

@author: iwoods

Track the whole animal in a movie clip by background subtraction.

usage: python autoTracker.py movie_file [pixel_threshold or auto] [false = no playback] [noanalyze]

Steps (see main):
  1. background   = per-pixel MODE of 100 frames spread through the clip
  2. threshold    = chosen from the video ('auto'), or given
  3. PASS 1       = find every object in every frame (at half size for big frames)
  4. animal size  = learned from the video
  5. PASS 2       = choose the animal in each frame: right size, smooth path,
                    moving along its body axis (best path over the whole clip)
  6. status       = ok / lookalike / ambiguous / size / edge / jump / lost for each frame
                    tracking confidence = % of frames that are ok
     (after 4: if what moves is not the size of the animal (manual measurement, or
      other clips of the same animal), or nothing moves, the animal may be MOTIONLESS
      (part of the background): click on it and measure it, and a still track is saved)
  7. head         = which end is the head (from the direction of movement),
                    body_bearing and head_x, head_y for each frame
  8. save to the pathtracking sheet, then run analyzeTrack.py, which also checks for
     an obviously wrong track (wrong size, jumps across the frame, many frames lost;
     gaitFunctions.trackProblems). A bad track is FLAGGED ('tracking warning' in path_stats,
     no cruising), and trackBatch lists the clip for clickerTracker
  9. play back the movie with the track; the direction the animal is heading
     is shown only during cruise bouts (sustained walking with no stops or turns,
     from analyzeTrack); stops and turns are labeled

To make a movie from saved frames:
   ffmpeg -f image2 -r 30 -pattern_type glob -i '*_frames_*.png' -pix_fmt yuv420p -crf 20 movie.mp4
"""

import cv2
import numpy as np
from matplotlib import colormaps as cm
import glob
import sys
import gaitFunctions
import pandas as pd
import os

BLUR_AT_FULL_SIZE = 21  # median blur (pixels) that fills holes in the animal, at full size
SIZE_STEP = 0.10  # chooseTrack: area changing by more than ~10% from one frame to the next = debris stuck on (or part lost)
VANISHED_VARIATION = 0.5  # chooseThreshold: size of the largest object varies this much (CV) = not an animal, but crumbs of it


def main(movie_file, track=True, difference_threshold='auto', showTracking=True,
         animal_area=None, animal_xy=None, ask_if_unsure=None,
         analyze=True, bl_speed_threshold='folder', redo='ask', detection_scale='auto'):
    '''
    Track the whole animal in a movie by background subtraction.

    difference_threshold : 'auto' (default) = choose from the video (see chooseThreshold),
        or a number from 1-255 (how different from the background a pixel must be)
    showTracking : play back the movie with the track when done
    animal_area : expected area of the animal in pixels (optional).
        If None, the size is learned from the video itself (see estimateAnimalSize),
        so this works for animals of any size without changing the code.
    animal_xy : (x, y) pixel position of the animal in the FIRST frame (optional).
        Use this if other animal-sized objects (debris, other animals) are present.
    ask_if_unsure : if True and other animal-sized objects are present, show the first
        frame and ask you to click on the animal. Default = same as showTracking.
    analyze : if True (default), run analyzeTrack.py after successful tracking
        (smoothing, speed, stops, turns, cruise bouts -> path_stats sheet)
    bl_speed_threshold : passed to analyzeTrack (body lengths / sec that defines a stop;
                         'folder' = the stop speed saved in cruise_speed.txt, else 0.1)
    redo : what to do if this clip already has tracking data:
        'ask' (default), 'always' (track again), or 'skip'
    detection_scale : 'auto' (half size if the frame is at least 720 pixels high
        or wide, otherwise full size), or a number like 0.5 or 1.
        Coordinates and sizes are always saved in full-size pixels.
    '''
    if ask_if_unsure is None:
        ask_if_unsure = showTracking

    # get or make excel file for this clip
    excel_file_exists, excel_filename = gaitFunctions.checkForExcel(movie_file)
    if excel_file_exists == False:
        import initializeClip
        initializeClip.main(movie_file)

    # is there already tracking data?
    tracking_data = gaitFunctions.readExcel(excel_filename, sheet_name='pathtracking')
    if 'xcoords' in tracking_data.columns:
        print('... looks like there is already tracking data for ' + movie_file)
        if redo == 'skip':
            print('... skipping')
            return
        elif redo != 'always':
            if continue_tracking() == 'skip':
                return

    # make background image (or load a background image that is already made)
    background_image = makeBackground(movie_file, 100)

    if track == False:
        # no tracking, just do background image.
        return

    # work at half size for big frames (much faster; same result within ~1 pixel)
    if detection_scale == 'auto':
        detection_scale = 0.5 if min(background_image.shape[:2]) >= 720 else 1.0

    # choose the pixel threshold from the video itself
    if difference_threshold in [None, 'auto']:
        difference_threshold = chooseThreshold(movie_file, background_image, scale=detection_scale)

    # PASS 1: find every object (contour) in every frame
    times, detections = detectObjects(movie_file, background_image, difference_threshold,
                                      scale=detection_scale)

    # how big is the animal?
    if animal_area is None:
        animal_area, body_length = estimateAnimalSize(detections)
        if animal_area is not None:
            print('... estimated animal size from the video: area ' + str(int(animal_area)) +
                  ' pixels, length ' + str(int(body_length)) + ' pixels')
    else:
        body_length = estimateBodyLength(detections, animal_area)
        print('... using animal area of ' + str(int(animal_area)) + ' pixels')

    # CHECK: is what moves the size of the animal? A MOTIONLESS animal is part of the
    # background image, so it cannot be seen; the 'animal' learned from the video is then
    # debris (or there is nothing at all). Compare with the expected size (manual
    # measurement, or other clips of the same animal).
    expected_length, expected_width, expected_source = gaitFunctions.expectedBodySize(movie_file)
    nothing_moves = animal_area is None
    measured = None
    if expected_length is None and ask_if_unsure:
        # no manual measurement and no other clips of this animal: the check needs a size,
        # so ask to measure the animal now (saved as the manual measurement)
        print('\n... no expected size for this animal (no manual measurement, no other clips of it)')
        if input(' ... measure its length and width now? (y/n)  ').strip().lower().startswith('y'):
            measured = measureAnimal(movie_file, excel_filename, title_note='measure the animal')
            if measured is not None:
                expected_length, expected_width, expected_source = measured[0], measured[1], 'manual measurement'
    wrong_size = not nothing_moves and gaitFunctions.sizeMismatch(body_length, expected_length)
    if nothing_moves or wrong_size:
        if nothing_moves:
            print('\n*** Nothing differs from the background at pixel threshold ' + str(difference_threshold))
        else:
            print('\n*** The moving object is ' + str(int(body_length)) + ' pixels long, but the animal should be about ' +
                  str(int(expected_length)) + ' pixels (from ' + expected_source + '): it is probably NOT the animal')
        print('*** The animal may be MOTIONLESS: then it is part of the background image and cannot be tracked')
        # in a batch (no questions): track anyway if something moves. analyzeTrack then flags the
        # track as bad, and trackBatch lists the clip for clickerTracker
        choice = askMotionless(can_track=not nothing_moves) if ask_if_unsure else ('s' if nothing_moves else 't')
        if choice == 'm':
            df = recordMotionless(movie_file, excel_filename, times, expected_length, expected_width, difference_threshold,
                                  measured=measured)
            if df is not None and analyze:
                import analyzeTrack
                analyzeTrack.main(movie_file, bl_speed_threshold=bl_speed_threshold)
            return df
        if choice == 's':
            if not ask_if_unsure:
                print('... not saved. To record a motionless animal (and measure it), run: python autoTracker.py ' + movie_file)
                print('    or track it by clicking: python clickerTracker.py ' + movie_file)
            else:
                print('... skipped: tracking not saved for ' + movie_file)
            if nothing_moves:
                print('    (if the animal does move, try a lower threshold, e.g. 12)')
            return
        print('... tracking anyway' + ('' if ask_if_unsure else ' (the track will be flagged for clickerTracker)'))

    # PASS 2: choose the animal in each frame (best size + smoothest path over the whole clip)
    track_df = chooseTrack(times, detections, animal_area, body_length, animal_xy=animal_xy)
    if track_df is not None and animal_xy is None and ask_if_unsure and np.any(track_df['status'] == 'lookalike'):
        print('\n... other animal-sized objects are in this movie. Click on the animal!')
        animal_xy = clickOnAnimal(movie_file)
        if animal_xy is not None:
            track_df = chooseTrack(times, detections, animal_area, body_length, animal_xy=animal_xy)
    if track_df is None:
        print('No animal-sized objects found at pixel threshold of ' + str(difference_threshold))
        print('Tracking failed for ' + movie_file)
        return

    # which end is the head? body bearing and head position for each frame
    track_df = findHead(track_df, body_length)

    # report on tracking confidence
    reportTracking(track_df, difference_threshold)

    # save data ... same first columns as before, then the new ones
    tracking_uncertainty_key = 'tracking_uncertainty_' + str(difference_threshold)
    df = pd.DataFrame({'times': track_df['times'],
                       'xcoords': track_df['xcoords'], 'ycoords': track_df['ycoords'],
                       'areas': track_df['areas'], 'lengths': track_df['lengths'],
                       'widths': track_df['widths'],
                       tracking_uncertainty_key: track_df['status'] != 'ok',
                       'tracking_status': track_df['status'],
                       'body_bearing': track_df['body_bearing'],
                       'head_x': track_df['head_x'], 'head_y': track_df['head_y'],
                       'head_from': track_df['head_from']})
    print('Saving tracking data for ' + movie_file)
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='pathtracking')

    # analyze the path right away (speed, stops, turns, cruise bouts)
    if analyze:
        import analyzeTrack
        analyzeTrack.main(movie_file, bl_speed_threshold=bl_speed_threshold)

    # is the track obviously wrong? (analyzeTrack saved the reasons as the 'tracking warning')
    if analyze:
        warning = str(gaitFunctions.loadPathStats(movie_file).get('tracking warning', '') or '').strip()
        if warning.startswith('BAD TRACK'):
            print('\n' + '!' * 70 + '\n!!! ' + movie_file + ': ' + warning + '\n' + '!' * 70)

    # replay the movie with the chosen track (after analysis, so stops and turns can be shown)
    if showTracking:
        replayTracking(movie_file, track_df, loadStopsTurns(excel_filename, track_df['times'].values))

    return df

def askMotionless(can_track=True):
    ''' m = record a motionless animal, t = track anyway, s = skip '''
    options = '(m)otionless animal: click on it and measure it'
    options += ', (t)rack anyway' if can_track else ''
    options += ', or (s)kip?  '
    while True:
        selection = input('\n ... ' + options).strip().lower()
        if selection in ['m', 's'] or (selection == 't' and can_track):
            return selection

def recordMotionless(movie_file, excel_filename, times, expected_length=None, expected_width=None,
                     difference_threshold=0, measured=None):
    '''
    A MOTIONLESS animal: click on it in the first frame, measure its length and width on
    a close-up (as in manualCritterMeasurement), and save a still track at its position
    with tracking_status = motionless in every frame. analyzeTrack then reports no
    movement, no cruising and no steps, and the group cruise speed leaves it out.
    The measurements are saved as 'manual length (pixels)', 'manual width (pixels)' and
    'manual measurement frame' in path_stats (and the frame in measured_frames/).
    If you skip the measuring, the expected size is used (if known).
    Returns the pathtracking dataframe, or None if nothing was saved.
    '''
    if measured is None:  # (length, width, center) if just measured in main
        measured = measureAnimal(movie_file, excel_filename, expected_length, title_note='motionless animal')
    if measured is not None:
        length, width, center = measured
    elif expected_length and expected_width:
        print('... click on the animal (to place the still track)')
        center = clickOnAnimal(movie_file)
        if center is None:
            print('... no click: nothing saved for ' + movie_file)
            return None
        length, width = expected_length, expected_width
        print('... not measured: using the expected size (' + str(int(length)) + ' x ' + str(int(width)) + ' pixels)')
    else:
        print('... not measured, and no expected size: nothing saved for ' + movie_file)
        return None

    n = len(times)
    df = pd.DataFrame({'times': times,
                       'xcoords': [center[0]] * n, 'ycoords': [center[1]] * n,
                       'areas': [np.pi / 4 * length * width] * n,
                       'lengths': [length] * n, 'widths': [width] * n,
                       'tracking_uncertainty_' + str(difference_threshold): [False] * n,
                       'tracking_status': ['motionless'] * n,
                       'body_bearing': [np.nan] * n,
                       'head_x': [center[0]] * n, 'head_y': [center[1]] * n,
                       'head_from': ['unknown'] * n})
    print('Saving a still track (motionless animal) for ' + movie_file)
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='pathtracking')
    return df

def measureAnimal(movie_file, excel_filename, expected_length=None, title_note=''):
    '''
    Click on the animal in the first frame, then measure its LENGTH and WIDTH on a close-up
    (as in manualCritterMeasurement). Saved as 'manual length (pixels)', 'manual width (pixels)'
    and 'manual measurement frame' in path_stats, and the frame in measured_frames/.
    Returns (length, width, center) in pixels, or None if skipped.
    '''
    import manualCritterMeasurement as mcm
    frame = mcm.getFrame(movie_file, 0)
    if frame is None:
        print('Could not read the first frame of ' + movie_file)
        return None
    frame_height, frame_width = frame.shape[:2]
    print('\n... click on the animal')
    xy = clickOnAnimal(movie_file)
    if xy is None:
        return None
    box_size = min(max(frame_width, frame_height), 3 * expected_length) if expected_length else max(frame_width, frame_height) / 3
    clip_name = os.path.basename(os.path.splitext(movie_file)[0])
    print('... measure the animal: drag a line for the LENGTH, Enter, then the WIDTH, Enter (r = redo, s = skip)')
    result = mcm.measureZoomed(frame, xy, box_size, title=clip_name + '   frame 1' + ('   (' + title_note + ')' if title_note else ''))
    if result is None:
        print(' ... not measured')
        return None
    length, width, length_line, width_line = result
    center = ((length_line[0][0] + length_line[1][0]) / 2, (length_line[0][1] + length_line[1][1]) / 2)
    print(' ... length ' + str(round(length, 1)) + ' pixels, width ' + str(round(width, 1)) + ' pixels')
    path_stats = mcm.loadPathStats(excel_filename)
    path_stats['manual length (pixels)'] = round(length, 2)
    path_stats['manual width (pixels)'] = round(width, 2)
    path_stats['manual measurement frame'] = 1
    mcm.savePathStats(excel_filename, path_stats)
    mcm.saveMeasuredFrame(clip_name, frame, length_line, width_line, center, box_size)
    return length, width, center

def continue_tracking():
    selection = input('\n ... (r)edo the tracking, (s)kip for now, or (q)uit entirely?  ')
    if selection == 's':
        return 'skip'
    elif selection != 'r':
        sys.exit('')
    return ''

#### finding objects ##########################################################

def blurSize(scale):
    ''' median blur size for this scale (must be odd): 21 at full size, 11 at half size '''
    return int(BLUR_AT_FULL_SIZE * scale) // 2 * 2 + 1

def resizeGray(gray, scale):
    if scale == 1:
        return gray
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

def differenceFromBackground(frame, small_background, scale):
    '''
    Grayscale difference between a frame and the background, at the given scale.
    The frame's brightness is first matched to the background, so slow changes in
    the light (lamp drift, flicker) are not mistaken for objects.
    '''
    gray = resizeGray(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), scale)
    frame_level = np.median(gray[::8, ::8])
    background_level = np.median(small_background[::8, ::8])
    if frame_level > 0:
        gray = cv2.convertScaleAbs(gray, alpha=background_level / frame_level)
    return cv2.absdiff(small_background, gray)

def binaryFromDifference(diff, pixThreshold, scale):
    '''
    threshold the difference image, then median blur to fill holes in the animal
    and remove specks, then threshold again to get a clean black/white image
    '''
    _, binary = cv2.threshold(diff, pixThreshold, 255, cv2.THRESH_BINARY)
    binary = cv2.medianBlur(binary, blurSize(scale))
    _, binary = cv2.threshold(binary, 120, 255, cv2.THRESH_BINARY)
    return binary

def getBinaryFrame(frame, background, pixThreshold, scale=1):
    ''' black/white image of what differs from the background (kept for other scripts) '''
    small_background = resizeGray(background, scale)
    return binaryFromDifference(differenceFromBackground(frame, small_background, scale),
                                pixThreshold, scale)

def chooseThreshold(movie_file, background, scale=0.5, num_frames=20,
                    thresholds=(4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80)):
    '''
    Choose the pixel threshold from the video itself.

    On num_frames frames spread through the video, try each threshold and measure
      - noise : number of objects per frame. Too LOW a threshold turns noise into
                lots of extra objects.
      - animal: size of the largest object. Too HIGH a threshold breaks the animal
                into pieces, so its size shrinks and jumps around.
    low  = lowest threshold where objects/frame is within 1 of the best (fewest)
    high = highest threshold where the largest object is still >= 80% of its
           size at 'low', and its size varies little between frames (CV < 0.12)
    (if the largest object at 'low' varies a lot in size, CV >= 0.5, the animal has vanished there:
     low is chosen again without such thresholds)
    Choose the geometric middle of low and high (nearest threshold tried).
    '''
    vid = cv2.VideoCapture(movie_file)
    n = int(vid.get(7))
    wanted = set(np.linspace(0, max(n - 1, 0), num_frames).astype(int))
    small_background = resizeGray(background, scale)
    diffs = []
    i = 0
    while len(diffs) < len(wanted) and vid.grab():
        if i in wanted:
            ret, frame = vid.retrieve()
            if ret:
                diffs.append(differenceFromBackground(frame, small_background, scale))
        i += 1
    vid.release()

    objects_per_frame, largest, variation = [], [], []
    for t in thresholds:
        counts, areas = [], []
        for d in diffs:
            contours, _ = cv2.findContours(binaryFromDifference(d, t, scale),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            a = [cv2.contourArea(c) for c in contours]
            counts.append(len(a))
            areas.append(max(a) if len(a) > 0 else 0)
        areas = np.array(areas)
        objects_per_frame.append(np.mean(counts))
        largest.append(np.median(areas))
        variation.append(np.std(areas) / max(np.mean(areas), 1))
    objects_per_frame, largest, variation = map(np.array, [objects_per_frame, largest, variation])

    found = largest > 0
    if not np.any(found):
        print('... could not find any objects while choosing a threshold; using 12')
        return 12
    fewest = objects_per_frame[found].min()
    low_i = int(np.where(found & (objects_per_frame <= fewest + 1))[0][0])
    # In a busy video (many specks), the fewest objects can be at a threshold so high that the animal itself
    # is gone and only crumbs of it are left. Their size changes wildly from frame to frame (an animal's does
    # not), so if that happened, choose again from the thresholds where the largest object is steady
    steady = found & (variation < VANISHED_VARIATION)
    if variation[low_i] >= VANISHED_VARIATION and np.any(steady):
        fewest = objects_per_frame[steady].min()
        low_i = int(np.where(steady & (objects_per_frame <= fewest + 1))[0][0])
    good = (largest >= 0.8 * largest[low_i]) & (variation < 0.12)
    good[:low_i] = False
    high_i = low_i
    for k in range(low_i, len(thresholds)):  # extend while consecutive thresholds stay good
        if good[k]:
            high_i = k
        else:
            break
    middle = np.sqrt(thresholds[low_i] * thresholds[high_i])
    chosen = min(thresholds, key=lambda t: abs(np.log(t / middle)))
    print('... choosing pixel threshold from the video: animal is cleanly found from ' +
          str(thresholds[low_i]) + ' to ' + str(thresholds[high_i]) + ' -> using ' + str(chosen))
    if high_i == low_i:
        print('    (narrow range: low contrast or noisy video; check the result)')
    return chosen

def detectObjects(video_file, background, pixThreshold, scale=1):
    '''
    PASS 1: go through the video and record every object that differs from the background.
    Nothing is shown during this pass (the result is shown afterward by replayTracking);
    progress is printed instead.

    Returns
    -------
    times : list of frame times (seconds)
    detections : list (one entry per frame) of numpy arrays, one row per object,
        in FULL-SIZE pixels whatever the scale:
        [x_centroid, y_centroid, area, length, width, body_axis_angle (radians), touches_edge]
    '''
    print('... starting video ' + video_file)
    vid = cv2.VideoCapture(video_file)
    fps = vid.get(5)
    printVidInfo(vid, True)
    print('... using pixel threshold ' + str(pixThreshold) +
          ('' if scale == 1 else ', finding objects at ' + str(int(100 * scale)) + '% size'))

    small_background = resizeGray(background, scale)
    small_height, small_width = small_background.shape[:2]
    times = []
    detections = []
    frame_number = 0
    total_frames = int(vid.get(7))
    report_every = max(1, total_frames // 10)  # print progress about every 10%

    while vid.isOpened():
        ret, frame = vid.read()
        if ret != True:  # no frame!
            break
        frame_number += 1
        frameTime = round(float(frame_number) / fps, 4)

        binary_frame = binaryFromDifference(differenceFromBackground(frame, small_background, scale),
                                            pixThreshold, scale)
        # RETR_EXTERNAL = outer outlines only (holes inside the animal are not separate objects)
        contours, hierarchy = cv2.findContours(binary_frame, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        objects = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] <= 0:
                continue
            (cx, cy), (w, h), angle = cv2.minAreaRect(cnt)
            body_axis = 0.5 * np.arctan2(2 * M["mu11"], M["mu20"] - M["mu02"])
            bx, by, bw, bh = cv2.boundingRect(cnt)
            touches_edge = bx <= 1 or by <= 1 or bx + bw >= small_width - 1 or by + bh >= small_height - 1
            objects.append([M["m10"] / M["m00"] / scale, M["m01"] / M["m00"] / scale,
                            cv2.contourArea(cnt) / scale ** 2, max(w, h) / scale, min(w, h) / scale,
                            body_axis, float(touches_edge)])
        times.append(frameTime)
        detections.append(np.array(objects).reshape(-1, 7))

        if frame_number % report_every == 0 or frame_number == total_frames:
            print('    finding objects: frame ' + str(frame_number) + ' of ' + str(total_frames) +
                  ' (' + str(int(100 * frame_number / max(total_frames, 1))) + '%)', flush=True)

    vid.release()
    return times, detections

#### choosing the animal #####################################################

def estimateAnimalSize(detections):
    '''
    Learn the size of the animal from the video itself.
    The animal is in (nearly) every frame, and is usually the largest moving object,
    so take the median of the largest object in each frame.
    Debris that is only there for some frames does not change the median much.
    Returns (area, length) in pixels, or (None, None) if nothing was found.
    '''
    largest = [d[np.argmax(d[:, 2])] for d in detections if len(d) > 0]
    if len(largest) == 0:
        return None, None
    largest = np.array(largest)
    return np.median(largest[:, 2]), np.median(largest[:, 3])

def estimateBodyLength(detections, animal_area):
    ''' median length of objects that are close to the expected area '''
    lengths = [row[3] for d in detections for row in d
               if 0.67 * animal_area <= row[2] <= 1.5 * animal_area]
    if len(lengths) > 0:
        return np.median(lengths)
    return 2.5 * np.sqrt(animal_area)  # rough guess for an elongated animal

def chooseTrack(times, detections, animal_area, body_length, animal_xy=None,
                min_size=0.33, max_size=3.0, motion_weight=5.0, heading_weight=0.5):
    '''
    PASS 2: pick the animal in each frame.

    1. Candidates = objects between min_size and max_size times the expected area
       (specks of dust and huge blobs are ignored).
    2. Choose ONE candidate per frame so that, over the whole clip,
           cost = sum of size mismatch
                + motion_weight * distance moved (in body lengths)
                + heading_weight * how sideways the object moves relative to its own body axis
       is as small as possible (Viterbi / dynamic programming).
       Because the whole path is considered at once, a piece of debris that is the
       right size, but appears somewhere else, does not pull the track away.
       The heading term helps tell a walking animal (moves along its body axis)
       from drifting debris (usually doesn't).
       If animal_xy is given, the track must start on the object nearest that point.
    3. Give every frame a status:
         ok        = one clear animal-sized object, on a smooth path
         lookalike = another animal-sized object elsewhere in the frame
                     (the track MIGHT be following the wrong object; check it,
                     or give animal_xy. Counted as ok once you've clicked the animal)
         ambiguous = another animal-sized object within one body length
         size      = chosen object is much bigger or smaller than the animal usually is
                     (tolerance learned from the clip: 4 robust SDs, at least 25%):
                     touching debris, or part of the animal missed;
                     if much BIGGER, position is interpolated from neighboring frames.
                     Also: frames between a sudden SIZE STEP (area changes by more than
                     ~10% in one frame; an animal's changes by about 3% at most) and the
                     step back, if their size is off the clip's usual size: debris stuck
                     to the animal (or part missed), pulling its center off a little
         edge      = animal touches the edge of the picture (partly out of view,
                     so its position and size are off)
         jump      = moved more than half a body length in one frame
         lost      = no animal-sized object; position is interpolated
    '''
    n = len(times)
    cands = []
    for d in detections:
        keep = (d[:, 2] >= min_size * animal_area) & (d[:, 2] <= max_size * animal_area)
        cands.append(d[keep])
    frames = [i for i in range(n) if len(cands[i]) > 0]
    if len(frames) == 0:
        return None

    # dynamic programming over the frames that have candidates
    node_cost = [np.abs(np.log(cands[i][:, 2] / animal_area)) for i in frames]
    if animal_xy is not None:
        # force the start: only the candidate nearest the clicked point is allowed
        first = cands[frames[0]]
        start = np.argmin(np.linalg.norm(first[:, :2] - np.array(animal_xy), axis=1))
        node_cost[0] = np.full(len(first), np.inf)
        node_cost[0][start] = 0
    total = node_cost[0].copy()
    back = [None]
    for k in range(1, len(frames)):
        prev, cur = cands[frames[k - 1]], cands[frames[k]]
        gap = frames[k] - frames[k - 1]
        step = cur[None, :, :2] - prev[:, None, :2]
        dist = np.linalg.norm(step, axis=2) / body_length / gap
        edge = motion_weight * dist + 20.0 * (dist > 1.0)  # > 1 body length per frame is implausible
        # heading: |sin(angle between movement and body axis)|, only counted when actually moving
        move_angle = np.arctan2(step[:, :, 1], step[:, :, 0])
        sideways = np.abs(np.sin(move_angle - cur[None, :, 5]))
        moving = np.clip(dist / 0.01, 0, 1)
        edge = edge + heading_weight * sideways * moving
        options = total[:, None] + edge
        back.append(np.argmin(options, axis=0))
        total = options.min(axis=0) + node_cost[k]
    chosen = [0] * len(frames)
    chosen[-1] = int(np.argmin(total))
    for k in range(len(frames) - 1, 0, -1):
        chosen[k - 1] = int(back[k][chosen[k]])

    # how much does the animal's area normally vary? (data-driven size tolerance)
    # tolerance = 4 robust SDs of log(area) along the chosen track, but at least 25%
    chosen_rows = np.array([cands[i][chosen[k]] for k, i in enumerate(frames)])
    not_edge = chosen_rows[:, 6] == 0
    size_rows = chosen_rows[not_edge] if np.any(not_edge) else chosen_rows
    log_areas = np.log(size_rows[:, 2])
    mad = np.median(np.abs(log_areas - np.median(log_areas)))
    size_tol = max(1.25, np.exp(4 * 1.4826 * mad))
    typical_area = np.median(size_rows[:, 2])
    stuck = sizeSteps(np.log(chosen_rows[:, 2]), chosen_rows[:, 6] > 0, np.log(typical_area))

    # assemble the track
    track = np.full((n, 7), np.nan)
    status = np.array(['lost'] * n, dtype=object)
    for k, i in enumerate(frames):
        obj = cands[i][chosen[k]]
        track[i] = obj
        ratio = obj[2] / typical_area
        others = np.delete(cands[i], chosen[k], axis=0)
        near_lookalike = far_lookalike = False
        if len(others) > 0:
            lookalike = (others[:, 2] >= 0.67 * animal_area) & (others[:, 2] <= 1.5 * animal_area)
            near = np.linalg.norm(others[:, :2] - obj[:2], axis=1) < body_length
            near_lookalike = np.any(lookalike & near)
            far_lookalike = np.any(lookalike & ~near)
        if obj[6] > 0:
            status[i] = 'edge'
        elif ratio < 1 / size_tol or ratio > size_tol or stuck[k]:
            status[i] = 'size'
        elif near_lookalike:
            status[i] = 'ambiguous'
        elif far_lookalike and animal_xy is None:
            status[i] = 'lookalike'
        else:
            status[i] = 'ok'
        if k > 0:
            step = np.linalg.norm(obj[:2] - track[frames[k - 1], :2]) / (i - frames[k - 1])
            if step > 0.5 * body_length:
                status[i] = 'jump'

    # fill lost frames: interpolate position, carry size from nearest tracked frame
    # frames where the animal is merged with debris (much too big) are treated the same way,
    # because the centroid of the merged blob is pulled toward the debris
    idx = np.arange(n)
    merged = np.zeros(n, bool)
    merged[frames] = (track[frames, 2] > size_tol * typical_area) & (track[frames, 6] == 0)
    track[merged] = np.nan
    good = ~np.isnan(track[:, 0])
    if not np.any(good):
        return None
    nearest = idx[good][np.abs(idx[:, None] - idx[good][None, :]).argmin(axis=1)]
    for col in range(7):
        if col < 2:
            track[:, col] = np.interp(idx, idx[good], track[good, col])
        else:
            track[:, col] = track[nearest, col]

    return pd.DataFrame({'times': times,
                         'xcoords': np.round(track[:, 0]).astype(int),
                         'ycoords': np.round(track[:, 1]).astype(int),
                         'areas': track[:, 2], 'lengths': track[:, 3], 'widths': track[:, 4],
                         'body_axis': track[:, 5],
                         'status': status})

def sizeSteps(log_area, at_edge, typical_log_area, step=SIZE_STEP):
    '''
    Frames where something sticks to the animal (or part of it is missed) for a while.
    An animal's outline changes size slowly (about 3% per frame at most), so a sudden
    step of more than step (log area, ~10%) between neighboring tracked frames means debris
    stuck on (step up) or came off (step down). Cut the track at such steps (and at frames
    at the edge of the picture, whose size is off anyway); a piece whose median size is
    more than step away from the clip's typical size is flagged.
    Returns a boolean array, one value per tracked frame.
    '''
    n = len(log_area)
    stuck = np.zeros(n, bool)
    if n < 2:
        return stuck
    cut = np.abs(np.diff(log_area)) > step
    cut |= at_edge[1:] | at_edge[:-1]
    starts = np.r_[0, np.where(cut)[0] + 1]
    ends = np.r_[starts[1:], n]
    if not np.any(np.abs(np.diff(log_area)) > step):
        return stuck  # no size steps at all: nothing stuck on
    for a, b in zip(starts, ends):
        piece = ~at_edge[a:b]
        if np.any(piece) and abs(np.median(log_area[a:b][piece]) - typical_log_area) > step:
            stuck[a:b] = piece
    return stuck

def findHead(track_df, body_length, window_seconds=0.5, min_move=0.05):
    '''
    Which end of the animal is the head?
    The body axis (from the outline) has two possible directions. While the animal
    is moving (more than min_move body lengths over window_seconds), the head is the
    end that points the way it is moving. While it is stopped, the head keeps
    pointing the same way as in the frame before (or after, at the start of the clip).

    Adds columns:
        body_bearing : direction the head points, in degrees, same convention as the
                       'bearings' from analyzeTrack (0 = up in the picture, 90 = right)
        head_x, head_y : position of the front end of the animal (pixels)
        head_from : 'moving' (from movement), 'carried' (from a neighboring frame),
                    or 'unknown' (the animal never moved, so head and tail may be swapped)
    '''
    times = track_df['times'].values
    xy = track_df[['xcoords', 'ycoords']].values.astype(float)
    axis = track_df['body_axis'].values
    n = len(times)
    fps = 1 / np.median(np.diff(times)) if n > 1 else 1
    half_window = max(1, int(round(window_seconds * fps / 2)))

    unit = np.column_stack([np.cos(axis), np.sin(axis)])
    movement = xy[np.minimum(np.arange(n) + half_window, n - 1)] - xy[np.maximum(np.arange(n) - half_window, 0)]
    moving = np.linalg.norm(movement, axis=1) > min_move * body_length
    along = np.sum(unit * movement, axis=1)

    direction = np.zeros((n, 2))
    source = np.array(['unknown'] * n, dtype=object)
    moving_frames = np.where(moving)[0]
    if len(moving_frames) > 0:
        first = moving_frames[0]
        previous = None
        order = list(range(first, n)) + list(range(first - 1, -1, -1))
        for i in order:
            if i == first - 1:
                previous = direction[first]  # going backward from the first moving frame
            if moving[i]:
                sign = 1 if along[i] >= 0 else -1
                source[i] = 'moving'
            else:
                sign = 1 if np.dot(unit[i], previous) >= 0 else -1
                source[i] = 'carried'
            direction[i] = sign * unit[i]
            previous = direction[i]
    else:
        direction = unit.copy()  # no movement at all: head and tail unknown

    half_length = track_df['lengths'].values / 2
    track_df = track_df.copy()
    track_df['head_x'] = np.round(xy[:, 0] + half_length * direction[:, 0]).astype(int)
    track_df['head_y'] = np.round(xy[:, 1] + half_length * direction[:, 1]).astype(int)
    # same convention as analyzeTrack 'bearings': 0 = up in the picture, 90 = right, 180 = down, 270 = left
    track_df['body_bearing'] = np.round(np.degrees(np.arctan2(direction[:, 0], -direction[:, 1])) % 360, 2)
    track_df['head_from'] = source
    return track_df

#### reporting and display ###################################################

def reportTracking(track_df, pixThreshold):
    ''' print tracking confidence (% of frames with status ok) and what went wrong in the rest '''
    status = track_df['status'].values
    confidence = round(100 * np.mean(status == 'ok'), 2)
    print('\nTracking confidence at a pixel threshold of ' + str(pixThreshold) + ' is ' + str(confidence) + '%')
    explanations = {'lookalike': 'another animal-sized object was in the frame (is the track on the right one?)',
                    'ambiguous': 'another animal-sized object was nearby',
                    'size': 'object much bigger (touching debris; position interpolated) or smaller (part missed) than the animal',
                    'edge': 'animal touches the edge of the picture (partly out of view)',
                    'jump': 'animal jumped more than half a body length in one frame',
                    'lost': 'no animal-sized object found (position interpolated)'}
    for s, text in explanations.items():
        bad = np.where(status == s)[0]
        if len(bad) > 0:
            print('   ' + str(len(bad)).rjust(5) + ' frames ' + s.ljust(9) + ': ' + text +
                  '  [' + frameRanges(track_df['times'].values, bad) + ']')
    if np.any(status == 'lookalike'):
        print('... other animal-sized objects present: check the track, or rerun with animal_xy=(x, y) of the animal in the first frame')
    if 'head_from' in track_df.columns and np.all(track_df['head_from'].values == 'unknown'):
        print('... the animal never moved, so head and tail may be swapped (body_bearing could be off by 180)')
    if confidence < 90:
        n_lost = np.sum(status == 'lost') + np.sum((status == 'size') & (track_df['areas'].values < np.median(track_df['areas'].values)))
        if n_lost > 0.5 * np.sum(status != 'ok'):
            print('... mostly LOST or TOO SMALL: try a LOWER pixel threshold (e.g. 12)')
        elif np.sum(status == 'edge') > 0.5 * np.sum(status != 'ok'):
            print('... mostly at the EDGE of the picture: the animal is partly out of view')
        else:
            print('... mostly DEBRIS: watch the flagged times (replay, or plotClip) to check the track')
    return confidence

def frameRanges(times, frame_indices, max_ranges=6):
    ''' turn a list of frame indices into a short string of time ranges, like 1.2-1.5s, 3.0s '''
    ranges = []
    start = prev = frame_indices[0]
    for f in list(frame_indices[1:]) + [None]:
        if f is not None and f == prev + 1:
            prev = f
            continue
        ranges.append(str(times[start]) + ('-' + str(times[prev]) if prev != start else '') + 's')
        if f is not None:
            start = prev = f
    if len(ranges) > max_ranges:
        ranges = ranges[:max_ranges] + ['...']
    return ', '.join(ranges)

def clickOnAnimal(movie_file, max_display=1000):
    ''' show the first frame, return the (x, y) the user clicks (full-size pixel coordinates) '''
    vid = cv2.VideoCapture(movie_file)
    ret, frame = vid.read()
    vid.release()
    if not ret:
        return None
    scale = min(1.0, max_display / max(frame.shape[:2]))
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    clicked = []
    def onClick(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x / scale, y / scale))
    window = 'click on the ANIMAL, then press any key'
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, onClick)
    while len(clicked) == 0:
        cv2.imshow(window, small)
        if cv2.waitKey(50) != -1 and len(clicked) == 0:
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    if len(clicked) == 0:
        print('... no click, continuing without it')
        return None
    print('... animal at ' + str(tuple(int(c) for c in clicked[-1])))
    return clicked[-1]

def loadStopsTurns(excel_filename, times):
    '''
    from analyzeTrack: stops, turns and cruising (True during cruise bouts) for each frame,
    or None if the path has not been analyzed
    '''
    try:
        df = gaitFunctions.readExcel(excel_filename, sheet_name='pathtracking')
        if 'stops' not in df.columns or 'turns' not in df.columns or len(df) != len(times):
            return None
        cruising = np.zeros(len(times), bool)
        path_stats = gaitFunctions.loadPathStats(excel_filename)
        bouts = str(path_stats.get('cruise bout timing', ''))
        for bout in bouts.split(';'):
            if '-' in bout:
                start, end = [float(x) for x in bout.split('-')]
                cruising |= (times >= start) & (times <= end)
        return df['stops'].values, df['turns'].values, cruising
    except Exception:
        return None

def replayTracking(movie_file, track_df, stops_turns=None):
    '''
    show the movie with the chosen track (colored by time).
    The heading (an arrow from the centroid to the head) is shown only during cruise bouts
    (sustained walking with no stops or turns, from analyzeTrack); stops and turns are labeled.
    Without analyzeTrack results, the heading is shown only while the animal is moving.
    Problem frames get a red ring and their status.
    '''
    vid = cv2.VideoCapture(movie_file)
    dot_colors = makeColorList('plasma', len(track_df))
    i = 0
    while vid.isOpened() and i < len(track_df):
        ret, frame = vid.read()
        if ret != True:
            break
        frame = drawReplayFrame(frame, i, track_df, stops_turns, dot_colors)
        cv2.imshow('tracking result ... (q) to close', frame)
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
        i += 1
    vid.release()
    cv2.destroyAllWindows()

def drawReplayFrame(frame, i, track_df, stops_turns, dot_colors):
    ''' draw the track so far, the heading (if cruising), stop/turn labels and problem flags on frame i '''
    xs, ys, status = track_df['xcoords'].values, track_df['ycoords'].values, track_df['status'].values
    times = track_df['times'].values
    frame = addCoordinatesToFrame(frame, list(zip(times, xs[:i + 1], ys[:i + 1])), dot_colors[:i + 1])

    label, label_color = '', (0, 0, 0)
    if stops_turns is not None:
        stopped, turning, cruising = stops_turns[0][i] > 0, stops_turns[1][i] > 0, stops_turns[2][i]
        if stopped:
            label, label_color = 'stop', (34, 34, 178)  # firebrick (BGR), as in plotClip
        elif turning:
            label, label_color = 'turn', (34, 139, 34)  # forestgreen
    else:
        cruising = 'head_from' in track_df.columns and track_df['head_from'].values[i] == 'moving'

    if cruising and 'head_x' in track_df.columns:
        cv2.arrowedLine(frame, (int(xs[i]), int(ys[i])),
                        (int(track_df['head_x'].values[i]), int(track_df['head_y'].values[i])),
                        (255, 0, 0), 6, tipLength=0.2)
    if status[i] != 'ok':
        cv2.circle(frame, (int(xs[i]), int(ys[i])), 40, (0, 0, 255), 6)
        cv2.putText(frame, status[i], (int(xs[i]) + 50, int(ys[i])), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 4)
    frame = cv2.putText(frame, str(times[i]).ljust(5, '0'), (150, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 5, dot_colors[i], 4, cv2.LINE_8)
    if label:
        frame = cv2.putText(frame, label, (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 4, label_color, 8, cv2.LINE_8)
    return frame

def addCoordinatesToFrame(frame, coordinates, colors):
    '''
    Parameters
    ----------
    frame : open CV image
    coordinates : list of tuples (time, x, y)
    colors : list of cv2 formatted colors ... can be longer than coordinates list

    Returns
    -------
    frame with a dot positioned at each coordinate
    '''
    for i, coord in enumerate(coordinates):
        cv2.circle(frame, (int(coord[1]), int(coord[2])), 5, colors[i], -1)
    return frame

def makeColorList(cmap_name, N):
    cmap = cm[cmap_name]
    cmap = cmap(np.linspace(0, 1, N))[:, 0:3]
    cmap = np.fliplr(cmap)  # RGB -> BGR for opencv
    cmap = cmap * 255  # 255 is max pixel intensity for opencv colors
    return [tuple(i) for i in cmap]

#### background image ########################################################

def loadBackgroundImage(imagepath):
    background_image = cv2.imread(imagepath)
    background_image = cv2.cvtColor(background_image, cv2.COLOR_BGR2GRAY)
    return background_image

def checkForBackgroundImage(movie_file):
    ''' look for <clip>_background.png here or in background_images/ '''
    background_imname = movie_file.split('.')[0] + '_background.png'
    background_exists = False
    imagepath = ''

    if len(glob.glob(background_imname)) > 0:
        background_exists = True
        imagepath = background_imname
    elif len(glob.glob(os.path.join('background_images', background_imname))) > 0:
        background_exists = True
        imagepath = os.path.join('background_images', background_imname)

    if background_exists:
        background_image = loadBackgroundImage(imagepath)
    else:
        background_image = np.array([])

    return background_imname, background_image, background_exists, imagepath

def fastMode(stack, rows_per_chunk=64):
    ''' per-pixel mode along axis 0 of a uint8 (frames, height, width) stack
    sorts each pixel's values, finds the longest run of equal values
    ties go to the lowest value (same as scipy.stats.mode) '''
    num_frames, height, width = stack.shape
    out = np.empty((height, width), np.uint8)
    idx = np.arange(num_frames, dtype=np.int16)[:, None, None]
    for r in range(0, height, rows_per_chunk):
        s = np.sort(stack[:, r:r+rows_per_chunk], axis=0)
        run_start = np.ones(s.shape, bool)
        run_start[1:] = s[1:] != s[:-1]
        start = np.maximum.accumulate(np.where(run_start, idx, 0), axis=0)
        best = np.argmax(idx - start, axis=0)
        out[r:r+rows_per_chunk] = np.take_along_axis(s, best[None], 0)[0]
    return out

def makeBackground(movie_file, num_background_frames=100):
    '''
    Load the background image for this movie file, or make one and save it
    in background_images/<clip>_background.png

    The background is the per-pixel MODE of num_background_frames frames
    spaced evenly through the video.
      - evenly spaced frames -> same background every time (reproducible)
      - grab() skips unwanted frames without converting them to images
      - fastMode() works on row chunks, so memory stays low, and does not
        depend on the scipy version (old scipy mode is very slow)
      - frames are brought to the same overall brightness first (light changes)
    Mode beats median for textured animals (tardigrades): a pixel under the
    animal keeps changing value, so the empty-background value is still the
    most common one even if the animal covers that pixel for much of the clip.
    '''
    background_imname, background_image, background_exists, imagepath = checkForBackgroundImage(movie_file)
    if background_exists:
        return background_image

    print("... no background image yet! Making one now ... ")
    background_impath = os.path.join('background_images', background_imname)

    frames_in_video = int(getFrameCount(movie_file))
    num_background_frames = min(num_background_frames, frames_in_video)
    wanted_frames = set(np.linspace(0, frames_in_video - 1, num_background_frames).astype(int))
    num_background_frames = len(wanted_frames)

    vid = cv2.VideoCapture(movie_file)
    img_width = int(vid.get(3))
    img_height = int(vid.get(4))
    video_stack = np.empty((num_background_frames, img_height, img_width), dtype=np.uint8)

    frame_counter = 0
    image_index = 0
    while image_index < num_background_frames:
        if not vid.grab():  # occasionally the video ends before the expected # of frames
            print('... empty image at frame ' + str(frame_counter + 1) + '!')
            print('... expected ' + str(frames_in_video) + ' frames in ' + movie_file)
            break
        if frame_counter in wanted_frames:
            ret, frame = vid.retrieve()
            if ret:
                video_stack[image_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                image_index += 1
        frame_counter += 1
    vid.release()
    video_stack = video_stack[:image_index]

    # bring every frame to the same overall brightness first, so changes in the light
    # during the clip do not make a patchy background
    levels = np.array([np.median(f[::8, ::8]) for f in video_stack])
    target_level = np.median(levels)
    for k in range(len(video_stack)):
        if levels[k] > 0 and abs(levels[k] - target_level) > 1:
            video_stack[k] = cv2.convertScaleAbs(video_stack[k], alpha=target_level / levels[k])

    print("... calculating mode of " + str(image_index) + " frames for background image ...")
    background_image = fastMode(video_stack)
    print('... saving background image as ' + background_imname)
    os.makedirs('background_images', exist_ok=True)
    cv2.imwrite(background_impath, background_image)
    return background_image

# old name, kept so older scripts still work
def backgroundFromRandomFrames(movie_file, num_background_frames=100):
    return makeBackground(movie_file, num_background_frames)

#### video info ##############################################################

def getFrameCount(movie_file):
    """get the number of frames in a movie file (from the excel identity sheet if there)"""
    excel_filename = movie_file.split('.')[0] + '.xlsx'
    try:
        info_df = gaitFunctions.readExcel(excel_filename, sheet_name='identity', index_col=None)
        info = dict(zip(info_df['Parameter'].values, info_df['Value'].values))
    except:
        import initializeClip
        info = initializeClip.main(movie_file, False) # False is whether or not to print
    return info['#frames']

def printVidInfo(vid, printIt = True):
    vid_width  = int(vid.get(3))
    vid_height = int(vid.get(4))
    vid_fps = int(np.round(vid.get(5)))
    vid_frames = int(vid.get(7))
    if printIt is True:
        print('  Video height: ' + str(vid_height))
        print('  Video width:  ' + str(vid_width))
        print('  Video fps:    ' + str(vid_fps))
        print('  Video frames: ' + str(vid_frames))
    return (vid_width, vid_height, vid_fps, vid_frames)

if __name__== "__main__":

    # usage: python autoTracker.py movie_file [pixel_threshold or auto] [false = no playback] [noanalyze]
    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])
    print('Movie is ' + movie_file)

    difference_threshold = 'auto'
    if len(sys.argv) > 2 and sys.argv[2].lower() != 'auto':
        difference_threshold = int(sys.argv[2])

    showTracking = True
    if len(sys.argv) > 3 and sys.argv[3].lower() == 'false':
        showTracking = False

    analyze = 'noanalyze' not in [a.lower() for a in sys.argv[2:]]

    main(movie_file, difference_threshold=difference_threshold, showTracking=showTracking, analyze=analyze)
