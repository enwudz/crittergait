#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 19 20:22:50 2022

@author: iwoods

WISHLIST:
new way to define stops as under % of average speed
(e.g. if no cruise bouts ... prompt to try this way.)

"""

import sys
import os
import time
import glob
import numpy as np
import pandas as pd
import gaitFunctions
import math

CRUISE_SPEED_FILE = 'cruise_speed.txt'  # group cruise speed for the clips in a folder (see groupCruiseSpeed)
CRUISE_BOUT_SECONDS = 3                 # minimum duration of a cruise bout
DEFAULT_STOP_SPEED = 0.1                # body lengths / sec; used when the folder has no saved stop speed
STOP_FRACTION = 0.3                     # group stop speed = this fraction of the group's median walking speed

def main(movie_file, bl_speed_threshold='folder', all_cruise = False, cruise_speed='folder'):
    '''
    Analyze the tracked path of one clip: smoothing, speed, stops, turns, cruise bouts.

    bl_speed_threshold : body lengths / sec below which the animal is STOPPED
        'folder'  = (default) the stop speed saved in cruise_speed.txt in the clip's folder
                    (made by groupCruiseSpeed), else DEFAULT_STOP_SPEED (0.1)
    all_cruise : True = count the whole clip as cruising (e.g. for step tracking)
    cruise_speed : how 'cruising' is defined
        None      = standard: no stops and no turns, for at least 3 seconds
        a number  = group: at least this speed (body lengths / sec, over 0.3 s windows)
                    and no stops or turns, for at least 3 seconds
        'folder'  = (default) use the group cruise speed saved in cruise_speed.txt in the
                    clip's folder if there is one (made by groupCruiseSpeed), else standard
    '''
    if cruise_speed == 'folder':
        cruise_speed = loadCruiseSpeed(os.path.dirname(movie_file) or '.')
    if bl_speed_threshold == 'folder':
        bl_speed_threshold = loadStopSpeed(os.path.dirname(movie_file) or '.') or DEFAULT_STOP_SPEED

    # tracking data is from autoTracker.py, and is in an excel file for each clip
    
    ''' things we can adjust to determine what is a STOP and what is a TURN '''
    # What time window should we look for stops and turns
    time_increment = 0.3 # in seconds ... 

    # define STOP = distance threshold expressed as fraction of body length of critter
    # if distance moved in a time window (increment) is below this threshold, it is a STOP!
    # ... for example, need to move 0.15 body lengths in 0.3 seconds
    
    # this was set at a standard of 0.03 until Aug 2026, when I decided to try to adjust for different species
    # After Aug 2026, stop_threshold = bl_speed_threshold (bl/sec) / (1 / time_increment) 
    # At bl_speed of 0.1/s ... this would be a stop threshold of 0.03
    stop_threshold = float(bl_speed_threshold) / (1 / time_increment)

    # define threshold for TURNS
    turn_threshold = 28 # in degrees ... minimum angle to be called a 'turn' within time increment
    cruise_bout_threshold = CRUISE_BOUT_SECONDS # in seconds ... what is minimum time to count as a 'cruise'?
    
    ''' finished setting parameters, get going on analysis '''
    # load the excel file with tracked data ==> pandas dataframe
    tracked_data, excel_filename = gaitFunctions.loadTrackedPath(movie_file)
    if tracked_data is None:
        print('No path tracking data yet - run autoTracker.py or clickerTracker.py')
        return
    else:
        print('\n**** Analyzing tracked path from ' + movie_file + ' ****')
    
    cols = tracked_data.columns.values
    for c in cols:
        if 'uncertainty' in c:
            uncertainty_col = c
            try:
                pixel_threshold = int(c.split('_')[-1])
            except:
                pixel_threshold = 100

    # collect relevant tracking data from dataframe
    frametimes = tracked_data.times.values

    # load tracked path stats for this clip (if available)
    path_stats = gaitFunctions.loadPathStats(movie_file)

    # save manual measurements if they exist already
    if 'manual length (pixels)' in path_stats.keys():
        manual_length = path_stats['manual length (pixels)']
    else:
        manual_length = np.nan

    if 'manual width (pixels)' in path_stats.keys():
        manual_width = path_stats['manual width (pixels)']
    else:
        manual_width = np.nan

    # frame used for the manual measurements (manualCritterMeasurement)
    manual_frame = path_stats.get('manual measurement frame', np.nan)
    
    # get scale (conversion between pixels and real distance)
    scale, unit, objective = getScale(path_stats, movie_file)
    
    try:
        # units for areas, lengths, widths are in pixels
        areas = tracked_data.areas.values 
        lengths = tracked_data.lengths.values
        widths = tracked_data.widths.values
        
    except:
        areas = np.zeros(len(frametimes))
        lengths = np.zeros(len(frametimes))
        widths = np.zeros(len(frametimes))
               
    try:
        uncertainties = tracked_data[uncertainty_col].values
    except:
        uncertainties = np.zeros(len(frametimes))
        uncertainty_col = 'uncertainty'
        pixel_threshold = 0

    # body length and width (pixels): the manual measurement if there is one (tracking can
    # miss parts of the animal, especially pale ones, and underestimate its size), else the
    # median tracked size. Used for stops, speeds in body lengths, and the edge check.
    body_length_pixels = manualSize(manual_length, lengths)
    body_width_pixels = manualSize(manual_width, widths)
    if body_length_pixels != np.median(lengths):
        print(' ... using the manual body length (' + str(round(body_length_pixels, 1)) + ' pixels; tracked median ' +
              str(round(np.median(lengths), 1)) + ')')

    # a motionless animal (recorded by autoTracker as a still track): no movement, no cruising
    motionless = gaitFunctions.isMotionless(tracked_data)
    # CHECK: is the track obviously wrong (debris or another animal instead of the animal)?
    # (gaitFunctions.trackProblems: wrong size, jumps across the frame, frames lost.) If so,
    # the clip is FLAGGED: nothing in it counts as moving or cruising, and trackBatch lists it
    # for clickerTracker (step 4) until it is tracked again
    tracking_warning = ''
    if motionless:
        print(' ... MOTIONLESS animal (still track): no movement, no cruising')
    elif gaitFunctions.isClickerTrack(tracked_data):
        if gaitFunctions.sizeMismatch(np.median(lengths), manual_length):
            tracking_warning = ('tracked object is ' + str(round(np.median(lengths) / float(manual_length), 2)) +
                                'x the manual body length: check the clicks and the measurement')
    else:
        problems = gaitFunctions.trackProblems(movie_file, tracked_data, scale, unit)
        if problems:
            tracking_warning = 'BAD TRACK: ' + '; '.join(problems) + '. Track again with clickerTracker'
    if tracking_warning:
        print(' *** WARNING: ' + tracking_warning)
        
    
    # get coordinates of centroids at every frame    
    xcoords = tracked_data.xcoords.values
    ycoords = tracked_data.ycoords.values
    
    # smooth the coordinates!
    smoothedx = gaitFunctions.smoothFiltfilt(xcoords,3,0.05)
    smoothedy = gaitFunctions.smoothFiltfilt(ycoords,3,0.05)
    # import matplotlib.pyplot as plt # smoothing quality control
    # plt.plot(ycoords,'r')
    # plt.plot(smoothedy,'k')
    # plt.show()
    # exit()

    # from smoothed data, get vectors for distance, speed, cumulative_distance, bearings, bearing_changes
    distance, speed, cumulative_distance, bearings = distanceSpeedBearings(frametimes, smoothedx, smoothedy)
    
    # get vector for stops
    distance_threshold = body_length_pixels * stop_threshold # this is in pixels
    stops = getStops(frametimes, smoothedx, smoothedy, time_increment, distance_threshold)
    
    # get vector for turns
    filtered_bearings, bearing_changes, turns = getTurns(frametimes, stops, bearings, time_increment, turn_threshold)

    # tracking confidence for clips tracked before autoTracker gave each frame a status:
    # judge each frame from the path (size, jump, edge), saved as path_status
    if 'tracking_status' in tracked_data.columns:
        path_status = None
        confidence_method = 'tracker: frames with status ok'
    else:
        frame_width, frame_height = frameSize(movie_file)
        path_status = pathTrackingStatus(tracked_data, filtered_bearings, frame_width, frame_height,
                                         body_length_pixels, body_width_pixels)
        confidence_method = PATH_CONFIDENCE + ('' if frame_width else '; frame size unknown, so no edge check')

    # frames where the animal is partly out of view (touches the edge of the picture) are
    # not cruising: legs may be cut off, so they cannot be used for step tracking
    if 'tracking_status' in tracked_data.columns:
        at_edge = (tracked_data['tracking_status'].astype(str).values == 'edge').astype(float)
    else:
        at_edge = (path_status == 'edge').astype(float)

    # group definition of cruising: frames slower than the group cruise speed are not cruising
    if cruise_speed is not None:
        window_speed = windowSpeed(frametimes, smoothedx, smoothedy, time_increment) / body_length_pixels  # body lengths / sec
        too_slow = (window_speed < cruise_speed).astype(float)
    else:
        too_slow = np.zeros(len(frametimes))

    # get vector for exploration index: (path distance / linear distance) - 1
    explore_increment = 1 # in seconds
    explore_vec, explore_list = getExplore(explore_increment, frametimes, smoothedx, smoothedy, cumulative_distance)
    
    if motionless or tracking_warning:
        stops = np.ones(len(stops))
        turns = np.zeros(len(turns))

    if all_cruise:
        stops = np.zeros(len(stops))
        turns = np.zeros(len(turns))
        too_slow = np.zeros(len(too_slow))
    
    
    # get medians for critter size: area and length
    median_area_pixels = np.median(areas)
    median_length_pixels = body_length_pixels
    median_width_pixels = body_width_pixels
    median_area_scaled = np.median(areas) / scale**2
    median_length_scaled = body_length_pixels / scale
    median_width_scaled = body_width_pixels / scale
    
    ### add all tracking vectors to the excel file, 'pathtracking' tab
    d = {'times':frametimes, 'xcoords':xcoords, 'ycoords':ycoords, 'areas':areas, 'lengths':lengths, 'widths':widths,
         'smoothed_x':smoothedx, 'smoothed_y':smoothedy, 'distance':distance,
         'speed':speed, 'cumulative_distance':cumulative_distance, 'explore index':explore_vec, 
         'bearings': bearings, 'filtered_bearings': filtered_bearings,
         'bearing_changes':bearing_changes, 'stops':stops, 'turns':turns, 'too_slow':too_slow,
         uncertainty_col:uncertainties}
    if path_status is not None:
        d['path_status'] = path_status
    # keep any other per-frame columns from autoTracker (tracking_status, body_bearing, head_x, ...)
    for col in tracked_data.columns:
        if col not in d.keys():
            d[col] = tracked_data[col].values
    df = pd.DataFrame(d)
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
        df.to_excel(writer, index=False, sheet_name='pathtracking')
    
    ### add SUMMARY values for path tracking to 'path_stats' tab

    # calculate summary values
    clip_duration = frametimes[-1]
    total_distance = np.sum(distance) / scale
    total_bodylengths = total_distance / median_length_scaled

    average_speed = np.mean(speed[:-1]) / scale
    bodylength_speed = average_speed / median_length_scaled
    num_turns = len(gaitFunctions.oneRuns(turns))
    num_stops = len(gaitFunctions.oneRuns(stops))
    cumulative_bearings = np.sum(np.abs(bearing_changes))
    if path_status is not None:
        tracking_confidence = round(100 * np.mean(path_status == 'ok'), 2)
        problems = {s: int(np.sum(path_status == s)) for s in ['edge', 'size', 'jump'] if np.any(path_status == s)}
        print(' ... Tracking confidence (path-based): ' + str(tracking_confidence) + '%' +
              (' (' + ', '.join(str(v) + ' ' + k for k, v in problems.items()) + ' frames)' if problems else ''))
    else:
        try:
            tracking_confidence = gaitFunctions.getTrackingConfidence(uncertainties, pixel_threshold)
        except:
            tracking_confidence = 100
            pixel_threshold = 100
    if motionless:
        confidence_method = 'motionless animal: still track at the position clicked'
        
    #### print out some info about this clip
    print('\n ... Clip duration: ' + str(np.round(clip_duration,1)) + ' secs, normalized speed: ' + 
          str(np.round(bodylength_speed,3)) + ' body lengths / sec')
    
    median_explore_index = np.median(np.array(explore_list))
    printed_explore_list = ','.join(np.array(explore_list).astype(str))
    
    #### add cruise bout data
    if all_cruise:
        print('\n ... Assuming this is 100% cruising')
        cruise_definition = 'whole clip'
    elif cruise_speed is not None:
        cruise_definition = ('group: at least ' + str(round(cruise_speed, 4)) + ' body lengths/sec, no stops, no turns, ' +
                             'not at the edge, for ' + str(cruise_bout_threshold) + '+ sec')
        print('\n ... Cruising (' + cruise_definition + ')')
    else:
        cruise_definition = ('standard: no stops, no turns, not at the edge, for ' + str(cruise_bout_threshold) + '+ sec')
        print('\n ... Cruise threshold is >' + str(stop_threshold) + ' body lengths' + 
            ' and <' + str(turn_threshold) + '˚ turn in ' + str(time_increment) + ' seconds' )
    cruise_bouts = cruiseBouts(turns, stops, too_slow, None if all_cruise else at_edge)
    cruise_bout_timing = []
    cruise_bout_durations = []
    speeds_during_cruising = []
    degrees_during_cruising = []
    cruise_bout_total_duration = 0
    cruise_bout_total_distance = 0
    num_cruising_frames= 0
    for bout in cruise_bouts:
        bout_start = frametimes[bout[0]]
        if bout[1] >= len(frametimes):
            bout_end = frametimes[-1]
        else:
            bout_end = frametimes[bout[1]]
        bout_duration = np.round(bout_end-bout_start,3)
        if bout_duration >= cruise_bout_threshold:
            cruise_bout_timing.append(str(bout_start) + '-' + str(bout_end))
            cruise_bout_durations.append(bout_duration)
            cruise_bout_total_duration += bout_duration
            start_idx = np.min(np.where(frametimes>=bout_start))
            end_idx = np.min(np.where(frametimes>=bout_end))  
            speeds_during_cruising.extend(speed[start_idx:end_idx])
            degrees_during_cruising.extend(bearing_changes[start_idx:end_idx])
            cruise_bout_total_distance += np.sum(distance[start_idx:end_idx])/scale
            num_cruising_frames +=  (end_idx - start_idx)

    # % cruising = % of frames in cruise bouts (at least 3 s with no stop, no turn, not too slow, not at the edge)
    cruising_proportion = np.round(num_cruising_frames * 100 / len(frametimes), 2)

    #### convert cruising speed with scale
    if len(speeds_during_cruising) > 0:
        speeds_during_cruising = np.array(speeds_during_cruising)
        average_cruising_speed_scaled = np.mean(speeds_during_cruising) / scale
        cruising_bodylength_speed = average_cruising_speed_scaled / median_length_scaled
        total_cruising_degrees = np.sum(np.abs(degrees_during_cruising))
    else:
        average_cruising_speed_scaled = np.nan
        cruising_bodylength_speed = np.nan
        total_cruising_degrees = np.nan

    num_cruise_bouts = len(cruise_bout_timing)
    print('     # cruising bouts: ' + str(num_cruise_bouts) + ', total seconds cruising: ' + 
          str(np.round(cruise_bout_total_duration,1)) + '\n')
    
    if num_cruise_bouts > 0:
        timing_string = ';'.join(cruise_bout_timing)
        print('   timing: ', timing_string)
        durations_string = ';'.join([str(x) for x in cruise_bout_durations])
        print('   durations: ', durations_string)
        print('\nBodylengths / sec cruising', np.round(cruising_bodylength_speed,3),  '\n')
    else:
        durations_string = ''
        timing_string = ''

    #### save parameters to path_stats sheet
    # BUT ... if the critter barely moved (i.e. total_bodylengths < threshold)
    # then set measurements to indicate no movement.
    bodylength_threshold = 0.1 # total moved over clip duration
    
    if total_bodylengths < bodylength_threshold:
        print(' ... Critter barely moved. Setting Explore Index to ZERO')
        median_explore_index = 0
        num_turns = 0
        num_stops = 1
        cumulative_bearings = 0
        explore_list = np.zeros(len(explore_list))
        printed_explore_list = ','.join(np.array(explore_list).astype(str))
    else:
        print(' ... Explore Index: ' + str(np.round(median_explore_index,3)))
    
    parameters = ['scale', 'unit', 'objective', 'body area (pixels^2)', 'body area (scaled)',
                  'body length (pixels)', 'body length (scaled)', 'manual length (pixels)',
                  'body width (pixels)', 'body width (scaled)', 'manual width (pixels)', 'manual measurement frame',
                  'clip duration','total distance', 'total bodylengths',
                  'average speed', 'average bodylengths/sec', 
                  'explore values', 'median explore index',
                  '# turns','# stops', '% cruising', '# cruising frames',
                  '# cruise bouts', 'total duration cruising', 'total distance cruising',
                  'cruise bout durations', 'cruise bout timing', 'average cruising speed', 'cruising bodylengths/sec',
                  'cumulative bearings','bearings during cruising','bin duration',
                  'pixel threshold','tracking confidence','tracking confidence method',
                  'cruise definition', 'cruise speed threshold (bodylengths/sec)',
                  'stop speed (bodylengths/sec)',
                  'motionless', 'tracking warning']
    vals = [scale, unit, objective, median_area_pixels, median_area_scaled,
            median_length_pixels, median_length_scaled, manual_length,
            median_width_pixels, median_width_scaled, manual_width, manual_frame,
            clip_duration, total_distance, total_bodylengths,
            average_speed, bodylength_speed, 
            printed_explore_list, median_explore_index,
            num_turns, num_stops, cruising_proportion, num_cruising_frames,
            num_cruise_bouts, cruise_bout_total_duration, cruise_bout_total_distance, 
            durations_string, timing_string, average_cruising_speed_scaled, cruising_bodylength_speed,
            cumulative_bearings, total_cruising_degrees, time_increment, 
            pixel_threshold, tracking_confidence, confidence_method,
            cruise_definition, cruise_speed if cruise_speed is not None else np.nan,
            float(bl_speed_threshold),
            'yes' if motionless else 'no', tracking_warning]
    
    path_stats = zip(parameters, vals)
    df2 = pd.DataFrame(path_stats)
    df2.columns = ['path parameter', 'value']
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
        df2.to_excel(writer, index=False, sheet_name='path_stats')
            
    return df, df2

PATH_CONFIDENCE = 'path-based: size, jump, edge (no check for other animals)'

def manualSize(manual, tracked):
    ''' a manual measurement (pixels) if there is a valid one, else the median of the tracked values '''
    try:
        manual = float(manual)
    except (TypeError, ValueError):
        manual = np.nan
    return manual if np.isfinite(manual) and manual > 0 else float(np.median(tracked))

def pathTrackingStatus(tracked_data, bearings, frame_width, frame_height, body_length=None, body_width=None):
    '''
    For clips tracked before autoTracker gave each frame a status (old autoTracker, which
    flagged any frame with more than one object, even a speck of debris): judge each frame
    from the tracked path alone, with the same rules autoTracker uses now -
        edge = the body reaches the edge of the picture (from its length, width and heading)
        size = area far from the animal's usual area (4 robust SDs of log(area), at least 25%)
        jump = moved more than half a body length since the last frame
    Other animal-sized objects ('lookalike', 'ambiguous') can only be seen in the video,
    so they are not checked. Returns an array of 'ok' / 'edge' / 'size' / 'jump'.
    body_length, body_width (pixels, e.g. manual measurements): used for the edge check
    and jumps instead of the tracked size in each frame, if given
    '''
    n = len(tracked_data)
    status = np.array(['ok'] * n, dtype=object)
    x = tracked_data['xcoords'].values.astype(float)
    y = tracked_data['ycoords'].values.astype(float)
    lengths = tracked_data['lengths'].values.astype(float)
    widths = tracked_data['widths'].values.astype(float)
    areas = tracked_data['areas'].values.astype(float)
    if body_length is not None and body_length > 0:
        lengths = np.full(n, float(body_length))  # for the edge check
    if body_width is not None and body_width > 0:
        widths = np.full(n, float(body_width))
    body_length = np.nanmedian(lengths)

    edge = np.zeros(n, bool)
    if frame_width and frame_height:
        heading = np.radians(np.asarray(bearings, dtype=float))  # direction of travel ~ body axis
        reach_x = 0.5 * lengths * np.abs(np.sin(heading)) + 0.5 * widths * np.abs(np.cos(heading))
        reach_y = 0.5 * lengths * np.abs(np.cos(heading)) + 0.5 * widths * np.abs(np.sin(heading))
        edge = (x - reach_x <= 2) | (y - reach_y <= 2) | (x + reach_x >= frame_width - 3) | (y + reach_y >= frame_height - 3)

    usable = (areas > 0) & ~edge
    if not usable.any():
        usable = areas > 0
    size = np.zeros(n, bool)
    if usable.any():
        log_areas = np.log(areas[usable])
        mad = np.median(np.abs(log_areas - np.median(log_areas)))
        size_tolerance = max(1.25, np.exp(4 * 1.4826 * mad))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = areas / np.exp(np.median(log_areas))
        size = (ratio < 1 / size_tolerance) | (ratio > size_tolerance)

    step = np.r_[0, np.hypot(np.diff(x), np.diff(y))]
    jump = step > 0.5 * body_length

    status[size] = 'size'
    status[edge] = 'edge'
    status[jump] = 'jump'
    return status

def frameSize(movie_file):
    ''' (width, height) of the video in pixels, from the identity sheet or the movie, or (None, None) '''
    try:
        info = gaitFunctions.loadIdentityInfo(movie_file, os.path.splitext(movie_file)[0] + '.xlsx')
        width, height = float(info.get('width', 0) or 0), float(info.get('height', 0) or 0)
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    try:
        import cv2
        vid = cv2.VideoCapture(movie_file)
        width, height = vid.get(cv2.CAP_PROP_FRAME_WIDTH), vid.get(cv2.CAP_PROP_FRAME_HEIGHT)
        vid.release()
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return None, None

def cruiseBouts(turns, stops, too_slow=None, at_edge=None):
    '''
    runs of frames with no turns, no stops, not at the edge of the picture
    (and not too slow, for the group definition)
    '''
    not_cruising = turns + stops
    if too_slow is not None:
        not_cruising = not_cruising + too_slow
    if at_edge is not None:
        not_cruising = not_cruising + at_edge
    cruise_bouts = gaitFunctions.zeroRuns(not_cruising)
    return cruise_bouts

def windowSpeed(times, xcoords, ycoords, time_increment):
    '''
    speed at each frame over a window of time_increment seconds (the same windows
    used to find stops): distance from this frame to the first frame at least
    time_increment later, divided by the time between them. In pixels / second.
    Frames too close to the end use the last full window.
    '''
    n = len(times)
    last_start = max(0, np.searchsorted(times, times[-1] - time_increment, side='right') - 1)
    starts = np.minimum(np.arange(n), last_start)
    ends = np.minimum(np.searchsorted(times, times[starts] + time_increment), n - 1)
    distance = np.hypot(xcoords[ends] - xcoords[starts], ycoords[ends] - ycoords[starts])
    elapsed = np.maximum(times[ends] - times[starts], 1e-9)
    return distance / elapsed

#### group definition of cruising ############################################

def savedSpeeds(folder='.'):
    '''
    the speeds saved in cruise_speed.txt (body lengths / sec): {'cruise': ..., 'stop': ...}
    lines 'cruise speed = 0.08' and 'stop speed = 0.03'; a bare number (files made before
    Dec 2026) is the cruise speed, and those files have no stop speed
    '''
    speeds = {}
    path = os.path.join(folder, CRUISE_SPEED_FILE)
    if not os.path.exists(path):
        return speeds
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            key = 'stop' if line.lower().startswith('stop') else 'cruise'
            try:
                speeds.setdefault(key, float(line.split('=')[-1]))
            except ValueError:
                pass
    return speeds

def loadCruiseSpeed(folder='.'):
    ''' the group cruise speed (body lengths / sec) saved in cruise_speed.txt, or None '''
    return savedSpeeds(folder).get('cruise')

def loadStopSpeed(folder='.'):
    ''' the group stop speed (body lengths / sec) saved in cruise_speed.txt, or None '''
    return savedSpeeds(folder).get('stop')

def individualID(movie_file):
    '''
    which animal a clip shows, so clips of the same animal can be pooled
    (same rule as combineClips: 20260607-s08-t09_036-060 -> 20260607-s08-t09)
    '''
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    if stem.startswith('20'):
        return stem.split('_')[0]
    try:
        info = gaitFunctions.loadIdentityInfo(movie_file, os.path.splitext(movie_file)[0] + '.xlsx')
        return '_'.join(str(info.get(k, '')) for k in ['initials', 'date', 'month', 'species', 'individualID', 'treatment'])
    except Exception:
        return stem

def movingSpeeds(movie_file):
    '''
    from an analyzed clip: speeds (body lengths / sec) in frames when not stopped,
    the number of frames, and the total distance moved (body lengths, along the smoothed path)
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    df = gaitFunctions.readExcel(excel_file, sheet_name='pathtracking')
    body_length = np.median(df['lengths'].values)
    try:  # the body length analyzeTrack used (the manual one, if measured)
        saved = float(gaitFunctions.loadPathStats(movie_file).get('body length (pixels)', np.nan))
        if np.isfinite(saved) and saved > 0:
            body_length = saved
    except Exception:
        pass
    speed = df['speed'].values[:-1] / body_length  # last frame has no speed
    moving = df['stops'].values[:-1] == 0
    if gaitFunctions.isMotionless(df) or not np.any(moving):
        return speed[:0], len(speed), 0.0  # motionless (or a track that is not the animal): no movement
    total_bodylengths = np.sum(df['distance'].values) / body_length
    return speed[moving], len(speed), total_bodylengths

def walkingSpeeds(movie_file, window=1.0, floor=0.02):
    '''
    from an analyzed clip: speeds (body lengths / sec) over 1 s windows along the smoothed path,
    for the frames in which the animal moves at least floor (0.02 body lengths / sec, about
    tracking noise). An individual's walking speed = the median of these over all its clips.
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    df = gaitFunctions.readExcel(excel_file, sheet_name='pathtracking')
    if gaitFunctions.isMotionless(df) or len(df) < 2:
        return np.array([])
    if str(gaitFunctions.loadPathStats(movie_file).get('tracking warning', '') or '').strip() not in ['', 'nan']:
        return np.array([])  # a bad (flagged) track: its speeds are not the animal's
    body_length = np.median(df['lengths'].values)
    try:
        saved = float(gaitFunctions.loadPathStats(movie_file).get('body length (pixels)', np.nan))
        if np.isfinite(saved) and saved > 0:
            body_length = saved
    except Exception:
        pass
    t = df['times'].values.astype(float)
    x = df['smoothed_x'].values.astype(float)
    y = df['smoothed_y'].values.astype(float)
    n = len(t)
    last = max(0, np.searchsorted(t, t[-1] - window, side='right') - 1)
    start = np.minimum(np.arange(n), last)  # windows near the end start earlier, so all are 1 s long
    end = np.minimum(np.searchsorted(t, t[start] + window), n - 1)
    speed = np.hypot(x[end] - x[start], y[end] - y[start]) / np.maximum(t[end] - t[start], 1e-9) / body_length
    speed = speed[np.isfinite(speed)]
    return speed[speed >= floor]

def trackedClips(folder='.'):
    ''' movie files in this folder whose excel file has tracking data '''
    clips = []
    for movie in sorted(glob.glob(os.path.join(folder, '*.mp4')) + glob.glob(os.path.join(folder, '*.mov'))):
        excel_file = os.path.splitext(movie)[0] + '.xlsx'
        try:
            if 'xcoords' in gaitFunctions.readExcel(excel_file, sheet_name='pathtracking', nrows=0).columns:
                clips.append(os.path.normpath(movie))
        except Exception:
            pass
    return clips

def groupCruiseSpeed(movie_files, fraction=0.8, min_bodylengths=1.0, bl_speed_threshold='relative',
                     stop_fraction=STOP_FRACTION, save=True):
    '''
    Define stopping and cruising from a GROUP of animals (e.g. all the clips in a folder):
    stopped  = below the group stop speed over 0.3 s
    cruising = at least 3 continuous seconds at or above 80% (fraction) of the average speed
               shown by active individuals in the group, with no stops and no turns.

    bl_speed_threshold : the stop speed (body lengths / sec)
        'relative' = (default) stop_fraction (0.3) x the group's median walking speed, so the stop
                     speed scales with how fast the species walks (0.3 x 0.27 = 0.08 for H. exemplaris,
                     0.3 x 0.09 = 0.03 for Pseudechiniscus). Before Dec 2026 it was a fixed 0.1,
                     which is about the walking speed of slow species: most of their walking
                     counted as stopped, and the cruise speed ended up above their walking speed.
        a number   = a fixed stop speed

    1. analyze every clip (to smooth the path); each individual's walking speed = median speed over
       1 s windows in which it moves at least 0.02 body lengths / sec (clips of the same animal pooled)
    2. active individuals = moved at least min_bodylengths (1 body length) in total, along the
       smoothed path, over their clips (so very slow animals still count)
    3. stop speed = stop_fraction x the median walking speed of the active individuals
    4. analyze every clip the standard way with that stop speed; for each active individual, the
       average speed over the frames when it is not stopped
    5. group average = mean of those averages; cruise speed = fraction (80%) of the group average
    6. save both in cruise_speed.txt (later analyzeTrack runs in this folder use them), with
       a table of individuals in group_cruise_speed.xlsx, then analyze every clip again with them

    Returns the cruise speed (body lengths / sec), or None if no individual is active.
    '''
    relative = isinstance(bl_speed_threshold, str)
    first_stop = DEFAULT_STOP_SPEED if relative else bl_speed_threshold
    print('\n**** Group cruising: analyzing ' + str(len(movie_files)) + ' clips the standard way first ****')
    for movie_file in movie_files:
        main(movie_file, bl_speed_threshold=first_stop, cruise_speed=None)

    individuals = {}
    for movie_file in movie_files:
        ind = individuals.setdefault(individualID(movie_file), {'clips': [], 'walking': [], 'bodylengths': 0})
        ind['clips'].append(movie_file)
        ind['walking'].extend(walkingSpeeds(movie_file))
        ind['bodylengths'] += movingSpeeds(movie_file)[2]
    for ind in individuals.values():
        ind['walking speed'] = float(np.median(ind['walking'])) if len(ind['walking']) else np.nan
        ind['active'] = ind['bodylengths'] >= min_bodylengths and np.isfinite(ind['walking speed'])
    active_walking = [ind['walking speed'] for ind in individuals.values() if ind['active']]
    if len(active_walking) == 0:
        print('\n==> No active individuals (moved at least ' + str(min_bodylengths) +
              ' body length): cannot set a group cruise speed')
        return None
    group_walking = float(np.median(active_walking))
    if relative:
        stop_speed = round(stop_fraction * group_walking, 4)
        print('\nGroup walking speed (median of ' + str(len(active_walking)) + ' active individuals) = ' +
              str(round(group_walking, 4)) + ' body lengths/sec')
        print('Stop speed = ' + str(stop_fraction) + ' x that = ' + str(stop_speed) + ' body lengths/sec')
        print('\n**** Analyzing every clip again with that stop speed ****')
        for movie_file in movie_files:
            main(movie_file, bl_speed_threshold=stop_speed, cruise_speed=None)
    else:
        stop_speed = bl_speed_threshold

    rows = []
    for name, ind in sorted(individuals.items()):
        speeds, frames = [], 0
        for movie_file in ind['clips']:
            moving, num_frames, _ = movingSpeeds(movie_file)
            speeds.extend(moving)
            frames += num_frames
        average = np.mean(speeds) if len(speeds) > 0 else 0
        rows.append({'individual': name, 'clips': len(ind['clips']), 'frames': frames,
                     '% of frames moving': round(100 * len(speeds) / max(frames, 1), 1),
                     'distance moved (bodylengths)': round(ind['bodylengths'], 2),
                     'walking speed (bodylengths/sec)': round(ind['walking speed'], 4) if np.isfinite(ind['walking speed']) else np.nan,
                     'average speed while moving (bodylengths/sec)': round(average, 4),
                     'active': ind['active'] and len(speeds) > 0,
                     'clip names': ', '.join(os.path.basename(c) for c in ind['clips'])})
    table = pd.DataFrame(rows)
    active = table[table['active']]
    if len(active) == 0:
        print('\n==> No active individuals moving above the stop speed: cannot set a group cruise speed')
        return None
    group_average = active['average speed while moving (bodylengths/sec)'].mean()
    cruise_speed = round(fraction * group_average, 4)

    print('\n**** Group cruising ****')
    print(table[['individual', 'clips', 'distance moved (bodylengths)', 'walking speed (bodylengths/sec)',
                 '% of frames moving', 'average speed while moving (bodylengths/sec)', 'active']].to_string(index=False))
    print('\n' + str(len(active)) + ' of ' + str(len(table)) + ' individuals active; average speed while moving ' +
          str(round(group_average, 4)) + ' body lengths/sec')
    print('Stop speed = ' + str(stop_speed) + ' body lengths/sec' +
          (' (' + str(stop_fraction) + ' x the group walking speed)' if relative else ' (fixed)'))
    print('Cruise speed = ' + str(int(100 * fraction)) + '% of the average speed while moving = ' +
          str(cruise_speed) + ' body lengths/sec')

    if save:
        folder = os.path.dirname(movie_files[0]) or '.'
        with open(os.path.join(folder, CRUISE_SPEED_FILE), 'w') as f:
            f.write('# group stop and cruise speeds (body lengths / sec), made by analyzeTrack.groupCruiseSpeed, ' +
                    time.strftime('%Y-%m-%d') + '\n')
            if relative:
                f.write('# stop speed = ' + str(stop_fraction) + ' x the median walking speed (' + str(round(group_walking, 4)) +
                        ') of ' + str(len(active_walking)) + ' active individuals (moved at least ' + str(min_bodylengths) +
                        ' body length)\n')
            else:
                f.write('# stop speed: fixed\n')
            f.write('# cruise speed = ' + str(int(100 * fraction)) + '% of the average speed while moving (not stopped) of ' +
                    str(len(active)) + ' active individuals\n')
            f.write('# delete this file to go back to the standard definitions (stop speed ' + str(DEFAULT_STOP_SPEED) +
                    ', no cruise speed)\n')
            # cruise speed first: code from before Dec 2026 reads the first value as the cruise speed
            f.write('cruise speed = ' + str(cruise_speed) + '\n')
            f.write('stop speed = ' + str(stop_speed) + '\n')
        summary = pd.DataFrame({'parameter': ['individuals', 'active individuals', 'active = moved at least (bodylengths)',
                                              'group walking speed (bodylengths/sec)', 'stop speed definition',
                                              'stop speed (bodylengths/sec)',
                                              'group average speed while moving (bodylengths/sec)', 'fraction of group average',
                                              'cruise speed (bodylengths/sec)', 'minimum cruise bout (sec)', 'date'],
                                'value': [len(table), len(active), min_bodylengths, round(group_walking, 4),
                                          (str(stop_fraction) + ' x group walking speed') if relative else 'fixed',
                                          stop_speed, round(group_average, 4), fraction,
                                          cruise_speed, CRUISE_BOUT_SECONDS, time.strftime('%Y-%m-%d')]})
        with gaitFunctions.excelWriter(os.path.join(folder, 'group_cruise_speed.xlsx')) as writer:
            summary.to_excel(writer, index=False, sheet_name='summary')
            table.to_excel(writer, index=False, sheet_name='individuals')
        print('... saved ' + CRUISE_SPEED_FILE + ' and group_cruise_speed.xlsx')

    print('\n**** Analyzing every clip again with the group stop and cruise speeds ****')
    for movie_file in movie_files:
        main(movie_file, bl_speed_threshold=stop_speed, cruise_speed=cruise_speed)
    return cruise_speed

def getExplore(explore_increment, frametimes, smoothedx, smoothedy, cumulative_distance):

    # initialize empty variables
    explore_vec = np.full(len(smoothedx),np.nan)
    explore_list = []

    # define boundaries of increments
    expore_time_stops = np.arange(explore_increment, frametimes[-1], explore_increment)
    start_ind = 0
    dist_at_beginning = 0
    
    for t in expore_time_stops:

        # where does this interval stop?
        stop_ind = np.where(frametimes>=t)[0][0]
        # print(frametimes[t_ind]) # testing OK
        # print(frametimes[start_ind:stop_ind]) # testing OK

        # get linear distance from beginning point to ending point
        start_x = smoothedx[start_ind]
        start_y = smoothedy[start_ind]
        stop_x = smoothedx[stop_ind]
        stop_y = smoothedy[stop_ind]
        # print((start_x,start_y),(stop_x,stop_y)) # testing OK
        linear_distance = math.dist((start_x,start_y),(stop_x,stop_y))

        # get path distance traveled
        path_distance = cumulative_distance[stop_ind] - dist_at_beginning

        # deal with divide by zero
        if linear_distance == 0: 
            linear_distance += 0.01
            path_distance += 0.01 

        # calculate explore index value
        explore_ind_value = (path_distance/linear_distance) - 1
        # print(linear_distance, path_distance, explore_ind_value) # testing OK
        # do we want to cap this at a particular ceiling?
        explore_vec[stop_ind] = float(explore_ind_value)
        explore_list.append(explore_ind_value)

        # set floors for next iteration
        dist_at_beginning = cumulative_distance[stop_ind]
        start_ind = stop_ind + 1
        
    return explore_vec, explore_list
    
def getStops(times, xcoords, ycoords, time_increment, distance_threshold):

    '''
    From vectors of times and coordinates ...
    group into bins based on a time increment

    estimate when tardigrade stops (where distance traveled in time window is < threshold)

    Parameters
    ----------
    times : numpy array
        times of each video frame
    xcoords : numpy array
        x coordinate at each frame (usually smoothed)
    ycoords : numpy array 
        y coordinate at each frame (usually smoothed)
    body_length : float
        length of body in mm
    time_increment : float
        increment duration (in seconds) ... window duration to call stops
    distance_threshold : float
        threshold body length moved in the time increment, measured in pixels
        if distance moved in time_increment is less than distance_threshold
        then it is a STOP

    Returns
    -------
    stops = binary vector (1 = stopped, 0 = moving)


    find STOPs
    look at AVERAGE SPEED of each bin (based on time increment)
    if below a threshold for speed? = a STOP
    in STOPS array , set all frames of this bin to 1
    ''' 
    
    time_of_last_batch = times[-1] - time_increment
    start_of_last_batch = np.where(times >= time_of_last_batch)[0][0]

    stops = np.zeros(len(times))
    for i, time in enumerate(times[:start_of_last_batch]):
        
        next_time = time + time_increment
        start_bin = np.where(times >= time)[0][0]
        end_bin = np.where(times >= next_time)[0][0]
        start_coord = np.array([xcoords[start_bin], ycoords[start_bin] ] )
        end_coord = np.array([xcoords[end_bin], ycoords[end_bin]])
        distance_traveled_in_bin = np.linalg.norm(start_coord - end_coord)
    
        if distance_traveled_in_bin <= distance_threshold:  
            status = 'stop'
            stops[start_bin:end_bin] = 1
        else:
            status = 'GO'
        # print(status, times[i], distance_traveled_in_bin, distance_threshold ) # quality control
    
    return stops
    
def getTurns(times, stops, bearings, increment, turn_threshold):
    
    '''
    make bearing constant for a bit at the beginning by
    setting bearings at beginning to average of first values?
    '''
    
    set_first_constant = True
    filtered_bearings = np.copy(bearings)
    
    if set_first_constant:
        num_frames_to_average = 30
        turn_buffer_frames = 10 
        if len(bearings) > num_frames_to_average:
            first_bearings = np.array(bearings[:num_frames_to_average])
            # the first_bearings cross 0, then the average will be inflated
            search_buffer = 45
            if len(np.where(first_bearings>=360-search_buffer)[0] ) > 1: # close to NORTH on left
                if len(np.where(first_bearings<=search_buffer)[0] ) > 1: # close to NORTH on right
                    # add 360 to the ones close to NORTH on the right
                    add_360 = np.zeros(len(first_bearings))
                    add_360[np.where(first_bearings<=search_buffer)[0]] = 360
                    first_bearings = first_bearings + add_360   
            first_avg_bearing = np.mean(first_bearings)
            if first_avg_bearing > 360:
                first_avg_bearing = first_avg_bearing - 360
            new_avg_bearings = np.array([first_avg_bearing] * len(first_bearings))
            after_bearing = bearings[num_frames_to_average]
            bearing_change = gaitFunctions.changeInBearing(first_avg_bearing, after_bearing)
            after_bearing = first_avg_bearing + bearing_change
            new_avg_bearings = gaitFunctions.fillLastBit(new_avg_bearings, first_avg_bearing, after_bearing, turn_buffer_frames)
            filtered_bearings[:num_frames_to_average] = new_avg_bearings
    
    ''' 
    deal with BEARINGs during each STOP ... 
    want to have bearings during a stop be mostly ZERO
    but also want to be pointing in the right direction after the stop
    '''
    
    num_frames_to_average = 5 # when looking for bearing before and after a stop
    turn_buffer_frames = 10  # for gradually turning from old bearing (before stop) to new bearing (after stop)
    
    # if zero runs (i.e. GO's) in stop_ranges are less
    # than a certain duration ... then do not call it a GO
    minimum_go = 2 * num_frames_to_average
    go_ranges = gaitFunctions.zeroRuns(stops)
    for go_range in go_ranges:
        duration = go_range[1]-go_range[0]
        if duration <= minimum_go:
            stops[go_range[0]:go_range[1]] = 1
    
    stop_ranges = gaitFunctions.oneRuns(stops)
    search_buffer = 45 # degrees to see if we crossed the NORTH line

    for stop_range in stop_ranges:
        
        # get bearing at BEGINNING of this stop
        # average of a few frames before the stop

        if stop_range[0] > num_frames_to_average:
            bearings_before_stop = bearings[stop_range[0] - num_frames_to_average : stop_range[0] ]         
            # if we crossed NORTH (e.g. from 350 to 10) we need to be careful about taking the average
            # print(stop_range[0], bearings_before_stop) # testing OK
            if len(np.where(bearings_before_stop>=360-search_buffer)[0] ) > 1: # close to NORTH on left
                if len(np.where(bearings_before_stop<=search_buffer)[0] ) > 1: # close to NORTH on right
                    # add 360 to the ones close to NORTH on the right
                    # print('We Crossed NORTH!!!!!') # testing
                    add_360 = np.zeros(len(bearings_before_stop))
                    add_360[np.where(bearings_before_stop<=search_buffer)[0]] = 360
                    bearings_before_stop = bearings_before_stop + add_360 
              
            prior_bearing = np.mean(bearings_before_stop)
        elif stop_range[0] > int(num_frames_to_average/2):
            num_frames_to_average = int(num_frames_to_average/2)
            prior_bearing = np.mean(bearings[stop_range[0] - num_frames_to_average : stop_range[0] ])
        else:
            prior_bearing = bearings[stop_range[0]]                                                     
        
        # set bearings during the stop to the prior bearing
        filtered_bearings[stop_range[0]:stop_range[1]] = prior_bearing
        
        # get bearing at END of this stop
        # average of a few frames after the stop
        if stop_range[1] + num_frames_to_average <= len(bearings):
            # print('got to here', stop_range[0], stop_range[1])
            bearings_after_stop = bearings[stop_range[1]:stop_range[1] + num_frames_to_average]
            # print(bearings_after_stop)
            # if we crossed NORTH (e.g. from 350 to 10) we need to be careful about taking the average
            if len(np.where(bearings_after_stop>=360-search_buffer)[0] ) > 1: # close to NORTH on left
                if len(np.where(bearings_after_stop<=search_buffer)[0] ) > 1: # close to NORTH on right
                    # add 360 to the ones close to NORTH on the right
                    # print('We Crossed NORTH!!!!!') # testing
                    add_360 = np.zeros(len(bearings_after_stop))
                    add_360[np.where(bearings_after_stop<=search_buffer)[0]] = 360
                    bearings_after_stop = bearings_after_stop + add_360 
            
            # print(stop_range[1], bearings_after_stop)
            after_bearing = np.mean(bearings_after_stop)

        elif stop_range[1] + int(num_frames_to_average/2) <= len(bearings): 
            num_frames_to_average = int(num_frames_to_average/2)
            after_bearing = np.mean(bearings[stop_range[1]:stop_range[1] + num_frames_to_average])
        elif stop_range[1] == len(bearings):
            after_bearing = bearings[-1]
        else:
            after_bearing = bearings[stop_range[1]]
        
        # need to find direction of rotation from prior bearing to after bearing
        # for example ... if old bearing is 90 and new bearing is 350
        # want to go LEFT (e.g. to -10) = differnce of 100 degrees
        # and not RIGHT = difference of 260 degrees
        if np.abs(after_bearing - prior_bearing) > 180:
            if prior_bearing < 180:
                after_bearing = after_bearing - 360
            else:
                after_bearing = after_bearing + 360

        # print(stop_range[1], prior_bearing, after_bearing)
        # set bearing changes towards end of the stop to equal steps between before and after
        old_bearings = np.copy(filtered_bearings)[stop_range[1]-turn_buffer_frames:stop_range[1]]
        new_bearings = gaitFunctions.fillLastBit(old_bearings,prior_bearing,after_bearing,turn_buffer_frames)
        # print(new_bearings)
        
        # some of these are negative ... that's not good!
        new_bearings = [x +360 if x<0 else x for x in new_bearings]
        new_bearings = [x -360 if x>360 else x for x in new_bearings]
        filtered_bearings[stop_range[1]-turn_buffer_frames:stop_range[1]] = new_bearings
        
    ''' 
    find bearing_changes from (new) bearings
    '''
    bearing_changes = np.zeros(len(filtered_bearings))
    for i, time in enumerate(times[:-1]):
        if i == 0:
            bearing_changes[i] = 0
        else:
            delta_bearing = gaitFunctions.changeInBearing(filtered_bearings[i], filtered_bearings[i-1])
            bearing_changes[i] = delta_bearing  
    
    ''' now find TURNS from the bearing changes 
    look at total change in bearing from this bin
    if ABOVE a threshold (eg 28 degrees)? = a TURN
    in the TURNS array , set all frames of this bin to 1
    '''
    
    # empty array for turns
    turns = np.zeros(len(bearings))
    
    time_of_last_batch = times[-1] - increment
    start_of_last_batch = np.where(times >= time_of_last_batch)[0][0]
    
    for i, time in enumerate(times[:start_of_last_batch]):                 

        next_time = time + increment
        start_bin = np.where(times >= time)[0][0]
        end_bin = np.where(times >= next_time)[0][0]
        
        if np.sum(np.abs(bearing_changes[start_bin:end_bin])) >= turn_threshold:
            turns[start_bin:end_bin] = 1
  
    return filtered_bearings, bearing_changes, turns 

def distanceSpeedBearings(times, xcoords, ycoords):
    '''
    for all video frames: 
    make vectors of speed, distance, cumulative distance, bearing

    Parameters
    ----------
    times : numpy array
        times of each video frame
    xcoords : numpy array
        x coordinates (usually smoothed)
    ycoords : numpy array
        y coordinates (usually smoothed)

    Returns
    -------

    vectors of same length as times:
    distance = distance traveled per video frame (in PIXELS)
    speed = speed of travel during video frame (in PIXELS / second)
    cumulative_distance = distance traveled from beginning through video frame (in PIXELS)
    bearings = bearing during video frame

    '''

    # get vector of distances traveled in every frame
    # could probably do list comprehension
    distance = np.zeros(len(times))
    speed = np.zeros(len(times))
    cumulative_distance = np.zeros(len(times))
    bearings = np.zeros(len(times))
    
    for i, time in enumerate(times[:-1]):
        current_x = xcoords[i]
        current_y = -ycoords[i] # we do -y because y=0 is the top of the image
        next_x = xcoords[i+1]
        next_y = -ycoords[i+1] # we do -y because y=0 is the top of the image
        
        start_coord = np.array([current_x, current_y])
        end_coord = np.array([next_x, next_y])
        
        time_interval = times[i+1] - times[i]
        
        distance_in_frame = np.linalg.norm(start_coord - end_coord)
        
        distance[i] = distance_in_frame
        speed[i] = distance_in_frame / time_interval
        
        bearings[i] = getBearing(start_coord, end_coord)
        
        if i == 0:
            cumulative_distance[i] = distance_in_frame
        else:
            cumulative_distance[i] = cumulative_distance[i-1] +  distance_in_frame
    
    # set last bearing to 2nd to last position
    bearings[-1] = bearings[-2]

    return distance, speed, cumulative_distance, bearings

def getScale(path_stats, movie_file):
    ''' (pixels per unit, unit, objective); the objective is '' if it was not recorded (see objectives.py) '''
    import objectives

    # was the objective of this animal recorded in this folder?
    scale, objective = objectives.scaleOf(movie_file)
    if scale is not None:
        unit = '1 mm'

    # does path_stats have the scale already?
    elif 'scale' in path_stats.keys():
        scale = float(path_stats['scale'])
        objective = path_stats.get('objective', '')
        if 'unit' in path_stats.keys():
            unit = path_stats['unit']
        else:
            unit = '1 mm'
    
    # is there a file that contains measurement from  micrometer image?
    elif len(glob.glob('*scale.txt')) > 0:
        scaleFile = glob.glob('*scale.txt')[0]
        with open(scaleFile,'r') as f:
            stuff = f.readlines()
            for thing in stuff:
                if '=' in thing:
                    scale = float(thing.split('=')[1])
                    unit = thing.split('=')[0]
                else:
                    scale = float(thing)
                    unit = '1 mm'
                    
    # is there a micrometer image?
    elif len(glob.glob('*micrometer*png')) > 0:

        print('... measure 1mm on the micrometer (see image) ... ')
        micrometerFile = glob.glob('*micrometer*png')[0]
        import measureImage
        scale = float(measureImage.main(micrometerFile, True))
        unit = '1 mm'

    # no micrometer ... measure something on first frame or just ignore scale
    else:
        print(' ... no micrometer image and no scale file ... ')
        print('\nOptions: ')
        print('   1. enter a known scale (e.g. 1000 pix per mm)')
        print('   2. measure a distance on the first frame')
        print('   3. just set scale to 1 (i.e. ignore scale)')
        print()
        selection = input('Which option? ')
        
        try:
            val = int(selection)
        except:
            sys.exit('Please choose a valid selection!')
        
        if val == 1:
            pixperunit = input('\nEnter number of pixels for a measured distance: ')
            
            try:
                scale = float(pixperunit)
            except:
                sys.exit('Please enter a number!')
            unit = input('\nEnter unit of measurement (e.g. inch or cm or mm): ')

        elif val == 2:
            firstframe = gaitFunctions.getFirstFrame(movie_file)
            imfile = movie_file.split('.')[0] + '_first.png'
            
            import cv2
            import os
            import measureImage
            
            cv2.imwrite(imfile, firstframe, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            pixel_distance = measureImage.main(imfile, False)
            os.remove(imfile)
            
            distance_measured = input('\nEnter numerical value of real distance (e.g. 95): ')
            
            try:
                measurement = float(distance_measured)
            except:
                sys.exit('Please enter a number!')
                
            unit = input('\nEnter unit of measurement (e.g. inch or cm or mm): ')
            
            scale = pixel_distance / measurement
            
        else:
            scale = 1
            unit = 'no units'

    objective = objective if isinstance(objective, str) else ''   # an empty cell is read as nan
    print('Scale is ' + str(np.round(scale,2)) + ' pixels per ' + unit + (' (' + objective + ')' if objective else ''))
    return scale, unit, objective

def getBearing(p1, p2):
    '''
    Given two coordinates, calculate the bearing of the direction of a line
    connecting the first point with the second. Bearing is 0 (North) - 360

    Parameters
    ----------
    p1 : tuple
        x and y coordinate of point 1
    p2 : tuple
        x and y coordinate of point 1.

    Returns
    -------
    bearing : floating point decimal
        Bearing between x and y. 0 = North/Up, 90 = East/Right, 180 = South/Down, 270 = West/Left

    '''
    deltaX = p2[0]-p1[0]
    deltaY = p2[1]-p1[1]
    degrees = np.arctan2(deltaX,deltaY) / np.pi * 180
    if degrees < 0:
        degrees = 360 + degrees
    return np.around(degrees, decimals = 2)

def binList(my_list, bin_size):
    '''
    Break up a list into a list of lists, where each list has length of bin_size

    Parameters
    ----------
    my_list : a list
        list of anything.
    bin_size : integer
        number of items in each bin.

    Returns
    -------
    binned_list : list (of lists)
        a list of lists, where each list has length of bin_size.

    '''
    binned_list = [my_list[x:x+bin_size] for x in range(0, len(my_list), bin_size)]
    return binned_list

def cumulativeDistance(x,y):
    '''
    Given a list of x and y points, calculate the cumulative distance of a path
    connecting the first x,y with the last x,y

    Parameters
    ----------
    x : list
        list of x coordinates.
    y : list
        list of y coordinates..

    Returns
    -------
    cumulative_distance : floating point decimal
        the distance of the path connecting the first point with the last point.

    '''
    # adapted from https://stackoverflow.com/questions/65134556/compute-cumulative-euclidean-distances-between-subsequent-pairwise-coordinates
    XY = np.array((x, y)).T
    cumulative_distance = np.linalg.norm(XY - np.roll(XY, -1, axis=0), axis=1)[:-1].sum()
    return np.around(cumulative_distance, decimals = 2)

if __name__== "__main__":

    # usage: python analyzeTrack.py clip.mp4 [all]   (all = whole clip counts as cruising)
    #        python analyzeTrack.py group            (group cruise speed for all tracked clips here)
    if len(sys.argv) > 1 and sys.argv[1] == 'group':
        clips = trackedClips('.')
        if len(clips) == 0:
            sys.exit('No tracked clips here: run autoTracker.py first')
        groupCruiseSpeed(clips)
        sys.exit()

    all_cruise = False
    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])

    if len(sys.argv) > 2:
        if sys.argv[2] in ['True','true','all']:
            all_cruise = True
        else:
            all_cruise = False

    main(movie_file, all_cruise=all_cruise)
