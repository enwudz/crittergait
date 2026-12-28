#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 12 11:01:45 2023, rewritten Nov 2026

@author: iwoods

Combine the data from every clip in this folder into one excel file,
<folder name>_combined.xlsx, with these sheets:

    path_summaries   one row per individual: size, speed, cruising, turning, stops ...
                     (from autoTracker / analyzeTrack)
    step_timing      one row per step, from every clip (from frameStepper / analyzeSteps)
    step_summaries   one row per individual: average step parameters while cruising
    gait_summaries   one row per individual: % of time in each gait style,
                     and coordination strength and consistency, while cruising
    gait_speeds      one row per frame with gait data, from every clip
                     ('cruising' = the frame is inside a cruise bout)
    coordination     one row per individual: coordination of the legs (see below)
    leg_measures     one row per clip: rear leg measures (legMeasure.py), with flags
    leg_summaries    one row per individual: the mean of its clips' leg measures, with flags
                     (a clip far from the animal's other clips, or an animal far from the
                     others, scaled to body length; see legMeasure.combineMeasures)
    leg4_length      one row per clip: length of the rear legs at full stretch, without claws
                     (leg4Length.py. By hand: beyond crease, the one to compare taxa with.
                     Automatic: beyond trunk and beyond gap). With the body length used for the hand
                     lengths, and where it comes from (body length from: hand or tracked)
    leg4_engagement  one row per tracked bout: are the rear legs used for walking, or do they float or drag
                     (leg4Engagement.py)? Bouts where they are not used are left out of everything
                     about the timing of the special legs (step_summaries, gait_summaries, coordination).
                     Their rows in step_timing and gait_speeds say so in the column leg4_engaged
    leg4_summaries   one row per individual: the mean of its clips for each leg, then of the two legs

It also saves one picture of each individual that has none yet, in critter_portraits/
(critterPortraits.py): the animal stretched out, in focus, straight, on a clean background,
turned head-up and cropped to the same size for every animal.

An individual can have several clips. Its clips are pooled: totals are summed
over clips (distance, duration, stops ...), averages are taken over all its
clips' values (body size, step parameters ...).

The coordination sheet (using coordination.py). For each clip:
  - coordinated legs: for each step, the phase offsets of the next swing of the anterior
    ipsilateral leg and of the contralateral leg, plus duty factor and speed.
    Only steps taken while cruising are used, compared only with swings of the other legs
    that are also in cruising steps.
    Per clip: the 3D coordination index (1 - mean distance to the densest
    (contralateral offset, ipsilateral offset, duty factor) point), and the 2D index
    (the same, from the two offsets only)
  - special legs (e.g. tardigrade 4th legs): contralateral offset and duty factor of each step,
    and for each swing, the proportion of it when the 'coordinated' leg is also swinging

Then for each individual, its clips are pooled and analyzed together (densest point,
% of steps close to it, closest ICP grid point ...), and the per-clip indices are averaged.

usage:
    python combineClips.py                                       combine the clips in this folder
    python combineClips.py coordination                          choose a combined file, and redo only its coordination sheet
    python combineClips.py coordination folder_combined.xlsx     the same, for this file
"""

import glob
import os
import re
import sys
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import clipSummary
import coordination
import gaitFunctions
import leg4Engagement

STEP_PARAMETERS = [('Stance duration', 'stance'), ('Swing duration', 'swing'),
                   ('Gait cycle', 'gait'), ('Duty factor', 'duty')]

GAIT_STYLES = {  # column in gait_summaries: (column in gait_styles, gait style)
    '% stand (coordinated legs)': ('coordinated_icps', 'full support'),
    '% pentapod (coordinated legs)': ('coordinated_icps', 'pentapod'),
    '% tetrapod canonical (coordinated legs)': ('coordinated_icps', 'tetrapod canonical'),
    '% tetrapod gallop (coordinated legs)': ('coordinated_icps', 'tetrapod gallop'),
    '% tripod (coordinated legs)': ('coordinated_icps', 'tripod'),
    '% unclassified (coordinated legs)': ('coordinated_icps', 'unclassified'),
    '% stand (special legs)': ('special_icps', 'full support'),
    '% hop (special legs)': ('special_icps', 'hop'),
    '% step (special legs)': ('special_icps', 'step')}

COORDINATION = [('tetrapod', 'Tetrapod'), ('tripod', 'Tripod')]
HEXAPODS = ['insect', 'tardigrade', 'wasp', 'ant', 'hexapod']
MOVER_BODYLENGTHS = 2  # 'movers' traveled at least this many body lengths (for the printed report)

#### pooling values for each individual ######################################

class Pool:
    ''' values collected from each clip, pooled by individual: pool.add(id, key, values) '''

    def __init__(self):
        self.data = defaultdict(lambda: defaultdict(list))

    def add(self, uid, key, values):
        self.data[uid][key].append(np.atleast_1d(np.asarray(values, dtype=float)).ravel())

    def values(self, uid, key):
        arrays = self.data[uid].get(key, [])
        return np.concatenate(arrays) if arrays else np.array([])

    def ids(self, key):
        ''' individuals that have values for this key '''
        return sorted(uid for uid in self.data if key in self.data[uid])

    def sum(self, uid, key):
        return np.nansum(self.values(uid, key))

    def mean(self, uid, key):
        return quietMean(self.values(uid, key))

def quietMean(values, nan=False):
    ''' mean (or nanmean), and nan instead of a warning when there are no values '''
    values = np.asarray(values, dtype=float)
    if nan:
        values = values[~np.isnan(values)]
    return np.mean(values) if values.size else np.nan

def ratio(a, b):
    ''' a / b, or nan when b is 0 '''
    return a / b if b else np.nan

#### reading one clip ########################################################

def findClips():
    ''' (movie file, excel file) for each movie here that has an excel file '''
    movies = sorted(set(glob.glob('*.mov') + glob.glob('*.mp4') + glob.glob('*.MOV') + glob.glob('*.MP4')))
    clips, missing = [], []
    for movie in movies:
        excel = os.path.splitext(movie)[0] + '.xlsx'
        (clips if os.path.exists(excel) else missing).append((movie, excel))
    if missing:
        print('These movies have no excel file (left out):\n  ' + '\n  '.join(m for m, e in missing))
    return clips

def withoutSkipped(df, skipped, time_column):
    ''' rows of a clip's step_timing or gait_styles that are not inside a skipped bout '''
    if df is None or time_column not in df.columns:
        return df
    times = pd.to_numeric(df[time_column], errors='coerce').values
    inside = np.zeros(len(df), dtype=bool)
    for sheet, (start, end) in skipped.items():
        if not (np.isfinite(start) and np.isfinite(end)):  # no times in the plan: use the sheet name
            match = re.search(r'steptracking_(\d+)-(\d+)', sheet)
            if not match:
                continue
            start, end = int(match.group(1)), int(match.group(2)) + 1
        inside |= (times >= start) & (times <= end)
    return df[~inside] if inside.any() else df

def text(info, key):
    ''' a value from the identity sheet as text ('' if missing) '''
    value = info.get(key, '')
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    return str(value)

def clipIdentity(movie, excel):
    ''' identity of the clip, and the id of the individual (several clips can have the same id) '''
    info = gaitFunctions.loadIdentityInfo(movie, excel) or {}
    stem = os.path.splitext(movie)[0]
    identity = {'clip': stem, 'treatment': text(info, 'treatment'), 'individual': text(info, 'individualID'),
                'date': text(info, 'date') + text(info, 'month'), 'species': text(info, 'species')}
    file_stem = text(info, 'file_stem') or stem
    if file_stem.startswith('202'):  # e.g. 20260607-s08-t09_036-060 -> 20260607-s08-t09
        identity['uniq_id'] = file_stem.split('_')[0]
    else:
        identity['uniq_id'] = '_'.join([text(info, 'initials'), identity['date'],
                                        identity['species'] + identity['individual'], identity['treatment']])
    return identity

def idParts(uid):
    ''' (treatment, individual, date) from an individual's id, as in the summary sheets '''
    if uid.startswith('202'):
        parts, order = uid.split('-'), (1, 2, 0)   # date-sample-individual
    else:
        parts, order = uid.split('_'), (3, 2, 1)   # initials_date_species+individual_treatment
    return tuple(parts[i] if i < len(parts) else '' for i in order)

def addPath(pool, uid, movie, excel):
    ''' path measurements for one clip (False if the clip has no path_stats yet) '''
    stats = gaitFunctions.loadPathStats(movie)
    if not stats:
        print(' ... no path_stats in ' + excel + ' (run analyzeTrack.py): left out of path_summaries')
        return False
    number = lambda key: pd.to_numeric(stats.get(key, np.nan), errors='coerce')

    # body length and width: manual measurement if there is one
    length = number('manual length (pixels)')
    if not length > 0:
        length = number('body length (pixels)')
    elif abs(np.log2(length / number('body length (pixels)'))) > 0.2:
        print(' ---> ' + os.path.splitext(movie)[0] + ': manual and automatic body lengths differ a lot')
    width = number('manual width (pixels)')
    if not width > 0:
        width = number('body width (pixels)')
    if not length > 0 or not width > 0:
        print('**** no body length or width for ' + os.path.splitext(movie)[0])

    for key, value in [('scale', number('scale')), ('length pixels', length), ('width pixels', width),
                       ('area', number('body area (scaled)')), ('length', number('body length (scaled)')),
                       ('width', number('body width (scaled)')), ('duration', number('clip duration')),
                       ('distance', number('total distance')), ('cruise duration', number('total duration cruising')),
                       ('cruise distance', number('total distance cruising')), ('stops', number('# stops')),
                       ('turns', number('# turns')), ('bearings', number('cumulative bearings')),
                       ('cruise bearings', number('bearings during cruising'))]:
        pool.add(uid, key, value)
    pool.add(uid, 'explore', [float(x) for x in str(stats.get('explore values', 'nan')).split(',') if x.strip()])

    # frames in cruise bouts (at least 3 s with no stop, no turn, not too slow: see analyzeTrack)
    path, _ = gaitFunctions.loadTrackedPath(movie)
    if path is not None and pd.notna(number('# cruising frames')):
        pool.add(uid, 'cruising frames', number('# cruising frames'))
        pool.add(uid, 'frames', len(path))
    return True

def addSteps(pool, uid, steps, coordinated_legs, special_legs):
    ''' step parameters while cruising, metachronal lag ... for one clip '''
    cruising = steps[steps['cruising_during_step'] == True]
    for group, legs in [('coordinated', coordinated_legs), ('special', special_legs)]:
        legsteps = cruising[cruising['legID'].isin(legs)]
        if group == 'special':
            legsteps = legsteps[legsteps['leg4_engaged']]
        for name, column in STEP_PARAMETERS + [('pixels per step', 'distance_during_step')]:
            pool.add(uid, column + ' ' + group, legsteps[column].values)

    left, right, mean_gait_cycle = gaitFunctions.getMetachronalLag(steps, coordinated_legs)
    lag = np.concatenate([left, right])
    pool.add(uid, 'metachronal lag', lag)
    pool.add(uid, 'metachronal lag normalized', lag / mean_gait_cycle)
    lr_ratio = np.abs(np.log2(np.mean(left) / np.mean(right))) if len(left) and len(right) else np.nan
    pool.add(uid, 'metachronal lag ratio', lr_ratio)
    for key, column in [('mcl ratio per step', 'mcl_LR_ratio'), ('L3 bearing change', 'L3_bearing_change')]:
        if column in steps.columns:
            pool.add(uid, key, gaitFunctions.omitNan(cruising[column].values))

def cruisingGaitFrames(gaits, movie, excel):
    '''
    True for each row of a clip's gait_styles that is inside a cruise bout (the same rule as
    cruising_during_step in analyzeSteps). Clips without cruise bout timing (older analyzeTrack):
    True for frames with no stop and no turn, which is what analyzeSteps does for those clips.
    '''
    times = gaits['frametimes'].values.astype(float)
    path_stats = gaitFunctions.readSheet(excel, 'path_stats')
    inside = gaitFunctions.cruiseFrames(times, path_stats) if path_stats is not None else None
    if inside is not None:
        return inside
    path, _ = gaitFunctions.loadTrackedPath(movie)
    if path is None or not {'times', 'stops', 'turns'}.issubset(path.columns):
        print(' ... cannot tell which frames are cruising (run analyzeTrack.py): gait styles of this clip left out')
        return np.zeros(len(gaits), dtype=bool)
    print(' ... no cruise bout timing (older analyzeTrack): using frames with no stop and no turn')
    moving = (path['stops'].values == 0) & (path['turns'].values == 0)
    nearest = np.abs(path['times'].values.astype(float)[None, :] - times[:, None]).argmin(axis=1)
    return moving[nearest]

def addGaits(pool, uid, gaits):
    '''
    frames in each gait style, and coordination strength, for one clip: only frames while cruising
    (the strength of a bout of tetrapod or tripod is saved in its first frame, so that frame decides)
    '''
    gaits = gaits[gaits['cruising']]
    pool.add(uid, 'gait frames', len(gaits))
    pool.add(uid, 'special gait frames', np.count_nonzero(gaits['leg4_engaged']))
    for column_name, (column, style) in GAIT_STYLES.items():
        used = gaits[gaits['leg4_engaged']] if column == 'special_icps' else gaits
        pool.add(uid, column_name, np.count_nonzero(used[column].values == style) if column in gaits.columns else 0)
    for icp, name in COORDINATION:
        if icp + '_coordination' in gaits.columns:
            for key in ['coordination', 'speed']:
                values = gaits[icp + '_' + key].values.astype(float)
                pool.add(uid, icp + ' ' + key, values[~np.isnan(values)])

def labelled(df, identity):
    ''' a clip's rows, with columns saying which clip and individual they are from '''
    df = df.copy()
    for key in ['clip', 'treatment', 'individual', 'date', 'uniq_id']:
        df[key] = identity[key]
    return df

#### the summary sheets ######################################################

def idColumns(ids, with_date=True):
    columns = {'Identifier': ids,
               'treatment': [idParts(uid)[0] for uid in ids],
               'individual': [idParts(uid)[1] for uid in ids]}
    if with_date:
        columns['date'] = [idParts(uid)[2] for uid in ids]
    return columns

def pathSummaries(pool):
    ids = pool.ids('scale')
    rows = []
    for uid in ids:
        length = pool.mean(uid, 'length')
        width = pool.mean(uid, 'width')
        duration = pool.sum(uid, 'duration')
        distance = pool.sum(uid, 'distance')
        cruise_duration = pool.sum(uid, 'cruise duration')
        cruise_distance = pool.sum(uid, 'cruise distance')
        bearings = pool.sum(uid, 'bearings')
        stops, turns = pool.sum(uid, 'stops'), pool.sum(uid, 'turns')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            explore = np.nanmedian(pool.values(uid, 'explore'))
        cruising = cruise_distance > 0
        rows.append({
            'Scale (pixels in 1mm)': pool.mean(uid, 'scale'),
            '# clips': len(pool.values(uid, 'scale')),
            'Body Size (mm^2)': pool.mean(uid, 'area'),
            'Body Length (mm)': length,
            'Body Width (mm)': width,
            'Body Width/Length Ratio': ratio(width, length),
            'Duration analyzed (sec)': duration,
            'Distance traveled (mm)': distance,
            'Bodylengths traveled': ratio(distance, length),
            'Speed (mm/sec)': ratio(distance, duration),
            'Speed (body lengths / sec)': ratio(ratio(distance, length), duration),
            'Percentage of time cruising': 100 * ratio(pool.sum(uid, 'cruising frames'), pool.sum(uid, 'frames')),
            'Speed (mm/sec cruising)': ratio(cruise_distance, cruise_duration) if cruising else np.nan,
            'Speed (body lengths / sec cruising)': (ratio(ratio(cruise_distance, length), cruise_duration)
                                                    if cruising else np.nan),
            'Total bearing change (deg)': bearings,
            'Explore index': explore,
            'Bearing change (deg) / sec': ratio(bearings, duration),
            'Bearing change (deg) / sec cruising': ratio(pool.sum(uid, 'cruise bearings'), cruise_duration),
            'Number of stops': stops,
            'Stops / sec': ratio(stops, duration),
            'Number of turns': turns,
            'Turns / sec': ratio(turns, duration)})
    df = pd.concat([pd.DataFrame(idColumns(ids)), pd.DataFrame(rows)], axis=1)

    # report the average speed of the individuals that moved
    movers = df[df['Bodylengths traveled'] >= MOVER_BODYLENGTHS]
    if len(movers):
        speed = movers['Speed (body lengths / sec)'].mean()
        print('\nMovers (traveled at least ' + str(MOVER_BODYLENGTHS) + ' body lengths): ' + str(len(movers)) +
              ' of ' + str(len(df)) + ' individuals')
        print('   Mean mover speed = ' + str(np.round(speed, 4)) + ' body lengths / sec;  0.8 x that = ' +
              str(np.round(0.8 * speed, 4)) + '\n')
    return df

def stepSummaries(pool, step_timing, not_engaged):
    ''' not_engaged: {individual: % of its tracked time with leg 4 not engaged} (leg4Engagement) '''
    ids = pool.ids('stance coordinated')
    rows = []
    for uid in ids:
        row = {}
        scales = pool.values(uid, 'scale')
        body_length_pixels = np.median(pool.values(uid, 'length pixels'))
        for group in ['coordinated', 'special']:
            for name, column in STEP_PARAMETERS:
                row[name + ' (' + group + ' legs)'] = pool.mean(uid, column + ' ' + group)
            pixels = pool.mean(uid, 'distance_during_step ' + group)
            row['mm per step (' + group + ' legs)'] = quietMean(pixels / scales) if scales.size else np.nan
            row['bodylength per step (' + group + ' legs)'] = ratio(pixels, body_length_pixels)
        row['Metachronal lag (coordinated legs)'] = pool.mean(uid, 'metachronal lag')
        row['Metachronal lag (normalized, coordinated legs)'] = pool.mean(uid, 'metachronal lag normalized')
        row['Metachronal lag Abs (Left-Right Ratio)'] = quietMean(pool.values(uid, 'metachronal lag ratio'), nan=True)
        row['Metachronal lag ratios per L3 step'] = pool.mean(uid, 'mcl ratio per step')
        row['Bearing change per L3 step'] = pool.mean(uid, 'L3 bearing change')
        # average size of the left-right metachronal lag ratio, over all L3 steps
        if 'mcl_LR_ratio' in step_timing.columns:
            of_animal = (step_timing['uniq_id'] == uid) & (step_timing['cruising_during_step'] == True)
            ratios = step_timing.loc[of_animal, 'mcl_LR_ratio'].values.astype(float)
            row['Abs MCL Ratio per L3'] = quietMean(np.abs(ratios), nan=True)
        row['% of tracked time leg 4 not engaged'] = not_engaged.get(uid, np.nan)
        rows.append(row)
    return pd.concat([pd.DataFrame(idColumns(ids, with_date=False)), pd.DataFrame(rows)], axis=1)

def gaitSummaries(pool):
    ids = pool.ids('gait frames')
    rows = []
    for uid in ids:
        frames = pool.sum(uid, 'gait frames')
        row = {'Number of frames': frames}
        for column_name, (column, style) in GAIT_STYLES.items():
            row[column_name] = ratio(100 * pool.sum(uid, column_name),
                                     pool.sum(uid, 'special gait frames') if column == 'special_icps' else frames)
        rows.append(row)
    df = pd.concat([pd.DataFrame(idColumns(ids)), pd.DataFrame(rows)], axis=1)
    for icp, name in COORDINATION:  # coordination strength, if any clip has it
        if pool.ids(icp + ' coordination'):
            df[name + ' Coordination Strength'] = [pool.mean(uid, icp + ' coordination') for uid in ids]
            df[name + ' Bout Speed (bodylength / s)'] = [pool.mean(uid, icp + ' speed') for uid in ids]
    return addCLR(df)

def addCLR(gait_summaries):
    '''
    centered log-ratio (CLR) transform of the gait style percentages, for statistics
    on proportions. Needs the composition_stats package (pip install composition_stats).
    '''
    try:
        import composition_stats as cs
    except ImportError:
        print('(no CLR columns: composition_stats is not installed)')
        return gait_summaries
    groups = [(['stand', 'pentapod', 'tetrapod canonical', 'tetrapod gallop', 'tripod'], 'coordinated', 'lateral'),
              (['stand', 'step', 'hop'], 'special', 'special')]
    for styles, group, label in groups:
        data = gait_summaries[['% ' + s + ' (' + group + ' legs)' for s in styles]].values.astype(float)
        usable = np.isfinite(data).all(axis=1) & (data.sum(axis=1) > 0)
        clr = np.full(data.shape, np.nan)
        if usable.any():
            clr[usable] = cs.clr(cs.multiplicative_replacement(data[usable]))
        for i, style in enumerate(styles):
            gait_summaries['CLR ' + style + ' (' + label + ' legs)'] = clr[:, i]
    return gait_summaries

#### coordination of the legs ##############################################

# values from each clip that are pooled for each individual (saved as lists of numbers)
POOLED = ['contralateral phase offsets', 'ipsilateral phase offsets', 'duty factors', 'bodylength speeds',
          'special leg contralateral phase offsets', 'special leg duty factors',
          'L: proportions of overlap for each swing', 'R: proportions of overlap for each swing']

# results of analyzing each individual's pooled values
ANALYZED = ['num analyzed steps', 'mean duty factor in analyzed steps', 'mean bodylength speed in analyzed steps',
            'top icp gridpoint', '% steps near densest point', '3d coordination index', '2d coordination index',
            'best 3d point',
            'special leg num analyzed steps', 'special leg coordinated swing index',
            'contra offset vs duty factor top point', 'special leg coordination consistency index']

# indices calculated for each clip (and averaged for each individual)
PER_CLIP = {'per clip coordination index 3d': '3d coordination index',
            'per clip coordination index 2d': '2d coordination index',
            'per clip special coordinated swing index': 'special leg coordinated swing index',
            'per clip special coordination consistency index': 'special leg coordination consistency index'}

def asText(values):
    ''' a list of numbers as text that is easy to read back: "0.25 0.3333 0.5" '''
    return ' '.join(str(round(float(v), 4)) for v in np.atleast_1d(values))

#### species of each clip ####################################################

def clipSpecies(clips, folder='.'):
    '''
    {clip: species}: from the identity sheet of the clip's own excel file if it is in
    the folder, otherwise guessed from the clip name, otherwise asked (once).
    '''
    import initializeClip
    species, asked = {}, None
    for clip in clips:
        excel = os.path.join(folder, clip + '.xlsx')
        found = None
        if os.path.exists(excel):
            info = gaitFunctions.loadIdentityInfo('', excel) or {}
            if isinstance(info.get('species'), str) and info['species'].strip():
                found = info['species'].strip()
        if found is None:
            guess = initializeClip.guessSpecies(clip)[0]
            if guess != 'unknown':
                found = guess
        if found is None:
            if asked is None:
                asked = input('What species are the clips in this file (e.g. tardigrade)? ').strip() or 'tardigrade'
            found = asked
        species[clip] = found
    return species

#### coordination: one clip ################################################

def analyzeClip(species, step_df, gait_df):
    '''
    coordination of one clip: (pooled values, per-clip indices, ICP grid counts)
    Raises ValueError (etc.) if the clip has too few steps.
    '''
    collected = coordination.collectCoordinates(species, step_df, print_report=False)
    collected, grid_counts = coordination.countPointsInICPs(collected, print_report=False)
    analyzed = coordination.analyzeCoordinates(len(collected['coordinated legs']),
                                               collected['contralateral phase offsets'],
                                               collected['ipsilateral phase offsets'],
                                               collected['duty factors'], collected['bodylength speeds'],
                                               print_report=False)
    if len(collected['special legs']) > 0:
        special = coordination.specialLegs(collected, gait_df, step_df, print_report=False, do_plots=False)
        collected = collected | special
        analyzed = analyzed | analyzeSpecial(species, collected)
    pooled = {k: np.atleast_1d(collected[k]) for k in POOLED if k in collected}
    per_clip = {k: analyzed[v] for k, v in PER_CLIP.items() if v in analyzed}
    return pooled, per_clip, grid_counts

def analyzeSpecial(species, values):
    ''' special leg analysis of (pooled) values, or {} if there are none '''
    if len(values.get('special leg contralateral phase offsets', [])) == 0:
        return {}
    return coordination.analyzeSpecialLegCoordination(
        species, values['special leg contralateral phase offsets'], values['special leg duty factors'],
        values.get('L: proportions of overlap for each swing', np.array([])),
        values.get('R: proportions of overlap for each swing', np.array([])), print_report=False)

#### coordination: all individuals ########################################

def coordinationTable(all_step_df, gait_speeds_df, species_of_clip):
    '''
    one row per individual (uniq_id): pooled coordination analysis of all its clips.
    all_step_df and gait_speeds_df are the step_timing and gait_speeds sheets of a combined file.
    '''
    if 'leg4_engaged' in all_step_df.columns:   # no leg 4 steps from bouts where leg 4 is not used (leg4Engagement)
        special = all_step_df['legID'].isin(['L4', 'R4'])
        all_step_df = all_step_df[~special | (all_step_df['leg4_engaged'] == True)]
    individuals = {}  # uniq_id: {'species', 'pooled': {key: [arrays]}, 'per clip': {key: []}, 'grid': {point: count}}
    steps_by_clip = dict(tuple(all_step_df.groupby('clip')))
    gaits_by_clip = dict(tuple(gait_speeds_df.groupby('clip'))) if len(gait_speeds_df) else {}
    for clip, step_df in steps_by_clip.items():
        species = species_of_clip[clip]
        try:
            pooled, per_clip, grid_counts = analyzeClip(species, step_df, gaits_by_clip.get(clip, pd.DataFrame()))
        except (ValueError, IndexError, KeyError, ZeroDivisionError) as problem:
            print('    skipping ' + str(clip) + ' for coordination: ' + str(problem))
            continue
        uid = step_df['uniq_id'].values[0]
        ind = individuals.setdefault(uid, {'species': species, 'pooled': {}, 'per clip': {}, 'grid': {}})
        for k, v in pooled.items():
            ind['pooled'].setdefault(k, []).append(v)
        for k, v in per_clip.items():
            ind['per clip'].setdefault(k, []).append(v)
        for point, count in grid_counts.items():
            ind['grid'][point] = ind['grid'].get(point, 0) + count

    rows, grid_points = [], []
    for uid in sorted(individuals):
        ind = individuals[uid]
        values = {k: np.concatenate(v) for k, v in ind['pooled'].items()}
        coordinated_legs, special_legs = gaitFunctions.getLegLists(ind['species'], printreport=False)
        analyzed = coordination.analyzeCoordinates(len(coordinated_legs), values['contralateral phase offsets'],
                                                   values['ipsilateral phase offsets'], values['duty factors'],
                                                   values['bodylength speeds'], print_report=False)
        if special_legs:
            analyzed = analyzed | analyzeSpecial(ind['species'], values)

        row = {'uniq id': uid}
        row.update({k: analyzed.get(k, np.nan) for k in ANALYZED})
        row.update({k: asText(values[k]) if k in values else np.nan for k in POOLED})
        row.update({k: asText(ind['per clip'][k]) if k in ind['per clip'] else np.nan for k in PER_CLIP})
        row.update({k.replace('per clip', 'average'): np.mean(ind['per clip'][k]) if k in ind['per clip'] else np.nan
                    for k in PER_CLIP})
        row.update(ind['grid'])
        grid_points.extend(p for p in ind['grid'] if p not in grid_points)
        rows.append(row)

    columns = (['uniq id'] + ANALYZED + POOLED + list(PER_CLIP) +
               [k.replace('per clip', 'average') for k in PER_CLIP] + grid_points)
    return pd.DataFrame(rows, columns=columns)

def redoCoordination(combined_file):
    ''' make the coordination sheet of a combined file again '''
    print('Reading ' + combined_file + ' ...')
    sheets = gaitFunctions.readExcel(combined_file, sheet_name=['step_timing', 'gait_speeds'], index_col=None)
    all_step_df, gait_speeds_df = sheets['step_timing'], sheets['gait_speeds']
    species = clipSpecies(sorted(all_step_df['clip'].unique()), os.path.dirname(os.path.abspath(combined_file)))
    df = coordinationTable(all_step_df, gait_speeds_df, species)
    print('Adding coordination data for ' + str(len(df)) + ' individuals to ' + combined_file)
    with gaitFunctions.excelWriter(combined_file, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='coordination')
    return df

def isOutOfDate(movie):
    ''' did the step marks change after the steps of this clip were analyzed? '''
    summary = clipSummary.get(movie)
    if summary is None or summary['timing'] is None:
        return False
    skipped = gaitFunctions.skippedStepBouts(movie)
    used = [sheet for sheet in summary['marks'] if sheet not in skipped]
    return len(used) > 0 and not clipSummary.analysisIsCurrent(summary, used)

#### main ####################################################################

def main(saveExcel=True, portraits=True):
    clips = findClips()
    if not clips:
        print('No clips with excel files here')
        return None
    species = gaitFunctions.getSpecies(clips[0][0])
    coordinated_legs, special_legs = gaitFunctions.getLegLists(species, printreport=False)
    print('\nSpecies (from the first clip): ' + species + ', so the coordinated legs are treated as ' +
          gaitFunctions.getICPgroup(len(coordinated_legs)) + '\n')

    # steps that were analyzed before their marks changed
    old = [movie for movie, excel in clips if isOutOfDate(movie)]
    if old:
        print('!!! The step marks of these ' + str(len(old)) + ' clips changed after their steps were analyzed. '
              'Run trackBatch step 8 (n), then combine again:\n    ' + '\n    '.join(old) + '\n')

    identities = {movie: clipIdentity(movie, excel) for movie, excel in clips}

    # bouts where the rear legs are not used for walking
    engagement = leg4Engagement.boutTable([movie for movie, excel in clips],
                                          {movie: identities[movie]['uniq_id'] for movie, excel in clips}) if special_legs else []
    if engagement:
        leg4Engagement.printTable(engagement)
        print()

    pool = Pool()
    step_frames, gait_frames, leg_clips, portrait_clips = [], [], [], []
    for movie, excel in clips:
        print('**** ' + movie)
        identity = identities[movie]
        uid = identity['uniq_id']
        leg_clips.append((identity['clip'], uid, excel))
        portrait_clips.append((movie, uid))
        coordinated_legs, special_legs = gaitFunctions.getLegLists(identity['species'] or species, printreport=False)
        addPath(pool, uid, movie, excel)

        steps = gaitFunctions.loadStepData(movie, excel)
        gaits = gaitFunctions.loadGaitData(movie, excel)

        # bouts skipped in the step tracking plan are left out (also when step_timing is older than the skip)
        skipped = gaitFunctions.skippedStepBouts(movie)
        if skipped:
            used_sheets, skipped_sheets = gaitFunctions.stepTrackingSheets(excel, movie)
            if not used_sheets:
                print(' ... every tracked bout is skipped in the step tracking plan: no steps or gaits from this clip')
                steps, gaits = None, None
            else:
                print(' ... leaving out skipped ' + ', '.join(skipped_sheets))
                steps = withoutSkipped(steps, skipped, 'DownTime')
                gaits = withoutSkipped(gaits, skipped, 'frametimes')

        # leave out the special legs in bouts where they are not engaged
        idle = [row for row in engagement if row['clip'] == identity['clip'] and row['leg 4'] in leg4Engagement.NOT_ENGAGED]
        if steps is not None:
            steps = steps.copy()
            steps['leg4_engaged'] = ~leg4Engagement.inside(steps['DownTime'], idle)
        if gaits is not None:
            gaits = gaits.copy()
            gaits['leg4_engaged'] = ~leg4Engagement.inside(gaits['frametimes'], idle)

        if steps is not None:
            step_frames.append(labelled(steps, identity))
            addSteps(pool, uid, steps, coordinated_legs, special_legs)

        if gaits is not None:
            gaits = gaits[gaits['coordinated_icps'] != 'no data'].copy()  # only frames with gait data
            gaits['cruising'] = cruisingGaitFrames(gaits, movie, excel)
            gait_frames.append(labelled(gaits, identity))
            addGaits(pool, uid, gaits)

    step_timing = pd.concat(step_frames) if step_frames else pd.DataFrame()
    gait_speeds = pd.concat(gait_frames) if gait_frames else pd.DataFrame()
    path_summaries = pathSummaries(pool)
    step_summaries = stepSummaries(pool, step_timing, leg4Engagement.notEngagedShare(engagement))
    gait_summaries = gaitSummaries(pool)

    # how consistently the legs are coordinated, for each individual
    if species in HEXAPODS and len(step_timing) and len(gait_speeds):
        # only cruising: no legs swinging in the other frames (kept as empty frames, so that swings
        # in two different cruise bouts are never joined into one)
        cruising_gaits = gait_speeds.copy()
        cruising_gaits['swinging_leg'] = cruising_gaits['swinging_leg'].where(cruising_gaits['cruising'], '')
        for icp in ['tetrapod', 'tripod']:
            gait_summaries = gaitFunctions.coordinationComboConsistency(cruising_gaits, gait_summaries, species, icp)

    # coordination of the legs for each individual
    leg_coordination = pd.DataFrame()
    if len(step_timing):
        try:
            species_of_clip = clipSpecies(sorted(step_timing['clip'].unique()))
            leg_coordination = coordinationTable(step_timing, gait_speeds, species_of_clip)
        except Exception as problem:  # never lose the rest of the combined file because of this
            print('(no coordination sheet: ' + str(problem) + ')')

    # rear leg measures (legMeasure.py)
    leg_measures, leg_summaries = pd.DataFrame(), pd.DataFrame()
    try:
        import legMeasure
        leg_measures, leg_summaries = legMeasure.combineMeasures(leg_clips)
        if len(leg_summaries):
            print('\nRear leg measures: {} clips, {} individuals'.format(len(leg_measures), len(leg_summaries)))
            for table, what in [(leg_measures, 'clip'), (leg_summaries, 'individual')]:
                for _, row in table[table['flags'] != ''].iterrows():
                    print('  check ' + str(row[what]) + ': ' + row['flags'])
    except Exception as problem:  # never lose the rest of the combined file because of this
        print('(no leg measures: ' + str(problem) + ')')

    # length of the rear legs (leg4Length.py)
    leg4_length, leg4_summaries = pd.DataFrame(), pd.DataFrame()
    try:
        import leg4Length
        leg4_length, leg4_summaries = leg4Length.combineLengths(leg_clips)
        if len(leg4_summaries):
            print('\nLeg 4 length: {} clips, {} individuals'.format(len(leg4_length), len(leg4_summaries)))
            for _, row in leg4_summaries[leg4_summaries['check'] != ''].iterrows():
                print('  check ' + str(row['individual']) + ': ' + row['check'])
    except Exception as problem:  # never lose the rest of the combined file because of this
        print('(no leg 4 lengths: ' + str(problem) + ')')

    if saveExcel:
        out_file = os.path.basename(os.getcwd()) + '_combined.xlsx'
        with gaitFunctions.excelWriter(out_file, engine='openpyxl') as writer:
            for sheet, df in [('path_summaries', path_summaries), ('step_timing', step_timing),
                              ('step_summaries', step_summaries), ('gait_summaries', gait_summaries),
                              ('gait_speeds', gait_speeds), ('coordination', leg_coordination), ('leg4_engagement', pd.DataFrame(engagement)),
                              ('leg_measures', leg_measures), ('leg_summaries', leg_summaries),
                              ('leg4_length', leg4_length), ('leg4_summaries', leg4_summaries)]:
                if len(df):
                    df.to_excel(writer, index=False, sheet_name=sheet)
        print('\nCombined ' + str(len(clips)) + ' clips (' + str(len(path_summaries)) + ' individuals) into ' + out_file)

    # one picture of each individual that has none yet (critterPortraits.py)
    if portraits:
        try:
            import critterPortraits
            critterPortraits.makePortraits(portrait_clips)
        except Exception as problem:  # never lose the combined file because of this
            print('(no portraits: ' + str(problem) + ')')

    return path_summaries, step_timing, step_summaries, gait_summaries, gait_speeds

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'coordination':
        redoCoordination(sys.argv[2] if len(sys.argv) > 2 else gaitFunctions.selectFile(['xlsx']))
    else:
        main(True)
