#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Coordination of the legs for each individual, from a combined file (from combineClips.py).
Adds (or replaces) a 'coordination' sheet in that file: one row per individual.

For each clip (using coordination.py):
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
    python combineCoordination.py                    choose a combined file
    python combineCoordination.py folder_combined.xlsx

Also runs at the end of combineClips.py.
'''

import os
import sys
import numpy as np
import pandas as pd
import coordination
import gaitFunctions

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

#### one clip ################################################################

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

#### all individuals #########################################################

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

def main(combined_file):
    print('Reading ' + combined_file + ' ...')
    sheets = gaitFunctions.readExcel(combined_file, sheet_name=['step_timing', 'gait_speeds'], index_col=None)
    all_step_df, gait_speeds_df = sheets['step_timing'], sheets['gait_speeds']
    species = clipSpecies(sorted(all_step_df['clip'].unique()), os.path.dirname(os.path.abspath(combined_file)))
    df = coordinationTable(all_step_df, gait_speeds_df, species)
    print('Adding coordination data for ' + str(len(df)) + ' individuals to ' + combined_file)
    with gaitFunctions.excelWriter(combined_file, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='coordination')
    return df

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        main(gaitFunctions.selectFile(['xlsx']))
