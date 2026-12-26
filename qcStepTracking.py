#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  8 10:14:59 2023, updated Nov 2026

@author: iwoods

Quality control for leg tracking: compare two trackings of the same clip
(e.g. two people, or the same person twice).

How: make a copy of the clip's movie and excel file with a different name
(e.g. clip_round2.mp4 and clip_round2.xlsx), track the legs in each with
frameStepper.py, run analyzeSteps.py on each, then run this.

usage:
    python qcStepTracking.py                         choose two excel files
    python qcStepTracking.py round1.xlsx round2.xlsx

Shows three comparisons:
  1. foot down and foot up times: round 1 vs. round 2, each leg a color
     (filled = down, open = up), with the correlation (Pearson r) for each leg and
     the mean difference in time between matching events
  2. step parameters (stance, swing, gait cycle, duty factor) of each leg set
  3. gait styles (ICPs) of each leg set, and how well they agree frame by frame
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import gaitFunctions

PARAMETERS = ['stance', 'swing', 'gait', 'duty']

def main(excel_file_1=None, excel_file_2=None):
    if excel_file_1 is None or excel_file_2 is None:
        excel_files = gaitFunctions.getFileList(['xlsx'])
        print('\nSelect TWO excel files to compare . . .')
        selected = gaitFunctions.selectMultipleFromList(excel_files)
        if len(selected) != 2:
            sys.exit('Please select TWO files only')
        excel_file_1, excel_file_2 = selected
    files = [excel_file_1, excel_file_2]

    species = (gaitFunctions.loadIdentityInfo('', excel_file_1) or {}).get('species', 'tardigrade')
    coordinated_legs, special_legs = gaitFunctions.getLegLists(species, printreport=False)
    leg_sets = {'coordinated': coordinated_legs}
    if special_legs:
        leg_sets['special'] = special_legs

    sheet = stepTrackingSheet(files)
    times = [upDownTimes(f, sheet) for f in files]
    scatterLegTimes(times[0], times[1])
    plotLegParameterComps(files, leg_sets)
    plotGaitstyleComps(files, list(leg_sets))

#### loading #################################################################

def stepTrackingSheet(files):
    ''' the steptracking sheet to compare (asks if both files have more than one) '''
    sheets = [set(s for s in gaitFunctions.excelFile(f).sheet_names if s.startswith('steptracking')) for f in files]
    common = sorted(sheets[0] & sheets[1])
    if not common:
        sys.exit('These files have no steptracking sheet with the same name: ' +
                 ', '.join(sorted(sheets[0])) + ' vs. ' + ', '.join(sorted(sheets[1])))
    if len(common) == 1:
        return common[0]
    print('Which bout?')
    return gaitFunctions.selectOneFromList(common)

def upDownTimes(excel_file, sheet):
    ''' {leg: {'d': array of down times, 'u': array of up times}} '''
    mov_data, _ = gaitFunctions.loadUpDownData(excel_file, sheet)
    up_down_times, _ = gaitFunctions.getUpDownTimes(mov_data)
    return {leg: {k: np.array(v.get(k, []), dtype=float) for k in ['d', 'u']} for leg, v in up_down_times.items()}

#### 1. event times ##########################################################

def matchingPoints(vec1, vec2):
    '''
    pair up events: each event of the shorter vector with the closest event of the
    other one. Returned in the same order as given (vec1's events, vec2's events).
    '''
    vec1, vec2 = np.asarray(vec1, dtype=float), np.asarray(vec2, dtype=float)
    if len(vec1) == 0 or len(vec2) == 0:
        return np.array([]), np.array([])
    if len(vec1) <= len(vec2):
        return vec1, np.array([vec2[np.argmin(np.abs(vec2 - t))] for t in vec1])
    return np.array([vec1[np.argmin(np.abs(vec1 - t))] for t in vec2]), vec2

def correlation(a, b):
    ''' Pearson r, or nan with fewer than 3 pairs (or no variation) '''
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return pearsonr(a, b)[0]

def scatterLegTimes(times_1, times_2):
    legs = gaitFunctions.orderLR([leg for leg in times_1 if leg in times_2])
    colors = plt.get_cmap('tab10')(np.arange(len(legs)) % 10)
    f, ax = plt.subplots(figsize=(8, 8))
    print('\nFoot down (d) and foot up (u) times, round 1 vs. round 2:')
    print('  leg   r (d)   r (u)   mean |difference| (s)')
    for leg, color in zip(legs, colors):
        d1, d2 = matchingPoints(times_1[leg]['d'], times_2[leg]['d'])
        u1, u2 = matchingPoints(times_1[leg]['u'], times_2[leg]['u'])
        rd, ru = correlation(d1, d2), correlation(u1, u2)
        difference = np.mean(np.abs(np.concatenate([d1 - d2, u1 - u2]))) if len(d1) + len(u1) else np.nan
        print('  {:4s}  {:6.4f}  {:6.4f}   {:.3f}'.format(leg, rd, ru, difference))
        ax.scatter(u1, u2, s=80, facecolors='none', edgecolors=color)
        ax.scatter(d1, d2, s=80, facecolors=color, edgecolors=color,
                   label='{}  d: {:.4f}  u: {:.4f}'.format(leg, rd, ru))
    limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(limits, limits, ':', color='gray', zorder=0)
    ax.set_xlabel('Time (sec): round 1')
    ax.set_ylabel('Time (sec): round 2')
    ax.set_title('filled = foot down, open = foot up; r for each leg')
    ax.legend(fontsize=9)
    plt.show()

#### 2. step parameters ######################################################

def plotLegParameterComps(files, leg_sets):
    step_timing = [gaitFunctions.loadStepData('', f) for f in files]
    if any(s is None for s in step_timing):
        print('Run analyzeSteps.py on both clips to compare step parameters')
        return
    f, axes = plt.subplots(nrows=len(leg_sets), ncols=len(PARAMETERS), figsize=(12, 3 * len(leg_sets)),
                           squeeze=False)
    for row, (leg_set, legs) in enumerate(leg_sets.items()):
        for col, parameter in enumerate(PARAMETERS):
            ax = axes[row, col]
            data = [s[s['legID'].isin(legs)][parameter].dropna().values for s in step_timing]
            bp = ax.boxplot(data, patch_artist=True, showfliers=False)
            gaitFunctions.formatBoxPlots(bp, ['tab:blue'], ['white'], ['lightsteelblue'])
            for k, values in enumerate(data):
                ax.scatter(np.random.normal(k + 1, 0.02, size=len(values)), values, s=10, c='slategray', alpha=0.4)
            if row == 0:
                ax.set_title(parameter, fontsize=18)
            if col == 0:
                ax.set_ylabel(leg_set + ' legs', fontsize=14)
            ax.set_xticks([1, 2], labels=['round 1', 'round 2'])
    plt.tight_layout()
    plt.show()

#### 3. gait styles ##########################################################

def gaitAgreement(files, leg_set):
    '''
    (difference score, % agreement) for the gait styles of a leg set:
    difference score = sum over gait styles of |frames in round 1 - frames in round 2|
    divided by 2 x the number of frames (0 = same proportions, 1 = completely different);
    % agreement = % of frames (with data in both) that have the same gait style
    '''
    gaits = [gaitFunctions.loadGaitData('', f) for f in files]
    if any(g is None for g in gaits):
        return np.nan, np.nan
    column = leg_set + '_icps'
    styles = [g[column].fillna('no data').astype(str).values for g in gaits]
    n = min(len(styles[0]), len(styles[1]))
    a, b = styles[0][:n], styles[1][:n]
    both = (a != 'no data') & (b != 'no data')
    a, b = a[both], b[both]
    if len(a) == 0:
        return np.nan, np.nan
    difference = sum(abs(np.count_nonzero(a == s) - np.count_nonzero(b == s)) for s in set(a) | set(b))
    return np.round(difference / (2 * len(a)), 2), np.round(np.mean(a == b) * 100, 1)

def plotGaitstyleComps(files, leg_sets):
    f, axes = plt.subplots(nrows=1, ncols=len(leg_sets), sharey=True, figsize=(5 * len(leg_sets), 4), squeeze=False)
    report = []
    for ax, leg_set in zip(axes[0], leg_sets):
        gaitFunctions.icpPercentagesPlot(ax, files, leg_set)
        ax.set_xlim([-0.5, 1.5])
        ax.set_xticks([0, 1], ['round 1', 'round 2'])
        score, agree = gaitAgreement(files, leg_set)
        report.append('{} legs: difference score {}, {}% of frames agree'.format(leg_set, score, agree))
    print('\n' + '\n'.join(report) + '\n')
    plt.suptitle('\n'.join(report), fontsize=10)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) > 2:
        main(sys.argv[1], sys.argv[2])
    else:
        main()
