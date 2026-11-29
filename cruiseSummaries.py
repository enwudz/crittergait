#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  8 18:44:02 2023

@author: iwoods

Looks at all excel files for clips with path tracking
Finds bouts of cruising (sustained forward walking) and prioritizes them by duration
    (longer = better) ... but is this always true?
Collects bouts until a minimum threshold of time is reached, or we run out of clips

"""
import pandas as pd
import numpy as np
import glob

## PARAMETERS TO ADJUST
# for each movie, find the bout that is closest to the target length
# collect bouts until reach a threshold of total time
target_duration = 7
minimum_total_duration = 10 # in seconds (12? 10? 8?, 6?, 4?) ... more = more flexibility to select good clips
########################

def find_nearest(array, value):
    array = np.asarray(array)
    if len(array) > 0:
        idx = (np.abs(array - value)).argmin()
        return array[idx], idx
    else:
        return 0, 0

excel_files = glob.glob('*.xlsx')

stems = []
clips = []
bouttiming = []
boutduration = []
boutspeeds = []

# build up lists for stems, clips, bouttiming, and boutduration
for f in excel_files:
    try:
        pathstats_df = pd.read_excel(f, sheet_name='path_stats', index_col=None)
        cruise_bouts = pathstats_df[pathstats_df['path parameter'] == 'cruise bout timing'].values[0][1]
        cruise_durations = pathstats_df[pathstats_df['path parameter'] == 'cruise bout durations'].values[0][1]
        cruise_speeds = pathstats_df[pathstats_df['path parameter'] == 'cruising bodylengths/sec'].values[0][1]
    except:
        print('Cannot find path_stats sheet in ' + f)
        exit()
    try:
        bouts = cruise_bouts.split(';')
        clip = f.split('.')[0]
        stem = '_'.join(clip.split('_')[:4])
        durations = cruise_durations.split(';')
        for i,bout in enumerate(bouts):
            stems.append(stem)
            clips.append(clip)
            bouttiming.append(bout)
            boutduration.append(float(durations[i]))
            boutspeeds.append(cruise_speeds)
            
    except:
        None
  
# add each list into dictionary
d = {}
d['stems'] = stems
d['clips'] = clips
d['bout timing'] = bouttiming
d['bout duration'] = boutduration
d['cruise speed'] = boutspeeds

df = pd.DataFrame(d)

# get unique movies
unique_movies = sorted(np.unique(df['stems'].values))

for movie in unique_movies:
    cumulative_duration = 0
    movie_df = df[df['stems'] == movie]
    movie_df = movie_df.sort_values(by=['bout duration'], ascending=True)
    
    movie_durations = movie_df['bout duration'].values
    movie_bouttiming = movie_df['bout timing'].values
    movie_clips = movie_df['clips'].values
    movie_speeds = movie_df['cruise speed'].values

    while cumulative_duration < minimum_total_duration and len(movie_durations) > 0:
        
        # is there a clip that is longer than the target threshold
        # if so, grab that first clip, and add the duration to cumulative_duration
        try:
            idx = np.where(movie_durations >= target_duration)[0][0]

        # if there is NOT a clip that is longer than the target threshold
        # grab the longest
        except:
            idx = np.argmax(movie_durations)
        
        print(movie_clips[idx], movie_bouttiming[idx], movie_durations[idx], np.round(movie_speeds[idx],3))
        cumulative_duration += movie_durations[idx]
            
        # remove items at this index
        movie_durations = np.delete(movie_durations,idx)
        movie_bouttiming = np.delete(movie_bouttiming, idx)
        movie_clips = np.delete(movie_clips, idx)
        
        # keep going until target threshold is reached or we run out of clips

