#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 12 11:01:45 2023

@author: iwoods

Combines data from all experiments in a folder into one excel spreadsheet

Each movie file should have a spreadsheet, which is produced by
    one or more of the following:
        trackCritter --> analyzeTrack
        frameStepper --> analyzeSteps

path_summaries = summary data from trackCritter and analyzeTrack
    each row is an individual
    each column is an average value across clips (mean or median)
step_timing = individual step data from frameStepper and analyzeSteps
    each row is a step
    each column is a measured parameter or other information about that step
step_summaries = summary data from step_timing
    each row is an individual
    each column is an average value of a step parameter across clips
gait_summaries = summary data from gait_styles
    each row is an individual
    each column is a gait style, and the values are the % time in that 
        gait style for that individual
        
Can use the resulting excel file to:
    compare treatments = average values for each individual in a group
    within an individual, see complete picture of gait style and step parameters

WISHLIST:

COORDINATED VS. SPECIAL
    Only do 'special' if len(special_legs) > 0 WORKING

ICPs WORKING ...
    code here includes hexapod gait types (e.g. tetrapod canonical)
        ... which is a problem because now they are different depending on critter
    maybe only do this part if a hexapod ... and omit for non-hexapods WORKING

Add combine coordination WORKING
    take from step_timing_combined_df made during this script
"""

import pandas as pd
import numpy as np
# import sys
import glob
import os
import gaitFunctions
import warnings


def main(saveExcel=True):
    
    if saveExcel:
        # set output file name to name of current directory
        current_directory = os.getcwd().split(os.sep)[-1]
        out_file = current_directory + '_combined.xlsx'
    
    # get list of excel files and make sure there is an excel for each movie
    clipstems = sorted(get_clips())

    # get species from the first clip
    print('\nGetting species from first clip')
    species = gaitFunctions.getSpecies(clipstems[0] + '.mov')
    coordinated_legs, special_legs = gaitFunctions.getLegLists(species, printreport=False)
    icpGroup = gaitFunctions.getICPgroup(len(coordinated_legs))
    print('... a ' + species + '! Treating coordinated legs as ' + icpGroup + '\n')

    # make empty dataframes to collect all available data
    path_summaries_df = pd.DataFrame()
    step_timing_combined_df = pd.DataFrame()
    step_summaries_df = pd.DataFrame()
    gait_summaries_df = pd.DataFrame()
    gait_speeds_df = pd.DataFrame()
    
    ## for PATH TRACKING data
    # make empty dictionaries to collect path data, keyed by unique individual
    cruise_bouts = {}
    clip_scales = {}
    clip_body_areas_pixels = {} 
    clip_body_lengths_pixels = {}
    clip_body_widths_pixels = {}
    clip_body_areas_scaled = {} 
    clip_body_lengths_scaled = {}
    clip_body_widths_scaled = {}
    explore_vals = {}
    clip_cruising = {}
    clip_duration = {}
    clip_cruising_distance = {}
    clip_cruising_duration = {}
    num_stops = {}
    num_turns = {}
    cumulative_bearings = {}
    cruising_bearings = {}
    distance_traveled = {}
    
    ## for STEP PARAMETER data
    # make empty dictionaries to collect step parameters, keyed by unique individual
    clip_stance_coordinated = {}
    clip_swing_coordinated = {}
    clip_gait_coordinated = {}
    clip_duty_coordinated = {}
    clip_pixels_per_step_coordinated = {}

    clip_metachronal_lag = {} # raw data in seconds
    clip_metachronal_lag_normalized = {} # normalized to gait cycle of 3rd pair
    clip_metachronal_lag_ratio = {} # abs(log2(L3/R3))

    clip_mclratio_steps = {} # Metachronal lag ratio (log2(L3/R3) for each L3 step
    clip_l3_bearingchanges = {} # bearing change during each L3 cycle (if metachronal lag available for L3)
    
    if len(special_legs) > 0:
        clip_stance_special = {}
        clip_swing_special = {}
        clip_gait_special = {}
        clip_duty_special = {}
        clip_pixels_per_step_special = {}
    
    ## for ICP (gait style) data
    # make empty dictionaries to collect gait style times, keyed by unique individual
    clip_total_frames = {}

    # if these are hexapods
    if icpGroup == 'hexapod':
        clip_stand_coordinated = {}
        clip_pentapod = {}
        clip_tetrapod_canonical = {}
        clip_tetrapod_gallop = {}
        clip_tripod = {}
        clip_unclassified = {}

        clip_coordination_tetrapod = {}
        clip_speed_tetrapod = {}
        clip_coordination_tripod = {}
        clip_speed_tripod = {}

    # WORKING SHOULD DO TETRAPOD AND OTHER

    # if special legs
    if len(special_legs) > 0:
        clip_stand_special = {}
        clip_hop = {}
        clip_step = {}
    
    ## collect data for each clip
    # ... each individual gets a unique id (uniq_id) and can have multiple clips
    if saveExcel == False:
        print('... loading data for clips in this folder')
    for clip in clipstems:
        movie_file = clip + '.mov'
        excel_file = clip + '.xlsx'
        if saveExcel:
            print('\n**** loading data for ' + movie_file + ' ****')
        
        #### ===> load identity info from this clip
        identity_info = gaitFunctions.loadIdentityInfo(movie_file, excel_file)
        treatment = identity_info['treatment']
        individual = str(identity_info['individualID'])
        date = str(identity_info['date'])
        month = identity_info['month']
        initials = identity_info['initials']
        species = identity_info['species']
        # print(treatment, individual, date, species) # testing
        if identity_info['file_stem'].startswith('202'):
            uniq_id = identity_info['file_stem'].split('_')[0]
        else:
            uniq_id = '_'.join([initials, date+month, species+individual, treatment])
        
        # get COORDINATED and SPECIAL legs for this species
        coordinated_legs, special_legs = gaitFunctions.getLegLists(species, printreport=False)

        if species in ['insect','tardigrade','wasp','ant','hexapod']:
            is_hexapod = True
        else:
            is_hexapod = False

        # if no cruise bout information collected yet for this individual,
        # add this individual to the cruise_bout dictionary and set up empty lists
        if uniq_id not in cruise_bouts.keys():
            cruise_bouts[uniq_id] = {}
            cruise_bouts[uniq_id]['bout durations'] = []
            cruise_bouts[uniq_id]['clip names'] = []
            cruise_bouts[uniq_id]['bout windows'] = []
        
        #### ===> load path_stats from this clip
        path_stats_dict = gaitFunctions.loadPathStats(movie_file)
        
        # collect scale for this individual for this clip
        clip_scales = updateDict(clip_scales, uniq_id, float(path_stats_dict['scale']))
        
        # collect body AREAS in pixels for this individual in this clip
        clip_body_areas_pixels = updateDict(clip_body_areas_pixels, uniq_id, float(path_stats_dict['body area (pixels^2)']))

        # collect body LENGTHS in pixels for this individual in this clip
        # use 'manual length (pixels)' if available
        if 'manual length (pixels)' in path_stats_dict.keys() and path_stats_dict['manual length (pixels)'] > 0:
            
            bodylength_this_clip = path_stats_dict['manual length (pixels)']
            print(' ... using manual length measurement for ' + clip + ' = ' + str(bodylength_this_clip)) # testing
            if np.abs(np.log2(path_stats_dict['manual length (pixels)'] / path_stats_dict['body length (pixels)'])) > 0.2:
                print(' ---> big difference between manual and auto length measurement??!?')
        else:
            bodylength_this_clip = path_stats_dict['body length (pixels)']
        
        clip_body_lengths_pixels = updateDict(clip_body_lengths_pixels, uniq_id, float(bodylength_this_clip))
        if float(bodylength_this_clip) == 0:
            print('**** NO LENGTH FOR ' + clip)
            
        # collect body WIDTHS in pixels for this individual in this clip
        # use 'manual width (pixels)' if available
        if 'manual width (pixels)' in path_stats_dict.keys() and path_stats_dict['manual width (pixels)'] > 0:
            bodywidth_this_clip = path_stats_dict['manual width (pixels)']
            # print('using manual width measurement for ' + clip) # testing
        else:
            bodywidth_this_clip = path_stats_dict['body width (pixels)']
        
        clip_body_widths_pixels = updateDict(clip_body_widths_pixels, uniq_id, float(bodywidth_this_clip))
        if float(bodywidth_this_clip) == 0:
            print('**** NO WIDTH FOR ' + clip)
        
        # collect scaled AREAS for this individual in this clip
        clip_body_areas_scaled = updateDict(clip_body_areas_scaled, uniq_id, float(path_stats_dict['body area (scaled)'])) 
        
        # collect scaled LENGTHS for this individual in this clip
        clip_body_lengths_scaled = updateDict(clip_body_lengths_scaled, uniq_id, float(path_stats_dict['body length (scaled)']))
            
        # collect scaled WIDTHS for this individual in this clip
        clip_body_widths_scaled = updateDict(clip_body_widths_scaled, uniq_id, float(path_stats_dict['body width (scaled)']))
        
        # collect clip duration for this individual for this clip
        clip_duration = updateDict(clip_duration, uniq_id, np.array(float(path_stats_dict['clip duration'])))
                      
        # collect clip cruising duration for this individual for this clip
        clip_cruising_duration = updateDict(clip_cruising_duration, uniq_id, np.array(float(path_stats_dict['total duration cruising'])))
        
        # collect clip cruising distance for this individual for this clip
        clip_cruising_distance = updateDict(clip_cruising_distance, uniq_id, np.array(float(path_stats_dict['total distance cruising'])))

        # collect list of explore values for this individual for this clip (it is a list)
        if ',' in str(path_stats_dict['explore values']):
            explore_val_floats = np.array([float(x) for x in path_stats_dict['explore values'].split(',')])
        else:
            explore_val_floats = np.array([float(path_stats_dict['explore values'])])
            
        if uniq_id in explore_vals.keys() and explore_val_floats.size > 0:
            explore_vals[uniq_id] = np.concatenate((explore_vals[uniq_id], explore_val_floats))
        else:
            explore_vals[uniq_id] = explore_val_floats
        
        # collect #stops for this individual for this clip
        num_stops = updateDict(num_stops, uniq_id, np.array(int(path_stats_dict['# stops'])))
        
        # collect #turns for this individual for this clip
        num_turns = updateDict(num_turns, uniq_id, np.array(int(path_stats_dict['# turns'])))
        
        # collect cumulative bearing changes for this individual for this clip
        cumulative_bearings = updateDict(cumulative_bearings, uniq_id, np.array(float(path_stats_dict['cumulative bearings'])))
        
        # collect cruising bearing changes for this individual for this clip
        cruising_bearings = updateDict(cruising_bearings, uniq_id, np.array(float(path_stats_dict['bearings during cruising'])))
        
        # collect distance_traveled for this individual for this clip
        distance_traveled = updateDict(distance_traveled, uniq_id, np.array(float(path_stats_dict['total distance'])))
        
        #### ===> load tracked data from this clip
        tdf, excel_file = gaitFunctions.loadTrackedPath(movie_file)
        if tdf is not None:
                     
            # collect cruising frames for this individual in this clip
            stop_frames = tdf['stops'].values
            turn_frames = tdf['turns'].values
            noncruise_frames = stop_frames + turn_frames
            cruise_frames = np.zeros(len(stop_frames))
            cruise_frames[np.where(noncruise_frames==0)] = 1
            if uniq_id in clip_cruising.keys():
                clip_cruising[uniq_id] = np.append(clip_cruising[uniq_id], cruise_frames)
            else:
                clip_cruising[uniq_id] = cruise_frames
        
        #### ===> load step_timing data from this clip
        sdf = gaitFunctions.loadStepData(movie_file, excel_file)
        
        # add step_timing data and identifying info for this clip to combined dataframe
        if sdf is not None:
            sdf = addColtoDF(sdf, 'clip', clip) # add clip name
            sdf = addColtoDF(sdf, 'treatment', treatment) # add treatment type
            sdf = addColtoDF(sdf, 'individual', individual) # add individual name
            sdf = addColtoDF(sdf, 'date', date+month) # add date
            sdf = addColtoDF(sdf, 'uniq_id', uniq_id)
            step_timing_combined_df = pd.concat([step_timing_combined_df, sdf])
            
        #### ===> make new summary sheet for step parameters = step_summaries
            
            # get steps while critter is 'cruising' 
            # (not turning, not stopping ... as determined by analyzePath.py)
            cruising = sdf[sdf['cruising_during_step'] == True]
            cruising_coordinated = cruising[cruising['legID'].isin(coordinated_legs)]
            cruising_special = cruising[cruising['legID'].isin(special_legs)]
            
            ## COORDINATED LEG step parameters
            # get stance duration for coordinated legs for this individual for this clip
            clip_stance_coordinated = updateDict(clip_stance_coordinated, uniq_id, cruising_coordinated['stance'].values)
                
            # get swing duration for coordinated legs for this individual for this clip
            clip_swing_coordinated = updateDict(clip_swing_coordinated, uniq_id, cruising_coordinated['swing'].values)
                
            # get gait cycle for coordinated legs for this individual for this clip
            clip_gait_coordinated = updateDict(clip_gait_coordinated, uniq_id, cruising_coordinated['gait'].values)
                
            # get duty factor for coordinated legs for this individual for this clip
            clip_duty_coordinated = updateDict(clip_duty_coordinated, uniq_id, cruising_coordinated['duty'].values)
        
            # get distance in pixels per coordinated leg step (will convert later)
            clip_pixels_per_step_coordinated = updateDict(clip_pixels_per_step_coordinated, uniq_id, cruising_coordinated['distance_during_step'].values)

            ## SPECIAL step parameters
            # get stance duration for SPECIAL legs for this individual for this clip
            clip_stance_special = updateDict(clip_stance_special, uniq_id, cruising_special['stance'].values)
                
            # get swing duration for special legs for this individual for this clip
            clip_swing_special = updateDict(clip_swing_special, uniq_id, cruising_special['swing'].values)
                
            # get gait cycle for special legs for this individual for this clip
            clip_gait_special = updateDict(clip_gait_special, uniq_id, cruising_special['gait'].values)
                
            # get duty factor for special legs for this individual for this clip
            clip_duty_special = updateDict(clip_duty_special, uniq_id, cruising_special['duty'].values)
        
            # get distance in pixels per special leg step (will convert later)
            clip_pixels_per_step_special = updateDict(clip_pixels_per_step_special, uniq_id, cruising_special['distance_during_step'].values)
        
            # get METACHRONAL LAG (coordinated legs) for this clip
            left_metachronal_lag, right_metachronal_lag, mean_gait_cycle = gaitFunctions.getMetachronalLag(sdf, coordinated_legs)
            metachronal_lag = np.concatenate([left_metachronal_lag, right_metachronal_lag])
            clip_metachronal_lag = updateDict(clip_metachronal_lag, uniq_id, metachronal_lag)
            # print(uniq_id, metachronal_lag) # just testing
                
            # get metachronal lag normalized to gait cycle (coordinated legs)
            normalized_metachronal_lag = metachronal_lag / mean_gait_cycle
            clip_metachronal_lag_normalized = updateDict(clip_metachronal_lag_normalized, uniq_id, normalized_metachronal_lag)
            
            # get abs (log2 (ratio of left / right metachronal lag))
            # print(uniq_id, left_metachronal_lag, right_metachronal_lag) # testing
            if len(left_metachronal_lag) > 0 and len(right_metachronal_lag) > 0:         
                metachronal_lag_ratio = np.abs(np.log2(np.mean(left_metachronal_lag)/np.mean(right_metachronal_lag)))
            else:
                metachronal_lag_ratio = np.nan
            clip_metachronal_lag_ratio = updateDict(clip_metachronal_lag_ratio, uniq_id, metachronal_lag_ratio)
                
            # metachronal lag ratio (log2(L3/R3)) for EACH L3 step
            clip_mclratios = sdf['mcl_LR_ratio'].values
            clip_mclratios = gaitFunctions.omitNan(clip_mclratios)
            clip_mclratio_steps = updateDict(clip_mclratio_steps, uniq_id, clip_mclratios)
            
            # Bearing changes during each L3 step (positive = right turn, negative = left turn)
            clip_L3bearings = sdf['L3_bearing_change'].values
            clip_L3bearings = gaitFunctions.omitNan(clip_L3bearings)
            clip_l3_bearingchanges = updateDict(clip_l3_bearingchanges, uniq_id, clip_L3bearings) 
            
            # left/right balance??
        
        #### ===> load gait_styles data from this clip
        gdf = gaitFunctions.loadGaitData(movie_file, excel_file)
        
        if gdf is not None:

            gdf = gdf[gdf['coordinated_icps'] != 'no data'] # only include frames with gait data
            coordinated_gaits = gdf['coordinated_icps'].values 
            special_gaits = gdf['special_icps'].values
            frames_in_clip = len(coordinated_gaits)
            
            # add this data to gait_speeds_df dataframe
            gdf = addColtoDF(gdf, 'clip', clip) # add clip name
            gdf = addColtoDF(gdf, 'treatment', treatment) # add treatment type
            gdf = addColtoDF(gdf, 'individual', individual) # add individual name
            gdf = addColtoDF(gdf, 'date', date+month) # add date
            gdf = addColtoDF(gdf, 'uniq_id', uniq_id)
            gait_speeds_df = pd.concat([gait_speeds_df, gdf])
            
            # get total #frames in each gait style for this individual for this clip
            clip_total_frames = updateDict(clip_total_frames, uniq_id, frames_in_clip)
            
            # get #frames where coordinated legs are all down = 'stand'
            clip_stand_coordinated = updateDict(clip_stand_coordinated, uniq_id, np.count_nonzero(coordinated_gaits=='full support'))
            
            # get #frames where one coordinated leg is up = 'pentapod'
            clip_pentapod = updateDict(clip_pentapod, uniq_id, np.count_nonzero(coordinated_gaits=='pentapod'))
                
            # get #frames where two coordinated legs are up in adjacent segments on opposite sides = 'tetrapod canonical'
            tetrapod_canonical_frames = np.count_nonzero(coordinated_gaits=='tetrapod canonical')
            clip_tetrapod_canonical = updateDict(clip_tetrapod_canonical, uniq_id, tetrapod_canonical_frames)
                 
            # get #frames where two coordinated legs are up in same segment on opposite sides = 'tetrapod gallop'
            tetrapod_gallop_frames = np.count_nonzero(coordinated_gaits=='tetrapod gallop')
            clip_tetrapod_gallop = updateDict(clip_tetrapod_gallop, uniq_id, tetrapod_gallop_frames)
            
            # get #frames where three coordinated legs are up in adjacent segments on opposite sides = 'tripod'
            tripod_frames = np.count_nonzero(coordinated_gaits=='tripod')
            clip_tripod = updateDict(clip_tripod, uniq_id, tripod_frames)
            
            # get #frames where legs are swinging but not in one of the patterns above = 'unclassified'
            unclassified_frames = np.count_nonzero(coordinated_gaits=='unclassified')
            clip_unclassified = updateDict(clip_unclassified, uniq_id, unclassified_frames)

            #### SPECIAL LEGS ... only do if there are indeed special legs    
            # get #frames where both special legs are down= 'stand'
            clip_stand_special = updateDict(clip_stand_special, uniq_id, np.count_nonzero(special_gaits=='full support'))
                
            # get #frames where both special legs are up= 'hop'
            clip_hop = updateDict(clip_hop, uniq_id, np.count_nonzero(special_gaits=='hop'))
                
            # get #frames where one special leg is up= 'step'
            clip_step = updateDict(clip_step, uniq_id, np.count_nonzero(special_gaits=='step'))
                
            # Collect coordination strength within each clip (if available)
            if 'tetrapod_coordination' in gdf.columns:
                coord_colvals = gdf['tetrapod_coordination'].values
                coord_colvals = coord_colvals = coord_colvals[~np.isnan(coord_colvals)]
                if uniq_id in clip_coordination_tetrapod.keys():
                    clip_coordination_tetrapod[uniq_id] = np.append(clip_coordination_tetrapod[uniq_id], coord_colvals)
                else:
                    clip_coordination_tetrapod[uniq_id] = coord_colvals
                speed_colvals = gdf['tetrapod_speed'].values
                speed_colvals = speed_colvals = speed_colvals[~np.isnan(speed_colvals)]
                if uniq_id in clip_speed_tetrapod.keys():
                    clip_speed_tetrapod[uniq_id] = np.append(clip_speed_tetrapod[uniq_id], speed_colvals)
                else:
                    clip_speed_tetrapod[uniq_id] = speed_colvals
                    
            if 'tripod_coordination' in gdf.columns:
                coord_colvals = gdf['tripod_coordination'].values
                coord_colvals = coord_colvals = coord_colvals[~np.isnan(coord_colvals)]
                if uniq_id in clip_coordination_tripod.keys():
                    clip_coordination_tripod[uniq_id] = np.append(clip_coordination_tripod[uniq_id], coord_colvals)
                else:
                    clip_coordination_tripod[uniq_id] = coord_colvals
                speed_colvals = gdf['tripod_speed'].values
                speed_colvals = speed_colvals = speed_colvals[~np.isnan(speed_colvals)]
                if uniq_id in clip_speed_tripod.keys():
                    clip_speed_tripod[uniq_id] = np.append(clip_speed_tripod[uniq_id], speed_colvals)
                else:
                    clip_speed_tripod[uniq_id] = speed_colvals
                
    #### ===> finished collecting data.
    #### NEXT, build up dataframes to save

    #### ==> path_summaries dataframe ... info for each unique individual
    ids = sorted(clip_scales.keys())
    if ids[0].startswith('202'):
        treatments = [x.split('-')[1] for x in ids]
        individuals = [x.split('-')[2] for x in ids]
        dates = [x.split('-')[0] for x in ids]
    else:
        treatments = [x.split('_')[3] for x in ids]
        individuals = [x.split('_')[2] for x in ids]
        dates = [x.split('_')[1] for x in ids]
    num_clips = [len(clip_scales[x]) for x in ids] # HERE
    scales = [np.mean(clip_scales[x]) for x in ids]
    lengths = [np.mean(clip_body_lengths_scaled[x]) for x in ids]
    widths = [np.mean(clip_body_widths_scaled[x]) for x in ids]
    bodyratio = [widths[i]/lengths[i] for i, width in enumerate(widths)]
    areas = [np.mean(clip_body_areas_scaled[x]) for x in ids]
    durations = [np.sum(clip_duration[x]) for x in ids]
    distances = [np.sum(distance_traveled[x]) for x in ids]
    explores = [np.nanmedian(explore_vals[x]) for x in ids]
    cruising_durations = [np.sum(clip_cruising_duration[x]) for x in ids]
    cruising_distances = [np.sum(clip_cruising_distance[x]) for x in ids]
    speed_mm = [distance / durations[i] for i, distance in enumerate(distances)]
    speed_bodylength = [distance / lengths[i] / durations[i] for i, distance in enumerate(distances)]
    
    # for cruising speed, cannot divide by zero if no cruising, so list comprehension too convoluted (if possible at all)
    speed_mm_cruising = np.zeros(len(cruising_distances))
    speed_bodylength_cruising = np.zeros(len(cruising_distances))
    for i, cruising_distance in enumerate(cruising_distances):
        if cruising_distance > 0:
            speed_mm_cruising[i] = cruising_distance / cruising_durations[i]
            speed_bodylength_cruising[i] = cruising_distance / lengths[i] / cruising_durations[i] 
        else:
            speed_mm_cruising[i] = np.nan
            speed_bodylength_cruising[i] = np.nan
    
    cruising = [np.sum(clip_cruising[x]) * 100 / len(clip_cruising[x]) for x in ids]
    bearings = [np.sum(cumulative_bearings[x]) for x in ids]
    degrees_per_sec = [bearings[i] / duration for i, duration in enumerate(durations) ]
    
    # for degrees per second cruising, cannot divide by zero if no cruising ...
    total_degrees_cruising = [np.nansum(cruising_bearings[x]) for x in ids]
    degrees_per_sec_cruising = np.zeros(len(cruising_durations))
    for i, cruise_duration in enumerate(cruising_durations):
        if cruise_duration > 0:
            degrees_per_sec_cruising[i] = total_degrees_cruising[i] / cruise_duration
        else:
            degrees_per_sec_cruising[i] = np.nan
       
    stops = [np.sum(num_stops[x]) for x in ids]
    stops_per_sec = [stops[i] / duration for i, duration in enumerate(durations) ]
    turns = [np.sum(num_turns[x]) for x in ids]
    turns_per_sec = [turns[i] / duration for i, duration in enumerate(durations) ]

    # add a column for total bodylengths traveled
    bodylengths_traveled = np.array([distances[i] / length for i, length in enumerate(lengths)])

    bl_threshold = 2 # movers vs. nonmovers
    movers = np.where(bodylengths_traveled>=bl_threshold)[0]
    mean_mover_bls = np.mean(np.array(speed_bodylength)[movers])
    print('\nMover threshold = ' + str(bl_threshold) + ' bodylengths traveled')
    print('   Mean mover speed = ' + str(np.round(mean_mover_bls,4)))
    cruise_multiplier = 0.8
    print('   ' + str(cruise_multiplier) + ' * mean mover speed = ' + str(np.round(mean_mover_bls*cruise_multiplier,4)))
    print()
    
    path_summaries_dict = {'Identifier':ids,
                           'treatment':treatments,
                           'individual':individuals,
                           'date':dates,
                           'Scale (pixels in 1mm)':scales,
                           '# clips':num_clips,
                           'Body Size (mm^2)':areas,
                           'Body Length (mm)':lengths,
                           'Body Width (mm)':widths,
                           'Body Width/Length Ratio':bodyratio,
                           'Duration analyzed (sec)':durations,
                           'Distance traveled (mm)':distances,
                           'Bodylengths traveled':bodylengths_traveled,
                           'Speed (mm/sec)':speed_mm,
                           'Speed (body lengths / sec)':speed_bodylength,
                           'Percentage of time cruising':cruising,
                           'Speed (mm/sec cruising)':speed_mm_cruising,
                           'Speed (body lengths / sec cruising)':speed_bodylength_cruising,
                           'Total bearing change (deg)':bearings,
                           'Explore index':explores,
                           'Bearing change (deg) / sec':degrees_per_sec,
                           'Bearing change (deg) / sec cruising':degrees_per_sec_cruising,
                           'Number of stops': stops,
                           'Stops / sec':stops_per_sec,
                           'Number of turns': turns,
                           'Turns / sec':turns_per_sec}
    
    path_summaries_df = pd.DataFrame(path_summaries_dict)
    
    #### ==> step_summaries dataframe ... info for each unique individual
    ids = sorted(clip_stance_coordinated.keys())
    if len(ids) > 0 and ids[0].startswith('202'):
        treatments = [x.split('-')[1] for x in ids]
        individuals = [x.split('-')[2] for x in ids]
        dates = [x.split('-')[0] for x in ids]
    else:
        treatments = [x.split('_')[3] for x in ids]
        individuals = [x.split('_')[2] for x in ids]
        dates = [x.split('_')[1] for x in ids]
    stance_duration_coordinated = [np.mean(clip_stance_coordinated[x]) for x in ids]
    swing_duration_coordinated = [np.mean(clip_swing_coordinated[x]) for x in ids]
    gait_cycle_coordinated = [np.mean(clip_gait_coordinated[x]) for x in ids]
    duty_factor_coordinated = [np.mean(clip_duty_coordinated[x]) for x in ids]
    distance_per_step_coordinated = [np.mean(np.mean(clip_pixels_per_step_coordinated[x]) / clip_scales[x]) for x in ids]    
    bodylength_per_step_coordinated = [np.mean(clip_pixels_per_step_coordinated[x]) / np.median(clip_body_lengths_pixels[x]) for x in ids]
    stance_duration_special = [np.mean(clip_stance_special[x]) for x in ids]
    swing_duration_special = [np.mean(clip_swing_special[x]) for x in ids]
    gait_cycle_special = [np.mean(clip_gait_special[x]) for x in ids]
    duty_factor_special = [np.mean(clip_duty_special[x]) for x in ids]
    distance_per_step_special = [np.mean(np.mean(clip_pixels_per_step_special[x]) / clip_scales[x]) for x in ids]
    bodylength_per_step_special = [np.mean(clip_pixels_per_step_special[x]) / np.median(clip_body_lengths_pixels[x]) for x in ids]
    metachronal_lag = [np.mean(clip_metachronal_lag[x]) for x in ids]     
    metachronal_lag_normalized = [np.mean(clip_metachronal_lag_normalized[x]) for x in ids]
    metachronal_lag_ratio_per_L3_step = [np.mean(clip_mclratio_steps[x]) for x in ids]
    bearing_change_per_L3_step =  [np.mean(clip_l3_bearingchanges[x]) for x in ids]
    # nanmean gives warnings if only nan in array
    with warnings.catch_warnings():
        warnings.filterwarnings(action='ignore', message='Mean of empty slice')
        metachronal_lag_ratio = [np.nanmean(clip_metachronal_lag_ratio[x]) for x in ids] 
        
    step_summaries_dict = {'Identifier':ids,
                           'treatment':treatments,
                           'individual':individuals,
                           'Stance duration (coordinated legs)':stance_duration_coordinated,
                           'Swing duration (coordinated legs)':swing_duration_coordinated,
                           'Gait cycle (coordinated legs)':gait_cycle_coordinated,
                           'Duty factor (coordinated legs)':duty_factor_coordinated,
                           'mm per step (coordinated legs)':distance_per_step_coordinated,
                           'bodylength per step (coordinated legs)':bodylength_per_step_coordinated,
                           'Stance duration (special legs)':stance_duration_special,
                           'Swing duration (special legs)':swing_duration_special,
                           'Gait cycle (special legs)':gait_cycle_special,
                           'Duty factor (special legs)':duty_factor_special,
                           'mm per step (special legs)':distance_per_step_special,
                           'bodylength per step (special legs)':bodylength_per_step_special,
                           'Metachronal lag (coordinated legs)':metachronal_lag,
                           'Metachronal lag (normalized, coordinated legs)':metachronal_lag_normalized,
                           'Metachronal lag Abs (Left-Right Ratio)':metachronal_lag_ratio,
                           'Metachronal lag ratios per L3 step':metachronal_lag_ratio_per_L3_step,
                           'Bearing change per L3 step':bearing_change_per_L3_step,
                           }
    
    step_summaries_df = pd.DataFrame(step_summaries_dict)
   
    #### ==> gait_summaries dataframe ... info for each unique individual
    ids = sorted(clip_total_frames.keys())
    if len(ids) > 0 and ids[0].startswith('202'):
        treatments = [x.split('-')[1] for x in ids]
        individuals = [x.split('-')[2] for x in ids]
        dates = [x.split('-')[0] for x in ids]
    else:
        treatments = [x.split('_')[3] for x in ids]
        individuals = [x.split('_')[2] for x in ids]
        dates = [x.split('_')[1] for x in ids]
    num_frames = [np.sum(clip_total_frames[x]) for x in ids]
    frames_standing_coordinated = [np.sum(clip_stand_coordinated[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_pentapod = [np.sum(clip_pentapod[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_tetrapod_canonical = [np.sum(clip_tetrapod_canonical[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_tetrapod_gallop = [np.sum(clip_tetrapod_gallop[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_tripod = [np.sum(clip_tripod[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_unclassified = [np.sum(clip_unclassified[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_stand_special = [np.sum(clip_stand_special[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_hop = [np.sum(clip_hop[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    frames_step = [np.sum(clip_step[x]) * 100 / num_frames[i] for i,x in enumerate(ids)]
    
    gait_summaries_dict = {'Identifier':ids,
                           'treatment':treatments,
                           'individual':individuals,
                           'date':dates,
                           'Number of frames':num_frames,
                           '% stand (coordinated legs)':frames_standing_coordinated,
                           '% pentapod (coordinated legs)':frames_pentapod,
                           '% tetrapod canonical (coordinated legs)':frames_tetrapod_canonical,
                           '% tetrapod gallop (coordinated legs)':frames_tetrapod_gallop,
                           '% tripod (coordinated legs)':frames_tripod,
                           '% unclassified (coordinated legs)':frames_unclassified,
                           '% stand (special legs)':frames_stand_special,
                           '% hop (special legs)':frames_hop,
                           '% step (special legs)':frames_step
                           }
    
    # Calculate coordination strength averages if available
    # and add these to gait_summaries_dict
    # Check for tetrapod coordination data
    if len(clip_coordination_tetrapod.keys()) > 0:
        tetrapod_coordination_strength = []
        tetrapod_coordination_speed = []
        for i, x in enumerate(ids):
            if x in clip_coordination_tetrapod.keys():
                if len(clip_coordination_tetrapod[x]) > 0:
                    tetrapod_coordination_strength.append(np.mean(clip_coordination_tetrapod[x]))
                    tetrapod_coordination_speed.append(np.mean(clip_speed_tetrapod[x]))
                else:
                    tetrapod_coordination_strength.append(np.nan)
                    tetrapod_coordination_speed.append(np.nan)
            else:
                tetrapod_coordination_strength.append(np.nan)
                tetrapod_coordination_speed.append(np.nan)
        gait_summaries_dict['Tetrapod Coordination Strength'] = tetrapod_coordination_strength
        gait_summaries_dict['Tetrapod Bout Speed (bodylength / s)'] = tetrapod_coordination_speed
    
    # Check for tripod coordination data     
    if len(clip_coordination_tripod.keys()) > 0:
        tripod_coordination_strength = []
        tripod_coordination_speed = []
        for i, x in enumerate(ids):
            if x in clip_coordination_tripod.keys():
                if len(clip_coordination_tripod[x]) > 0:
                    tripod_coordination_strength.append(np.mean(clip_coordination_tripod[x]))
                    tripod_coordination_speed.append(np.mean(clip_speed_tripod[x]))
                else:
                    tripod_coordination_strength.append(np.nan)
                    tripod_coordination_speed.append(np.nan)          
            else:
                tripod_coordination_strength.append(np.nan)
                tripod_coordination_speed.append(np.nan)
        gait_summaries_dict['Tripod Coordination Strength'] = tripod_coordination_strength
        gait_summaries_dict['Tripod Bout Speed (bodylength / s)'] = tripod_coordination_speed
    
    # convert gait_summaries_dict into a dataframe
    gait_summaries_df = pd.DataFrame(gait_summaries_dict)
    
    # calculate abs(mcl ratio) from per-step MCL ratios in step_timing_combined_df
    # and add to step_summaries_df
    step_summaries_df = getAbsPerStepMCL(step_timing_combined_df, step_summaries_df)
    
    # convert gait style percentages into CLR and add to gait_summaries_df
    try:
        gait_summaries_df = getCLR(gait_summaries_df)
    except:
        pass

    # Add coordination consistency score
    if is_hexapod and sdf is not None:
        gait_summaries_df = gaitFunctions.coordinationComboConsistency(gait_speeds_df, gait_summaries_df, species, 'tetrapod')
        gait_summaries_df = gaitFunctions.coordinationComboConsistency(gait_speeds_df, gait_summaries_df, species, 'tripod')

    if saveExcel:
        # save all dataframes to different sheets in the combined output file
        with pd.ExcelWriter(out_file, engine='openpyxl') as writer: 
            if len(path_summaries_df) > 0:
                path_summaries_df.to_excel(writer, index=False, sheet_name='path_summaries')
            if len(step_timing_combined_df) > 0:
                step_timing_combined_df.to_excel(writer, index=False, sheet_name='step_timing')
            if len(step_summaries_df) > 0:
                step_summaries_df.to_excel(writer, index=False, sheet_name='step_summaries')
            if len(gait_summaries_df) > 0:
                gait_summaries_df.to_excel(writer, index=False, sheet_name='gait_summaries')
            if len(gait_speeds_df) > 0:
                gait_speeds_df.to_excel(writer, index=False, sheet_name='gait_speeds')
        print('\nCombined data from all clips into ' + out_file)

    # COULD ADD COMBINE COORDINATION HERE
            
    return (path_summaries_df, step_timing_combined_df, step_summaries_df, gait_summaries_df, gait_speeds_df)

def getCLR(gait_summaries_df):
    '''
    calculate center log ratio (CLR) transformation 
    for coordinated and special gait style percentages    
    '''
    import composition_stats as cs
    
    coordinateddata = np.hstack([[
        gait_summaries_df['% stand (coordinated legs)'].values,
        gait_summaries_df['% pentapod (coordinated legs)'].values,
        gait_summaries_df['% tetrapod canonical (coordinated legs)'].values,
        gait_summaries_df['% tetrapod gallop (coordinated legs)'].values,
        gait_summaries_df['% tripod canonical (coordinated legs)'].values,
        ]])
    
    # print(np.shape(coordinateddata)) 
    coordinateddata_nozeros = cs.multiplicative_replacement(coordinateddata)
    coordinateddata_clr = cs.clr(coordinateddata_nozeros)
    
    gait_summaries_df['CLR stand (lateral legs)'] = coordinateddata_clr[0]
    gait_summaries_df['CLR pentapod (lateral legs)'] = coordinateddata_clr[1]
    gait_summaries_df['CLR tetrapod canonical (lateral legs)'] = coordinateddata_clr[2]
    gait_summaries_df['CLR tetrapod gallop (lateral legs)'] = coordinateddata_clr[3]
    gait_summaries_df['CLR tripod canonical (lateral legs)'] = coordinateddata_clr[4]
    
    specialdata = np.hstack([[gait_summaries_df['% stand (special legs)'].values,
                          gait_summaries_df['% step (special legs)'].values,
                          gait_summaries_df['% hop (special legs)'].values
                           ]])
    
    specialdata_nozeros = cs.multiplicative_replacement(specialdata)
    specialdata_clr = cs.clr(specialdata_nozeros)
    
    gait_summaries_df['CLR stand (special legs)'] = specialdata_clr[0]
    gait_summaries_df['CLR step (special legs)'] = specialdata_clr[1]
    gait_summaries_df['CLR hop (special legs)'] = specialdata_clr[2]

    return gait_summaries_df

def getAbsPerStepMCL(step_timing_combined_df, step_summaries_df):
    '''
    calculate abs(mcl ratio) from per-step MCL ratios in step_timing_combined_df
    and add to step_summaries_df
    '''
    
    individuals = step_summaries_df.Identifier.values
    abs_mcl_ratios = np.full(len(individuals), np.nan)
    
    for i, individual in enumerate(individuals):
        ind_data = step_timing_combined_df[step_timing_combined_df['uniq_id']==individual]
        mcl_ratios = gaitFunctions.omitNan(ind_data['mcl_LR_ratio'].values)
        # print(mcl_ratios)
        if len(mcl_ratios) > 0:
            abs_mcl_ratios[i] = np.mean(np.abs(mcl_ratios))
        
    step_summaries_df['Abs MCL Ratio per L3'] = abs_mcl_ratios
            
    return step_summaries_df

def updateDict(mydict, uniqid, arr):
    '''
    Takes a dictionary and appends information if a key is already there, or makes an array for that key if not there already

    Parameters
    ----------
    mydict : dictionary
        A Dictionary to update
    k : any
        A key in that dictionary
    vals : np.array
        values to add to dictionary

    Returns
    -------
    mydict : description
        The original dictionary, with vals added (or appended) to k

    '''
    if uniqid in mydict.keys():
        mydict[uniqid] = np.append(mydict[uniqid], arr)
    else:
        mydict[uniqid] = np.array([arr]) # this used to be just mydict[uniqid] = arr
    return mydict

def addColtoDF(df, colname, st):
    st_stem = st.split('.')[0]
    num_rows = df.shape[0]
    st_column = [st_stem] * num_rows
    df[colname] = st_column
    return df    
    
def get_clips():
    
    mov_files = gaitFunctions.getFileList(['mov','mp4'])
    mov_filestems = [x.split('.')[0] for x in mov_files]
    excel_files = glob.glob('*.xlsx')
    excel_filestems = [x.split('.')[0] for x in excel_files]
    
    problem_files = []
    ok_files = []
    for mov_stem in mov_filestems:
        if mov_stem in excel_filestems:
            ok_files.append(mov_stem)
        else:
            problem_files.append(mov_stem)
    
    if len(problem_files) > 0:
        print('These movies do not have excel files:\n')
        print('\n  '.join(problem_files))
        
    return ok_files

if __name__ == '__main__':
    main(True)