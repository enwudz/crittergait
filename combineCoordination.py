#!/usr/bin/python

'''
Takes dataframes from combined excel file
Finds uniq ids
Finds clip ids for each uniq id

From each clip, get step_df, gait_df, and species
From these, run coordination

add coord_data to individual info

'''

import coordination
import gaitFunctions
import sys
import pandas as pd
import numpy as np
import initializeClip

def getCombinedStepDF(combined_file):
    return pd.read_excel(combined_file, sheet_name='step_timing', index_col=None)

def main(combined_file):

    # this code is eventually going to combineClips
    print_report = False

    # what data do we want to keep from the coordination analysis?
    keepers_coordinates, keepers_analyzed = getCoordinationKeepers()

    ### combineClips makes all_step_df with the combined step timing data
    # or I can get all_step_df from a combined excel file like this:
    all_step_df = getCombinedStepDF(combined_file)

    ### combineClips makes gait_speeds_df with the per-frame ICPs and speeds
    # or I can get this from the combined excel file like this:
    gait_speeds_df = pd.read_excel(combined_file, sheet_name='gait_speeds', index_col=None)

    # from all_step_df, get all clips 
    clips = np.unique(all_step_df['clip'].values)

    # Make a dictionary keyed by uniqID of individuals
    coord_data = {} 
    # e.g. coord_data[individual][contra offsets] = [array of contra offsets]

    # go through clips and collect data for each individual
    for clip in clips:# [:10]:

        ### CAN GET SPECIES FROM CLIP NAME
        species, _, _ = initializeClip.guessSpecies(clip)
        coordinated_legs, special_legs = gaitFunctions.getLegLists(species, print_report)
        # print(clip, species) # testing

        # get the step_df for this particular clip
        step_df = all_step_df[all_step_df['clip']==clip]

        # get the gait_df for this particualr clip
        gait_df = gait_speeds_df[gait_speeds_df['clip']==clip]

        # what is the uniqID of the individual we are looking at
        uniq_id = step_df['uniq_id'].values[0]
        # print('for ' + clip + ' we are looking at ' + uniq_id) # testing

        # get gridpoints
        gridded_icp_coordinates = coordination.icpCoordinates(len('coordinated legs'))
        
        try:
            # collect the coordination data for this clip (for coordinated legs)
            collected_coordinates = coordination.collectCoordinates(species, step_df, print_report)
            # print(clip, np.mean(collected_coordinates['bodylength speeds']), collected_coordinates['bodylength speeds']) # testing OK
            
            # Get the counts of offset intersection in the gridded ICP points for this clip
            collected_coordinates, gridded_icp_counts = coordination.countPointsInICPs(collected_coordinates, print_report)
            gridpoints = list(gridded_icp_counts.keys())
            
            # Add SPECIAL LEG data to collected_coordinates before analyzing
            if len(special_legs) > 0:
                special_collected_coordinates = coordination.specialLegs(collected_coordinates, gait_df, step_df, print_report, do_plots=False)
                special_analyzed_coordinates = coordination.analyzeSpecialLegCoordination(species, 
                                                                        special_collected_coordinates['special leg contralateral phase offsets'], 
                                                                        special_collected_coordinates['special leg duty factors'], 
                                                                        special_collected_coordinates['L: proportions of overlap for each swing'], 
                                                                        special_collected_coordinates['R: proportions of overlap for each swing'], 
                                                                        print_report)
                special_coordinated_swing_index = special_analyzed_coordinates['special leg coordinated swing index']
                special_coordination_consistency_index = special_analyzed_coordinates['special leg coordination consistency index']

            # Combine collected data
            collected_coordinates = collected_coordinates | special_collected_coordinates

            # Get the important per-clip values (the coordination indices for this clip)
            analyzed_coordinates = coordination.analyzeCoordinates(collected_coordinates['num legs'], 
                                                collected_coordinates['contralateral phase offsets'], 
                                                collected_coordinates['ipsilateral phase offsets'], 
                                                collected_coordinates['duty factors'], 
                                                collected_coordinates['bodylength speeds'],
                                                print_report)
            coordination_index_3d = analyzed_coordinates['3d coordination index']
            # print('hithere',clip, coordination_index_3d, special_coordinated_swing_index, special_coordination_consistency_index) # testing 

        except:
            print('    skipping ' + clip + ' ... not enough steps for coordination analysis.')
            continue

        # Do we already have data for this individual? Add information from this clip if so
        if uniq_id in coord_data.keys():
            
            # add specific keys from collected_coordinates
            for k in keepers_coordinates:
                coord_data[uniq_id][k] = np.append(coord_data[uniq_id][k], collected_coordinates[k])
            
            # add coordination indices for this clip
            coord_data[uniq_id]['per clip coordination index 3d'] = np.append(coord_data[uniq_id]['per clip coordination index 3d'], 
                                                                     coordination_index_3d)
            if len(special_legs) > 0:
                coord_data[uniq_id]['per clip special coordinated swing index'] = np.append(coord_data[uniq_id]['per clip special coordinated swing index'], 
                                                                        special_coordinated_swing_index)
                coord_data[uniq_id]['per clip special coordination consistency index'] = np.append(coord_data[uniq_id]['per clip special coordination consistency index'], 
                                                                        special_coordination_consistency_index)

            # add grid point counts from gridded_icp_counts
            for p in gridded_icp_counts.keys():
                coord_data[uniq_id][p] = coord_data[uniq_id][p] + gridded_icp_counts[p]
        
        # If we do not already have data for this individual, start to collect it
        else:
            
            # set up a dictionary for this individual 
            coord_data[uniq_id] = {}

            for k in keepers_coordinates:
                coord_data[uniq_id][k] = collected_coordinates[k]

            coord_data[uniq_id]['per clip coordination index 3d'] = np.array(coordination_index_3d)
            if len(special_legs) > 0:
                coord_data[uniq_id]['per clip special coordinated swing index'] = np.array(special_coordinated_swing_index)
                coord_data[uniq_id]['per clip special coordination consistency index'] = np.array(special_coordination_consistency_index)

            for p in gridpoints:
                coord_data[uniq_id][p] = gridded_icp_counts[p]
            
    # done COLLECTING data for all clips for all individuals
    # Go through individuals and do ANALYSIS on the aggregated coordinates, and keep the data we want to keep
    for uniq_id in coord_data.keys():

        # Now that we have aggregated the data from all the clips, we need to analyze the aggregated data for this individual
        analyzed_coordinates = coordination.analyzeCoordinates(len(coordinated_legs), 
                                                               coord_data[uniq_id]['contralateral phase offsets'], 
                                                               coord_data[uniq_id]['ipsilateral phase offsets'], 
                                                               coord_data[uniq_id]['duty factors'], 
                                                               coord_data[uniq_id]['bodylength speeds'],
                                                               print_report)
        
        # Analyze the rear leg simultaneous swings for this individual
        if len(special_legs) > 0:
            # WORKING need to change specialLegs to take the arrays we need, not the entire dictionary
            # print('hohoho', coord_data[uniq_id]['special leg contralateral phase offsets']) # testing never got here
            special_analyzed_coordinates = coordination.analyzeSpecialLegCoordination(species, 
                                                                     coord_data[uniq_id]['special leg contralateral phase offsets'], 
                                                                     coord_data[uniq_id]['special leg duty factors'], 
                                                                     coord_data[uniq_id]['L: proportions of overlap for each swing'], 
                                                                     coord_data[uniq_id]['R: proportions of overlap for each swing'], 
                                                                     print_report)
            analyzed_coordinates = analyzed_coordinates | special_analyzed_coordinates

        # Get averages for the per-clip values of coordination indices
        perclip_indices = ['per clip coordination index 3d',
                           'per clip special coordinated swing index',
                           'per clip special coordination consistency index'
        ]
        newkeys = []
        for k in perclip_indices:
            if k in coord_data[uniq_id].keys():
                newk = k.replace('per clip','average')
                newkeys.append(newk)
                coord_data[uniq_id][newk] = np.mean(coord_data[uniq_id][k])

        # add the analyzed data to the dictionary for this individual
        for k in keepers_analyzed:
            coord_data[uniq_id][k] = analyzed_coordinates[k]

    # WORKING Add the data for each individual to the dataframe vectors
    all_keepers =  keepers_analyzed + keepers_coordinates + perclip_indices + newkeys + gridpoints
    d = {'uniq id': [individual for individual in sorted(coord_data.keys())]}
    
    for k in all_keepers:
        d[k] = [coord_data[individual][k] if k in coord_data[individual].keys() else np.nan for individual in sorted(coord_data.keys())]

    # print(d['special leg num analyzed steps']) # testing

    df = pd.DataFrame(d)
    print('Adding coordination data to ' + combined_file)
    with pd.ExcelWriter(combined_file, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
            df.to_excel(writer, index=False, sheet_name='coordination')


def getCoordinationKeepers():
    
    keepers_coordinates = [
        'contralateral phase offsets',
        'ipsilateral phase offsets',
        'duty factors',
        'bodylength speeds',
        # special legs
        'special leg contralateral phase offsets',
        'special leg duty factors',
        'L: proportions of overlap for each swing',
        'R: proportions of overlap for each swing'
    ]

    keepers_analyzed = [
        'num analyzed steps',
        'mean duty factor in analyzed steps',
        'mean bodylength speed in analyzed steps',
        'top icp gridpoint',
        'top icp percentage',
        '3d coordination index',
        'best 3d point',
        # special legs
        'special leg num analyzed steps',
        'special leg coordinated swing index',
        'contra offset vs duty factor top point',
        'special leg coordination consistency index'
    ]

    return keepers_coordinates, keepers_analyzed

if __name__== "__main__":

    if len(sys.argv) > 1:
        combined_file = sys.argv[1]
        print('Looking at ' + combined_file)
    else:
        combined_file = gaitFunctions.selectFile(['*xlsx'])
     
    main(combined_file)