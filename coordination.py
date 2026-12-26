#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 13:38:29 2025

@author: iwoods

WISHLIST:

INPUT: species
    step_df (from step tracking, typically from step_timing sheet in a clip file)
    gait_df (from step tracking, from gait_styles sheet in clip file)

OUTPUT:
    If running on a single file, record data to a new sheet on excel file
    If running as part of combine, return data needed

PLOTS:
    COORDINATED LEGS HEAT MAP (or histogram if human)
    heat map of Contralateral Offsets vs. Ipsilateral Offsets
    Labels top density of intersections

    SPECIAL LEGS HEAT MAP
    Heat map of Contralateral Offsets vs. Duty Factor
    Labels top density of intersections

    BARS (wave, tetra, tripod)

"""

import sys
import gaitFunctions
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import plotStyles
import seaborn as sns
from scipy import stats

def setupParameters():
    params = {}
    params['firstlast'] = False # include first-->last offset in ipsi offsets
    params['contra one side'] = True # contra offsets just consider from one side by taking 1-offset if offset > 0.5
    params['icp threshold'] = 0.15 # threshold distance to top ICP intersection to call 'close'
    params['coordination threshold'] = 0.4 # minimum overlap of a leg swing with another leg to call the pair 'coordinated'
    params['make three heatmaps'] = False # Make three heatmaps comparing offsets and duty factor
    params['plot top icp'] = True # plot a circle of threshold radius surrounding top ICP intersection
    params['plot grid'] = True # overlay grid on the heatmap plot
    params['plot scatter'] = False # add scatter of all offset intersections
    params['contra duty threshold'] = params['icp threshold']  # threshold distance to top intersection of contra vs. dutyfactor
    params['duty factor weight'] = 1.0 # weight of duty factor (vs. the phase offsets) in 3D distances: 1 = same weight
    params['cruising only'] = True # only use steps taken while cruising (cruising_during_step, from analyzeSteps)
    params['center contra'] = False # heat map x axis centred on 1/2 (mirrored), instead of 0 to 1/2
    return params

def cruising(steps):
    ''' True for each step taken while cruising (all True if there is no cruising_during_step column) '''
    if 'cruising_during_step' not in steps.columns or not setupParameters()['cruising only']:
        return np.ones(len(steps), dtype=bool)
    return (steps['cruising_during_step'] == True).values

def main(species, step_df, gait_df, print_report=False, do_plots=False):   
    collected_coordinates = collectCoordinates(species, step_df, print_report)
    collected_coordinates, gridded_icp_counts = countPointsInICPs(collected_coordinates, print_report)
    analyzed_coordinates = analyzeCoordinates(len(collected_coordinates['coordinated legs']), 
                                              collected_coordinates['contralateral phase offsets'], 
                                              collected_coordinates['ipsilateral phase offsets'], 
                                              collected_coordinates['duty factors'], 
                                              collected_coordinates['bodylength speeds'],
                                              print_report)
    
    # combine the dictionaries into one
    collected_coordinates = collected_coordinates | analyzed_coordinates | gridded_icp_counts

    if do_plots:
        coordinationPlots(collected_coordinates)

    if len(collected_coordinates['special legs']) > 0:
        special_collected_coordinates = specialLegs(collected_coordinates, gait_df, step_df, print_report, do_plots)
        special_analyzed_coordinates = analyzeSpecialLegCoordination(species, 
                                                                     special_collected_coordinates['special leg contralateral phase offsets'], 
                                                                     special_collected_coordinates['special leg duty factors'], 
                                                                     special_collected_coordinates['L: proportions of overlap for each swing'], 
                                                                     special_collected_coordinates['R: proportions of overlap for each swing'], 
                                                                     print_report)
        if do_plots:
            plotSpecialLegs(special_collected_coordinates, special_analyzed_coordinates)

        # combine the rear data into collected_coordinates
        collected_coordinates = collected_coordinates | special_collected_coordinates | special_analyzed_coordinates

    return collected_coordinates

def collectCoordinates(species, step_df, print_report=True):

    params = setupParameters()

    if print_report:
        print(' ... We are looking at a ' + species)
        print()

    ### Get coordinated legs and special legs depending on species
    coordinated_legs, special_legs = gaitFunctions.getLegLists(species, print_report)
    num_legs = len(coordinated_legs) + len(special_legs)

    ### Get offsets and duty factors and speeds for every step of coordinated legs
    contra_swing_offset_proportions, ipsi_swing_offset_proportions, duty_factors, bodylength_speeds = getOffsetProportions(step_df, coordinated_legs)
    
    ### convert these into 2D coordinates (contra offset, ipsi offset)
    ### and 3D coordinates for (contra offset, ipsi offset, duty factor)
    offset_coordinates, coordinates3d = makeCoordinates(contra_swing_offset_proportions, ipsi_swing_offset_proportions, duty_factors)

    ##### COLLECTED ALL 3D (OFFSET & DUTY FACTOR) COORDINATES THIS CLIP #####

    collected_coordinates = {}
    collected_coordinates['species'] = species
    collected_coordinates['num legs'] = num_legs
    collected_coordinates['coordinated legs'] = coordinated_legs
    collected_coordinates['special legs'] = special_legs
    collected_coordinates['num measured steps'] = len(contra_swing_offset_proportions)
    collected_coordinates['contralateral phase offsets'] = contra_swing_offset_proportions
    collected_coordinates['ipsilateral phase offsets'] = ipsi_swing_offset_proportions
    collected_coordinates['offset coordinates'] = offset_coordinates
    collected_coordinates['duty factors'] = duty_factors
    collected_coordinates['coordinates3d'] = coordinates3d
    collected_coordinates['bodylength speeds'] = bodylength_speeds
    return collected_coordinates

def countPointsInICPs(collected_coordinates, print_report=False):
    gridded_icp_keys = []
    gridded_icp_vals = []
    gridded_icp_coordinates = icpCoordinates(len(collected_coordinates['coordinated legs']))
    offset_coordinates = collected_coordinates['offset coordinates']
    closest_icps = [closestPoint(point, gridded_icp_coordinates) for point in offset_coordinates]
    icp_counts, icp_count_list = countIcps(closest_icps, offset_coordinates, print_report=False)

    ##### SAVING THE ICP GRID POINTS AND COUNTS
    #### CHOOSE ONE OF THESE TWO OPTIONS ####
    ### keys = ALL ICP grid points (many will have count = 0)
    for point in gridded_icp_coordinates: # THIS WAS ON
        formatted_point = formatPointAsString(point) # this will be the key
        gridded_icp_keys.append(formatted_point)
        if point in icp_counts.keys():
            count_in_gridpoint = icp_counts[point]
            percentage_in_gridpoint = np.round( count_in_gridpoint / len(offset_coordinates) * 100, 1)
        else:
            count_in_gridpoint = 0
            percentage_in_gridpoint = 0
        gridded_icp_vals.append(count_in_gridpoint) # count_in_gridpoint OR percentage_in_gridpoint
    ##### OR # THIS WAS OFF
    ### OR keys = ONLY the ICP points with data 
    # for count_point in icp_count_list:
    #     count = count_point[0]
    #     gridpoint = count_point[1]
    #     formatted_point = formatPointAsString(gridpoint) # this will be the KEY
    #     coordinated_dict_keys.append(formatted_point)
    #     percentage_in_gridpoint = np.round(count / len(offset_coordinates) * 100, 1))
    #     coordinated_dict_vals.append(str(count) + ', ' + percentage_in_gridpoint)
    #####
    gridded_icp_counts = dict(zip(gridded_icp_keys, gridded_icp_vals ))

    # add new things from here to collected_coordinates
    collected_coordinates['gridded icp coordinates'] = gridded_icp_coordinates
    collected_coordinates['icp counts'] = icp_counts
    collected_coordinates['icp count list'] = icp_count_list

    return collected_coordinates, gridded_icp_counts

def analyzeCoordinates(num_legs, contras, ipsis, duty_factors, blspeeds, print_report=True):
    '''
    num_legs = number of COORDINATED legs (e.g. 6 for a tardigrade): sets the grid of ICP points
    '''

    params = setupParameters()

    ##### COMPARE OBSERVED COORDINATES WITH GRID OF ICP COORDINATES BASED ON LEG NUMBER #####
    #### For each 2D offset coordinate, get the closest point from the set of gridded ICP points
    # gridded ICP points = a grid of contra vs. ipsi intersections, based on the number of legs
    gridded_icp_coordinates = icpCoordinates(num_legs)
    offset_coordinates, coordinates3d = makeCoordinates(contras, ipsis, duty_factors)
    
    closest_icps = [closestPoint(point, gridded_icp_coordinates) for point in offset_coordinates]
    
    # Report info about the ICP point from the grid that has the most close points from the data
    icp_counts, icp_count_list = countIcps(closest_icps, offset_coordinates, print_report)
    top_intersection = icp_count_list[0][1]
    top_percent = np.round(icp_count_list[0][0] / len(offset_coordinates) * 100,1)
    if print_report:
        print('Overall top ICP coordinate: ' + formatPointAsString(top_intersection) )
        print('  with ' + str(icp_count_list[0][0]) + ' out of ' + str(len(offset_coordinates)) + ', ' + str(top_percent) + '% in this grid square\n')

    ############ CHOOSE ONE OF THESE TWO OPTIONS ############
    ######## Report percentage of contra vs ipsi intersections that are within a threshold distance of the top ICP grid intersection
    # best_icp, top_icp_percentage = findBestPoint(icp_lists.keys(), offset_coordinates, icp_threshold)
    ########### OR
    ######## OR Report maximum density of contra vs ipsi intersections #######
    icp_threshold = params['icp threshold']
    x_data = np.array([coord[0] for coord in offset_coordinates])
    y_data = np.array([coord[1] for coord in offset_coordinates])
    x_data = foldContra(x_data)   # (already folded by getOffsetProportions; makes sure for stored data)
    offset_coordinates = list(zip(x_data, y_data))
    coordinates3d = [(c, i, d) for (c, i), d in zip(offset_coordinates, duty_factors)]
    peak_x, peak_y = highestDensityPoint(x_data, y_data, fold_x=True, wrap_y=True)
    best_icp, top_icp_percentage = findBestPoint([(peak_x, peak_y)], offset_coordinates, icp_threshold, wrap_y=True)
    ##########################################################

    # what is the closest grid coordinate (ICP) to the highest density point?
    top_icp_gridpoint = closestPoint(best_icp,gridded_icp_coordinates)
    
    ### Also considering DUTY FACTOR to make point in THREE dimensions!
    mean_df = np.mean(duty_factors)
    # (duty factor is multiplied by 'duty factor weight' when measuring distances in 3D)
    weight = np.array([1, 1, params['duty factor weight']])
    weighted3d = np.asarray(coordinates3d, float) * weight
    best_3d = (peak_x, peak_y, mean_df)
    jnk, top_3d_percentage = findBestPoint([tuple(np.array(best_3d) * weight)], weighted3d, icp_threshold, wrap_y=True)

    # 2D coordination index: from the phase offsets only (no duty factor); ipsilateral distance wraps (0 = 1)
    distances_to_best_2d = offsetDistances(offset_coordinates, (peak_x, peak_y), wrap_y=True)

    # find mean distance to best_3d point = defines coordination index
    distances_to_best_3d = offsetDistances(weighted3d, np.array(best_3d) * weight, wrap_y=True)

    # print stuff out
    if print_report:

        # print('Best of the top: ') # comment this one on or off
        print('Finding highest density point:') # comment this one on or off
        print('   ' + str(top_icp_percentage) + '% of the ' + str(len(offset_coordinates)) + 
            ' offset intersections are within ' + str(icp_threshold) + ' of the highest density point: ' + formatPointAsString(best_icp))
        print('   The closest point on the ICP grid is ' + formatPointAsString(top_icp_gridpoint))

        print('\nWhen DUTY FACTOR also considered:')
        print('   ' + str(top_3d_percentage) + '% of the ' + str(len(offset_coordinates)) + 
              ' offset intersections AND duty factor are within ' + str(icp_threshold) + ' of the highest density point: ')
        print('   ' + formatPointAsString(best_3d))

        print('\n#### Coordination Index ##############')
        print('Mean distance to best 3D point: ', np.round(np.mean(distances_to_best_3d),3))
        print('3D coordination index:          ', 1-np.round(np.mean(distances_to_best_3d),3))
        print('2D coordination index (offsets only):', 1-np.round(np.mean(distances_to_best_2d),3))
        print('######################################\n')
    
    ### collect the data to return
    analyzed_coordinates = {}
    analyzed_coordinates['icp threshold'] = icp_threshold
    analyzed_coordinates['num analyzed steps'] = len(contras)
    analyzed_coordinates['mean duty factor in analyzed steps'] = mean_df
    analyzed_coordinates['mean bodylength speed in analyzed steps'] = np.mean(blspeeds)
    analyzed_coordinates['best 2d point'] = formatPointAsString(best_icp)
    analyzed_coordinates['% steps near densest point'] = top_icp_percentage  # within icp threshold (0.15) of the densest 2D point
    analyzed_coordinates['top icp gridpoint'] = formatPointAsString(top_icp_gridpoint)
    analyzed_coordinates['% steps near densest 3d point'] = top_3d_percentage
    analyzed_coordinates['best 3d point'] = formatPointAsString(best_3d)
    analyzed_coordinates['mean dist to 3d point'] = np.round(np.mean(distances_to_best_3d),3)
    analyzed_coordinates['3d coordination index'] = 1-np.round(np.mean(distances_to_best_3d),3)
    analyzed_coordinates['mean dist to 2d point'] = np.round(np.mean(distances_to_best_2d),3)
    analyzed_coordinates['2d coordination index'] = 1-np.round(np.mean(distances_to_best_2d),3)
    return analyzed_coordinates

def coordinationPlots(collected_coordinates):
    params = setupParameters()
    coordinates3d = collected_coordinates['coordinates3d']
    duty_factors = collected_coordinates['duty factors']

    ## Look at heat maps of the 3D pairs (phase offsets and duty factor) # THIS WAS ON
    if params['make three heatmaps']:
        contras = [coordinates3d[i][0] for i in np.arange(len(coordinates3d))]
        ipsis = [coordinates3d[i][1] for i in np.arange(len(coordinates3d))]
        f = threeHeatMaps([duty_factors, contras, ipsis], ['Duty Factor', 'Contralateral','Ipsilateral'])
        plt.show()

    f = plt.figure(figsize=(7,6))
    ax = f.add_subplot([0.12, 0.12, 0.6, 0.78])
    dutyfactor_ax = f.add_subplot([0.72, 0.12, 0.2, 0.78])
    drawCoordinatedLegs(ax, dutyfactor_ax, collected_coordinates)
    plt.show()

def drawCoordinatedLegs(ax, dutyfactor_ax, collected_coordinates):
    '''
    draw the coordinated legs plot on axes you provide: heat map of contralateral vs.
    ipsilateral swing offsets (ax), and the distribution of duty factors (dutyfactor_ax)
    '''
    params = setupParameters()
    duty_factors = collected_coordinates['duty factors']
    plot_scatter = params['plot scatter']
    coordinated_legs = collected_coordinates['coordinated legs']
    icp_threshold = params['icp threshold']
    contras = collected_coordinates['contralateral phase offsets']
    ipsis = collected_coordinates['ipsilateral phase offsets']
    ax, tick_locations, tick_labels = plotOffsetHeatMap(ax, coordinated_legs, 
                                                        contras,
                                                        ipsis, 
                                                        icp_threshold, 
                                                        params['contra one side'], 'Grays')
    if params['plot grid']:
        ax = overlayGrid(ax, len(coordinated_legs))
    if params['plot top icp']:
        ax = plotPointCircle(ax, collected_coordinates['best 2d point'], icp_threshold)
    if plot_scatter:
        ax.scatter(contras,ipsis,s=10,c='m')

    # duty factor density on the right
    if plot_scatter:
        xs = np.zeros(len(duty_factors))
        dutyfactor_ax.scatter(xs,duty_factors,s=20,c='m')
    verticalDensityPlot(dutyfactor_ax, duty_factors, tick_locations, tick_labels)
    return ax, dutyfactor_ax

def specialLegs(collected_coordinates, gait_df, step_df, print_report, do_plots):

    params = setupParameters()
    coordination_threshold = params['coordination threshold']
    if print_report:
        print('\n##### Assessing coordination characteristics of special legs #####\n')
    special_legs = collected_coordinates['special legs']
    num_legs = collected_coordinates['num legs']

    ###### contra offsets and duty factors of special legs######
    comp_legs = special_legs[::-1] # legs on opposite sides of special legs
    offsets = []
    proportions = []
    dutyfactors = []

    for i, leg in enumerate(special_legs):
        ref_leg_events = step_df[step_df['legID'] == leg]['UpTime'].values
        comp_leg_events = step_df[step_df['legID'] == comp_legs[i]]['UpTime'].values
        ref_leg_dutyfactors = step_df[step_df['legID'] == leg]['duty'].values
        ref_leg_cruising = cruising(step_df[step_df['legID'] == leg])
        comp_leg_cruising = cruising(step_df[step_df['legID'] == comp_legs[i]])
        offsets, proportions, dutyfactors = getOffsets(offsets, proportions, dutyfactors, ref_leg_events, comp_leg_events,
                                                       ref_leg_dutyfactors, ref_leg_cruising, comp_leg_cruising)
    
    # if a proportion is > 0.5, replace with 1-proportion
    special_leg_offset_proportions = [1-x if x > 0.5 else x for x in proportions]

    ##################### Assessing coordination characteristics of SPECIAL LEGS ####################
    ### Get vector of swinging legs for each frame in this clip
    up_legs = gait_df['swinging_leg'].values
    up_legs = gaitFunctions.replaceNanNone(up_legs)

    ###### swing overlap between special leg and a coordinated (usually anterior contralateral)
    # NOT DONE IF species is HUMAN!
    coordinated_leg_candidates = []
    special_collected_coordinates = {}
    special_collected_coordinates['special leg contralateral phase offsets'] = special_leg_offset_proportions
    special_collected_coordinates['special leg duty factors'] = dutyfactors

    if collected_coordinates['species'] != 'human': 

        # For each swing of a special leg, what proportion of that swing is a 'coordinated leg' also swinging?
        special_coordinated_proportions = [np.array([]) for _ in range(len(special_legs))]
        # pat = []
        for i, leg in enumerate(special_legs):

            # Get coordinated leg
            coordinated_leg = getCoordinatedLeg(leg, num_legs)

            # For each swing of this leg (in a cruising step), get proportion of that swing where another leg
            # is swinging (counting only swings of that leg in its cruising steps)
            swing_together_proportions = gaitFunctions.getCoordinatedSwings(cruisingSwingsOnly(up_legs, gait_df, step_df, [leg, coordinated_leg]),
                                                                            leg, coordinated_leg)
            coordinated_leg_candidates.append(coordinated_leg)
            special_coordinated_proportions[i] = swing_together_proportions

        # Add special leg coordination parameters to output dictionary (collected_coordinates)
        special_collected_coordinates['L special leg'] = special_legs[0]
        special_collected_coordinates['R special leg'] = special_legs[1]
        special_collected_coordinates['Coordinated leg for L'] = coordinated_leg_candidates[0]
        special_collected_coordinates['Coordinated leg for R'] = coordinated_leg_candidates[1]
        special_collected_coordinates['Special leg coordination threshold'] = coordination_threshold
        special_collected_coordinates['L: proportions of overlap for each swing'] = special_coordinated_proportions[0]
        special_collected_coordinates['R: proportions of overlap for each swing'] = special_coordinated_proportions[1]
    
    return special_collected_coordinates

def analyzeSpecialLegCoordination(species, special_phase_offsets, special_duty_factors, 
                                  left_proportions, right_proportions, print_report):
    
    params = setupParameters()
    coordination_threshold = params['coordination threshold']
    contra_duty_threshold = params['contra duty threshold']

    ### Analyze phase offsets and duty factors to get common points ### 
    # identify highest density point
    peak_x, peak_y = highestDensityPoint(foldContra(special_phase_offsets), special_duty_factors, fold_x=True)

    if peak_y > 0:
        # Report percentage of contra vs. dutyfactor points that are within a threshold distance of the highest density point
        contra_duty_threshold = params['contra duty threshold']
        best_point, top_point_percentage = findBestPoint([(peak_x, peak_y)], list(zip(special_phase_offsets, special_duty_factors)), contra_duty_threshold)
    else:
        print('No point with top percentage for special legs - all are equivalent')
        print('phase offsets:', special_phase_offsets)
        print('duty factors:', special_duty_factors)
        top_point_percentage = 1 / len(special_phase_offsets) * 100
        
    if print_report:
        print('\n' + str(top_point_percentage) + '% of the ' + str(len(special_phase_offsets)) + 
            ' points are within ' + str(contra_duty_threshold) + ' of the top contra-offset vs. duty factor point:')
        print('   ' +  formatPointAsString((peak_x, peak_y)))
        print()

    ''' prepare dataframe for saving '''
    special_analyzed_coordinates = {}
    special_analyzed_coordinates['special leg num analyzed steps'] = len(special_phase_offsets)
    special_analyzed_coordinates['contra offset vs duty factor top point'] = formatPointAsString((peak_x, peak_y))
    special_analyzed_coordinates['threshold distance to top point'] = contra_duty_threshold
    special_analyzed_coordinates['special leg coordination consistency index'] = top_point_percentage / 100 # closeness to top contra offset x duty factor point

    ### analyze coordinated swings between special legs and a coordinated leg ###
    jnk, special_legs = gaitFunctions.getLegLists(species, print_report)
    num_legs = len(jnk) + len(special_legs)

    coordinated_legs = [getCoordinatedLeg(leg, num_legs) for leg in special_legs]

    pat = []
    sides = ['left','right']

    for i, side in enumerate([left_proportions, right_proportions]):
        # Percent of swinging together above threshold:
        # For all swings of reference leg, report % of swings where coordinated leg is also swinging, above a threshold
        side = np.asarray(side, dtype=float)
        above_threshold = np.where(side >= coordination_threshold)[0]
        percent_above_threshold = np.round(len(above_threshold) / len(side) * 100,1) if len(side) else np.nan
        pat.append(percent_above_threshold)

        if print_report:
            print(str(percent_above_threshold) + '% of ' + sides[i] + ' swings have ' + coordinated_legs[i] + ' swinging at a threshold of ' + str(coordination_threshold))

    # calculate total proportion of swings where swinging together is above the threshold
    total_proportions = np.concatenate([left_proportions, right_proportions])
    total_above_threshold = np.where(total_proportions >= coordination_threshold)[0]
    total_percent_above_threshold = (np.round(len(total_above_threshold) / len(total_proportions) * 100,1)
                                     if len(total_proportions) else np.nan)
    if print_report:
        print(str(total_percent_above_threshold) + '% of special leg swings also have their coordinated leg swinging at a threshold of ' + str(coordination_threshold))

    special_analyzed_coordinates['special leg coordinated swing index'] = total_percent_above_threshold / 100
    special_analyzed_coordinates['L: # of swings analyzed for coordination'] = len(left_proportions)
    special_analyzed_coordinates['R: # of swings analyzed for coordination'] = len(right_proportions)
    special_analyzed_coordinates['special leg num analyzed steps'] = len(left_proportions) + len(right_proportions)
    special_analyzed_coordinates['L: % of swings with other leg also swinging above the coordination threshold'] = pat[0]
    special_analyzed_coordinates['R: % of swings with other leg also swinging above the coordination threshold'] = pat[1]

    return special_analyzed_coordinates

def plotSpecialLegs(special_collected_coordinates, special_analyzed_coordinates):
    f, ax = plt.subplots(1,1,figsize=(6,6))
    drawSpecialLegs(ax, special_collected_coordinates, special_analyzed_coordinates)
    plt.show()

def drawSpecialLegs(ax, special_collected_coordinates, special_analyzed_coordinates):
    ''' draw the special legs plot (contralateral offset vs. duty factor) on an axes you provide '''
    params = setupParameters()
    contras = special_collected_coordinates['special leg contralateral phase offsets']
    dutyfactors = special_collected_coordinates['special leg duty factors']
    circlecenter = special_analyzed_coordinates['contra offset vs duty factor top point']
    contra_duty_threshold = special_analyzed_coordinates['threshold distance to top point']
    ax = heatmapOffsetDutyfactor(contras, dutyfactors, ax=ax)
    ax = plotPointCircle(ax, circlecenter, contra_duty_threshold)
    if params['plot scatter']:
        ax.scatter(contras, dutyfactors, s=15, c='m')
    return ax
    
def printDict(my_dict):
    # print out data to see what is up
    for k in my_dict.keys():
        print(k, my_dict[k], '\n')

def getOffsetProportions(step_df, coordinated_legs):
    params = setupParameters()
    # print('##### Assessing coordination between coordinated legs #####\n')
    ### from coordinated legs, get contra offsets, ipsi offsets, and duty factors
    ### Define ipsi and contra relationships, based on coordinated legs.
    #     e.g. ipsi of L3 is L2, contra of L3 is R3
    # if the 'firstlast' parameter is True, then we also consider the offset between the first leg and the last leg
    
    ipsi_legs, contra_legs = gaitFunctions.getOffsetRelationships(coordinated_legs, params['firstlast'])
    
    ### for each step of the coordinated legs, get phase offsets for ipsi & contra, duty factors, and speed
    contra_swing_offset_proportions, ipsi_swing_offset_proportions, duty_factors, bodylength_speeds = getOffsetCoordinates(step_df, ipsi_legs, contra_legs)
    
    ### for contralateral offsets, just consider from one side
    # that is, if the offset is > 0.5, set the offset to 1-offset
    if params['contra one side']:
        # print(' *** converting contralateral offsets so all are between 0 and 0.5 *** ')
        # for some wiggle room on the plots 
        # fold exactly at 1/2: an offset of x from the left leg is an offset of 1-x from the right leg,
        # so every contralateral offset is stored in [0, 1/2]. (Folding only above 1/2 + 1/(2*legs)
        # left some steps on the far side of 1/2 and biased the density peak and distances near 1/2.)
        contra_swing_offset_proportions = list(foldContra(contra_swing_offset_proportions))

    # print('Made it to bottom of getOffsetProportions') # TESTING
    return contra_swing_offset_proportions, ipsi_swing_offset_proportions, duty_factors, bodylength_speeds

def makeCoordinates(contra_proportions, ipsi_proportions, duty_factors):
    offset_coordinates = [(contra_proportions[i], ipsi) for i, ipsi in enumerate(ipsi_proportions)] 
    coordinates3d = [(offset_coordinates[i][0], offset_coordinates[i][1], dutyfactor) 
                        for i, dutyfactor in enumerate(duty_factors)]
    return offset_coordinates, coordinates3d

def cruisingSwingsOnly(up_legs, gait_df, step_df, legs):
    '''
    up_legs (the swinging legs in each frame, e.g. 'L2_R4'), keeping each of these legs
    only in frames that are in the swing of one of its cruising steps
    '''
    if 'frametimes' not in gait_df.columns:
        return up_legs
    times = gait_df['frametimes'].values.astype(float)
    up_legs = [str(frame) for frame in up_legs]
    for leg in legs:
        leg_steps = step_df[step_df['legID'] == leg]
        is_cruising = cruising(leg_steps)
        if is_cruising.all():
            continue
        keep = np.zeros(len(times), dtype=bool)
        for up, swing in zip(leg_steps['UpTime'].values[is_cruising], leg_steps['swing'].values[is_cruising]):
            if np.isfinite(swing):
                keep |= (times >= up - 1e-6) & (times < up + swing - 1e-6)
        up_legs = [frame if keep[i] else '_'.join(x for x in frame.split('_') if x != leg)
                   for i, frame in enumerate(up_legs)]
    return np.array(up_legs, dtype=object)

def getOffsets(offsets, proportions, dutyfactors, ref_leg_events, comp_leg_events, ref_leg_dutyfactors,
               ref_leg_cruising=None, comp_leg_cruising=None):
    # code based on gaitFunctions.offsetsForLegEvents
    # ref_leg_cruising, comp_leg_cruising: True for steps that can be used (default: all)
    for i, ref_event in enumerate(ref_leg_events[:-1]):
        if ref_leg_cruising is not None and not ref_leg_cruising[i]:
            continue
        next_ref_event = ref_leg_events[i+1]
        next_comp_idx = np.where(comp_leg_events>ref_event)[0]

        if len(next_comp_idx) > 0 and (comp_leg_cruising is None or comp_leg_cruising[next_comp_idx[0]]):
            next_comp_event = comp_leg_events[next_comp_idx[0]]
            ref_cycle = next_ref_event-ref_event
            comp_event_offset = next_comp_event-ref_event
            comp_event_phase_proportion = comp_event_offset / ref_cycle

            if comp_event_offset <= ref_cycle: 
                offsets.append(comp_event_offset)
                proportions.append(comp_event_phase_proportion)
                dutyfactors.append(ref_leg_dutyfactors[i])

    return offsets, proportions, dutyfactors

def countIcps(closest_icps, offset_coordinates, print_report=True):
    # make dictionary where key = ICP coordinate from the grid, value = list of closest offset coordinates from the data
    icp_lists = {} # could do dictionary comprehension instead of the loops below
    for i,point in enumerate(closest_icps):
        if point in icp_lists.keys():
            icp_lists[point].append(offset_coordinates[i])
        else:
            icp_lists[point] = [offset_coordinates[i]]
    
    icp_counts = {point: len(icp_lists[point]) for point in icp_lists.keys()}
    icp_count_list = sorted( ((v,k) for k,v in icp_counts.items()), reverse=True) 

    if print_report:
        print()
        print('Counts of offset points within each grid square:')
        for count_point in icp_count_list:
            count = count_point[0]
            point = count_point[1]
            x_val = np.round(point[0],3)
            y_val = np.round(point[1],3)
            print('  ' + str(count) + ' (' + str(x_val) + ', ' + str(y_val) + ')')
        print()

    return icp_counts, icp_count_list

def formatPointAsString(point):
    formatted_coordinates = [str(np.round(coordinate,3)) for coordinate in point]
    formatted_point = '(' + ', '.join(formatted_coordinates) + ')'
    return formatted_point

def foldContra(x):
    ''' fold contralateral offsets into [0, 1/2] (x and 1-x are the same left-right relationship) '''
    x = np.mod(np.asarray(x, dtype=float), 1)
    return np.where(x > 0.5, 1 - x, x)

def offsetDistances(points, target, wrap_y=True):
    '''
    distances from each point to target, for (folded contralateral offset, ipsilateral offset, ...) points.
    Contralateral offsets must already be folded into [0, 1/2]; plain differences are then correct
    (the distance to a mirrored copy is never shorter).
    Ipsilateral offsets are phases, so 0 and 1 are the same: their difference wraps (wrap_y=True).
    Any further columns (e.g. duty factor) are ordinary numbers.
    '''
    d = np.abs(np.asarray(points, dtype=float) - np.asarray(target, dtype=float))
    if d.ndim == 1:
        d = d[np.newaxis, :]
    if wrap_y:
        d[:, 1] = np.mod(d[:, 1], 1)
        d[:, 1] = np.minimum(d[:, 1], 1 - d[:, 1])
    return np.sqrt(np.sum(d ** 2, axis=1))

def offsetDensity(x_data, y_data, X, Y, fold_x=False, wrap_y=False):
    '''
    Gaussian KDE of (x, y) evaluated at grid points X, Y, without edge bias:
      fold_x: x is a folded contralateral offset in [0, 1/2]; data are reflected at 0 and at 1/2
      wrap_y: y is a phase in [0, 1]; data wrap around (0 = 1)
    The bandwidth comes from the observed data only, so it matches an ordinary gaussian_kde.
    '''
    kernel = stats.gaussian_kde(np.vstack([x_data, y_data]))
    x_images = [X, -X, 1 - X] if fold_x else [X]
    y_images = [Y, Y - 1, Y + 1] if wrap_y else [Y]
    Z = np.zeros(X.shape)
    for xi in x_images:
        for yi in y_images:
            Z += kernel.evaluate(np.vstack([xi.ravel(), yi.ravel()])).reshape(X.shape)
    return Z

def highestDensityPoint(x_data, y_data, fold_x=False, wrap_y=False):
    # totally cribbed this from AI answer on Google Search. Feel somewhat guilty about it. 
    # Googled: "python find highest density in set of points"
    x_data = np.array(x_data, dtype=float)
    y_data = np.array(y_data, dtype=float)
    xy = np.vstack([x_data, y_data])
    try:
        kernel = stats.gaussian_kde(xy)
    except (np.linalg.LinAlgError, ValueError):
        print(' *** Cannot calculate gaussian kernal for special leg data ***\n')
        print(' *** Setting best point as mean ***\n')
        print('x data:', x_data)
        print('mean x', np.mean(x_data))
        print()
        print('y data:', y_data)
        print('mean y', np.mean(y_data))
        return (np.mean(x_data), np.mean(y_data))

    ##### Evaluate the density on a grid
    # Create a fine grid for evaluation, covering the data (and a little beyond)
    x_pad = max(0.05, 0.1 * np.ptp(x_data))
    y_pad = max(0.05, 0.1 * np.ptp(y_data))
    x_grid = np.linspace(x_data.min() - x_pad, x_data.max() + x_pad, 100)
    y_grid = np.linspace(y_data.min() - y_pad, y_data.max() + y_pad, 100)
    if fold_x:   # folded contralateral offsets live in [0, 1/2]
        x_grid = np.linspace(0, 0.5, 101)
    if wrap_y:   # ipsilateral offsets are phases in [0, 1)
        y_grid = np.linspace(0, 1, 200, endpoint=False)
    X, Y = np.meshgrid(x_grid, y_grid)

    # Evaluate the KDE on the grid points (reflected / wrapped so there is no edge bias)
    Z = offsetDensity(x_data, y_data, X, Y, fold_x=fold_x, wrap_y=wrap_y)

    ##### Find the maximum density and its coordinates
    max_density_index = np.argmax(Z)
    # Convert 1D index back to 2D coordinates using numpy.unravel_index
    max_density_coords_index = np.unravel_index(max_density_index, Z.shape)

    # Get the coordinates of the highest density point
    peak_x = X[max_density_coords_index]
    peak_y = Y[max_density_coords_index]
    # peak_density = Z[max_density_coords_index] # do not really need this . . . 

    return peak_x, peak_y

def plotPointCircle(ax, point, threshold, circcolor = 'r'):
    # print('plotting circle', point) # 
    try:
        point = eval(point)
    except:
        point = point
    circle1 = plt.Circle(point, threshold, color=circcolor, fill=False, linestyle = 'dashed', linewidth = 1)
    ax.add_patch(circle1)
    return ax

def findBestPoint(target_points, sample_points, threshold, wrap_y=False):
    # given a set of target_points
    # find the single target point (best_target) within that set that has best % of sample_points within a threshold distance
    # ... see highestDensityPoint here for finding the single point of highest density given a set of coordinates
    samples = np.asarray(sample_points, dtype=float)
    best_target, match_percentage = target_points[0], 0.0  # (0% if no sample is close to any target)
    for target in target_points:
        if wrap_y:
            distances_to_target = offsetDistances(samples, target, wrap_y=True)
        else:
            distances_to_target = np.linalg.norm(samples - np.asarray(target, dtype=float), axis=1)
        threshold_percentage = np.round(np.count_nonzero(distances_to_target <= threshold) / len(samples) * 100, 1)
        if threshold_percentage > match_percentage:
            best_target = target
            match_percentage = threshold_percentage
    return best_target, match_percentage

def getOffsetCoordinates(step_df, ipsi_legs, contra_legs):
    # code modified from swingTimingProportions in gaitFunctions to get paired offsets (contra and ipsi) for each step

    ipsi_swing_offset_proportions = []
    contra_swing_offset_proportions = []
    duty_factors = []
    bodylength_speeds = []

    median_bodylength = np.median(step_df['average_critter_length'].values) # in pixels

    left_out = []

    # for each leg, get ipsi offsets, contra offsets, and duty factors for each step
    # (steps of the reference leg taken while cruising, compared with the next swings of the
    #  other legs, only if those are in cruising steps too)
    for ref_leg in ipsi_legs.keys():

        ref_steps = step_df[step_df['legID'] == ref_leg]
        ref_steps = ref_steps[cruising(ref_steps)]
        ref_leg_swings = ref_steps['UpTime'].values
        anterior_steps = step_df[step_df['legID'] == ipsi_legs[ref_leg]]
        opposite_steps = step_df[step_df['legID'] == contra_legs[ref_leg]]
        anterior_leg_swings, anterior_cruising = anterior_steps['UpTime'].values, cruising(anterior_steps)
        opposite_leg_swings, opposite_cruising = opposite_steps['UpTime'].values, cruising(opposite_steps)
        ref_leg_dutyfactors = ref_steps['duty'].values
        ref_leg_gaitcycles = ref_steps['gait'].values
        ref_leg_speeds = ref_steps['speed_during_step'].values # in pixels / sec

        reflegdata = False

        for i, ref_swing in enumerate(ref_leg_swings):#[:-1]):

            # next_ref_swing = ref_leg_swings[i+1]
            next_ant_idx = np.where(anterior_leg_swings>ref_swing)[0]
            next_opp_idx = np.where(opposite_leg_swings>ref_swing)[0]
            
            # record only if the next swings of the other two legs are also in cruising steps
            if (len(next_ant_idx) > 0 and len(next_opp_idx) > 0 and
                    anterior_cruising[next_ant_idx[0]] and opposite_cruising[next_opp_idx[0]]):
               
                next_ant_swing = anterior_leg_swings[next_ant_idx[0]]
                next_opp_swing = opposite_leg_swings[next_opp_idx[0]]
                
                ref_cycle = ref_leg_gaitcycles[i]
                # ref_cycle = next_ref_swing-ref_swing
                
                # get offsets in time units
                ant_swing_offset = next_ant_swing-ref_swing
                opp_swing_offset = next_opp_swing-ref_swing
                # print(ref_leg, ref_cycle, ant_swing_offset, opp_swing_offset) # testing
                
                # convert offsets to proportion of phase by dividing by gait cycle
                ant_swing_phase_proportion = ant_swing_offset / ref_cycle
                opp_swing_phase_proportion = opp_swing_offset / ref_cycle
                
                # compare offset to cycle, or proportion to 1
                if ant_swing_offset <= ref_cycle and opp_swing_offset < ref_cycle:
                    ipsi_swing_offset_proportions.append(ant_swing_phase_proportion) 
                    contra_swing_offset_proportions.append(opp_swing_phase_proportion)
                    duty_factors.append(ref_leg_dutyfactors[i])
                    bodylength_speeds.append(ref_leg_speeds[i] / median_bodylength)
                    reflegdata = True
                    # print(ref_leg, ref_cycle, ant_swing_offset, opp_swing_offset, ref_leg_dutyfactors[i]) # testing
        
        # done with this leg ... make sure it has data
        if reflegdata == False:
            left_out.append(ref_leg)

    if len(duty_factors) == 0:
        raise ValueError('no cruising steps with offsets to the anterior and contralateral legs')
    if left_out:
        print('    (no usable cruising steps for ' + ', '.join(left_out) + ': left out)')
    return contra_swing_offset_proportions, ipsi_swing_offset_proportions, duty_factors, bodylength_speeds

def verticalDensityPlot(ax, data,  tick_locations, tick_labels):
    sns.kdeplot(y=data, ax=ax, color='gray', fill=True)
    ax.set_yticks(tick_locations, tick_labels)
    ax.set_xticks([])
    ax.set_xlabel('')
    for side in ['top','right','bottom']:
        ax.spines[side].set_visible(False)
    ax.set_ylabel('Duty Factor', fontsize=14)
    return ax

def threeHeatMaps(data,labels):
    f,(ax1,ax2,ax3) = plt.subplots(1,3,figsize=(9,3), constrained_layout=True)
    ax1 = plotHeatMap(ax=ax1, xdata=data[0], ydata=data[1])
    ax2 = plotHeatMap(ax=ax2, xdata=data[0], ydata=data[2])
    ax3 = plotHeatMap(ax=ax3, xdata=data[1], ydata=data[2])
    for ax in [ax1,ax2]:
        ax.set_xlabel(labels[0])
    for ax in [ax2,ax3]:
        ax.set_ylabel(labels[2])
    ax3.set_xlabel(labels[1])
    ax1.set_ylabel(labels[1])
    for ax in [ax1,ax2,ax3]:
        ax.set_xlim([0,1])
        ax.set_ylim([0,1])
        ax.set_aspect('equal', adjustable='box')
    return f

def plotHeatMap(ax, xdata, ydata, levels = 50, fill=True, colormap = 'Grays', thresh=0):
    cmap = plt.get_cmap(colormap) 
    ax_background = cmap(0)

    ax = sns.kdeplot(ax=ax, x=xdata, y=ydata, fill=fill, cmap=cmap, thresh=thresh, levels=levels)
    ax.set_facecolor(ax_background)
    return ax

def plotOffsetHeatMap(ax, coordinated_legs, contra_swing_offset_proportions, ipsi_swing_offset_proportions, threshold,
                      contra_one_side=True, colormap_name='Grays', center=None, half_width=0.5):
    '''
    Heat map of contralateral vs. ipsilateral swing-onset offsets.
    contra_one_side: fold contralateral offsets into [0, 1/2] (x and 1-x are the same relationship)
    center: draw the folded density mirrored about 1/2, with the x axis from 1/2 - half_width
            to 1/2 + half_width, so a cloud near 1/2 is shown whole (default: params['center contra'])
    The density is a Gaussian KDE reflected at 0 and 1/2 and wrapped in the ipsilateral direction,
    so there is no edge bias at 1/2 or at 0/1 (same density as highestDensityPoint).
    '''
    if center is None:
        center = setupParameters()['center contra']
    stepsize = 1/len(coordinated_legs)
    halfstepsize = stepsize/2
    cmap = plt.get_cmap(colormap_name)

    ipsis = np.mod(np.asarray(ipsi_swing_offset_proportions, dtype=float), 1)
    if contra_one_side:
        contras = foldContra(contra_swing_offset_proportions)
        if center:
            xlims = [0.5 - half_width, 0.5 + half_width]
        else:
            xlims = [0 - halfstepsize, 0.5 + halfstepsize]
        x_grid = np.linspace(xlims[0], xlims[1], 201)
        y_grid = np.linspace(0 - halfstepsize, 1 + halfstepsize, 241)
        X, Y = np.meshgrid(x_grid, y_grid)
        # evaluate the folded density at the folded position of each grid point (mirror image beyond 1/2)
        Z = offsetDensity(contras, ipsis, foldContra(X), np.mod(Y, 1), fold_x=True, wrap_y=True)
    else:
        contras = np.mod(np.asarray(contra_swing_offset_proportions, dtype=float), 1)
        xlims = [0 - halfstepsize, 1 + halfstepsize]
        x_grid = np.linspace(xlims[0], xlims[1], 241)
        y_grid = np.linspace(0 - halfstepsize, 1 + halfstepsize, 241)
        X, Y = np.meshgrid(x_grid, y_grid)
        # both offsets are phases: wrap in both directions
        kernel = stats.gaussian_kde(np.vstack([contras, ipsis]))
        Z = np.zeros(X.shape)
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                Z += kernel.evaluate(np.vstack([np.mod(X, 1).ravel() + dx, np.mod(Y, 1).ravel() + dy])).reshape(X.shape)

    ax.contourf(X, Y, Z, levels=50, cmap=cmap)
    ax.set_facecolor(cmap(0))

    tick_locations, tick_labels = getFractionTicks(len(coordinated_legs))
    ax.set_xticks(tick_locations, tick_labels)
    ax.set_yticks(tick_locations, tick_labels)

    ax.set_xlabel('Contralateral Offset', fontsize=14)
    ax.set_ylabel('Ipsilateral Offset', fontsize=14)
    ax.set_xlim(xlims)
    ax.set_ylim([0-halfstepsize, 1+halfstepsize])
    ax.set_aspect('equal', adjustable='box')
    ax.set_title('Coordinated Legs', fontsize=16)

    return ax, tick_locations, tick_labels

def overlayGrid(ax, num_legs, linecol = 'g'):
    stepsize = 1/num_legs
    halfstepsize = stepsize/2
    for i in np.arange(0, 1+stepsize, stepsize):
        ax.plot([0-halfstepsize, 1+halfstepsize], [i-halfstepsize, i-halfstepsize], linewidth=1, color=linecol)
        ax.plot([i-halfstepsize, i-halfstepsize], [0-halfstepsize, 1+halfstepsize], linewidth=1, color=linecol)
    return ax

def getFractionTicks(num_legs):

    # Define the numerical locations for the ticks
    tick_locations = [x/num_legs for x in np.arange(num_legs+1)]

    # get the labels
    if num_legs == 2:
        tick_labels = [0, r'$\frac{1}{2}$', 1]
    elif num_legs == 4:
        tick_labels = [0, r'$\frac{1}{4}$', r'$\frac{1}{2}$',
                    r'$\frac{3}{4}$', 1]
    elif num_legs == 6:
        tick_labels = [0, r'$\frac{1}{6}$', r'$\frac{1}{3}$',
                    r'$\frac{1}{2}$', r'$\frac{2}{3}$',
                    r'$\frac{5}{6}$', 1]
    elif num_legs == 8:
        tick_labels = [0, r'$\frac{1}{8}$', r'$\frac{1}{4}$',
                    r'$\frac{3}{8}$', r'$\frac{1}{2}$',
                    r'$\frac{5}{8}$', r'$\frac{3}{4}$',
                    r'$\frac{7}{8}$', 1]
    else:
        print('Do not know how many legs to label')
        tick_labels = [str(x) for x in tick_locations]
    return tick_locations, tick_labels

def icpCoordinates(leg_number):
    '''
    Docstring for icpCoordinates
    
    :param leg_number: number of legs in the critter

    Output: matrix of tuples = fraction coordinates for that leg number
    '''

    increment = 1/leg_number
    start = - leg_number / 2
    mat_size = leg_number + 1
    fractions = [x*increment for x in np.arange(mat_size)]

    xcoords = np.array(fractions * mat_size)
    ycoords = np.zeros(len(xcoords))

    start_ind = 0
    for x in np.arange(mat_size):
        ycoords[start_ind:start_ind+mat_size] = fractions[x]
        start_ind += mat_size
    
    gridded_icp_coordinates = list(zip(xcoords,ycoords))
    return gridded_icp_coordinates

def closestPoint(point,coordinates):
    distances = np.linalg.norm(np.asarray(coordinates, dtype=float) - np.asarray(point, dtype=float), axis=1)
    return coordinates[int(np.argmin(distances))]

#### functions for special legs

def heatmapOffsetDutyfactor(single_side_proportions, dutyfactors, colormap_name = 'Grays', ax=None):

    cmap = plt.get_cmap(colormap_name) 
    ax_background = cmap(0)   

    if ax is None:
        f,ax = plt.subplots(1,1,figsize=(6,6))
    ax = sns.kdeplot(ax=ax, x=single_side_proportions, y=dutyfactors, 
                    fill=True, cmap=colormap_name, thresh=0, levels=50, warn_singular=False)
    # ax.scatter(contra_swing_offset_proportions, ipsi_swing_offset_proportions) # testing

    ax.set_xlabel('Contralateral Offset', fontsize=14)
    ax.set_ylabel('Duty Factor', fontsize=14)
    ax.set_xlim([0, 0.55])
    ax.set_ylim([0, 1])
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor(ax_background)
    ax.set_title('Special Legs', fontsize=16)

    return ax

def getCoordinatedLeg(special_leg, num_legs):

    num_lateral_legs = int(num_legs/2)
    segment = int(special_leg[1])

    if 'L' in special_leg:
        coordinated_side = 'R'
    else:
        coordinated_side = 'L'

    if segment == 1:
        try:
            coordinated_leg = coordinated_side + str(2)
        except:
            sys.exit('Cannot find a coordinated leg for ' + special_leg)
    else:
        try:
            coordinated_leg = coordinated_side + str(segment-1)
        except:
            sys.exit('Cannot find a coordinated leg for ' + special_leg)

    # print('coordinated leg is ' + coordinated_leg) testing
    return coordinated_leg

#### rear pair (special legs), version 2 ####
# Additions (Dec 2026); the functions above are unchanged. Differences from specialLegs():
#   - each left-leg cycle is used once (left leg = reference), instead of L->R and R->L,
#     which count nearly every cycle twice
#   - cycles in which the other leg swings 0 or 2+ times are kept and counted as 1:1
#     failures (getOffsets drops the 0 case and keeps only the first of 2+)
#   - cycles longer than max_gap_factor x the median cycle (pauses) are skipped, and so are
#     cycles where the other leg is not tracked before and after (clip edges)
#   - duty factor on the heat map is the mean of the two legs in that cycle
#   - consistency is PPC of the unfolded offset (0 for unrelated legs, whatever the number
#     of cycles; failures count as zero vectors), not the share of points near the peak,
#     whose chance level is about 0.4 and which falls as duty factor varies
#   - the offset x duty plane is tied to the Anderson et al. 2024 stand / step / hop
#     categories: for legs with swing lengths 1-dL and 1-dR and offset phi, the time
#     both swing (hop) and both stand follows from the geometry (pairStateFractions)

def pairCycles(ref_ups, ref_downs, other_ups, other_downs, max_gap_factor=2.0):
    '''
    One row per cycle of the reference leg (swing onset to swing onset):
      t0, cycle, n_other (swing onsets of the other leg in the cycle), phi (its phase if
      exactly one, else nan), duty_ref, duty_other (cycle of the other leg starting at that
      swing onset, if complete), duty_pair (mean of the two)
    '''
    ref_ups, other_ups = np.sort(np.asarray(ref_ups, float)), np.sort(np.asarray(other_ups, float))
    ref_downs, other_downs = np.sort(np.asarray(ref_downs, float)), np.sort(np.asarray(other_downs, float))
    rows = []
    if len(ref_ups) < 2 or len(other_ups) < 2:
        return pd.DataFrame(columns=['t0', 'cycle', 'n_other', 'phi', 'duty_ref', 'duty_other', 'duty_pair'])
    gap = max_gap_factor * np.median(np.diff(ref_ups))

    def duty(ups, downs, t0, t1):
        d = downs[(downs > t0) & (downs < t1)]
        return (t1 - d[0]) / (t1 - t0) if len(d) == 1 else np.nan

    for t0, t1 in zip(ref_ups[:-1], ref_ups[1:]):
        if t1 - t0 > gap or t0 < other_ups[0] or t1 > other_ups[-1]:
            continue
        inside = other_ups[(other_ups >= t0) & (other_ups < t1)]
        phi = (inside[0] - t0) / (t1 - t0) if len(inside) == 1 else np.nan
        d_ref = duty(ref_ups, ref_downs, t0, t1)
        d_oth = np.nan
        if len(inside) == 1:
            nxt = other_ups[other_ups > inside[0]]
            if len(nxt) and nxt[0] - inside[0] <= gap:
                d_oth = duty(other_ups, other_downs, inside[0], nxt[0])
        rows.append((t0, t1 - t0, len(inside), phi, d_ref, d_oth, np.nanmean([d_ref, d_oth]) if np.isfinite([d_ref, d_oth]).any() else np.nan))
    return pd.DataFrame(rows, columns=['t0', 'cycle', 'n_other', 'phi', 'duty_ref', 'duty_other', 'duty_pair'], dtype=float)

def pairStateFractions(phi, duty_ref, duty_other, n=400):
    '''
    Fractions of one cycle with both legs down (stand), one swinging (step) and both
    swinging (hop), for a reference leg that swings from 0 to 1-duty_ref and another leg
    that swings from phi to phi+1-duty_other (mod 1). Works on arrays.
    '''
    phi, dr, do = np.broadcast_arrays(np.asarray(phi, float), np.asarray(duty_ref, float), np.asarray(duty_other, float))
    t = (np.arange(n) + 0.5) / n
    sw_r = t[None, :] < (1 - dr.ravel()[:, None])
    sw_o = ((t[None, :] - phi.ravel()[:, None]) % 1) < (1 - do.ravel()[:, None])
    hop, stand = (sw_r & sw_o).mean(1), (~sw_r & ~sw_o).mean(1)
    bad = ~np.isfinite(phi.ravel() + dr.ravel() + do.ravel())
    hop[bad], stand[bad] = np.nan, np.nan
    return stand.reshape(phi.shape), (1 - hop - stand).reshape(phi.shape), hop.reshape(phi.shape)

def pairPPC(phi):
    ''' pairwise phase consistency (Vinck et al. 2010); nan phases (1:1 failures) count as zero vectors '''
    phi = np.asarray(phi, float)
    n = len(phi)
    if n < 2:
        return np.nan
    z = np.where(np.isfinite(phi), np.exp(2j * np.pi * np.nan_to_num(phi)), 0)
    return (np.abs(z.sum()) ** 2 - np.sum(np.abs(z) ** 2)) / (n * (n - 1))

def rearPairSummary(cycles, near=0.125):
    '''
    Summary of pairCycles() rows (one animal, or one clip): consistency (PPC), circular mean
    offset, folded median, share near antiphase / in-phase, 1:1 failures, median pair duty, and
    the stand / step / hop fractions the offsets and duties predict.
    '''
    c = cycles.astype({k: float for k in ('cycle', 'phi', 'duty_ref', 'duty_other', 'duty_pair') if k in cycles})
    out = {'n_cycles': len(c)}
    if len(c) == 0:
        return out
    ok = c.dropna(subset=['phi'])
    fold = foldContra(ok['phi'].values)
    z = np.exp(2j * np.pi * ok['phi'].values)
    out['lock_fail'] = 1 - len(ok) / len(c)
    out['ppc'] = pairPPC(c['phi'].values)
    out['offset_mean'] = (np.angle(z.mean()) / (2 * np.pi)) % 1 if len(ok) else np.nan
    out['offset_fold_median'] = np.median(fold) if len(ok) else np.nan
    out['near_antiphase'] = np.mean(fold >= 0.5 - near) if len(ok) else np.nan
    out['near_inphase'] = np.mean(fold <= near) if len(ok) else np.nan
    out['duty_pair'] = np.nanmedian(c['duty_pair']) if c['duty_pair'].notna().any() else np.nan
    full = ok.dropna(subset=['duty_ref', 'duty_other'])
    if len(full):
        st, sp, hp = pairStateFractions(full['phi'].values, full['duty_ref'].values, full['duty_other'].values)
        w = full['cycle'].values
        out['pred_stand'], out['pred_step'], out['pred_hop'] = [np.sum(x * w) / np.sum(w) for x in (st, sp, hp)]
    return out

def drawRearPairHeatmap(ax, phi, duty, weights=None, bins=(10, 12), duty_range=(0.2, 0.8),
                        cmap='Greys', boundaries=True, vmax=None):
    '''
    Heat map of folded contralateral offset (x, 0-1/2, folded at exactly 1/2) against pair duty
    factor (y), as a normalised 2D histogram (sums to 1; pass per-animal weights so that
    animals count equally). With boundaries=True, the two lines that bound the Anderson et
    al. 2024 categories are drawn, for two legs with the same duty factor d and folded
    offset phi:
      d > 1/2: some stand in every cycle; hop only where phi < 1 - d (left of the blue line)
      d < 1/2: some hop in every cycle; stand only where phi < d (left of the orange line)
    Both lines meet at (1/2, 1/2), the only point with pure stepping.
    '''
    x = foldContra(phi)
    H, xe, ye = np.histogram2d(x, duty, bins=bins, range=[[0, 0.5], list(duty_range)], weights=weights)
    H = H / H.sum() if H.sum() > 0 else H
    ax.pcolormesh(xe, ye, H.T, cmap=cmap, vmin=0, vmax=vmax, shading='flat')
    if boundaries:
        hi = np.linspace(0.5, max(duty_range[1], 0.5), 50)     # d > 1/2: hop boundary
        lo = np.linspace(min(duty_range[0], 0.5), 0.5, 50)     # d < 1/2: stand boundary
        ax.plot(1 - hi, hi, color='#257de0', lw=1.5)
        ax.plot(lo, lo, color='#f47230', lw=1.5)
        ax.axhline(0.5, color='#999999', lw=0.6, ls=':')
        kw = dict(fontsize=8, ha='center', va='center')
        ax.text(0.39, duty_range[1] - 0.04, 'stand + step\nno hop', color='#191919', **kw)
        ax.text(0.10, duty_range[1] - 0.04, 'stand + hop', color='#191919', **kw)
        ax.text(0.39, duty_range[0] + 0.05, 'hop + step\nno stand', color='#191919', **kw)
        ax.text(0.10, duty_range[0] + 0.05, 'hop + stand', color='#191919', **kw)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(*duty_range)
    ax.set_xlabel('Contralateral offset (folded)')
    ax.set_ylabel('Duty factor (mean of the pair)')
    return H, xe, ye

if __name__== "__main__":

    ##### When run on its own, gets the dataframe and species from a movie clip
    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])

    ### load data and get ready #####
    # make sure this clip has an excel file
    excel_file_exists, excel_filename = gaitFunctions.checkForExcel(movie_file)

    # get species from excel file for this clip
    species = gaitFunctions.getSpecies(movie_file)     

    # load the step_timing data into a dataframe        
    step_df = gaitFunctions.loadStepData(movie_file, excel_filename)

     # load the gait_styles data into a dataframe
    gait_df = gaitFunctions.loadGaitData(movie_file, excel_filename)

    # run the main function for coordination
    collected_coordinates = main(species, step_df, gait_df, do_plots=True, print_report=True)
    parameters = list(collected_coordinates.keys())
    values = [collected_coordinates[k] for k in parameters]
    coord_df = pd.DataFrame({'Parameters':parameters, 'Values':values})

    ### add coordination data to excel file ... 
    print('Adding coordination data to ' + excel_filename + '\n')
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
            coord_df.to_excel(writer, index=False, sheet_name='coordination')
