#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 09:17 2026

@author: iwoods

Lifted some of this code out of legAnimator.py for use in general step simulation

Given:
    duty factor
    ipsilateral offset
    contralateral offset

[option to plot things along the way]

Return: dictionary
    keys = frame times
    values = swinging legs for each frame time

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gaitFunctions import addNoise
import gaitFunctions
import plotStyles
import analyzeSteps
import sys
import seaborn as sns

def main(num_legs, contra, ipsi, duty, plot_step_icp=True, coordination_heatmap=True):
    
    offset_fuzziness = 0 # imperfections in offsets

    num_strides = 5
    step_period = 1
    step_period_buffer = 2
    strides_buffer = num_strides + step_period_buffer * step_period

    # ipsi_offsets = fractionsFromLegNum(num_legs)
    # contra_offsets = fractionsFromLegNum(num_legs)
    # duty_factors = fractionsFromLegNum(num_legs)

    simulation = getSimulation(num_legs, step_period, duty, ipsi, contra, offset_fuzziness, strides_buffer, fps=30)
    up_down_times, frame_times = loadSimulatedSteps(simulation)

    # get leg matrix: rows = each leg 0's (stand) 1's (swing); columns = each frame
    legs, leg_matrix = getLegMatrix(up_down_times, frame_times)

    # start showing things AFTER the buffer period (defined by step_period_buffer above)
    frames_buffer = step_period_buffer * simulation['fps']
    frame_times = frame_times[frames_buffer:]
    frame_times = frame_times-frame_times[0]
    leg_matrix = leg_matrix[:,frames_buffer:]

    up_legs = gaitFunctions.legMatrixToSwings(legs, leg_matrix)
    frames_swinging = dict(zip(frame_times, up_legs))
    pattern_list, coordinated_swing_patterns = gaitFunctions.coordinatedSwingPatterns(len(legs))
    coordinated_icps = gaitFunctions.getICPs(up_legs, coordinated_swing_patterns)
    # for i, swings in enumerate(up_legs):
    #     print(swings, coordinated_icps[i])
    # exit()

    #### testing swings and called patterns
    # for i, swinging in enumerate(up_legs): 
    #     print(swinging, coordinated_icps[i])
    
    #### some attempts to calculate coordination strength in simulation - hard when overlapping bouts, or even a whole clip 100% coordinated
    # if 'tripod' in coordinated_icps: # WORKING but do not love it because weirdness in overlapping bouts
    #     print('\nCalculating tripod coordination strength')
    #     tripod_css = getCss(coordinated_icps, up_legs, 'tripod')
    #     tripod_bouts = tripod_css[np.where(~np.isnan(tripod_css)) ]
    #     print('# tripod bouts: ', len(tripod_bouts), 'Average score: ', np.round(np.mean(tripod_bouts),3))
        
    # if 'tetrapod canonical' in coordinated_icps: # WORKING close but not quite. Breaks during switch from tet to tri
    #     print('\nCalculating tetrapod coordination strength')
    #     tetrapod_css = getCss(coordinated_icps, up_legs, 'tetrapod')
    #     tetrapod_bouts = tetrapod_css[np.where(~np.isnan(tetrapod_css)) ]
    #     print('# tetrapod bouts: ', len(tetrapod_bouts), 'Average score: ', np.round(np.mean(tetrapod_bouts),3))
    #     for i, frame in enumerate(up_legs): # testing
    #         print(frame, tetrapod_css[i])

    # quick check of swing plot and icp percentages. . .
    if plot_step_icp:
        swingIcpPlot(legs, frames_swinging, pattern_list, coordinated_icps, plot_type = 'bar', add_legend=True)

    # run coordination? 
    # make vectors of ipsi, contra, df, add noise, and then send to plot
    if coordination_heatmap: # WORKING do this on the real simulation produced here rather than re-creating the offsets
        import coordination
        f = plt.figure(figsize=(7,6))
        ax = f.add_subplot([0.12, 0.12, 0.6, 0.78])
        # num_offsets = int(len(legs)/2 - 1) * len(legs) * num_strides
        num_offsets = 200
        threshold = 0.15
        heatmap_fuzziness = 0.05
        ipsis = addNoise(ipsi * np.ones(num_offsets), heatmap_fuzziness)
        contras = addNoise(contra * np.ones(num_offsets), heatmap_fuzziness)
        duties = addNoise(duty * np.ones(num_offsets), heatmap_fuzziness)
        ax, tlocs, tlabs = coordination.plotOffsetHeatMap(ax, legs, contras, ipsis, threshold, contra_one_side=True, colormap_name='Grays')
        ax = coordination.overlayGrid(ax, len(legs))
        ax = coordination.plotPointCircle(ax, (contra,ipsi), threshold)

        duty_ax = f.add_subplot([0.72, 0.12, 0.2, 0.78])
        duty_ax = coordination.verticalDensityPlot(duty_ax, duties,  tlocs, tlabs)
        plt.show()

    return frame_times, up_legs, pattern_list, coordinated_swing_patterns

def swingIcpPlot(legs, frames_swinging, pattern_list, coordinated_icps, plot_type = 'pie', add_legend=True):
    f = plt.figure(figsize=(12,4))
    ax1 = f.add_axes([0.1, 0.15, 0.55, 0.55]) # footfall diagram for all legs
    ax1 = swingPlot(ax1, legs, frames_swinging)

    ax2 = f.add_axes([0.1, 0.75, 0.55, 0.15]) # ICP pattern ribbon plot
    ax2 = icpRibbonPlot(ax2, frames_swinging, coordinated_icps)

    ax3 = f.add_axes([0.7, 0.15, 0.1, 0.75]) # stacked bar or pie of ICP percentages
    ax3 = icpPercentagesPlot(ax3, pattern_list, coordinated_icps, plot_type = 'bar', add_legend=True)
    plt.show()

def icpRibbonPlot(ax, frames_swinging, coordinated_icps):
    icps, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(icps,colors))

    frame_times = sorted(frames_swinging.keys())

    previous_time = 0
    for i, pattern in enumerate(coordinated_icps):
        bar_width = frame_times[i] - previous_time
        ax.barh(1, bar_width, height=0.6, left=previous_time, color = icp_colors[pattern]) # WORKING ERRRORR
        previous_time = frame_times[i]

    ax.set_axis_off()
    # ax.set_xticks([])
    # ax.set_yticks([])
    return

def icpPercentagesPlot(ax, pattern_list, coordinated_icps, plot_type='bar', add_legend=True): # choose stacked bar or pie

    pattern_proportions = gaitFunctions.percentagesFromList(coordinated_icps)
    icps, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(icps,colors))

    # stacked bar
    if plot_type in ['stacked','bar','stacked bar']:
        barWidth = 0.5
        bottom = 0
        for j, pattern in enumerate(pattern_list):
            if pattern in pattern_proportions.keys():
                ax.bar(0, pattern_proportions[pattern], bottom = bottom, color = icp_colors[pattern],
                                edgecolor='white', linewidth=0.4, width = barWidth, label = pattern)
                bottom += pattern_proportions[pattern]
        
        if add_legend:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[::-1], labels[::-1], loc='upper left',
                    bbox_to_anchor=(1,1), ncol=1, fontsize=8)
            ax.set_ylabel('ICPs')
        ax.set_ylim([0,100])    
        ax.set_xticks([])

    elif plot_type in ['pie','piechart']:
        patterns_in_plot = [pattern for pattern in pattern_proportions.keys() if pattern in pattern_proportions.keys()]
        sizes = [pattern_proportions[x] for x in patterns_in_plot]
        colors = [icp_colors[x] for x in patterns_in_plot]
        labels = patterns_in_plot
        patches, texts = ax.pie(sizes, colors = colors)
        ax.axis('equal')
        if add_legend:
            ax.legend(patches, labels, loc='upper center', bbox_to_anchor=(1,1), ncol=1, fontsize=8)

    return ax

def swingPlot(ax, legs, frames_swinging):
    plot_styles = plotStyles.getPlotStyles()
    stance_color = plot_styles['stepdiagram_stance']
    swing_color = plot_styles['stepdiagram_swing']
    frame_times = sorted(frames_swinging.keys())
    legs = np.flip(gaitFunctions.orderLR(legs))
    for i, leg in enumerate(legs):
        for j, frame_time in enumerate(frame_times[:-1]):
            bar_width = frame_times[i+1] - frame_times[i]
            if leg in frames_swinging[frame_time]:
                bar_color = swing_color
            else:
                bar_color = stance_color
            ax.barh(i+1, bar_width, height=1, left = j*bar_width,
                       color = bar_color)

    ax.set_ylim([0.5, len(legs)+0.5])
    ax.set_xlabel('Time (sec)')
    ax.set_yticks(np.arange(len(legs))+1)
    ax.set_yticklabels(legs)
    ax.set_ylabel('legs')
    ax.set_frame_on(False)
    
    return ax

def getLegMatrix(up_down_times, frame_times):
    '''
    Leg matrix: rows = vector of swings (1's) and stances (0's) for each leg
            columns = each frame of video clip.
    '''
    num_legs = len(up_down_times)
    legs = gaitFunctions.getLegNames(num_legs)
    legs = [x for x in legs if x in up_down_times.keys()]
    
    # get leg matrix ... frames and leg states (1=swing or 0=stance)
    leg_matrix = np.zeros([len(legs), len(frame_times)])
    leg_matrix = gaitFunctions.fillLegMatrix(leg_matrix, legs, up_down_times, frame_times)
    return legs, leg_matrix

def getLegStates(up_down_times, frame_times):
    ''' make a vector for each leg, where each frame is either up or down'''
    legs, leg_matrix = getLegMatrix(up_down_times, frame_times)
    ## get leg states (up or down) from leg_matrix
    legstates = {}
    for i, leg in enumerate(legs):
        leg_binary = leg_matrix[i,:]
        legstates[leg] = ['up' if x == 1 else 'down' for x in leg_binary]

    return legstates

def fractionsFromLegNum(num_legs):
    return np.arange(0, num_legs, 1/num_legs)

def getSimulation(num_legs, step_period, duty_factor, anterior_offset, opposite_offset, offset_fuzziness, num_strides=8, fps=30):
    simulation = {}
    simulation['num_legs'] = num_legs
    simulation['num_cycles'] = num_strides
    simulation['gait_cycle'] = step_period # in seconds
    simulation['duty_factor'] = duty_factor
    simulation['opposite_offset'] = opposite_offset
    simulation['anterior_offset'] = anterior_offset
    simulation['offset_fuzziness'] = offset_fuzziness
    simulation['fps'] = fps
    max_time = int(num_strides * step_period)
    frame_times = np.linspace(0,max_time,max_time*fps)
    simulation['frame_times'] = frame_times[1:]
    simulation['max_time'] = max_time
    return simulation

def loadSimulatedSteps(simulation):
    up_down_times, frame_times = simulateSteps(simulation)
    return up_down_times, frame_times

def simulateSteps(simulation):
    """
    generate up/down times for each leg, and frametimes, from an input simulation.
    input simulation include duty factor and phase offsets and fps (and other information)

    Args:
        simulation (dictionary): Dictionary with parameters about the simulation.

    Returns:
        up_down_times (dictionary): keyed by each leg and 'u' or 'd'
        frame_times (numpy vector): timing of each simulated video frame
    """
    # leg quantity and number of cycles to show
    num_legs = simulation['num_legs']
    legs_per_side = int(num_legs/2)
    num_cycles = simulation['num_cycles']
    
    # step parameters
    gait_cycle = simulation['gait_cycle'] # in seconds
    duty_factor = simulation['duty_factor'] # in fraction of gait cycle
    opposite_offset = simulation['opposite_offset'] # in fraction of gait cycle
    anterior_offset = simulation['anterior_offset'] # in fraction of gait cycle
    max_time = simulation['max_time']
    frame_times = simulation['frame_times']
    offset_fuzziness = simulation['offset_fuzziness']

    # figure out some parameters of timing
    seconds_per_stance = duty_factor * gait_cycle
    opposite_offset_seconds = opposite_offset * gait_cycle
    anterior_offset_seconds = anterior_offset * gait_cycle
    
    # figure out some relationships between legs
    left_legs = np.array(['L' + str(n+1) for n in range(legs_per_side)])
    right_legs = np.array([x.replace('L','R') for x in left_legs])
    all_leg_list = np.hstack((left_legs, right_legs))
    anterior_left = np.roll(left_legs,1)
    anterior_right = np.roll(right_legs,1)
    anterior_leg_list = np.hstack((anterior_left,anterior_right))
    anterior_legs = dict(zip(all_leg_list, anterior_leg_list))
    opposite_legs = {}
    for i, leg in enumerate(left_legs):
        opposite_legs[leg] = right_legs[i]
    for i, leg in enumerate(right_legs):
        opposite_legs[leg] = left_legs[i]
    
    leg_ups = {}
    leg_downs = {}
    
    # set ups and downs times for rear left leg
    rear_left  = 'L' + str(legs_per_side)
    leg_ups[rear_left] = []
    leg_downs[rear_left] = [-gait_cycle * 3, 0]
    for x in range(num_cycles):
        if offset_fuzziness > 0: # add fuzziness to gait_cycle?
            this_stride = addNoise([gait_cycle], offset_fuzziness)[0]
        else:
            this_stride = gait_cycle
        leg_downs[rear_left].append(leg_downs[rear_left][-1] + this_stride) 

    if offset_fuzziness > 0:# add fuzziness to seconds_per_stance
        leg_ups[rear_left] = leg_downs[rear_left] + addNoise(np.ones(len(leg_downs[rear_left]))*seconds_per_stance, offset_fuzziness)
    else:
        leg_ups[rear_left] = leg_downs[rear_left] + np.ones(len(leg_downs[rear_left]))*seconds_per_stance

    # get times for other left legs 
    for leg in np.flip(left_legs)[:-1]:
        if offset_fuzziness > 0:
            down_adds = addNoise(np.ones(len(leg_downs[leg])) * anterior_offset_seconds, offset_fuzziness)
            up_adds = addNoise(np.ones(len(leg_ups[leg])) * anterior_offset_seconds, offset_fuzziness)         
        else:
            down_adds = np.ones(len(leg_downs[leg])) * anterior_offset_seconds
            up_adds = np.ones(len(leg_ups[leg])) * anterior_offset_seconds
        leg_downs[anterior_legs[leg]] = leg_downs[leg] + down_adds
        leg_ups[anterior_legs[leg]] = leg_ups[leg] + up_adds
    
    # get times for all right legs
    for leg in left_legs:
        if offset_fuzziness > 0:
            down_adds = addNoise(np.ones(len(leg_downs[leg])) * opposite_offset_seconds, offset_fuzziness)
            up_adds = addNoise(np.ones(len(leg_ups[leg])) * opposite_offset_seconds, offset_fuzziness)
        else:
            down_adds = np.ones(len(leg_downs[leg])) * opposite_offset_seconds
            up_adds = np.ones(len(leg_ups[leg])) * opposite_offset_seconds
        leg_downs[opposite_legs[leg]] = leg_downs[leg] + down_adds
        leg_ups[opposite_legs[leg]] = leg_ups[leg] + up_adds

    # trim to times we want . . .
    for leg in leg_downs.keys():
        leg_downs[leg] = [x for x in leg_downs[leg] if x >= 0]
        leg_downs[leg] = [x for x in leg_downs[leg] if x <= max_time]
        leg_ups[leg] = [x for x in leg_ups[leg] if x >= 0]
        leg_ups[leg] = [x for x in leg_ups[leg] if x <= max_time]
        
    # convert to the legacy dictionary up_down_times
    up_down_times = {}
    for leg in leg_downs.keys():
        up_down_times[leg] = {}
        up_down_times[leg]['d'] = leg_downs[leg]
        up_down_times[leg]['u'] = leg_ups[leg]
    
    return up_down_times, frame_times

def upDownTimesToSteps(up_down_times):

    leg_state = []
    times = []
    
    for k in up_down_times.keys():
        for ud in up_down_times[k].keys():
            if ud == 'd':
                leg_state.append(k+ '_' + 'down')
            else:
                leg_state.append(k + '_' + 'up')
            times.append( ' '.join([str(x) for x in up_down_times[k][ud]]))
    # if 'R4' not in up_down_times.keys() and critter == 'tardigrade': # if no data for rear legs, just copy leg3 legs
    #     leg_state.append('R4_down')
    #     times.append( ' '.join([str(x) for x in up_down_times['R3']['d']]))
    #     leg_state.append('R4_up')
    #     times.append( ' '.join([str(x) for x in up_down_times['R3']['u']]))
    # if 'L4' not in up_down_times.keys() and critter == 'tardigrade':
    #     leg_state.append('L4_down')
    #     times.append( ' '.join([str(x) for x in up_down_times['L3']['d']]))
    #     leg_state.append('L4_up')
    #     times.append( ' '.join([str(x) for x in up_down_times['L3']['u']]))
    steps = {'leg_state': leg_state, 'times': times}
    return steps

def makeExcelFromSimulatedSteps(fname, critter, up_down_times, frame_times):
    
    # make identity tab
    from datetime import date 
    import calendar
    import pandas as pd
    info = {}
    todays_date = date.today() 
    fstem = fname.split('.')[0]
    excel_filename = fstem + '.xlsx'
 
    info['file_stem'] = fname.split('.')[0]
    info['month'] = calendar.month_abbr[todays_date.month].lower()
    info['date'] = todays_date.day
    info['species'] = critter
    species = ['human','tardigrade','cat','dog','insect','tetrapod','hexapod']
    num_legs = [2, 8, 4, 4, 6, 4, 6]
    species_legs = dict(zip(species,num_legs))
    info['num_legs'] = 6 # guessing
    for thing in species:
        if thing in critter:
            info['num_legs'] = species_legs[thing]
    info['treatment'] = 'simulation'
    info['individualID'] = 1
    info['initials'] = 'ani'
    info['width'], info['height'], info['fps'], info['#frames'], info['duration'] = gaitFunctions.getVideoData(fname, False)
    info['time_range'] ='0-' + str(info['duration'])

    print_order = gaitFunctions.identityPrintOrder()
    vals = [info[x] for x in print_order if x in print_order]
    d = {'Parameter':print_order,'Value':vals}
    df = pd.DataFrame(d)
    with gaitFunctions.excelWriter(excel_filename) as writer:
        df.to_excel(writer, index=False, sheet_name='identity')
            
    # make pathtracking tab
    fakenumbers = 101 * np.ones(len(frame_times))
    pathtracking = {}
    pathtracking['times'] = frame_times
    pathtracking['xcoords'] = np.linspace(0,900,len(frame_times))
    pathtracking['ycoords'] = fakenumbers
    pathtracking['areas'] = 10 * fakenumbers
    pathtracking['lengths'] = fakenumbers
    pathtracking['widths'] = fakenumbers
    pathtracking['tracking_uncertainty_25'] = np.array(['FALSE'] * len(frame_times))
    path_df = pd.DataFrame(pathtracking)
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
        path_df.to_excel(writer, index=False, sheet_name='pathtracking')   
    
    # make path_stats tab
    import analyzeTrack
    analyzeTrack.main(fname)
    
    # make steptracking tab
    steps = upDownTimesToSteps(up_down_times, critter)
    steps_df = pd.DataFrame(steps)
    
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
        steps_df.to_excel(writer, index=False, sheet_name='steptracking')  
    
    # run analyzeSteps to make remaining tabs
    analyzeSteps.main(fname)

# Coordination Strength Calculations

def commonMember(a, b):
    '''
    Function to see if there is any intersection between two lists
    '''
    a_set = set(a)
    b_set = set(b)
    if len(a_set.intersection(b_set)) > 0:
        return(True) 
    return(False) 

def getCss(icp_vec, swinging_legs, icp_type):

    '''
    MODIFIED FROM analyzeSteps.getCssAndSpeeds 29 Jan 2026!
        CSS is now robust to changes in identities of swinging legs
        For example: 
        L1R2 ==> L3R2 seamlessly is now considered same bout of tetrapod instead of two bouts

    Calculate 'coordination strength' for a specified gait_style ('tetrapod' or 'tripod')
    This only considers bouts of 'canonical' gait
    
    See Wosnitza et al. 2013: https://doi.org/10.1242/jeb.078139
    
    Inputs:
    gait_styles_df: DataFrame - loaded from gait_styles sheet
    gait_style: String - 'tetrapod' or 'tripod'
    
    Returns:
    coord_strength_vec: numpy array
        Coordination strength for each bout of the specified gait_style
    '''
    
    # define searchterm
    if 'tetrapod' in icp_type:
        searchterm = 'tetrapod canonical'
    else:
        searchterm = 'tripod'
    
    # set up vector for return
    coord_strength_vec = np.empty(len(icp_vec))
    coord_strength_vec[:] = np.nan

    current_combo = ''
    begin_bout = 0
    
    for i, frame in enumerate(icp_vec):

        # print(frame) # WORKING edge case - what if ALL frames are the same combo? # testing
        if frame == searchterm: # this frame contains the combo we are looking for

            if len(current_combo) > 0: # are we already connecting a current combo?

                if frame == current_combo: # this is the same combo
                    end_bout = i # update end to this frame

                else: # this is a different combo
                    currentcombo_list = current_combo.split('_')
                    newcombo_list = swinging_legs[i].split('_')

                    if commonMember(currentcombo_list, newcombo_list): # If overlap with current combo
                        current_combo = swinging_legs[i] # Update current combo
                        end_bout = i # update end to this frame

                    else: # No overlap with current combo, all done with old one

                        # print('done with ', current_combo, i, frame, len(icp_vec)) # testing
                        # Calculate things based on beginning and end
                        coordination_strength, bout_duration = analyzeSteps.css(swinging_legs, begin_bout, end_bout)

                        # Insert into CSS and Boutspeed vectors at beginning index
                        coord_strength_vec[begin_bout] = coordination_strength
                        # print(begin_bout, end_bout, coordination_strength) # testing

                        # done ... set current combo to this new one
                        current_combo = frame

            else: # do not have a current combo, start one here
                current_combo = swinging_legs[i] # Update current combo
                begin_bout = i # update beginning to this frame
                end_bout = i # update end to this frame

        else: # not the combo we are interested in

            if len(current_combo) > 0: # if have a current combo, all done with it
                
                # Calculate things based on beginning and end
                coordination_strength, bout_duration = analyzeSteps.css(swinging_legs, begin_bout, end_bout)
                # print('hi i was here', i, frame, begin_bout, end_bout, coordination_strength) # testing

                # Insert into CSS and Boutspeed vectors at beginning index
                coord_strength_vec[begin_bout] = coordination_strength
                # print(begin_bout, end_bout, coordination_strength) # testing

                # done ... empty out current combo
                current_combo = ''

    # finished going through frames, return coordinated strength vector
    return coord_strength_vec

if __name__== "__main__":

    if len(sys.argv) == 1:
        num_legs = int(input('\nEnter number of legs: '))
        contra = float(input('Enter contralateral phase offset: '))
        ipsi = float(input('Enter ipsilateral phase offset: '))
        duty = float(input('Enter duty factor: '))
    else:
        num_legs = int(sys.argv[1])
        contra = float(sys.argv[2])
        ipsi = float(sys.argv[3])
        duty = float(sys.argv[4])

    print('\nNumber of legs:             ', num_legs)
    print('Contralateral Phase Offset: ', contra)
    print('Ipsilateral Phase Offset:   ', ipsi)
    print('Duty factor:                ', duty)

    if num_legs % 2 == 0:
        if 0 <= ipsi <= 1:
            if 0 <= contra <= 1:
                if 0 < duty <= 1:
                    main(num_legs, contra, ipsi, duty)
                else:
                    sys.exit('\nInvalid duty factor: ' + str(duty))
            else:
                sys.exit('\nInvalid contralateral phase offset: ' + str(contra))
        else:
            sys.exit('\nInvalid ipsilateral phase offset: ' + str(ipsi))
    else:
        sys.exit('\nInvalid leg number: ' + str(num_legs))