#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 28 19:07 2026

@author: iwoods

WISHLIST
for pie charts, control radius
"""

import numpy as np
import stepSimulator
import gaitFunctions
import matplotlib.pyplot as plt
import plotStyles
import sys

def main(duty, num_legs=6, plot_figure=True, half_graph=True, 
         chart_type='pie', make_legend=True): # pie or bar

    ipsi_offsets = fractionsFromLegNum(num_legs)
    contra_offsets = fractionsFromLegNum(num_legs)

    figheight = 7
    keepidx = int(len(contra_offsets)/2)+1
    
    if half_graph:
        contra_offsets = contra_offsets[:keepidx]
        figwidth = 4.3
    else:
        figwidth = figheight

    intersections = np.empty(len(contra_offsets) * len(ipsi_offsets), dtype='object')

    ind = 0
    for i, ipsi in enumerate(np.flip(ipsi_offsets)):
        for c, contra in enumerate(contra_offsets):
            intersections[ind] = (contra, ipsi)
            # print(contra,ipsi,ind) # testing OK
            ind+=1
    
    ##### MAKING THE FIGURE of GRIDDED ICPs #####
    
    # setup axes for grids
    grid_fig, axs = plt.subplots(len(ipsi_offsets), len(contra_offsets), figsize=(figwidth,figheight), 
                                 sharex=True, sharey=True, dpi=150)
    flataxs = axs.flat
    grid_fig.subplots_adjust(hspace=0, wspace=0)

    # set up the 'big axis' that will contain all the gridded smaller axes
    # we need this big axis for the labels and ticks
    bigax = grid_fig.add_axes([0.125,0.11,0.775,0.77])
    for sp in ['top','bottom','left','right']:
        bigax.spines[sp].set_visible(False)
    bigax.set_facecolor('none')
    bigax.set_xlabel('Contralateral Offset', fontsize=18)
    bigax.set_ylabel('Ipsilateral Offset', fontsize=18)

    # Do halfgraph (contras one side)
    jnk, ytick_labels = plotStyles.getFractionTicks(num_legs)
    ytick_locations = np.linspace(1/len(ipsi_offsets),1,len(ipsi_offsets)) - 1/(len(ipsi_offsets))/2
    xtick_locations = np.linspace(1/len(contra_offsets),1,len(contra_offsets)) - 1/(len(contra_offsets))/2

    if half_graph:
        xtick_labels = ytick_labels[:keepidx]
    else:
        xtick_labels = ytick_labels

    bigax.set_xticks(xtick_locations, xtick_labels, fontsize=14)
    bigax.set_yticks(ytick_locations, ytick_labels, fontsize=14)

    icps, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(icps,colors))

    for i, coord in enumerate(intersections):

        contra = coord[0]
        ipsi = coord[1]
        ax = flataxs[i]

        frame_times, up_legs, pattern_list, coordinated_swing_patterns = stepSimulator.main(num_legs, contra, ipsi, duty, 
                                                                                            plot_step_icp=False,
                                                                                            coordination_heatmap=False)

        coordinated_icps = gaitFunctions.getICPs(up_legs, coordinated_swing_patterns)
    
        # stacked bar charts
        if chart_type in ['bar','stacked','stacked bar']:
            ax = filledICPPercentages(ax, pattern_list, coordinated_icps) # stacked bar

        # pie charts
        else: # pie
            pattern_proportions = gaitFunctions.percentagesFromList(coordinated_icps)
            patterns_in_plot = [pattern for pattern in icps if pattern in pattern_proportions.keys()]
            sizes = [pattern_proportions[x] for x in patterns_in_plot]
            colors = [icp_colors[x] for x in patterns_in_plot]
            # labels = patterns_in_plot
            ax.pie(sizes, colors=colors) # radius=XX

        ax.set_xticks([])
        ax.set_yticks([])

    if plot_figure:
        plt.show()

    ##### MAKE A LEGEND FOR THE GRIDDED ICP FIGURE #####
    if make_legend:
        legend_fig,ax = plt.subplots(1,1,figsize=(3,2),dpi=150)
        yvals = np.arange(len(pattern_list))+1
        for i, pat in enumerate(pattern_list):
            plt.plot([1,2],[yvals[i],yvals[i]], linewidth=12, color = icp_colors[pat])
        ax.set_yticks(yvals, pattern_list)
        ax.set_xticks([])
        ax.set_ylim([0.5, yvals[-1] + 0.5])
        ax.set_xlim([0.8, 2.2 ])
        for sp in ['top','bottom','left','right']:
            ax.spines[sp].set_visible(False)
        plt.subplots_adjust(left = 0.52)
        plt.show()

    return grid_fig

    
def filledICPPercentages(ax, pattern_list, coordinated_icps): 

    pattern_proportions = gaitFunctions.percentagesFromList(coordinated_icps)
    icps, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(icps, colors))

    barWidth = 0.6
    bottom = 0
    for j, pattern in enumerate(pattern_list):
        if pattern in pattern_proportions.keys():
            ax.bar(0, pattern_proportions[pattern], bottom = bottom, color = icp_colors[pattern],
                            edgecolor='white', linewidth=0, width = barWidth, label = pattern)
            bottom += pattern_proportions[pattern]

    ax.set_ylim([0,100])   
    ax.set_xlim([-0.1,0.1]) 

    return ax

def fractionsFromLegNum(num_legs):
    return np.linspace(0, 1, num_legs+1)

if __name__== "__main__":

    chart_type = 'pie'
    if len(sys.argv) == 1:
        duty = float(input('Enter duty factor (between 0 and 1): '))
    elif len(sys.argv) == 2:
        duty = float(sys.argv[1])
    elif len(sys.argv) == 3:
        duty = float(sys.argv[1])
        chart_type = sys.argv[2]
    if 0 < duty <= 1:
        main(duty, chart_type=chart_type)
    else:
        sys.exit('\nInvalid duty factor: ' + str(duty))
