#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 13:38:29 2025

@author: iwoods
""" 

import numpy as np

def getPlotStyles():
    
    plot_styles = {

    # list of colors for plotting different things
    'plot_colors':getPlotColors(),

    # plot colors and parameters
    'axis_fontsize':11,
    'tick_fontsize':9,

    # colors for step kinematics
    'stance_color' : '#5656ff',
    'swing_color' : '#e1e813',
    'duty_color' : '#4d4d4d',
    'ipsi_color' : 'tab:red',
    'contra_color' : 'tab:green',
    'mcl_color' : 'tab:orange',

    # colors for step diagrams
    'stepdiagram_stance' : '#f3f3f3',
    'stepdiagram_swing' : '#272727',

    # colors for legs
    'first_pair_color' : '#bc272d', # red
    'first_pair_color_alt' : '#f77276', # salmon
    'second_pair_color' : '#50a9d4', # teal
    'second_pair_color_alt' : '#95dafc', # sky blue
    'third_pair_color' : '#fa9805', # orange
    'third_pair_color_alt' : '#e9c716', # gold
    'fourth_leg_color' : '#a665c9', # violet
    'fourth_leg_color_alt' : '#0000a2', # indigo

    # scatter marker size and alpha
    'marker_size' : 10,
    'marker_alpha' : 0.4,
    'marker_color' : 'k'

    }

    return plot_styles

def getPlotColors(num_colors=9, palette = 'default'):
    # see https://matplotlib.org/stable/gallery/color/named_colors.html
    if palette == 'tab':
        plot_colors = np.array(['tab:orange','tab:green','tab:purple','tab:red',
                       'tab:blue', 'tab:cyan', 'tab:pink', 'tab:olive', 'black'])
    else:
        plot_colors = np.array(['firebrick','gold','forestgreen', 'darkviolet', 'steelblue',
        'darkorange', 'lawngreen', 'gainsboro', 'black'])

    if num_colors > len(plot_colors):
        print('too many colors, returning 9')
    return plot_colors

def swingPatternColors():

    nodata = ['no data']
    nodata_color = ['white']

    nolegs = ['none', 'stand', 'full support', '']
    noleg_colors = ["#f8e965"] * len(nolegs)

    singlelegs = ['amble','pentapod']
    singleleg_colors = ["#c284e7"] * len(singlelegs)

    diagonalpairs = ['tetrapod canonical','diagonal pair']
    diagonalpair_colors = ['#0273a3'] * len(diagonalpairs)

    gallopingpairs = ['gallop','tetrapod gallop','galloping pair']
    gallopingpair_colors = ['#63cbf7'] * len(gallopingpairs)

    alternating = ['trot','tripod','alternating']
    alternating_colors = ['#d22d7b'] * len(alternating)

    pace = ['pace','step']
    pace_color = ['#238B21'] * len(pace)

    single_support = ['single leg','single support']
    single_support_color = ["#F2A1DD"] * len(single_support)

    hop = ['hop','jump']
    hop_color = ['#FE0502'] * len(hop)

    unclassified = ['unclassified','other']
    unclassified_colors = ['#2e2c2c'] * len(unclassified)

    patterns = nodata + nolegs + singlelegs + diagonalpairs + gallopingpairs + alternating + pace + single_support + hop + unclassified
    colors = nodata_color + noleg_colors + singleleg_colors + diagonalpair_colors + gallopingpair_colors + alternating_colors + pace_color + single_support_color + hop_color + unclassified_colors

    return patterns, colors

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