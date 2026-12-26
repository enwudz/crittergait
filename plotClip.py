#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 17:01:09 2022
Rewritten Nov 2026

@author: iwoods

Plots for tracked clips, all in ONE window: click a button (or press a key)
to change the plot, or to go to the next clip. No need to go back to the terminal.

usage:
    python plotClip.py                     browse all tracked clips in this folder
    python plotClip.py clip.mp4            start with this clip
    python plotClip.py clip.mp4 speed      start with this clip and plot
    python plotClip.py clip.mp4 save       save every plot for this clip (no window)
    python plotClip.py all save            save every plot for every clip (no window)

in the window:
    1-9, 0      choose a plot (or click the buttons on the left)
    left/right  previous / next clip (or p / n)
    [ and ]     change the set of legs in the 'legs' plot (or click the list)
    s           save this plot      a  save all plots for this clip
    q           quit

Plots are saved as PNG files in a 'plots' folder: plots/<clip>_<plot>.png
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button
import gaitFunctions

PLOT_FOLDER = 'plots'

#### the data for one clip ###################################################

class Clip:
    ''' everything plotClip needs for one movie clip, loaded once '''

    def __init__(self, movie_file):
        self.movie_file = movie_file
        self.name = os.path.splitext(os.path.basename(movie_file))[0]
        self.excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
        self.problem = ''          # why plots cannot be made (shown in the window)
        self.has_track = False     # path tracked AND analyzed
        self.has_steps = False     # steps tracked AND analyzed
        self.tracked_df = None
        self.path_stats = {}
        self.step_df = None
        self.gait_df = None
        self.species = ''
        self.coordinated_legs, self.special_legs = [], []

        if not os.path.exists(self.excel_file):
            self.problem = 'No excel file yet: run autoTracker.py first'
            return
        sheets = gaitFunctions.excelFile(self.excel_file).sheet_names

        if 'pathtracking' in sheets:
            self.tracked_df = gaitFunctions.readExcel(self.excel_file, sheet_name='pathtracking')
        if self.tracked_df is None or 'xcoords' not in self.tracked_df.columns:
            self.problem = 'No tracking data yet: run autoTracker.py'
            return
        if 'speed' not in self.tracked_df.columns or 'path_stats' not in sheets:
            self.problem = 'Path not analyzed yet: run analyzeTrack.py'
            return
        self.path_stats = gaitFunctions.loadPathStats(movie_file)
        self.has_track = True

        try:
            self.species = gaitFunctions.getSpecies(movie_file)
        except SystemExit:
            self.species = 'tardigrade'
        self.coordinated_legs, self.special_legs = gaitFunctions.getLegLists(self.species, printreport=False)

        if 'step_timing' in sheets and 'gait_styles' in sheets:
            self.step_df = gaitFunctions.readExcel(self.excel_file, sheet_name='step_timing')
            self.gait_df = gaitFunctions.readExcel(self.excel_file, sheet_name='gait_styles')
            self.has_steps = True

    def unit(self):
        ''' unit of distance, e.g. 'mm' (scale files say '1 mm') '''
        unit = str(self.path_stats.get('unit', 'pixels'))
        if unit.startswith('1 '):
            unit = unit[2:]
        return {'inch': 'in', 'no units': 'pixels'}.get(unit, unit)

    def scale(self):
        try:
            return float(self.path_stats['scale'])
        except (KeyError, ValueError, TypeError):
            return 1.0

    def summary(self):
        ''' one line of numbers about the path '''
        if not self.has_track:
            return self.problem
        ps = self.path_stats
        unit = self.unit()
        duration = float(ps['clip duration'])
        distance = float(ps['total distance'])
        length = float(ps['body length (scaled)'])
        speed = distance / duration if duration > 0 else 0
        parts = ['length ' + fmt(length) + ' ' + unit,
                 'distance ' + fmt(distance) + ' ' + unit,
                 'time ' + fmt(duration) + ' s',
                 'speed ' + fmt(speed) + ' ' + unit + '/s',
                 fmt(speed / length if length > 0 else 0) + ' body lengths/s',
                 str(int(ps['# stops'])) + ' stops',
                 str(int(ps['# turns'])) + ' turns',
                 fmt(float(ps['% cruising'])) + '% cruising']
        if 'tracking confidence' in ps:
            parts.append('tracking confidence ' + fmt(float(ps['tracking confidence'])) + '%')
        return ',  '.join(parts)

def fmt(x):
    ''' a number with 3 significant digits '''
    return '{:.3g}'.format(x)

#### a region of a figure to draw a plot in ###############################

class PlotArea:
    '''
    A rectangle of a figure that plots are drawn in, so the same plot functions
    work for the window (plot area to the right of the buttons) and for saving
    (the whole figure). Positions given to add_axes, subplots_adjust and text are
    fractions of the plot area (0 to 1), like for a whole figure.
    '''

    def __init__(self, fig, bounds=(0, 0, 1, 1)):
        self.figure = fig
        self.left, self.bottom, self.width, self.height = bounds
        self.axes = []    # axes made by add_axes or subplots (in order)
        self.artists = [] # everything made here, so clear() can remove it
        self.gridspec = None

    def x(self, fraction):
        return self.left + fraction * self.width

    def y(self, fraction):
        return self.bottom + fraction * self.height

    def add_axes(self, rect):
        l, b, w, h = rect
        ax = self.figure.add_axes([self.x(l), self.y(b), w * self.width, h * self.height])
        self.axes.append(ax)
        return ax

    def subplots(self, nrows, ncols):
        self.gridspec = self.figure.add_gridspec(nrows, ncols, left=self.x(0.08), right=self.x(0.95),
                                                 bottom=self.y(0.1), top=self.y(0.9))
        axes = [self.figure.add_subplot(self.gridspec[i, j]) for i in range(nrows) for j in range(ncols)]
        self.axes.extend(axes)
        return axes

    def subplots_adjust(self, left=0.08, right=0.95, bottom=0.1, top=0.9, wspace=None, hspace=None):
        if self.gridspec is not None:
            self.gridspec.update(left=self.x(left), right=self.x(right), bottom=self.y(bottom), top=self.y(top),
                                 wspace=wspace, hspace=hspace)

    def text(self, x, y, s, **kwargs):
        t = self.figure.text(self.x(x), self.y(y), s, **kwargs)
        self.artists.append(t)
        return t

    def clear(self, keep_axes=()):
        ''' remove everything drawn here (keep_axes = axes that belong to the window, like buttons) '''
        for ax in list(self.figure.axes):
            if ax not in keep_axes:
                ax.remove()
        for artist in self.artists:
            artist.remove()
        self.axes, self.artists, self.gridspec = [], [], None

#### the plots ###############################################################
# each draw function fills a figure (or the plot area of the window) for one clip
# state = settings that last between plots (like which legs to show)

def drawTrack(fig, clip, state):
    ax = fig.add_axes([0.04, 0.06, 0.82, 0.88])
    ax_colorbar = fig.add_axes([0.89, 0.2, 0.015, 0.6])
    gaitFunctions.plotTrack(ax, ax_colorbar, clip.movie_file, clip.tracked_df, True)

def drawSpeed(fig, clip, state):
    tracked_df = clip.tracked_df
    speed_ax = fig.add_axes([0.08, 0.1, 0.68, 0.6])
    speed_ax, distance_ax = speedDistancePlot(speed_ax, tracked_df, clip.scale(), clip.unit())
    xlim = speed_ax.get_xlim()

    bearing_ax = fig.add_axes([0.08, 0.8, 0.68, 0.13])
    bearingPlot(bearing_ax, tracked_df)
    bearing_ax.set_xlim(xlim)

    time_ax = fig.add_axes([0.08, 0.74, 0.68, 0.02])
    timeRibbonPlot(time_ax, tracked_df)
    time_ax.set_xlim(xlim)
    time_ax.axis('off')

    cruising_ax = fig.add_axes([0.9, 0.1, 0.04, 0.83])
    cruisingProportionPlot(cruising_ax, tracked_df)

def drawSteps(fig, clip, state):
    ''' steps of all legs, with the coordination pattern (ICP) ribbon above '''
    if len(clip.special_legs) > 0:  # 2 sets of plots, special legs on the bottom
        coord_icp_ax = fig.add_axes([0.07, 0.85, 0.6, 0.05])
        coord_step_ax = fig.add_axes([0.07, 0.45, 0.6, 0.35])
        spec_icp_ax = fig.add_axes([0.07, 0.30, 0.6, 0.05])
        spec_step_ax = fig.add_axes([0.07, 0.10, 0.6, 0.15])
        coord_prop_ax = fig.add_axes([0.75, 0.55, 0.08, 0.35])
        spec_prop_ax = fig.add_axes([0.75, 0.10, 0.08, 0.25])
        gaitFunctions.plotLegSet(spec_step_ax, clip.movie_file, clip.species, legs_to_plot=clip.special_legs)
        gaitFunctions.plotGaits(spec_icp_ax, clip.excel_file, 'special')
        gaitFunctions.icpPercentagesPlot(spec_prop_ax, [clip.excel_file], 'special')
    else:  # 1 set of plots for coordinated legs
        coord_icp_ax = fig.add_axes([0.07, 0.75, 0.6, 0.12])
        coord_step_ax = fig.add_axes([0.07, 0.12, 0.6, 0.58])
        coord_prop_ax = fig.add_axes([0.75, 0.12, 0.08, 0.75])
    gaitFunctions.plotLegSet(coord_step_ax, clip.movie_file, clip.species, legs_to_plot=clip.coordinated_legs)
    gaitFunctions.plotGaits(coord_icp_ax, clip.excel_file, 'coordinated')
    gaitFunctions.icpPercentagesPlot(coord_prop_ax, [clip.excel_file], 'coordinated')

def drawLegs(fig, clip, state):
    ''' steps for one set of legs; [ and ] (or the list on the right) change the set '''
    leg_combos = gaitFunctions.getLegCombos(clip.species)
    names = list(leg_combos.keys())
    state['leg_set'] = state.get('leg_set', 0) % len(names)
    legs = leg_combos[names[state['leg_set']]]
    height = min(0.8, 0.08 * len(legs) + 0.1)
    ax = fig.add_axes([0.08, 0.5 - height / 2, 0.68, height])
    gaitFunctions.plotLegSet(ax, clip.movie_file, clip.species, legs)
    ax.set_title(names[state['leg_set']], fontsize=11)

    if state.get('interactive', False):  # clickable list of leg sets
        list_ax = fig.add_axes([0.82, 0.1, 0.16, 0.8])
        list_ax.axis('off')
        list_ax.set_title('legs (click, or [ and ])', fontsize=10)
        for i, name in enumerate(names):
            y = 1 - (i + 0.5) / len(names)
            selected = i == state['leg_set']
            list_ax.text(0.05, y, ('▶ ' if selected else '    ') + name, transform=list_ax.transAxes,
                         fontsize=10, va='center', picker=True, gid='legset_' + str(i),
                         fontweight='bold' if selected else 'normal')

def drawStepParameters(fig, clip, state):
    fig.subplots(1, 5)
    fig.subplots_adjust(left=0.06, right=0.98, wspace=0.45, bottom=0.25, top=0.85)
    gaitFunctions.stepParameterPlot(fig, clip.step_df, clip.coordinated_legs + clip.special_legs)

def drawLeftRight(fig, clip, state):
    fig.subplots(1, 5)
    fig.subplots_adjust(left=0.06, right=0.98, wspace=0.45, bottom=0.25, top=0.85)
    gaitFunctions.stepParameterLeftRightPlot(fig, clip.step_df, clip.coordinated_legs)

def drawSpeedSteps(fig, clip, state):
    fig.subplots(1, 5)
    fig.subplots_adjust(left=0.06, right=0.98, wspace=0.45, bottom=0.25, top=0.85)
    gaitFunctions.speedStepParameterPlot(fig, clip.step_df, clip.coordinated_legs)
    for ax in fig.axes:
        ax.set_xlabel('Speed (' + clip.unit() + '/s)')
    fig.axes[0].text(0, 1.06, 'black = cruising, red = not cruising', transform=fig.axes[0].transAxes, fontsize=9)

def drawMetachronalLag(fig, clip, state):
    fig.subplots(1, 2)
    fig.subplots_adjust(left=0.25, right=0.75, wspace=0.5, bottom=0.2, top=0.8)
    gaitFunctions.metachronalLagLRPlot(fig, clip.step_df, clip.coordinated_legs)
    fig.axes[0].text(0, 1.08, 'time from the swing of the rear-most leg to the swing of the front-most leg (one side)',
                     transform=fig.axes[0].transAxes, fontsize=9)

def drawGaitStyles(fig, clip, state):
    if len(clip.special_legs) > 0:
        coord_ax = fig.add_axes([0.12, 0.1, 0.15, 0.8])
        special_ax = fig.add_axes([0.6, 0.1, 0.15, 0.8])
        gaitFunctions.icpPercentagesPlot(coord_ax, [clip.excel_file], 'coordinated')
        gaitFunctions.icpPercentagesPlot(special_ax, [clip.excel_file], 'special')
    else:
        coord_ax = fig.add_axes([0.3, 0.1, 0.2, 0.8])
        gaitFunctions.icpPercentagesPlot(coord_ax, [clip.excel_file], 'coordinated')

def drawSwingOffsets(fig, clip, state):
    '''
    coordination (swing offsets): coordinated legs on the left (heat map of contralateral
    vs. ipsilateral offsets, with duty factors beside it); special legs (e.g. the 4th
    pair of a tardigrade) on the right, if the animal has them
    '''
    import coordination
    results = coordination.main(clip.species, clip.step_df, clip.gait_df, do_plots=False)
    has_special = 'special leg contralateral phase offsets' in results
    if has_special:
        offsets_ax = fig.add_axes([0.06, 0.12, 0.33, 0.76])
        dutyfactor_ax = fig.add_axes([0.40, 0.12, 0.07, 0.76])
        special_ax = fig.add_axes([0.58, 0.12, 0.38, 0.76])
    else:
        offsets_ax = fig.add_axes([0.2, 0.12, 0.45, 0.76])
        dutyfactor_ax = fig.add_axes([0.66, 0.12, 0.1, 0.76])
    coordination.drawCoordinatedLegs(offsets_ax, dutyfactor_ax, results)
    offsets_ax.set_title('Coordinated legs (' + str(results['num analyzed steps']) + ' steps)', fontsize=14)
    # the heat map keeps equal scales, so it is narrower than its space: put the duty
    # factors right beside it, the same height (y labels in the gap between them)
    offsets_ax.apply_aspect()
    box = offsets_ax.get_position()
    df_box = dutyfactor_ax.get_position()
    dutyfactor_ax.set_position([box.x1 + 0.06 * fig.width, box.y0, df_box.width, box.height])
    if has_special:
        coordination.drawSpecialLegs(special_ax, results, results)
        special_ax.set_title('Special legs (' + str(results['special leg num analyzed steps']) + ' steps)', fontsize=14)

# the plots, in menu order:  key, name, description, needs step data, draw function, size when saved
VIEWS = [
    ('1', 'track',           'path on the video',                  False, drawTrack,          (10, 7)),
    ('2', 'speed',           'speed, distance, turns, stops',      False, drawSpeed,          (10, 6)),
    ('3', 'steps',           'all steps + coordination patterns',  True,  drawSteps,          (12, 6)),
    ('4', 'legs',            'steps for a set of legs',            True,  drawLegs,           (12, 5)),
    ('5', 'step parameters', 'stance, swing, duty factor ...',     True,  drawStepParameters, (14, 3.5)),
    ('6', 'left vs. right',  'step parameters, left vs. right',    True,  drawLeftRight,      (14, 3.5)),
    ('7', 'speed vs. steps', 'speed vs. step parameters',          True,  drawSpeedSteps,     (14, 3.5)),
    ('8', 'metachronal lag', 'back-to-front swing delay',          True,  drawMetachronalLag, (8, 3.5)),
    ('9', 'gait styles',     'proportions of gait styles',         True,  drawGaitStyles,     (8, 6)),
    ('0', 'swing offsets',   'coordinated and special legs',       True,  drawSwingOffsets,   (13, 6)),
]
VIEW_NAMES = [v[1] for v in VIEWS]
OLD_NAMES = {'coordination': 'swing offsets'}

def viewInfo(name):
    return VIEWS[VIEW_NAMES.index(name)]

def availableViews(clip):
    return [v[1] for v in VIEWS if clip.has_track and (clip.has_steps or not v[3])]

def whyNot(clip, view_name):
    ''' message if this plot can't be made for this clip, else '' '''
    if not clip.has_track:
        return clip.problem
    if viewInfo(view_name)[3] and not clip.has_steps:
        return 'No step data for this clip yet: run frameStepper.py, then analyzeSteps.py'
    return ''

#### saving plots ############################################################

def savePlot(clip, view_name, folder=PLOT_FOLDER, state=None):
    ''' draw one plot in its own figure and save it as plots/<clip>_<plot>.png '''
    if whyNot(clip, view_name) != '':
        return []
    state = {} if state is None else dict(state)
    state['interactive'] = False
    key, name, description, needs_steps, draw, size = viewInfo(view_name)
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, clip.name + '_' + view_name.replace(' ', '_').replace('.', ''))
    fig = plt.figure(figsize=size)
    draw(PlotArea(fig), clip, state)
    fig.suptitle(clip.name + ' - ' + view_name, fontsize=11)
    fig.savefig(stem + '.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    return [stem + '.png']

def saveAllPlots(clip, folder=PLOT_FOLDER):
    saved = []
    for view_name in availableViews(clip):
        saved.extend(savePlot(clip, view_name, folder))
    return saved

#### the window ##############################################################

TOOLBAR = 50  # points: matplotlib's toolbar below the plot

def windowFigsize(width, height):
    '''
    figure size (inches) for the window: width x height, made smaller if needed so the
    window (with its title bar and toolbar) fits above the Dock and below the menu bar
    '''
    try:
        from windowTools import windowSpace
        space_width, space_height = windowSpace()
    except Exception:
        return width, height
    dpi = plt.rcParams['figure.dpi']  # window points per inch of figure
    return min(width, space_width / dpi), min(height, (space_height - TOOLBAR) / dpi)

class PlotBrowser:
    '''
    One window: buttons for the plots on the left, the plot on the right,
    clip and save buttons at the bottom left, messages along the bottom.
    '''

    SIDEBAR = 0.16  # fraction of the window width used by the buttons
    KEYS_HELP = '1-9, 0 = plots    ←/→ = clips    [ ] = legs    s = save    a = save all    q = quit'

    # matplotlib's own keyboard shortcuts that use the same keys (s = save dialog,
    # left/right = zoom history, p = pan, q = close): turned off while this window is open
    MATPLOTLIB_KEYMAPS = ['keymap.save', 'keymap.back', 'keymap.forward', 'keymap.pan', 'keymap.quit']
    OUR_KEYS = ['s', 'a', 'q', 'n', 'p', 'left', 'right', 'up', 'down', '[', ']'] + [v[0] for v in VIEWS]

    def __init__(self, movie_files, start_clip=0, start_view='track'):
        self.saved_keymaps = {k: list(mpl.rcParams[k]) for k in self.MATPLOTLIB_KEYMAPS}
        for k in self.MATPLOTLIB_KEYMAPS:
            mpl.rcParams[k] = [key for key in mpl.rcParams[k] if key not in self.OUR_KEYS]
        self.movie_files = movie_files
        self.clip_index = start_clip
        self.clips = {}  # loaded clips, by index
        self.view = start_view
        self.state = {'interactive': True}

        self.fig = plt.figure(figsize=windowFigsize(15, 8.5))
        try:
            self.fig.canvas.manager.set_window_title('plotClip')
        except AttributeError:
            pass
        left = self.SIDEBAR + 0.04  # room for axis labels
        self.plot_area = PlotArea(self.fig, (left, 0.08, 0.995 - left, 0.82))
        self.title = self.fig.text(self.SIDEBAR + 0.01, 0.965, '', fontsize=12, fontweight='bold', va='center')
        self.subtitle = self.fig.text(self.SIDEBAR + 0.01, 0.93, '', fontsize=9, va='center', color='dimgray')
        self.status = self.fig.text(self.SIDEBAR + 0.01, 0.025, '', fontsize=9, va='center', color='dimgray')
        self.makeButtons()
        self.window_axes = set(self.fig.axes)  # buttons: never cleared
        self.fig.canvas.mpl_connect('key_press_event', self.onKey)
        self.fig.canvas.mpl_connect('pick_event', self.onPick)
        self.fig.canvas.mpl_connect('close_event', self.onClose)
        self.showClip()

    MAX_CLIPS_KEPT = 20  # clips kept in memory (most recently viewed); others are loaded again if needed

    def clip(self):
        if self.clip_index not in self.clips:
            self.setStatus('loading ' + os.path.basename(self.movie_files[self.clip_index]) + ' ...')
            self.clips[self.clip_index] = Clip(self.movie_files[self.clip_index])
            while len(self.clips) > self.MAX_CLIPS_KEPT:
                del self.clips[next(iter(self.clips))]  # forget the clip loaded longest ago
        else:
            self.clips[self.clip_index] = self.clips.pop(self.clip_index)  # now most recent
        return self.clips[self.clip_index]

    def addButton(self, rect, label, action, fontsize=9):
        ax = self.fig.add_axes(rect)
        button = Button(ax, label, color='whitesmoke', hovercolor='lightsteelblue')
        button.label.set_fontsize(fontsize)
        button.on_clicked(lambda event: action())
        return button

    def makeButtons(self):
        self.fig.text(0.012, 0.965, 'Plots', fontsize=12, fontweight='bold', va='center')
        self.view_buttons = {}
        height = 0.062
        for i, (key, name, description, needs_steps, draw, size) in enumerate(VIEWS):
            rect = [0.01, 0.93 - (i + 1) * (height + 0.006), self.SIDEBAR - 0.015, height]
            button = self.addButton(rect, key + '  ' + name, lambda n=name: self.showView(n), fontsize=10)
            button.label.set_horizontalalignment('left')
            button.label.set_position((0.05, 0.62))
            button.ax.text(0.05, 0.22, description, transform=button.ax.transAxes,
                           fontsize=7, color='dimgray', va='center')
            self.view_buttons[name] = button
        half = (self.SIDEBAR - 0.02) / 2
        self.other_buttons = [
            self.addButton([0.01, 0.065, half, 0.04], 'save plot (s)', self.saveCurrent),
            self.addButton([0.015 + half, 0.065, half, 0.04], 'save all (a)', self.saveAll),
            self.addButton([0.01, 0.012, half, 0.04], '◀ prev clip', lambda: self.changeClip(-1)),
            self.addButton([0.015 + half, 0.012, half, 0.04], 'next clip ▶', lambda: self.changeClip(1)),
        ]

    def updateButtons(self):
        available = availableViews(self.clip())
        for name, button in self.view_buttons.items():
            color = 'lightsteelblue' if name == self.view else 'whitesmoke'
            button.color = color
            button.ax.set_facecolor(color)
            button.label.set_color('black' if name in available else 'gray')

    def showClip(self):
        clip = self.clip()
        n = len(self.movie_files)
        self.title.set_text(clip.name + ('   (clip ' + str(self.clip_index + 1) + ' of ' + str(n) + ')' if n > 1 else ''))
        self.subtitle.set_text(clip.summary())
        self.showView(self.view)

    def showView(self, view_name, message=''):
        self.view = view_name
        clip = self.clip()
        self.updateButtons()
        self.plot_area.clear(self.window_axes)
        problem = whyNot(clip, view_name)
        if problem:
            self.plot_area.text(0.5, 0.5, problem, ha='center', va='center', fontsize=13, color='firebrick')
        else:
            self.setStatus('drawing ' + view_name + ' ...')
            try:
                viewInfo(view_name)[4](self.plot_area, clip, self.state)
            except Exception as e:  # show the problem instead of closing the window
                self.plot_area.clear(self.window_axes)
                self.plot_area.text(0.5, 0.5, 'Could not make the ' + view_name + ' plot:\n' +
                                    type(e).__name__ + ': ' + str(e), ha='center', va='center',
                                    fontsize=11, color='firebrick', wrap=True)
        self.setStatus(message)

    def setStatus(self, text):
        self.status.set_text((text + '      ' if text else '') + self.KEYS_HELP)
        self.fig.canvas.draw_idle()
        try:
            self.fig.canvas.flush_events()
        except NotImplementedError:
            pass

    def changeClip(self, step):
        self.clip_index = (self.clip_index + step) % len(self.movie_files)
        self.showClip()

    def saveCurrent(self):
        files = savePlot(self.clip(), self.view, state=self.state)
        self.setStatus(('saved ' + ', '.join(files)) if files else 'nothing to save for this plot')

    def saveAll(self):
        self.setStatus('saving all plots ...')
        files = saveAllPlots(self.clip())
        self.setStatus('saved ' + str(len(files)) + ' plots in ' + PLOT_FOLDER + '/')

    def onKey(self, event):
        key = event.key
        for k, name, *rest in VIEWS:
            if key == k:
                self.showView(name)
                return
        if key in ['right', 'n', 'down']:
            self.changeClip(1)
        elif key in ['left', 'p', 'up']:
            self.changeClip(-1)
        elif key in ['[', ']'] and self.view == 'legs':
            self.state['leg_set'] = self.state.get('leg_set', 0) + (1 if key == ']' else -1)
            self.showView('legs')
        elif key == 's':
            self.saveCurrent()
        elif key == 'a':
            self.saveAll()
        elif key in ['q', 'escape']:
            self.restoreKeymaps()
            plt.close(self.fig)

    def onClose(self, event=None):
        self.restoreKeymaps()

    def restoreKeymaps(self):
        ''' give matplotlib its keyboard shortcuts back '''
        for k, keys in self.saved_keymaps.items():
            mpl.rcParams[k] = keys

    def onPick(self, event):
        gid = event.artist.get_gid()
        if gid and gid.startswith('legset_'):
            self.state['leg_set'] = int(gid.split('_')[1])
            self.showView('legs')

#### starting up #############################################################

def findClips(folder='.'):
    ''' movie files in this folder that have an excel file '''
    movies = []
    for ext in ['mov', 'mp4', 'MOV', 'MP4']:
        movies.extend(glob.glob(os.path.join(folder, '*.' + ext)))
    movies = [os.path.normpath(m) for m in movies]
    return sorted(set(m for m in movies if os.path.exists(os.path.splitext(m)[0] + '.xlsx')
                      and '_timestamps' not in m))

def main(movie_file=None, plot_style=''):
    '''
    Open the plot window.
    movie_file : one movie file, a list of movie files, or None (= all clips in this folder)
        With one movie file, the other clips in the same folder are also available
        with the next / previous buttons.
    plot_style : which plot to start with (default 'track')
    '''
    plot_style = OLD_NAMES.get(plot_style, plot_style)
    if plot_style not in VIEW_NAMES:
        plot_style = 'track'

    if movie_file is None:
        movie_files, start = findClips(), 0
    elif isinstance(movie_file, (list, tuple)):
        movie_files, start = list(movie_file), 0
    else:
        movie_files = findClips(os.path.dirname(movie_file) or '.')
        names = [os.path.basename(m) for m in movie_files]
        if os.path.basename(movie_file) in names:
            start = names.index(os.path.basename(movie_file))
        else:
            movie_files, start = [movie_file] + movie_files, 0
    if len(movie_files) == 0:
        print('No clips with excel files here: run autoTracker.py first')
        return

    browser = PlotBrowser(movie_files, start, plot_style)
    plt.show()
    browser.restoreKeymaps()
    return browser

def saveFromCommandLine(which):
    movie_files = findClips() if which == 'all' else [which]
    for movie_file in movie_files:
        clip = Clip(movie_file)
        if not clip.has_track:
            print(clip.name + ': ' + clip.problem)
            continue
        files = saveAllPlots(clip)
        print(clip.name + ': saved ' + str(len(files)) + ' plots in ' + PLOT_FOLDER + '/')

#### pieces of the 'speed' plot ##############################################

def cruisingProportionPlot(ax, tracked_df):
    not_cruising = tracked_df.stops.values + tracked_df.turns.values
    if 'too_slow' in tracked_df.columns:  # group definition of cruising (see analyzeTrack.groupCruiseSpeed)
        not_cruising = not_cruising + tracked_df.too_slow.values
    non_cruising_proportion = np.count_nonzero(not_cruising) / len(not_cruising)
    cruising_proportion = 1 - non_cruising_proportion
    cruising_color = 'lightcoral'
    ax.set_ylabel('Proportion forward walking (cruising)', color=cruising_color)
    ax.bar(1, cruising_proportion, bottom=0, color=cruising_color, edgecolor='white', width=0.5)
    ax.bar(1, non_cruising_proportion, bottom=cruising_proportion, color='lightgray', edgecolor='white', width=0.5)
    ax.set_xticks([])
    ax.set_ylim([0, 1])
    return ax

def timeRibbonPlot(ax, tracked_df):
    ''' a row of dots colored by time, matching the colors in the track plot '''
    times = tracked_df.times.values[:-1]
    cols = mpl.colormaps['plasma'](np.linspace(0, 1, len(times)))
    ax.scatter(times, np.ones(len(times)), c=cols, s=10)
    return ax

def shadeBouts(ax, times, on_off, color):
    ''' shade the times when on_off is 1 (stops or turns) '''
    ylim = ax.get_ylim()
    for start, end in gaitFunctions.oneRuns(on_off):
        ax.add_patch(Rectangle(xy=(times[start], ylim[0]), width=times[end] - times[start],
                               height=ylim[1] - ylim[0], facecolor=color, alpha=0.5, edgecolor=None))
    ax.set_ylim(ylim)

def bearingPlot(ax, tracked_df):
    '''
    direction of travel over time, with turns shaded green.
    Unwrapped, so going from 359 to 1 degree is a small step, not a jump across the plot.
    '''
    times = tracked_df.times.values[1:-1]
    bearings = tracked_df.filtered_bearings.values[1:-1]
    unwrapped = np.degrees(np.unwrap(np.radians(bearings)))
    unwrapped = unwrapped - 360 * np.round(np.median(unwrapped) / 360)  # center on -180 to 180 (0 = up)
    ax.plot(times, unwrapped, color='black')
    ax.set_xticks([])
    ax.set_ylabel('Bearing (˚)')
    for side in ['top', 'right', 'bottom']:
        ax.spines[side].set_visible(False)
    shadeBouts(ax, tracked_df.times.values, tracked_df.turns.values, 'forestgreen')
    return ax

def speedDistancePlot(ax, tracked_df, scale, unit):
    ''' speed (left axis) and cumulative distance (right axis) over time, with stops shaded red '''
    times = tracked_df.times.values
    speed = tracked_df.speed.values / scale
    line1 = ax.plot(times[:-1], speed[:-1], color='black', label='speed')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Speed (' + unit + '/s)')
    ax.set_xlim([0, times[-1]])

    distance_ax = ax.twinx()
    cumulative_distance = tracked_df.cumulative_distance.values / scale
    line2 = distance_ax.plot(times[:-1], cumulative_distance[:-1], color='tab:purple', label='distance', linewidth=3)
    distance_ax.set_ylabel('Cumulative distance (' + unit + ')', color='tab:purple')

    lines = line1 + line2
    ax.legend(lines, [l.get_label() for l in lines], loc='lower right')
    shadeBouts(ax, times, tracked_df.stops.values, 'firebrick')
    return ax, distance_ax

if __name__ == "__main__":

    args = sys.argv[1:]
    if 'save' in args:
        args.remove('save')
        saveFromCommandLine(args[0] if len(args) > 0 else 'all')
    elif len(args) == 0:
        main()
    else:
        movie = None if args[0] == 'all' else args[0]
        main(movie, args[1] if len(args) > 1 else '')
