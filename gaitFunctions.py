#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
Functions shared by the tracking and analysis scripts.

    video clips and their excel files     getVideoData, checkForExcel, getFrameTimes ...
    clip identity, species and legs       getSpecies, getLegLists, getLegNames, getLegCombos ...
    coordination patterns (ICPs)          coordinatedSwingPatterns, specialSwingPatterns, getICPs ...
    files and menus                       selectFile, selectOneFromList, moveFile ...
    path tracking                         smoothFiltfilt, zeroRuns, oneRuns, changeInBearing ...
    loading sheets from a clip's excel    loadPathStats, loadTrackedPath, loadUpDownData,
                                          loadStepData, loadGaitData, loadIdentityInfo
    steps                                 getUpDownTimes, getStepSummary, getGaits, fillLegMatrix ...
    plots (plotClip, compareGroups)       plotTrack, plotLegSet, plotGaits, stepParameterPlot ...
    coordination consistency              coordinationComboConsistency ...
    stats and box plots                   formatBoxPlots, statsFromBoxData, pairwiseStats
'''

import os
import sys
import glob
import re
import importlib
import numpy as np

class Later:
    '''
    a library that is imported when it is first used. Most scripts, and the menu of trackBatch, need only
    a few functions of this file: they should not have to wait for the plotting and statistics libraries.
    '''
    def __init__(self, name):
        self._name = name

    def __getattr__(self, attribute):
        if attribute.startswith('__'):
            raise AttributeError(attribute)
        return getattr(importlib.import_module(self._name), attribute)

cv2 = Later('cv2')
pd = Later('pandas')
signal = Later('scipy.signal')
stats = Later('scipy.stats')
mpl = Later('matplotlib')
plt = Later('matplotlib.pyplot')
mpath = Later('matplotlib.path')
sns = Later('seaborn')
plotStyles = Later('plotStyles')


#### saving Excel files safely in cloud folders (OneDrive, Dropbox, iCloud) ###############

import contextlib
import shutil
import tempfile
import time as _time


# folders that clipMarker (with splitMovie) makes inside the main folder
PIPELINE_FOLDERS = ['original_videos', 'video_archive', 'tracking_in_progress', 'timestamped_videos']

def mainFolder(folder=None):
    '''
    The main folder: the one with the raw videos, and with original_videos/, video_archive/ and
    tracking_in_progress/ inside it. If `folder` (default: here) is one of those, the folder above it.
    '''
    folder = os.path.abspath(folder or os.getcwd())
    if os.path.basename(folder) in PIPELINE_FOLDERS:
        return os.path.dirname(folder)
    return folder

def clipsFolder(folder=None):
    '''
    Where the clips to track are: here if there are clips (or a step tracking plan) here,
    otherwise tracking_in_progress/ in the main folder, if there is one; otherwise here.
    '''
    import re
    folder = os.path.abspath(folder or os.getcwd())
    names = os.listdir(folder)
    has_clips = any(re.search(r'_[0-9.]+-[0-9.]+$', os.path.splitext(n)[0]) and
                    os.path.splitext(n)[1].lower() in ['.mp4', '.mov'] for n in names)
    if has_clips or 'step_tracking_plan.csv' in names:
        return folder
    in_progress = os.path.join(mainFolder(folder), 'tracking_in_progress')
    return in_progress if os.path.isdir(in_progress) else folder

def goToMainFolder():
    ''' for clipMarker and splitMovie: work in the main folder, even if started inside one of its folders '''
    main = mainFolder()
    if main != os.getcwd():
        os.chdir(main)
        print('... working in ' + main + ' (the folder with the raw videos)')

def patiently(read, file_name, *args, attempts=6, **kwargs):
    '''
    read(file_name, ...), and again after 2, 4, 8 ... s if the cloud folder is busy (TimeoutError,
    PermissionError and other OSErrors). A file that is not there is not tried again.
    '''
    wait = 2
    for attempt in range(attempts):
        try:
            return read(file_name, *args, **kwargs)
        except FileNotFoundError:
            raise
        except OSError as e:
            if attempt == attempts - 1:
                raise
            print('... cannot open ' + os.path.basename(str(file_name)) + ' (' + type(e).__name__ +
                  '), trying again in ' + str(wait) + ' s')
            _time.sleep(wait)
            wait *= 2

def readExcel(excel_file, **kwargs):
    ''' pd.read_excel (same arguments), but patient with OneDrive. Always with openpyxl, so results never depend on what is installed '''
    return patiently(pd.read_excel, excel_file, **dict({'engine': 'openpyxl'}, **kwargs))

def excelFile(excel_file, **kwargs):
    ''' pd.ExcelFile (same arguments), but patient with OneDrive '''
    return patiently(pd.ExcelFile, excel_file, **dict({'engine': 'openpyxl'}, **kwargs))

def _moveIntoPlace(local_file, destination, attempts=6):
    '''
    copy a finished local file to destination in one go: copy next to it under a temporary
    name, then rename over the old file (so the destination is never half written).
    Retries if the cloud folder is busy (TimeoutError / OSError), waiting 2, 4, 8 ... s.
    '''
    folder, name = os.path.split(os.path.abspath(destination))
    temporary = os.path.join(folder, '.~saving_' + name)
    wait = 2
    for attempt in range(attempts):
        try:
            shutil.copyfile(local_file, temporary)
            os.replace(temporary, destination)
            return
        except OSError as e:
            if attempt == attempts - 1:
                print('\n!!! Could not save ' + destination + ' (' + str(e) + ')')
                print('    the new version is kept at ' + local_file)
                raise
            print('... ' + name + ': the folder is busy (' + type(e).__name__ + '), trying again in ' + str(wait) + ' s')
            _time.sleep(wait)
            wait *= 2

@contextlib.contextmanager
def excelWriter(excel_filename, attempts=6, **kwargs):
    '''
    use like pd.ExcelWriter (same arguments): with excelWriter(f, engine='openpyxl', mode='a', ...) as writer
    Writing an xlsx (a zip file) jumps back and forth inside the file. In a cloud folder
    (~/Library/CloudStorage/OneDrive...) that can hang while the cloud app is syncing the file,
    and fail with TimeoutError [Errno 60]. So the writing is done on a local copy, which is
    then copied back in one go (see _moveIntoPlace).
    attempts: how often to try when the cloud folder is busy
    '''
    local_folder = tempfile.mkdtemp(prefix='crittergait_')
    local_file = os.path.join(local_folder, os.path.basename(excel_filename))
    if kwargs.get('mode') == 'a' and os.path.exists(excel_filename):
        patiently(shutil.copyfile, excel_filename, local_file, attempts=attempts)
    with pd.ExcelWriter(local_file, **kwargs) as writer:
        yield writer
    _moveIntoPlace(local_file, excel_filename, attempts)
    shutil.rmtree(local_folder, ignore_errors=True)

def saveWorkbook(wb, excel_filename):
    ''' wb.save(excel_filename) for an openpyxl workbook, through a local copy (see excelWriter) '''
    local_folder = tempfile.mkdtemp(prefix='crittergait_')
    local_file = os.path.join(local_folder, os.path.basename(excel_filename))
    wb.save(local_file)
    _moveIntoPlace(local_file, excel_filename)
    shutil.rmtree(local_folder, ignore_errors=True)

def fileStem(file_name):
    ''' file name without its extension: 'folder/clip_1.5-3.mp4' -> 'folder/clip_1.5-3' '''
    return os.path.splitext(file_name)[0]

def cruiseFrames(frametimes, pathstats_df):
    '''
    True for each frame inside a cruise bout ('cruise bout timing' in path_stats, from analyzeTrack:
    fast enough, no stops, no turns, not at the edge, for at least 3 s).
    None if path_stats has no 'cruise bout timing' row at all (all False if the row is empty: no bouts).
    '''
    row = pathstats_df[pathstats_df['path parameter'] == 'cruise bout timing']
    if len(row) == 0:
        return None
    times = np.asarray(frametimes, dtype=float)
    inside = np.zeros(len(times), dtype=bool)
    timing = row['value'].values[0]
    for bout in (timing.split(';') if isinstance(timing, str) else []):
        try:
            start, end = [float(x) for x in bout.strip().split('-')]
        except ValueError:
            continue
        inside |= (times >= start - 1e-3) & (times <= end + 1e-3)
    return inside

def skippedStepBouts(movie_file):
    '''
    steptracking sheets of this clip that are marked 'skipped' in the step tracking plan
    (step_tracking_plan.csv in the clip's folder, from cruiseSummaries / trackBatch step 6),
    as {sheet name: (start, end) in seconds}. Empty if there is no plan.
    '''
    import csv
    folder = os.path.dirname(os.path.abspath(movie_file))
    plan_file = os.path.join(folder, 'step_tracking_plan.csv')
    if not os.path.exists(plan_file):
        return {}
    clip = os.path.basename(fileStem(movie_file))
    skipped = {}
    with open(plan_file, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('status') == 'skipped' and row.get('sheet') and fileStem(row.get('clip', '')) == clip:
                try:
                    skipped[row['sheet']] = (float(row['start']), float(row['end']))
                except (TypeError, ValueError):
                    skipped[row['sheet']] = (np.nan, np.nan)
    return skipped

def stepTrackingSheets(excel_filename, movie_file=None):
    '''
    the steptracking sheets of a clip's excel file, leaving out bouts that are
    skipped in the step tracking plan. Returns (sheets to use, skipped sheets).
    '''
    sheets = sorted(x for x in excelFile(excel_filename).sheet_names if 'steptracking' in x)
    skipped = skippedStepBouts(movie_file or excel_filename)
    return [s for s in sheets if s not in skipped], [s for s in sheets if s in skipped]

#### video parameters and files associated with a video clip

def getVideoData(movie_file, printOut = True):
    # used by timeStamper
    if len(glob.glob(movie_file)) == 0:
        sys.exit('Cannot find ' + movie_file)
    else:
        vid = cv2.VideoCapture(movie_file)
        vid_width  = int(vid.get(3))
        vid_height = int(vid.get(4))
        actual_fps = vid.get(5)
        vid_fps = int(np.round(actual_fps))
        vid_frames = int(vid.get(7))
        vid.release()
        vid_length = np.around(vid_frames / actual_fps, decimals = 2)
    if printOut == True:
        printString = 'width: ' + str(vid_width)
        printString += ', height: ' + str(vid_height)
        printString += ', fps: ' + str(vid_fps)
        printString += ', #frames: ' + str(vid_frames)
        printString += ', duration: ' + str(vid_length)
        print(printString)
    return (vid_width, vid_height, vid_fps, vid_frames, vid_length)

def checkForExcel(movie_file):
    # changed name from check_for_excel
    excel_filename = fileStem(movie_file) + '.xlsx'
    return os.path.exists(excel_filename), excel_filename

def displayFrame(frame):
    # show the frame
    cv2.imshow('press any key to exit', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def getFirstFrame(videofile):
    vidcap = cv2.VideoCapture(videofile)
    success, image = vidcap.read()
    if success:
        return image

def getFirstLastFrames(movie_file):
    '''
    first and last frames of a movie (from <clip>_first.png / <clip>_last.png if saved)
    the last frame is found by jumping to near the end of the movie (fast),
    then reading forward to the last frame that can be read
    '''
    filestem = fileStem(movie_file)

    first_frame_file = filestem + '_first.png'
    last_frame_file = filestem + '_last.png'

    if len(glob.glob(first_frame_file)) > 0:
        first_frame = cv2.imread(first_frame_file)
    else:
        vidcap = cv2.VideoCapture(movie_file)
        success, first_frame = vidcap.read()
        vidcap.release()
        if not success:
            print('cannot get an image from ' + filestem)
            first_frame = None

    if len(glob.glob(last_frame_file)) > 0:
        last_frame = cv2.imread(last_frame_file)
    else:
        vidcap = cv2.VideoCapture(movie_file)
        num_frames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
        last_frame = None
        for back in [5, 30, num_frames]:  # if the jump fails, start further back
            vidcap.set(cv2.CAP_PROP_POS_FRAMES, max(num_frames - back, 0))
            while True:
                ret, frame = vidcap.read()
                if not ret:
                    break
                last_frame = frame
            if last_frame is not None:
                break
        vidcap.release()

    return first_frame, last_frame

def getFrameTimes(movie_file):
    '''
    time (seconds) of each frame of a movie: from the pathtracking sheet of its excel file,
    or by reading through the movie (frame number / fps, as in splitMovie), and then
    saved in a pathtracking sheet if the excel file exists
    '''
    excel_file_exists, excel_filename = checkForExcel(movie_file)
    pathtracking_df = readSheet(excel_filename, 'pathtracking') if excel_file_exists else None
    if pathtracking_df is not None and 'times' in pathtracking_df.columns:
        return pathtracking_df['times'].values

    print('Getting frame times for ' + movie_file)
    vid = cv2.VideoCapture(movie_file)
    fps = vid.get(cv2.CAP_PROP_FPS)
    frame_times = []
    while vid.grab():  # grab without decoding: just counting frames
        frame_times.append(round((len(frame_times) + 1) / fps, 4))
    vid.release()
    frame_times = np.array(frame_times)

    if excel_file_exists:
        with excelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
            pd.DataFrame({'times': frame_times}).to_excel(writer, index=False, sheet_name='pathtracking')
    return frame_times

def superImposedFirstLast(movie_file):
    # superimpose first and last frames
    first_frame, last_frame = getFirstLastFrames(movie_file)
    combined_frame = cv2.addWeighted(first_frame, 0.3, last_frame, 0.7, 0)
    return combined_frame

### identity parameters for individual clip

def identityPrintOrder():
    # changed from identity_print_order
    # used by timeStamper
    return ['file_stem','sample_number','month','date','species','num_legs','treatment','individualID','time_range',
            'initials','#frames','fps','width','height','duration']

def getSpecies(movie_file):
   '''
   input: movie_file = a clip for a video with a descriptive filename (or an associated excel file)

   returns: species = the best guess for what species is shown in the movie file
   '''
   excel_file_exists, excel_filename = checkForExcel(movie_file)
   if not excel_file_exists:
      sys.exit('No excel file for ' + movie_file + ', need to track and record steps!')
   info = loadIdentityInfo(movie_file, excel_filename)
   if info is None:
      sys.exit('No identity sheet in ' + excel_filename)
   if 'species' not in info:
      sys.exit('No species info in ' + excel_filename)
   return info['species']

### leg characteristics for particular video clips or species

def getInsects():
    return ['ant','wasp','beetle','hexapod','insect']

def getTetrapods():
    return ['tetrapod','tetrapods','cat','dog','horse','lizard','squirrel','mouse',
            'deer','duiker','hippo','cheetah','cow','monkey']

def getTardigrades():
    return ['tardigrade','exemplaris','ramazzottius','minibiotus','macrobiotus','milnesium',
            'echiniscus','paramacrobiotus','xerobiotus','convergens','hypsibius']

def getLegLists(species, printreport=False):

    num_legs = getFeetFromSpecies(species)
    all_legs = getLegNames(num_legs)
    # print(all_legs) # testing
    tardigrades = getTardigrades()

    if species in tardigrades:
        coordinated_legs = all_legs[:6]
        special_legs = all_legs[6:]
    else:
        coordinated_legs = all_legs
        special_legs = []

    if printreport:
        print(' ... coordinated legs: ',coordinated_legs)
        print(' ... special legs:     ',special_legs)

    return coordinated_legs, special_legs

def getFeetFromSpecies(species='tardigrade'):
    tardigrades = getTardigrades()
    tetrapods = getTetrapods()
    if species in ['two','human', '2' , 'rear', 'tardigrade_rear']:
        num_legs = 2
    elif species in tetrapods + ['4', 'four']:
        num_legs = 4
    elif species in ['lateral','insect','tardigrade_lateral','six','ant','wasp','6']:
        num_legs = 6
    elif species in tardigrades + ['spider','eight','8']:
        num_legs = 8
    else:
        selection = input('Enter number of legs for this critter: ')
        num_legs = int(selection)
    return num_legs

def getLegNames(num_legs=6):
    # replaces get_leg_list
    '''
    input: num_legs = the number of legs (e.g. 2)

    return: the abbreviated names for legs (e.g. L1, R1)
    '''
    all_legs = []
    if num_legs % 2 != 0:
        print('Need an even number of legs')
        return []
    one_side = int(num_legs / 2)
    
    for i in range(1,one_side+1):
        for side in ['L','R']:
            leg = side + str(i)
            all_legs.append(leg)
    return all_legs

def getLegCombos(species):

    '''
    Gets named leg combinations depending on the species
        all
        all left
        all right
        coordinated all
        coordinated left
        coordinated right
        special all
        special left
        special right
        pairs

    Parameters
    ----------
    num_legs : integer
        The number of legs

    Returns
    -------
    leg_combos : dictionary  
        key is combo name, and value is list of legs in that combo

    '''

    num_legs = getFeetFromSpecies(species)

    if num_legs % 2 != 0:
        print('Odd number of legs - that is ODD')
        return None
    
    oneside = int(num_legs/2)
    segments = np.arange(1, oneside+1)
    all_left = ['L' + str(x) for x in segments]
    all_right = ['R' + str(x) for x in segments]
    all_legs = all_left + all_right

    leg_combos = {'all legs':all_legs, 'all left':all_left, 'all right':all_right}

    coordinated_legs, special_legs = getLegLists(species, printreport=False)

    if len(coordinated_legs) > 0 and len(special_legs) > 0: # two categories of legs
        leg_combos['coordinated all'] = coordinated_legs
        leg_combos['coordinated left'] = [x for x in coordinated_legs if 'L' in x]
        leg_combos['coordinated right'] = [x for x in coordinated_legs if 'R' in x]

    elif len(special_legs) > 0:
        leg_combos['special legs'] = special_legs
        # assuming there is just a single pair of special legs

    for segment in segments:
        pair_key = 'pair ' + str(segment)
        leg_combos[pair_key] = ['L'+str(segment), 'R'+str(segment)]

    return leg_combos

def getOffsetRelationships(coordinated_legs, firstlast = False):
    '''
    Docstring for getOffsetRelationships
    
    input coordinated_legs: list of legs expected to be moving in a coordinated way
    input firstlast: if True, then we consider offset between first and last ipsilateral legs

    return: ipsi_legs = a dictionary where key is individual leg, value is anterior ipsilateral leg
    return: contra_leg = a dictionary where key is individual leg, value is contralateral leg
    '''
    # firstlast = 
    ipsi_legs = {}
    contra_legs = {}

    # set up ipsilateral leg relationships
    for i in range(len(coordinated_legs)-1, 2, -2):
        ipsi_legs[coordinated_legs[i]] = coordinated_legs[i-2]
        ipsi_legs[coordinated_legs[i-1]] = coordinated_legs[i-3]
    # print(ipsi_legs) # testing

    ### option to include first-->last in ipsi legs
    if firstlast:
        ipsi_legs[coordinated_legs[0]] = coordinated_legs[-1]

    # set up contralateral leg relationships
    for i in range(0,len(coordinated_legs),2):
        contra_legs[coordinated_legs[i]] = coordinated_legs[i+1]
        contra_legs[coordinated_legs[i+1]] = coordinated_legs[i]
    # print(contra_legs) # testing
    return ipsi_legs, contra_legs

def getCoordinatedSwings(up_legs, ref_leg, coordinated_leg):
    '''
    :param up_legs: a list of legs in swing phase for every frame of a video clip
    :param ref_leg: a leg (e.g. 'L3') for which we want to get coordinated swings with another leg
    :param coordinated_leg: a leg (e.g. 'R2') for which we want to assess swing coordination with the ref_leg

    :return an array of proportions for each ref_leg swing where the coordinated_leg is also in swing phase
    '''
    frames_swinging = 0
    coordinated_swinging = 0

    swing_together_proportions = []

    for frame in up_legs:
        if ref_leg in frame:
            frames_swinging += 1
            if coordinated_leg in frame:
                coordinated_swinging += 1
                # print(frame) # testing
        else:
            # if we have data for this swing, process it
            if frames_swinging > 0:
                swing_together_proportions.append(coordinated_swinging / frames_swinging)
            # reset to no swing
            frames_swinging = 0
            coordinated_swinging = 0

    return np.array(swing_together_proportions)

def specialSwingPatterns(leg_list):

    leg_list = sorted(leg_list)

    if len(leg_list) == 2:

        stand = ['']
        singles = [leg_list[0], leg_list[1]]
        hop = ['_'.join(singles)]

        special_swing_patterns = {
            'full support':stand,
            'step':singles,
            'hop':hop
            }
    return special_swing_patterns

def coordinatedSwingPatterns(num_legs):
    '''
    Get leg coordination patterns from # of legs
    DIAGONAL-UP: L3R2, L2R1, L1R3
                    Left 3-2-1, Right 2-1-3 (first → last on right)
    DIAGONAL-DOWN: L3R1, L2R3, L1R2
                    Left 3-2-1, Right 1-3-2 (last → first on right)
    DIAGONAL-SYMMETRIC: (average of all above)
    GALLOP: L3R3, L2R2, L1R1
    Left 3-2-1, Right 3-2-1
    DIAGONAL PAIR: L3R2L1, R3L2R1 (tripod)
                    321 LRL 321 RLR
    '''
    num_per_side = int(num_legs/2)
    back_to_front = np.arange(num_per_side,0,-1)
    last_first = np.roll(back_to_front, shift = 1)
    first_last = np.roll(back_to_front, shift = -1)

    # make empty arrays for each coordination type
    singles = np.empty(num_legs, dtype = object)
    diagonal_up = np.empty(num_per_side, dtype=object)
    diagonal_down = np.empty(num_per_side, dtype=object)
    gallop = np.empty(num_per_side, dtype=object)
    Lpace = []
    Rpace = []
    jumplist = []

    sides = 'LR' * num_per_side
    Lsides = sides[:num_per_side]
    Rsides = sides[1:num_per_side+1]
    Lpairs = []
    Rpairs = []

    j = 0
    for i, segment in enumerate(back_to_front):
        leftfoot = 'L' + str(segment)
        rightfoot = 'R' + str(segment)
        jumplist.extend([leftfoot,rightfoot])
        singles[j] = leftfoot
        singles[j+1] = rightfoot
        j += 2
        Lstring = 'L' + str(segment) + '_R' 
        diagonal_up[i] = Lstring + str(first_last[i])
        diagonal_down[i] = Lstring + str(last_first[i])
        gallop[i] = Lstring + str(segment)
        Lpairs.append(Lsides[i] + str(segment))
        Rpairs.append(Rsides[i] + str(segment))
        Lpace.append('L' + str(segment))
        Rpace.append('R' + str(segment))
    
    stand = ['']
    diagonal_symmetric = np.hstack([diagonal_up, diagonal_down])
    alternating = ['_'.join(sorted(Lpairs)), '_'.join(sorted(Rpairs))]
    pace = ['_'.join(sorted(Lpace)), '_'.join(sorted(Rpace))]
    jump = ['_'.join(sorted(jumplist))]
    
    # single leg support
    single_support = []
    for leg in singles:
        single_support.append('_'.join(sorted([x for x in singles if x != leg])))

    # does not fit in any category
    unclassified = ['unclassified']

    # return dictionary of coordinated swing patterns, based on number of legs
    stand_description = 'full support'
    if num_legs == 2:
        pattern_list = [stand_description, 'step','hop']
        patterns = [stand, singles, gallop]
    elif num_legs == 4:
        pattern_list = [stand_description,'amble','trot','pace','gallop','single leg', 'jump', 'unclassified']
        patterns = [stand, singles, alternating, pace, gallop, single_support, jump, unclassified]
    elif num_legs == 6:
        pattern_list = [stand_description,'pentapod','tetrapod canonical','tetrapod gallop','tripod',
                        'pace', 'single leg', 'jump','unclassified']
        patterns = [stand, singles, diagonal_symmetric, gallop, alternating, pace, single_support, jump, unclassified]
    else:
        pattern_list = [stand_description,'amble','diagonal pair','galloping pair','alternating',
                        'pace', 'single leg', 'jump','unclassified']
        patterns = [stand, singles, diagonal_symmetric, gallop, alternating, pace, single_support,  jump, unclassified]
    coordinated_swing_patterns = dict(zip(pattern_list,patterns))

    return pattern_list, coordinated_swing_patterns

def getICPgroup(numfeet):
    if numfeet == 2:
        return 'bipod'
    elif numfeet == 4:
        return 'tetrapod'
    elif numfeet == 6:
        return 'hexapod'
    elif numfeet == 8:
        return 'octopod'
    else:
        sys.exit('I do not know what kind of animal this is')

### system and file management

def moveFile(fname,destination_directory):
    
    # changed from move_file
    # used by timeStamper
    from pathlib import Path
    
    currentdir = os.getcwd()
    currpath = os.path.join(currentdir, fname)
    newpath = os.path.join(currentdir, destination_directory, fname)

    # make the directory if it is not there already
    os.makedirs(os.path.join(currentdir, destination_directory), exist_ok=True)
    
    try:
        Path(currpath).rename(newpath)
        print('Moved ' + fname + ' to ' + destination_directory)
    except OSError as problem:
        print('\nCould not move ' + fname + ' to ' + destination_directory + ' (' + str(problem) + ')')
        print('You may want to move it on your own\n')

def getFileList(filetypes = ['mov','mp4']):
    # filetypes is a list of extensions
    # get list of files with a certain extension
    file_list = []
    for filetype in filetypes:
        searchterm = '*.' + filetype
        file_list.extend(glob.glob(searchterm))
    return sorted(file_list)

def selectFile(filetypes = ['mov','mp4']):
    '''
    input:  filetypes = a list of file extensions,
        show list of files in current working directory that match extensions in the list
        prompt for user selection
    return: selected_file = a file selected from list
    '''

    file_list = getFileList(filetypes)
    # print(movie_files)
    if len(file_list) > 0:
        selected_file = selectOneFromList(file_list)
    else:
        selected_file = ''
        print('Cannot find a file that matches ' + ' or '.join(filetypes) + ' - do you have one here?')
    return selected_file

def selectOneFromList(li):
    '''
    input:  li = a list
        display list and prompt for user selection (asks again after a typing mistake)
    return: the item selected
    '''
    print('\nChoose from this list : ')
    for i, thing in enumerate(li):
        print(str(i + 1) + ': ' + str(thing))
    while True:
        entry = input('\nWhich ONE would you like? ').strip()
        if entry.isdigit() and 1 <= int(entry) <= len(li):
            choice = li[int(entry) - 1]
            print('\nYou chose ' + str(choice) + '\n')
            return choice
        print('==> "' + entry + '" is not a number from 1 to ' + str(len(li)) + ', try again')

def selectMultipleFromList(li):
    '''
    input: li = a list
        show items in list
        prompt user to select one item, several (separated by commas), or all
        (asks again after a typing mistake)
    return: a list of items selected
    '''
    print('\nChoose from this list (separate by commas if multiple choices): ')
    for i, thing in enumerate(li):
        print(str(i + 1) + ': ' + str(thing))
    print(str(len(li) + 1) + ': select ALL')
    while True:
        entry = input('\nWhich number(s) do you want? ').strip()
        numbers = [x.strip() for x in entry.split(',') if x.strip()]
        if numbers and all(x.isdigit() and 1 <= int(x) <= len(li) + 1 for x in numbers):
            if str(len(li) + 1) in numbers:
                print('\nYou chose them all\n')
                return list(li)
            choices = [li[int(x) - 1] for x in numbers]
            print('You chose: ' + ' and '.join(str(c) for c in choices))
            return choices
        print('==> "' + entry + '" is not one or more numbers from 1 to ' + str(len(li) + 1) + ', try again')

### doing things to vectors of data

def addNoise(vec, fuzziness):
    """
    Adds noise to a vector or list

    Args:
        vec (list or numpy array): Vector of numbers.
        fuzziness (float): Add +/- fuzziness to each element of vector.

    Returns:
        noisyvec: vector +/- fuzziness for each element of vector.
    """
    rng = np.random.default_rng()
    noise = 1 + fuzziness * rng.standard_normal(len(vec))
    noisyvec = noise * vec
    return noisyvec

def omitNan(arr):
    arr = np.asarray(arr, dtype=float)
    return arr[~np.isnan(arr)]

def replaceNanNone(arr):
    ''' text values as they are; missing values (nan, None) as '' '''
    return np.array([val if isinstance(val, str) else '' for val in arr], dtype=object)

### Tracking

def smoothFiltfilt(x, pole=3, freq=0.1):

    '''
    adapted from https://swharden.com/blog/2020-09-23-signal-filtering-in-python/
    output length is same as input length
    as freq increases, signal is smoothed LESS

    Parameters
    ----------
    x : numpy array
        numpy array of x or y coordinates
    pole : integer
        see documentation.
    freq : floating point decimal between 0 and 1
        see documentation

    Returns
    -------
    filtered: numpy array
        smoothed data
    '''
    # b, a = scipy.signal.butter(pole, freq)
    # filtered = scipy.signal.filtfilt(b,a,x)
    sos = signal.butter(pole, freq, output = 'sos')
    filtered = signal.sosfiltfilt(sos, x)
    
    return filtered

def getTrackingConfidence(problem_frames, difference_threshold, printme = False):
    tracking_confidence = round( 100 - (sum(problem_frames) / len(problem_frames)) * 100 , 2)
    if printme:
        print('Tracking confidence at a pixel threshold of ' + str(difference_threshold) + ' is ' + str(tracking_confidence) + '%')
        if tracking_confidence < 90:
            print('... you might want to try running autoTracker again with a different pixel threshold')
            if difference_threshold < 15:
                new_threshold = 25
            else:
                new_threshold = 12
            print('... try a threshold of ' + str(new_threshold) + ' instead of ' + str(difference_threshold))
    return tracking_confidence

def labelTimes(frametimes, labeltimes, buffer):
    '''
    Goal is to add label to a movie that gradually appears and disappears
    
    Take a vector of times, and return a vector of alphas
        alpha = 1 during the times when an event is occurring
            alpha ranges from 0 to 1 during buffer before event
            alpha ranges from 1 to zero during buffer after event
        
    Parameters
    ----------
    frametimes : numpy array
        A vector of times for each frame during the video
    labeltimes : numpy array
        A vector of times that should be labeled 
    buffer : TYPE
        The number of time increments (video frames) during which
        the fade-in or fade-out occurs

    Returns
    -------
    alphas : numpy array
        A vector of alphas to show text

    '''
    
    alphas = np.zeros(len(frametimes))
    buffervals = np.linspace(0,1,buffer+2)[1:-1]
    rev_buffervals = np.flip(buffervals)
    # print(buffervals) # testing oK

    for i, frametime in enumerate(frametimes[:-1]):
        
        current_alpha = alphas[i]
        # print(frametime) # testing OK
        
        if frametime in labeltimes:
            alphas[i] = 1
            # print('in list') # testing OK
        
        else:
            
            # look in frames AFTER this one (i.e. frame i) ... 
            for j, b in enumerate(np.arange(buffer)):
                
                if i + j < len(frametimes):
                    if frametimes[i + j] in labeltimes:
                        # print('coming up soon',j)
                        alpha_val = rev_buffervals[j]
                        if alpha_val > current_alpha:
                            alphas[i] = alpha_val
                            break
                            
                    # look in frames BEFORE this one (i.e. before frame i)
                    elif i - (j+1) >= 0 and frametimes[i - (j+1)] in labeltimes:
                        # print('saw it awhile ago', j)
                        alpha_val = rev_buffervals[j]
                        if alpha_val > current_alpha:
                            alphas[i] = alpha_val
                            break
    
    return alphas 

def zeroRuns(a):
    '''
    From a 1-d array (vector) of zeros and ones
    Find the indices where each 'bout' of zeros starts and stops

    Parameters
    ----------
    a : numpy array
        a vector of zeros and ones.

    Returns
    -------
    ranges : numpy array
        start and end indices of each 'run' of zeros within a.

    changed name from zero_runs
    '''
    # Create an array that is 1 where a is 1, and pad each end with an extra 0.
    iszero = np.concatenate(([0], np.equal(a, 0).view(np.int8), [0]))
    absdiff = np.abs(np.diff(iszero))
    # Runs start and end where absdiff is 1.
    ranges = np.where(absdiff == 1)[0].reshape(-1, 2)
    return ranges

def oneRuns(a):
    '''
    From a 1-d array (vector) of zeros and ones
    Find the indices where each 'bout' of ones starts and stops

    Parameters
    ----------
    a : numpy array
        a vector of zeros and ones.

    Returns
    -------
    ranges : numpy array
        start and end indices of each 'run' of ones within a.

    changed name from one_runs
    '''
    # Create an array that is 1 where a is 1, and pad each end with an extra 0.
    isone = np.concatenate(([0], np.equal(a, 1).view(np.int8), [0]))
    absdiff = np.abs(np.diff(isone))
    # Runs start and end where absdiff is 1.
    ranges = np.where(absdiff == 1)[0].reshape(-1, 2)
    if len(ranges) > 0 and ranges[-1][1] == len(a):
        ranges[-1][1] = len(a)-1
    return ranges

def need_tracking():
    print('\n ==> Need to run autoTracker.py before analyzing the path!\n')

def loadPathStats(movie_file):
    ''' {parameter: value} from the path_stats sheet, or {} if there is none '''
    df = readSheet(fileStem(movie_file) + '.xlsx', 'path_stats')
    if df is None or 'path parameter' not in df.columns:
        return {}
    return dict(zip(df['path parameter'].values, df['value'].values))

def readSheet(excel_file, sheet):
    ''' a sheet of an excel file as a dataframe, or None if the file or the sheet is not there '''
    if not os.path.exists(excel_file):
        return None
    try:
        return readExcel(excel_file, sheet_name=sheet, index_col=None)
    except ValueError:  # no sheet with that name
        return None

def loadUpDownData(excel_file, sheet = 'steptracking'):
    '''
    get step up and down times for a movie
    
    Parameters
    ----------
    excel_file : string
        file name for an excel file (.xlsx) associated with a movie clip

    Returns
    -------
    mov_data : dictionary
        keys = leg_state (e.g. 'L1_up', or 'R4_down')
        values = a string of integers representing timing in milliseconds
    excel_filename : string
        fine name of excel spreadsheet associated with movie_file.

    '''
    excel_filename = fileStem(excel_file) + '.xlsx'
    df = readSheet(excel_filename, sheet)
    if df is None or 'leg_state' not in df.columns:
        needFrameStepper()
    # times as text ("0.045 0.5 ..."): a single time can come back from excel as a number
    mov_data = {leg_state: ('' if pd.isna(times) else str(times))
                for leg_state, times in zip(df['leg_state'].values, df['times'].values)}

    num_feet = getNumFeet('junk', excel_filename)
    if len(mov_data) < 2 * num_feet:
        sys.exit('Need to finish tracking all legs with frameStepper.py! \n')
    return mov_data, excel_filename


def loadGaitData(movie_file, excel_filename = ''):
    '''
    Parameters
    ----------
    movie_file : string
        file name of a movie (.mov).
    excel_filename : string
        name of the excel file associated with a clip. The default is ''.

    Returns
    -------
    gait_df : pandas dataframe
        contents of the 'gait_styles' sheet in the excel file.

    '''
    if len(excel_filename) == 0:
        excel_filename = fileStem(movie_file) + '.xlsx'
    gait_df = readSheet(excel_filename, 'gait_styles')
    if gait_df is None:
        print(' ... no gait_styles in ' + excel_filename + ': run frameStepper.py, then analyzeSteps.py')
    return gait_df

def loadStepData(movie_file, excel_filename = ''):
    '''
    Parameters
    ----------
    movie_file : string
        file name of a movie (.mov).

    Returns
    -------
    stepdata_df : pandas dataframe
        parameters for every step ... in step_timing sheet, from analyzeSteps.

    '''
    if len(excel_filename) == 0:
        excel_filename = fileStem(movie_file) + '.xlsx'
    step_df = readSheet(excel_filename, 'step_timing')
    if step_df is None:
        print(' ... no step timing data yet, need to run analyzeSteps.py ... ')
    return step_df

def loadTrackedPath(movie_file):
    '''
    From pathtracking tab, produced by autoTracker (and analyzePath)
    frametimes, coordinates, per-frame speed, distance, bearings . . . 

    Parameters
    ----------
    movie_file : string
        file name of a movie (.mov).

    Returns
    -------
    tracked_df : pandas dataframe
        frametimes, coordinates, etc.
    excel_filename : string
        file name of excel file associated with the movie

    '''
    excel_filename = fileStem(movie_file) + '.xlsx'
    tracked_df = readSheet(excel_filename, 'pathtracking')
    if tracked_df is None or 'xcoords' not in tracked_df.columns:
        need_tracking()
        return None, None
    return tracked_df, excel_filename

def loadIdentityInfo(movie_file, excel_file = ''):
    '''
    get information about the clip from the identity tab of the excel spreadsheet associated with the clip

    Parameters
    ----------
    movie_file : string
        file name of a movie (.mov).

    Returns
    -------
    identity_info : dictionary
        movie identity information in identity sheet, from initializeClip
        keys = movie data parameters, e.g. date, treatment, individualID, time_range ...
        values = values for these parameters

    '''
    
    if len(excel_file) == 0:
        excel_file = fileStem(movie_file) + '.xlsx'
    identity_df = readSheet(excel_file, 'identity')
    if identity_df is None or 'Parameter' not in identity_df.columns:
        print('No data in identity sheet for ' + excel_file)
        return None
    return dict(zip(identity_df['Parameter'].values, identity_df['Value'].values))

def fillLastBit(vec,startval,endval,numtofill):
    increment = (endval - startval) / numtofill
    # print('\n',startval,endval,increment,'\n')
    if numtofill <= len(vec):
        newvec = np.copy(vec)
        for i in np.arange(numtofill):
            idx = len(vec) - numtofill + i
            newvec[idx] = vec[idx] + i * increment
    else:
        newvec = np.linspace(startval,endval,len(vec))
    return newvec


def changeInBearing(bearing1, bearing2):
    # changed name from change_in_bearing
    '''
    need some care:  if successive bearings cross north (i.e. 0/360) ...
    both will be near (e.g. within ~20 degrees) of 0 or 360
    and so we need to adjust how we calculate difference in bearing
    '''

    buffer = 80
    
    # changd on 10Oct23 to allow delta_bearing to be negative if going LEFT
    if bearing1 > 360-buffer and bearing2 < buffer: # the path crossed North from left to right
        delta_bearing = bearing2 + 360 - bearing1
    elif bearing2 > 360-buffer and bearing1 < buffer: # the path crossed North from right to left
        delta_bearing = bearing2 - (360 + bearing1)
    else:
        delta_bearing = bearing2 - bearing1
    
    return delta_bearing

def needFrameStepper():
    sys.exit('==> Need to track legs with frameStepper.py <== \n')

### Plots and plot parameters

def plotTrack(ax, ax_colorbar, movie_file, tracked_df, addStopsTurns = True):
    
    times = tracked_df.times.values
    xcoords = tracked_df.xcoords.values
    ycoords = tracked_df.ycoords.values
    smoothedx = tracked_df.smoothed_x.values
    smoothedy = tracked_df.smoothed_y.values
    
    combined_frame = superImposedFirstLast(movie_file)
    combined_frame = combined_frame[:, :, [2, 1, 0]] # convert BGR to RGB

    ax.imshow(combined_frame) # combined_frame or last_frame
    
    # plot path of raw coordinates (i.e. not smoothed)
    # a.plot(xcoords,ycoords, linewidth=8, color = 'gray') # raw coordinates
    
    cmap_name = 'plasma'
    cmap = mpl.colormaps.get_cmap(cmap_name)
    cols = cmap(np.linspace(0,1,len(xcoords)))
    ax.scatter(xcoords,ycoords, s=50, c = 'k', alpha = 0.2) # raw coordinates
    ax.scatter(smoothedx, smoothedy, c = cols, s=5) # smoothed data
    
    ax.set_xticks([])
    ax.set_yticks([])
    
    # add legend/colorbar for time
    norm = mpl.colors.Normalize(vmin=0, vmax=times[-1])
    plt.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), label = 'Time (sec)', cax = ax_colorbar)
    
    # add stops and turns
    if addStopsTurns:
        
        arrowup, arrowdown, cut_arrowup, cut_arrowdown = getArrowMarkers()
        markersize = 15
        stop_color = 'firebrick' # 'tab:red' or 'firebrick'
        turn_color = 'forestgreen' # 'limegreen' or 'tab:green' or 'green' or 'forestgreen'
    
        # get runs of stops ... the stop marker will be plotted in the beginning of the stop bout
        stops = tracked_df.stops.values
        stop_bouts = oneRuns(stops)
        # stop_indices = [int((x[0]+x[1])/2) for x in stop_bouts] #  at middle of bout
        stop_indices = [x[0] for x in stop_bouts] # at beginning of bout
        stop_x = [smoothedx[i] for i in stop_indices]
        stop_y = [smoothedy[i] for i in stop_indices]
    
        # plot stops
        ax.plot(stop_x, stop_y, "8", markersize=markersize, markerfacecolor=stop_color, markeredgecolor="k")
    
        # get turns ... the turn marker will be plotted at the END of the turn
        turns = tracked_df.turns.values
        turn_bouts = oneRuns(turns)
        turn_indices = [x[1] for x in turn_bouts]
    
        turn_x = [smoothedx[i] for i in turn_indices]
        turn_y = [smoothedy[i] for i in turn_indices]
    
        turn_directions = np.zeros(len(turn_bouts))
        for i, idx in enumerate(turn_indices):
            turn_directions[i] = np.mean(tracked_df.filtered_bearings.values[idx:idx+5])
    
        # plot turns
        # print(turn_directions) # testing OK
        for i, angle in enumerate(turn_directions):
            t = mpl.markers.MarkerStyle(marker=arrowup)
            t._transform = t.get_transform().rotate_deg(-angle)
            ax.plot(turn_x[i], turn_y[i], marker=t, markersize=markersize, markerfacecolor=turn_color, markeredgecolor="k")

    return ax, ax_colorbar

def getArrowMarkers():
    # homemade arrow markers (vector paths) for use in plots
    arrowhead_offset = 0.3
    arrowhead_length = 0.4
    arrowup_verts = [
       (arrowhead_offset, 0),  # left, bottom
       (arrowhead_offset, 1-arrowhead_length),  # left, top before arrow
       (0, 1-arrowhead_length), # left lower corner of arrow
       (0.5, 1), # top point of arrow
       (1, 1-arrowhead_length), # right lower corner of arrow
       (1-arrowhead_offset, 1-arrowhead_length),  # right, top before arrow
       (1-arrowhead_offset, 0.),  # right, bottom
       (0., 0),  # ignored
    ]

    arrowup_verts = [(x[0]*2 - 1,x[1]*2-1) for x in arrowup_verts]
    arrowdown_verts = [(x[0],-x[1]) for x in arrowup_verts]

    arrow_codes = [
        mpath.Path.MOVETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.LINETO,
        mpath.Path.CLOSEPOLY,
    ]
    arrowup   = mpath.Path(arrowup_verts, arrow_codes)
    arrowdown = mpath.Path(arrowdown_verts, arrow_codes)

    # some voodoo here
    flipped = arrowdown.vertices[::-1, ...]
    flipped[0] = [-0.4,1]

    # cirle 
    circle = mpath.Path.unit_circle()

    cut_vertsup   = np.concatenate([circle.vertices, arrowup.vertices])
    cut_vertsdown = np.concatenate([circle.vertices, flipped])

    cut_codesup   = np.concatenate([circle.codes, arrowup.codes])
    cut_codesdown = np.concatenate([circle.codes, arrowdown.codes])

    cut_arrowup   = mpath.Path(cut_vertsup,   cut_codesup)
    cut_arrowdown = mpath.Path(cut_vertsdown, cut_codesdown)
    
    return arrowup, arrowdown, cut_arrowup, cut_arrowdown

### Step tracking

def getNumFeet(movie_file, excel_file = ''):
    # changed name from get_num_feet
    # Get the number of feet from the excel file    
    if len(excel_file) == 0:
        # load identity info
        identity_info = loadIdentityInfo(movie_file) or {}
        if 'num_legs' in identity_info.keys():
            num_feet = int(identity_info['num_legs'])
        else:
            import initializeClip
            identity_info = initializeClip.main(movie_file)
            if identity_info['num_legs'] > 0:
                num_feet = int(identity_info['num_legs'])
            else:
                # assume 8
                num_feet = 8
    else:
        identity_info = loadIdentityInfo('', excel_file) or {}
        if 'num_legs' not in identity_info:
            sys.exit('No num_legs in the identity sheet of ' + excel_file)
        num_feet = int(identity_info['num_legs'])
        
    # print(num_feet,'feet on this critter')
    return num_feet

def getUpDownTimes(mov_data):
    '''
    a function to take a mov_data dictionary and get up/down timing for a given leg

    Parameters
    ----------
    mov_data : dictionary
        keys = leg_state (e.g. 'L1_up', or 'R4_down')
        values = a string of integers representing timing in milliseconds

    Returns
    -------
    up_down_times : dictionary
        a dictionary of lists, of up and down timing in seconds
        keyed by leg, e.g. leg_dict['R4']['u']  ( = [ 2,5,6,8 ... ] )
        values are in seconds!
    latest_event : integer
        the time in milliseconds at which the last up or down step was recorded.

    '''
    up_down_times = {}
    latest_event = 0

    for leg_state in mov_data.keys():
        leg,state = leg_state.split('_')
        if leg not in up_down_times.keys():
            up_down_times[leg] = {}
        times = [float(x) for x in str(mov_data[leg_state]).split()]
        if times and max(times) > latest_event:
            latest_event = max(times)
        if state == 'down':
            up_down_times[leg]['d'] = times
        elif state == 'up':
            up_down_times[leg]['u'] = times

    return up_down_times, latest_event

def getStepSummary(downs, ups):

    # only want COMPLETE gait cycles ... so a Down first and a Down last
    if downs[0] > ups[0]:
        ups = ups[1:] # if an UP comes first, get rid of it
        
    # but if we get rid of an up and it's the ONLY step ... then we are in trouble
    if len(ups) == 0:
        print('No good data for this leg!')   
    elif ups[-1] > downs[-1]:
        ups = ups[:-1] # if an UP comes last, get rid of it

    stance_times = []
    swing_times = []
    gait_cycles = []
    duty_factors = []
    mid_swings = []

    # skip if not enough data, or if data bad
    if len(downs) < 2:
        print('No stance/swing/gait data for this leg')
    elif len(downs) != len(ups) + 1:
        print('Mismatch steps for this leg')
    else:
        stance_times = getIntervals(downs, ups, 4) # getIntervals wants to know how much to round values
        swing_times = getIntervals(ups, downs, 4)
        gait_cycles = getIntervals(downs[:-1], downs[1:], 4)
        duty_factors = np.around(np.array(stance_times) / np.array(gait_cycles), 4)

        half_swings = np.array(swing_times) / 2
        mid_swings = np.around(ups + half_swings, 4)

    return downs, ups, stance_times, swing_times, gait_cycles, duty_factors, mid_swings

# a function to take two lists and return a list of intervals between the list items
# every item in list 1 will have an associated interval
# set so beginning = lowest value in list 1, and end = highest value in list 2
def getIntervals(list1, list2, dec_round=3):
    intervals = []

    if list1[-1] >= list2[-1]:
        # last item of list1 is greater than last item of list2
        # ... so we will ignore the last item of list1
        list1 = list1[:-1]

    if list2[0] <= list1[0]:
        # first item of list2 is less than first item of list1
        # ... so we will ignore the first item of list2
        list2 = list2[1:]

    if len(list2) == 0 or len(list1) == 0:
        return []

    arr1 = np.array(list1)
    arr2 = np.array(list2)

    for item in arr1:
        next_item = arr2[np.argmax(arr2 > item)]
        interval = next_item - item
        intervals.append(interval)

    return np.round(np.array(intervals), dec_round)

def numberWithinRanges(num, rangestarts, rangeends):
    # check to see if a number is within specified ranges
    for i, rangestart in enumerate(rangestarts):
        if num >= rangestart and num <= rangeends[i]:
            return True
    return False

def qcDownsUps(downs, ups):
    # make sure ups and downs are alternating
    combo_times = np.array(downs + ups)
    down_array = ['d'] * len(downs)
    up_array = ['u'] * len(ups)
    combo_ud = np.array(down_array + up_array)
    inds = combo_times.argsort()
    sorted_ud = combo_ud[inds]
    sorted_times = combo_times[inds]
    problem = ''
    
    for i in range(len(sorted_ud[:-1])):
        current_state = sorted_ud[i]
        next_state = sorted_ud[i + 1]
        if current_state == next_state:
            problem += '\nalternating u/d problem!\n'
            problem += current_state + ' at ' + str(sorted_times[i]) + '\n'
            problem += next_state + ' at ' + str(sorted_times[i+1]) + '\n'
    return problem

def getOppAndAntLeg():
    # get dictionaries of opposite and anterior legs
    # keyed by each leg
    legs = ['R1', 'R2', 'R3', 'R4', 'L1', 'L2', 'L3', 'L4']
    opposites = ['L1', 'L2', 'L3', 'L4', 'R1', 'R2', 'R3', 'R4']
    anteriors = ['R3', 'R1', 'R2', 'R3', 'L3', 'L1', 'L2', 'L3']
    opposite_dict = dict(zip(legs, opposites))
    anterior_dict = dict(zip(legs, anteriors))
    return opposite_dict, anterior_dict

def makeGaitDataframe(movie_file):
    '''
    Make a gait styles (ICPs) dataframe

    Parameters
    ----------
    movie_file: string
        file name of a movie of a walking critter
        needs to be tracked with frameStepper before running this!

    Returns
    -------
    gait_df: pandas dataframe
        the gait style (ICP) dataframe, for saving into the 'gait_styles' sheet for a clip

    '''
    # get species
    species = getSpecies(movie_file)
    
    # get speeds (mm/s and bodylength/s) for each frame ... from pathtracking sheet
    speed_mm_s, speed_bodylength_s = getFrameSpeeds(movie_file)

    # need frame_times and up_legs ... save ICPs for another function
    frame_times, up_legs = getGaits(movie_file, species)
    
    d = {'frametimes':frame_times, 'speed (mm/s)':speed_mm_s, 'speed (bodylength/s)':speed_bodylength_s,
            'swinging_leg':up_legs}
    
    gait_df = pd.DataFrame(d)
    return gait_df

def getFrameSpeeds(movie_file):
    
    # look for pathtracking sheet; complain if not found
    tracked_df, excel_filename = loadTrackedPath(movie_file)
    
    # get vector of speeds
    speeds = tracked_df.speed.values
    
    # get scale and bodylength from path_stats 
    path_stats_dict = loadPathStats(movie_file)
    scale = path_stats_dict['scale']
    bodylength_pix = path_stats_dict['body length (pixels)']
    
    # convert speeds (in pixels/sec) to mm/s and bodylength/s
    scaled_speeds = speeds / scale
    bodylength_speeds = speeds / bodylength_pix
    
    return scaled_speeds, bodylength_speeds

def getGaits(movie_file, species):
    '''

    Parameters
    ----------
    movie_file: string
        file name of a movie of a walking critter
        needs to be tracked with frameStepper before running this!
    leg_set : string
        for tardigrades 'lateral' to get first 3 pairs, or 'rear' to get last pair
        can also do 'four' to get tetrapod, or 'human' to get 2

    Returns
    -------
    frame_times : numpy array
        frame times of movie clip, in seconds
    gait_styles : list
        list of gait styles, for every frame in frame_times
    up_legs : list
        list of which legs are swinging, for every frame in frame_times

    '''

    num_legs = getFeetFromSpecies(species)
    legs = getLegNames(num_legs)
    
    ## Get frame times for this movie 
    frame_times = getFrameTimes(movie_file)
    
    ## collect the steptracking sheets from this excel file 
    excel_file_exists, excel_filename = checkForExcel(movie_file)  
    steptracking_sheets, skipped_sheets = stepTrackingSheets(excel_filename, movie_file)  # skipped bouts left out
    
    if not steptracking_sheets:
        sys.exit('No steptracking sheets (other than skipped bouts) in ' + excel_filename + ': run frameStepper.py first')

    ## initialize leg_matrix
    leg_matrix = []
    
    ## get gaits during each steptracking bout
    for steptracking_sheet in steptracking_sheets:
        
        # get the frame times measured within this steptracking sheet
        # what are the time boundaries recorded in this steptracking_sheet?
        if steptracking_sheet == 'steptracking':
            bout_start_time = frame_times[0]
            bout_end_time = frame_times[-1]
        else:
            bout_start_time = 100000
            bout_end_time = 0
            mov_data, excel_filename = loadUpDownData(excel_filename, steptracking_sheet)
            for leg in mov_data.keys():
                vals = np.array([float(x) for x in str(mov_data[leg]).split()])
                if len(vals) == 0:
                    continue  # e.g. a rear leg held up for the whole bout (no touchdowns)
                if np.min(vals) < bout_start_time:
                    bout_start_time = np.min(vals)
                if np.max(vals) > bout_end_time:
                    bout_end_time = np.max(vals)
        
        bout_start_frame = np.min(np.where(frame_times>=bout_start_time))
        bout_end_frame = np.min(np.where(frame_times>=bout_end_time))
        # print(bout_start_frame, bout_end_frame) # test OK

        ## Get up_down_times for this steptracking dataset
        mov_data, excel_filename = loadUpDownData(movie_file, steptracking_sheet) 
        up_down_times, latest_event = getUpDownTimes(mov_data) 
        # print(legs) # test OK
        # print(up_down_times) # test OK
        # print(steptracking_sheet, latest_event) # test OK
        
        ## use legs and frame_times to set up leg_matrix if it there is not data in there already
        if len(leg_matrix) == 0:
            leg_matrix = -1 * np.ones([len(legs), len(frame_times)])   
        # print(np.shape(leg_matrix)) # test OK
        # print(leg_matrix) # test OK
        
        # trim frame_times to only include frames up to last recorded event <<==== OR FRAMES WITH EVENTS??
        if frame_times[-1] >= latest_event:
            last_event_frame = np.min(np.where(frame_times >= latest_event))
        else:
            last_event_frame = len(frame_times)-1
        # print(steptracking_sheet, last_event_frame, bout_end_frame, bout_start_time, bout_end_time) # test OK
        frame_indices_with_events = np.arange(bout_start_frame,last_event_frame+1) 
        # print(len(frame_indices_with_events), frame_indices_with_events[0], frame_indices_with_events[-1]) # test OK
        
        # update leg matrix
        leg_matrix = fillLegMatrix(leg_matrix, legs, up_down_times, frame_times, frame_indices_with_events)
        #print(last_event_frame, bout_end_frame) # test OK
        if last_event_frame < bout_end_frame:
        
            last_leg_state = np.array([leg_matrix[:,last_event_frame]])
            frame_diff = bout_end_frame - last_event_frame + 1
            to_fill = np.tile(last_leg_state.transpose(),(1,frame_diff))
            
            leg_matrix[:,last_event_frame:last_event_frame+frame_diff] = to_fill
        
        # QUALITY CONTROL for leg_matrix ... looks OK
        # print(legs)
        # for i, l in enumerate(legs):
        #     print(l)
        #     plt.plot(leg_matrix[i,:])
        # plt.show()       
        
        up_legs = legMatrixToSwings(legs, leg_matrix)

    return frame_times, up_legs

def legMatrixToSwings(legs, leg_matrix):
    # go through each column of leg matrix and determine which legs are swinging
    # add swinging legs to up_legs for each column
    up_legs = []
    legs = np.array(legs)
    for col_ind in np.arange(np.shape(leg_matrix)[1]):
        leg_swing_data = leg_matrix[:, col_ind]
        if np.any(leg_swing_data > -1):
            one_indices = np.where( leg_swing_data == 1)
            swinging_legs = sorted(legs[one_indices])
            swinging_leg_combo = '_'.join(sorted(swinging_legs))
            up_legs.append(swinging_leg_combo)
        else:
            up_legs.append('no data')
    return up_legs

def fillLegMatrix(leg_matrix, legs, up_down_times, frame_times, indices=[]):
    ''' 

    Parameters
    ----------
    leg_matrix : numpy array of rows = legs, columns = frame_times
    legs : list or numpy array
        a list of leg names (e.g. ['R1','L1','R2','L2',... ])
        the order of this list will be the order of rows in the output matrix
    up_down_times : dictionary
        from getUpDownTimes here
        timing is seconds!
    frame_times : numpy array
        1 dimensional vector of all frame times from a movie ... in seconds!

    Returns
    -------
    leg_matrix : numpy array
        rows = each leg: vector of swings (1's) and stances (0's)
        columns = each frame of video clip.

    '''

    # set to all columns if no input given
    if len(indices) == 0:
        indices = np.arange(0,len(frame_times))
    
    # fill up each row of leg matrix with data for each leg
    for i, leg in enumerate(legs):
        # print(leg)
        ups = np.array(up_down_times[leg]['u'])
        downs = np.array(up_down_times[leg]['d'])
        leg_vector = upDownTimesToBinary(downs, ups, frame_times)
        leg_matrix[i, indices] = leg_vector[indices]

    return leg_matrix

def upDownTimesToBinary(downs, ups, frame_times):
    '''
    convert list of leg-down and leg-up to vector of 0's (for stance), 1's (for swing)
    first, need to deal with differences in up/down order ... convert them to just swings ududud
    and add swing data (i.e. 1's) at beginning and/or end of leg_vector if necessary
    '''

    # make an empty vector for this leg
    leg_vector = np.zeros(len(frame_times))
    downs, ups = np.atleast_1d(downs), np.atleast_1d(ups)
    if len(ups) == 0:      # never lifted: down (stance) the whole time
        return leg_vector
    if len(downs) == 0:    # lifted and never put down: up (swing) from then on
        leg_vector[frame_times > ups[0]] = 1
        return leg_vector

    # leg patterns can be dududu, ududu, dududud, ududud
    # swing data at beginning and end depends on whether d/u first or last
    # figure this out, and then convert to ududud (just swings)

    if downs[0] < ups[0] and ups[-1] > downs[-1]:  # input is dududu
        # ... fill in start to first down with 1's
        # ... fill in last up to end with 1's
        # print('dududu ... filling in start frames with ones, end frames with ones, and omitting first down and last up')

        leg_vector[np.where(frame_times < downs[0])] = 1 
        leg_vector[np.where(frame_times > ups[-1])] = 1 

        downs = downs[1:]
        ups = ups[:-1]

    elif downs[0] > ups[0] and ups[-1] > downs[-1]:  # input is ududu
        # ... fill in last up to end with 1's
        # print('ududu ... filling in end frames with ones, and omitting last up')

        leg_vector[np.where(frame_times > ups[-1])] = 1

        ups = ups[:-1]

    elif downs[0] < ups[0] and downs[-1] > ups[-1]:  # input is dududud
        # ... fill in start to first down with 1's
        # print('dududud ... filling in start frames with ones, and omitting first down')

        leg_vector[np.where(frame_times < downs[0])] = 1

        downs = downs[1:]

    elif downs[0] > ups[0] and downs[-1] > ups[-1]:  # input is ududud
        # ... start and end with down, no need to fill in swing data
        # print('ududud ... go ahead and find swings')
        pass
    else:
        sys.exit('data for this leg does not follow the up-down pattern (a down and an up at the same time?)')

    # convert each swing interval to 1's
    leg_vector = udsToOnes(ups, downs, leg_vector, frame_times)

    return leg_vector

def udsToOnes(ups, downs, leg_vector, frame_times):
    '''
    ups and downs are lists of equal length
    each up should be < each down
    the interval between up and down is a swing ... fill in this interval with 1's
    '''

    if len(ups) == len(downs):
        for i, up in enumerate(ups):
            down = downs[i]
            leg_vector[np.where(np.logical_and(frame_times > up, frame_times < down))] = 1
    else:
        print('Problem - # ups != # downs !')

    return leg_vector

### Used in plotClip.py to visualize steps

def plotLegSet(ax, movie_file, species, legs_to_plot = 'all'):  
    '''
    For one clip: step plots of given leg set
    
    Parameters
    ----------
    ax : matplotlib axis object
    
    movie_file : string
        file name of a movie (.mov or .mp4).
    
    legs_to_plot : list (or the string 'all')
        which list of legs do we want to look at ... or 'all'
        
    Returns
    -------
    ax : matplotlib axis object
        now containing plotted steps for list in legs_to_plot (or all legs)
    '''
    
    frames_swinging, frames_nodata = frameSwings(movie_file)
    if frames_swinging is None: # nothing here
        print(' ... need data from frameStepper.py!')
        return ax
    
    # plot selected legs in same order as in leg_combos['legs_all']
    leg_combos = getLegCombos(species)
    
    if legs_to_plot == 'all':
        legs_to_plot = leg_combos['all legs']
    
    # plot with left on the top, right on the bottom    
    legs_to_plot = orderLR(legs_to_plot)[::-1]
    
    plot_styles = plotStyles.getPlotStyles()
    stance_color = plot_styles['stepdiagram_stance']
    swing_color = plot_styles['stepdiagram_swing']
    
    frame_times = np.array(sorted(frames_swinging.keys()))

    # draw each run of frames with the same leg state as one bar (much faster than a bar per frame)
    for i, leg in enumerate(legs_to_plot):
        states = []
        for frame_time in frame_times[:-1]:
            if leg in frames_swinging[frame_time]:
                states.append(swing_color)
            elif frame_time in frames_nodata.keys():
                states.append('white')
            else:
                states.append(stance_color)
        start = 0
        for j in range(1, len(states) + 1):
            if j == len(states) or states[j] != states[start]:
                ax.barh(i+1, frame_times[j] - frame_times[start], height=1,
                        left=frame_times[start], color=states[start])
                start = j

    ax.set_ylim([0.5, len(legs_to_plot)+0.5])
    ax.set_xlabel('Time (sec)')
    ax.set_yticks(np.arange(len(legs_to_plot))+1)
    ax.set_yticklabels(legs_to_plot)
    ax.set_ylabel('legs')
    ax.set_frame_on(False)
    
    return ax

def plotGaits(gaits_ax, excel_file, legset='coordinated'):
    
    '''
    for ONE clip - plot steps with color-coded gait styles
    
    Parameters
    ----------
    gaits_ax : a matplotlib axis object
    
    excel_file : string
        file name of an excel file associated with a clip
    
    leg_set : string
        which set of legs do we want to look at?
        typically 'coordinated' or 'special'
    '''

    # get the per-frame ICPs for this clip
    gait_df = loadGaitData(excel_file)
    icp_vec_col = legset + '_icps'
    icp_vec = gait_df[icp_vec_col].values
    times = gait_df['frametimes'].values

    # get the species from the excel file
    info = loadIdentityInfo('jnk',excel_file)
    species = info['species']
    
    # get icps available for this legset
    coordinated_legs, special_legs = getLegLists(species, printreport=False)
    if legset == 'special':
        legs = special_legs
    else:
        legs = coordinated_legs
    patterns, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(patterns,colors))

    # one bar for each run of frames with the same pattern (much faster than a bar per frame)
    previous_time = 0
    start = 0
    for i in range(1, len(icp_vec) + 1):
        if i == len(icp_vec) or icp_vec[i] != icp_vec[start]:
            gaits_ax.barh(1, times[i-1] - previous_time, height=0.6, left=previous_time,
                          color = icp_colors[icp_vec[start]])
            previous_time = times[i-1]
            start = i

    gaits_ax.set_ylabel(legset + '\nleg icps')

    gaits_ax.set_yticks([])
    gaits_ax.set_xticks([])
    gaits_ax.set_frame_on(False)
    
    return gaits_ax 

def frameSwings(movie_file):
    '''
    From gait_style sheet in the excel file associated with movie_file
    ... make a dictionary = frames_swinging

    Parameters
    ----------
    movie_file : string
        filename of a movie clip

    Returns
    -------
    frames_swinging : dictionary
        keys = frame times in seconds.
        values = list of legs that are swinging during this frame

    '''
    
    excel_file = fileStem(movie_file) + '.xlsx'
    gait_df = loadGaitData(movie_file, excel_file)
    if gait_df is None:
        return None, {}
    
    frametimes = gait_df['frametimes'].values
    frames_swinging = {k:[] for k in frametimes}    
    frames_nodata = {}
    
    cols = gait_df.columns.values
    for col in cols:
        if 'swinging' in col:
            
            swing_vals = gait_df[col].values
            
            for i, frame in enumerate(frametimes):
                
                try: 
                    swings = swing_vals[i].split('_')
                except:
                    swings = []
                
                # Also collect frames with no data
                if swing_vals[i] == 'no data':
                    frames_nodata[frame] = 'no data'
                    
                frames_swinging[frame] = frames_swinging[frame] + swings

    return frames_swinging, frames_nodata

def icpPercentagesPlot(ax, excel_files, legset = 'coordinated'):
    '''
 
    Parameters
    ----------
    ax : matplotlib axis object
        empty axis object.
    excel_files : list of excel files for clips
        From gait_styles sheet in each experiment excel file.
        Can do more than one on a single plot
    legset : string (optional)
        Do coordinated legs or special legs

    Returns
    -------
    ax : matplotlib axis object
        now filled with the stacked bar proportions of ICPs!

    '''
    
    barWidth = 0.4
    
    # initialize vectors for the selected movie files
    icp_vectors = []
    exp_names = []

    # get colors for icps
    patterns, colors = plotStyles.swingPatternColors()
    icp_colors = dict(zip(patterns,colors))
    
    for excel_file in excel_files:
        
        # get some ID info for this experiment
        exp_name = excel_file.split('.')[0]
        exp_names.append(exp_name)
        info = loadIdentityInfo('jnk',excel_file)
        species = info['species']
        
        # get icps available for this legset
        coordinated_legs, special_legs = getLegLists(species, printreport=False)
        if legset == 'special':
            legs = special_legs
        else:
            legs = coordinated_legs

        pattern_list, coordinated_swing_patterns = coordinatedSwingPatterns(len(legs)) 

        coordinated_swing_patterns['unclassified'] = 'unclassified'
        
        # get vector of swings
        gait_df = loadGaitData(excel_file)
        icp_vec_col = legset + '_icps'
        icp_vec = gait_df[icp_vec_col].values

        icp_vectors.append(icp_vec)

    for i, icp_vec in enumerate(icp_vectors):
        pattern_proportions = percentagesFromList(icp_vec)

        highest_proportion = 0
        prevalent_pattern = ''        
        for j, pattern in enumerate(pattern_list):

            if pattern not in pattern_proportions.keys():
                pattern_proportions[pattern] = 0

            pattern_proportion = pattern_proportions[pattern]
            if pattern_proportion > highest_proportion:
                highest_proportion = pattern_proportion
                prevalent_pattern = pattern

            if j == 0:
                bottom = 0
            if len(icp_vectors) > 1:
                if i == 0: # first dataset ... plot everything at 0 value to make labels for legend
                    ax.bar(i, 0, bottom = bottom, color = icp_colors[pattern],
                        edgecolor='white', linewidth=0.4, width=barWidth, label=pattern)
                if pattern in icp_vec:
                    ax.bar(i, pattern_proportions[pattern], bottom = bottom, color = icp_colors[pattern],
                        edgecolor='white', linewidth=0.4, width = barWidth)
                    bottom += pattern_proportions[pattern]
            elif pattern in icp_vec:
                ax.bar(i, pattern_proportions[pattern], bottom = bottom, color = icp_colors[pattern],
                        edgecolor='white', linewidth=0.4, width = barWidth, label=pattern)
                bottom += pattern_proportions[pattern]

    print(str(np.round(highest_proportion,1)) + '% ' + prevalent_pattern  + ' (most prevalent pattern for ' + 
          legset + ' legs in ' + exp_names[i] + ')\n')
    
    ax.set_xticks(np.arange(len(icp_vectors)))
    if len(exp_names) > 1:
        ax.set_xticklabels(exp_names)
    else:
        ax.set_xticks([])
    
    # Add a legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc='upper left',
              bbox_to_anchor=(1,1), ncol=1, fontsize=8)
    ax.set_ylabel('Coordination Patterns\nfor ' + legset + ' legs')
    ax.set_ylim([0,100])    

    return ax

def percentagesFromList(li):
    '''
    Parameters
    ----------
    li : list of strings
        a list containing a set of strings.

    Returns
    -------
    dict_with_proportional_values : dictionary
        keys = items in the input list ('no data' left out, and given 0)
        values = percentage of input list that is each item.
    '''
    from collections import Counter
    counts = Counter(x for x in li if x != 'no data')
    total = sum(counts.values())
    percentages = {k: v / total * 100 for k, v in counts.items()}
    percentages['no data'] = 0
    return percentages

def getICPs(up_legs, swing_patterns):
    '''
    the coordination pattern (ICP) of each frame: the first pattern in swing_patterns
    whose list of leg combinations contains the frame's swinging legs, or 'unclassified'
    '''
    lookup = {}
    for pattern, combos in swing_patterns.items():
        for combo in np.atleast_1d(np.array(combos, dtype=object)):
            lookup.setdefault(combo, pattern)
    lookup['no data'] = 'no data'
    return np.array([lookup.get(swings, 'unclassified') for swings in up_legs], dtype=object)

def stepParameterPlot(f, step_df, legs):
    
    parameters, ylabs = getStepParameters()
    ordered_legs = orderLR(legs)
    leg_parameter_data = getStepParameterValues(step_df, ordered_legs)
    
    for i, parameter in enumerate(parameters):

        # plot the data
        sns.boxplot(leg_parameter_data[parameter], ax=f.axes[i], width = 0.4, showfliers=False,
                    legend=False, color = 'tab:blue')
        sns.stripplot(leg_parameter_data[parameter], ax=f.axes[i], color='silver', size=5, jitter=True)

        # bp = f.axes[i].boxplot(leg_parameter_data[parameter], patch_artist=True, showfliers=False)
        # bp = formatBoxPlots(bp, ['tab:blue'], ['white'], ['lightsteelblue'])
        
        # # add scatter over the boxplot?
        # for j, val in enumerate(leg_parameter_data[parameter]):
        #     scatterx = np.random.normal(j+1, 0.03, size=len(val))
        #     f.axes[i].scatter(scatterx, val, s=20, c='slategray', alpha=0.5)
        
        f.axes[i].set_ylabel(ylabs[i])
        f.axes[i].set_xticks(range(len(legs)), labels=ordered_legs)
    
    return f

def getStepParameters():
    parameters = ['stance', 'swing', 'duty', 
                  'gait', 'distance_during_step_scaled']
    labels = ['stance duration (sec)', 'swing duration (sec)',
             'duty factor', 'gait cycle (sec)', 
             'distance traveled']
    return parameters, labels

def getStepParameterValues(step_df, legs):

    parameters, ylabs = getStepParameters()
    leg_parameter_data = {}
    
    # get cruising data from step_df
    cruising_steps = step_df[step_df['cruising_during_step'] == True]
    
    for i, parameter in enumerate(parameters):
        leg_parameter_data[parameter] = []
        
        for leg in legs:
            # get data for each leg
            data_for_leg = cruising_steps[cruising_steps['legID']==leg][parameter].values  
            leg_parameter_data[parameter].append(data_for_leg)

    return leg_parameter_data

def orderLR(legs):

    # left legs back-to-front
    lefts = sorted([x for x in legs if 'L' in x])
    ordered_legs = lefts[::-1]

    # right legs front-to-back
    rights = sorted([x for x in legs if 'R' in x])
    ordered_legs.extend(rights)

    return ordered_legs

def stepParameterLeftRightPlot(f, step_df, legs):
    
    parameters, ylabs = getStepParameters()
    
    left_legs = sorted([leg for leg in legs if 'L' in leg])
    right_legs = sorted([leg for leg in legs if 'R' in leg])

    left_leg_parameter_data = getStepParameterValues(step_df, left_legs)
    right_leg_parameter_data = getStepParameterValues(step_df, right_legs)

    for i, parameter in enumerate(parameters):

        # get data for this parameter
        left_parameter = np.concatenate(np.array(left_leg_parameter_data[parameter], dtype=object))
        right_parameter = np.concatenate(np.array(right_leg_parameter_data[parameter], dtype=object))

        # plot the data
        sns.boxplot([left_parameter, right_parameter], ax=f.axes[i], width = 0.4, showfliers=False,
                    legend=False, color = 'tab:blue')
        sns.stripplot([left_parameter, right_parameter], ax=f.axes[i], color='silver', size=5, jitter=True)
        
        # add axes labels
        f.axes[i].set_ylabel(ylabs[i])
        f.axes[i].set_xticks([0,1],['left','right'])
    
    return f 

def speedStepParameterPlot(f, step_df, legs):

    parameters, ylabs = getStepParameters()
    
    cruising = step_df[step_df['cruising_during_step'] == True]
    cruising = cruising[cruising['legID'].isin(legs)]
    speed_cruising = cruising['speed_during_step_scaled'].values
    
    noncruising = step_df[step_df['cruising_during_step'] == False]
    noncruising = noncruising[noncruising['legID'].isin(legs)]   
    speed_noncruising = noncruising['speed_during_step_scaled'].values

    for i, parameter in enumerate(parameters):
        parameter_cruising = cruising[parameter].values
        parameter_noncruising = noncruising[parameter].values
        
        f.axes[i].scatter(speed_cruising, parameter_cruising, s=10, c='k', alpha=0.8)
        f.axes[i].scatter(speed_noncruising, parameter_noncruising, s=10, c='tab:red', alpha=0.8)
        
        # add axes labels
        f.axes[i].set_ylabel(ylabs[i])
        f.axes[i].set_xlabel('Speed (mm / sec)') # units not generalizable here
                       
    return f

def metachronalLagLRPlot(f, step_df, legs): # used by plotClip
    
    left_metachronal_lag, right_metachronal_lag, mean_gait_cycle = getMetachronalLag(step_df, legs)
    norm_left_metachronal_lag = left_metachronal_lag / mean_gait_cycle
    norm_right_metachronal_lag = right_metachronal_lag / mean_gait_cycle

    toPlot = [[left_metachronal_lag, right_metachronal_lag],
              [norm_left_metachronal_lag, norm_right_metachronal_lag]]
    ylabs = ['Metachronal lag (sec)', 'Metachronal lag / \n gait cycle']

    for i, d in enumerate(toPlot):
        
        [left_parameter, right_parameter] = toPlot[i]

        # plot the data
        sns.boxplot([left_parameter, right_parameter], ax=f.axes[i], width = 0.4, showfliers=False,
                    legend=False, color = 'tab:blue')
        sns.stripplot([left_parameter, right_parameter], ax=f.axes[i], color='silver', size=5, jitter=True)
        
        # add axes labels
        f.axes[i].set_ylabel(ylabs[i])
        f.axes[i].set_xticks([0,1],['left','right'])
    
    return f

def getMetachronalLag(step_df, legs):
    
    cruising = step_df[step_df['cruising_during_step'] == True]
    gait_cycle = cruising[cruising['legID'].isin(legs)]['gait'].values
    mean_gait_cycle = np.mean(gait_cycle)
    
    lastleg = str(int(len(legs)/2))

    L_data = cruising[cruising['legID']=='L'+lastleg]
    R_data = cruising[cruising['legID']=='R'+lastleg]
    
    left_metachronal_lag = L_data['metachronal_lag'].values
    right_metachronal_lag = R_data['metachronal_lag'].values
    
    # omit nan
    left_metachronal_lag = omitNan(left_metachronal_lag)
    right_metachronal_lag = omitNan(right_metachronal_lag)
    
    return left_metachronal_lag, right_metachronal_lag, mean_gait_cycle

### COORDINATION

def coordinationComboConsistency(gait_speeds_df, gait_summaries_df, species, icp = 'tetrapod'):  # 'tetrapod' or 'tripod'
    
    '''
    calculates coordination consistency score (CCS) for each individual
    
    for each leg, finds the most common tetrapod or tripod ICP for that leg within a clip
    then calculates proportion of all strides of that leg that contain that particular ICP
    assigns a score to each individual by calculating # strides with ICP / total strides
    (summed across all legs)
    
    inputs = 
        gait_speeds_df (from combineClips.py)
        gait_summaries_df (from combineClips.py)
        icp = 'tetrapod or 'tripod'
        
    returns = 
        a copy of gait_summaries_df, with a new column for coordination consistency score (CCS)
    '''
    
    coord_consistency_dict = {}
    legs = ['L3','L2','L1','R3','R2','R1']
    individuals = np.unique(gait_speeds_df['uniq_id'].values)
    # print(len(individuals)) # testing OK

    coordinated_legs, special_legs = getLegLists(species, printreport=False)
    
    icp_combos = canonicalComboList(icp)
    # print(icp_combos) # testing OK

    # For each individual
    for individual in individuals:

        # reset counts
        total_swings = 0
        swings_with_icp = 0
        
        # make df for this individual from gait_speeds_df
        ind_df = gait_speeds_df[gait_speeds_df['uniq_id']==individual]
        # print(len(ind_df)) # testing OK

        # get clips for this individual
        clips = np.unique(ind_df['clip'].values)
        # print(clips) # testing OK
        
        # for each clip
        for clip in clips:
            
            clip_df = ind_df[ind_df['clip']==clip]
            # print(len(clip_df)) # testing OK
        
            # find counts for canonical leg combos in this clip
            swinging_legs = clip_df['swinging_leg'].values

            # filter swinging legs to only include coordinated legs
            swinging_legs = replaceNanNone(swinging_legs)
            swinging_legs = keepSpecificLegs(swinging_legs, coordinated_legs)
            # print(swinging_legs) # testing OK

            combo_counts = {}            
            for combo in icp_combos:
                combo_counts[combo] = len(np.where(swinging_legs == combo)[0])
            # print(clip, combo_counts) # testing OK

            # for each leg, get # of swings
            
            # figure out how many steps for this leg have the most prevalent combo
            common_icp = ''
            
            for leg in legs:

                # get the icp combos for this leg
                leg_combos = combosWithLeg(leg, icp)
                
                # figure out which combo is most prevalent for this leg
                counter = 0
                for leg_combo in leg_combos:
                    if combo_counts[leg_combo] > counter:
                        common_icp = leg_combo
                        counter = combo_counts[leg_combo]
                # print(leg, common_icp) # testing OK ... but sometimes common_icp is empty?

                # make vector of 1's (swings for this leg) and 0's from swinging_lateral column
                swings_for_this_leg = np.zeros(len(swinging_legs))
                for i, swing in enumerate(swinging_legs):
                    try:
                        if leg in swing:
                            swings_for_this_leg[i] = 1
                    except:
                        swings_for_this_leg[i] = 0
                # print(leg, swings_for_this_leg) # testing OK

                # From this vector, get num_swings (aka number of 1 runs)
                swings = oneRuns(swings_for_this_leg)
                #print(leg, len(swings), swings) # testing OK
                total_swings += len(swings)

                # For each swing
                for swing in swings:
                    # get each swing start through swing end
                    swing_start = swing[0]
                    swing_end = swing[1]

                    # Check vector of swinging_legs within this interval ... is common_icp in there?
                    if common_icp in swinging_legs[swing_start:swing_end]:
                        # print(leg,'yes',common_icp, swinging_legs[swing_start:swing_end]) # testing OK
                        # if yes, add 1 to swings_with_icp
                        swings_with_icp += 1
                    # else:
                        # print(leg,'no',common_icp, swinging_legs[swing_start:swing_end]) # testing OK

        # Finished collecting legs for this individual
        # Calculate coord_consistency (swings_with_icp / total_swings)
        coord_consistency = swings_with_icp / total_swings if total_swings else np.nan
        # print(individual, coord_consistency) # testing OK
        coord_consistency_dict[individual] = coord_consistency
    
    # add this dictionary as a column to gait_summaries df
    new_df = gait_summaries_df.copy()
    new_individuals = new_df.Identifier.values
    cc = [coord_consistency_dict[i] for i in new_individuals]
    # print(cc) # testing OK
    icp_lab = icp[0].upper() + icp[1:]
    new_df[icp_lab + ' Coordination Consistency'] = cc
    
    return new_df

def canonicalComboList(icp):
    if icp == 'tripod':
        return ['L1_L3_R2','L2_R1_R3']
    else:
        return ['L1_R2','L1_R3','L2_R1','L2_R3','L3_R1','L3_R2']

def combosWithLeg(leg, icp):
    '''
    make dictionary of tetrapod and tripod tripod combos
    key = leg; value = combo for that leg
    '''
    # could code these but too lazy
    tetrapod = {}
    tetrapod['L1'] = ['L1_R2','L1_R3']
    tetrapod['L2'] = ['L2_R1','L2_R3']
    tetrapod['L3'] = ['L3_R1','L3_R2']
    tetrapod['R1'] = ['L2_R1','L3_R1']
    tetrapod['R2'] = ['L1_R2','L3_R2']
    tetrapod['R3'] = ['L1_R3','L2_R3']
    
    tripod = {}
    tripod['L1'] = ['L1_L3_R2']
    tripod['L2'] = ['L2_R1_R3']
    tripod['L3'] = ['L1_L3_R2']
    tripod['R1'] = ['L2_R1_R3']
    tripod['R2'] = ['L1_L3_R2']
    tripod['R3'] = ['L2_R1_R3']
    
    if icp == 'tripod':
        return tripod[leg]
    else:
        return tetrapod[leg]

def keepSpecificLegs(swingvec, list_to_keep):
    '''
    Parameters
    ----------
    swingvec : vector of per-frame swing combinations including ALL legs 
    list_to_keep : a list of legs that we want to keep

    Returns
    -------
    filtered_swingvec : vector of per-frame swing combinations for desired legs
    '''

    filtered_swingvec = np.empty(len(swingvec),dtype='object')
    for i, frame in enumerate(swingvec):
        if frame != 'no data':
            legs_in_frame = frame.split('_')
            filtered_swingvec[i] = '_'.join([x for x in legs_in_frame if x in list_to_keep])
            if len(filtered_swingvec[i]) == 0:
                filtered_swingvec[i] = ''
        else:
            filtered_swingvec[i] = 'no data'
    return filtered_swingvec

#### Getting specific data out of dataframes, manipulating dataframes

# function to partition a dataframe into groups based on data within a particular column
def partitionDataframe(df, col, boundaries):
    partitioned_dfs = [] # # returns a list of dataframes, based on the partition boundaries

    for i, boundary in enumerate(boundaries[:-1]):

        sub_df = df[(df[col] > boundaries[i]) & (df[col] <= boundaries[i+1])]
        partitioned_dfs.append(sub_df)

    return partitioned_dfs

#### Stats and box plots (compareGroups.py, comparison plots notebook)

def formatBoxPlots(bp, boxColors=[], medianColors=[], flierColors=[]):
    '''
    color a matplotlib boxplot (made with patch_artist=True). Give one color to use for
    every box, or one color per box.
    '''
    num_boxes = len(bp['boxes'])
    if len(boxColors) == 0:
        boxColors, medianColors, flierColors = ['tab:blue'], ['white'], ['lightsteelblue']
    if len(boxColors) == 1:
        boxColors, medianColors, flierColors = (boxColors * num_boxes, medianColors * num_boxes,
                                                flierColors * num_boxes)
    width = 2
    for n, box in enumerate(bp['boxes']):
        box.set(color=boxColors[n], linewidth=width)
    for n, median in enumerate(bp['medians']):
        median.set(color=medianColors[n], linewidth=width)
    two_per_box = [c for c in boxColors for _ in range(2)]  # two whiskers and two caps per box
    for n, whisker in enumerate(bp['whiskers']):
        whisker.set(color=two_per_box[n], linewidth=width)
    for n, cap in enumerate(bp['caps']):
        cap.set(color=two_per_box[n], linewidth=width)
    for n, flier in enumerate(bp['fliers']):
        flier.set(marker='.', color=flierColors[n])
    return bp

def statsFromBoxData(boxData, statTest, printout=True):
    '''
    p values comparing each pair of groups in boxData (a list of arrays):
    statTest 'kw' = Kruskal-Wallis, 't' = t-test (independent samples)
    '''
    pvals = []
    for i in range(len(boxData)):
        for j in range(i + 1, len(boxData)):
            if statTest in ['k', 'kruskal', 'kruskalwallis', 'kw']:
                p = stats.kruskal(boxData[i], boxData[j]).pvalue
                test_type = 'Kruskal-Wallis'
            elif statTest in ['t', 'tt', 'ttest']:
                p = stats.ttest_ind(boxData[i], boxData[j]).pvalue
                test_type = 't-test (independent)'
            else:
                sys.exit('Unknown test: ' + str(statTest) + " (use 'kw' or 't')")
            pvals.append(p)
            if printout:
                print('%i vs. %i: %1.3f by %s' % (i + 1, j + 1, p, test_type))
    if printout:
        print('')
    return pvals

def pairwiseStats(pair, testtype='pair'):
    '''
    p value comparing two groups: (p value, name of the test)
    testtype 'kw' = Kruskal-Wallis. Otherwise: a t-test if both groups look normally
    distributed (Shapiro-Wilk statistic at least 0.9) with similar variances (Levene p at
    least 0.1), or else a Mann-Whitney U test.
    '''
    if testtype == 'kw':
        return stats.kruskal(pair[0], pair[1]).pvalue, 'Kruskal-Wallis'
    normal = all(stats.shapiro(d).statistic >= 0.9 for d in pair)
    equal_variance = stats.levene(pair[0], pair[1]).pvalue >= 0.1
    if normal and equal_variance:
        return stats.ttest_ind(pair[0], pair[1]).pvalue, 'T-test'
    return stats.mannwhitneyu(pair[0], pair[1]).pvalue, 'Mann-Whitney U'

#### motionless animals and size checks (autoTracker, analyzeTrack) ##########

SIZE_MISMATCH = 2.0  # tracked length more than 2x off the expected length = not the animal

def animalID(movie_file):
    '''
    the animal a clip shows, from its name (the clip times at the end are taken off):
        20240926-s05-t09_036-048.mp4 -> 20240926-s05-t09 (as in combineClips)
        16dec_iw_exemplaris_tardigrade02_177-212.mp4 -> 16dec_iw_exemplaris_tardigrade02
    '''
    stem = os.path.splitext(os.path.basename(movie_file))[0]
    if stem.startswith('20'):
        return stem.split('_')[0]
    return re.sub(r'_[0-9.]+-[0-9.]+$', '', stem)

def expectedBodySize(movie_file, other_clips=True):
    '''
    The expected body length and width (pixels) of the animal in a clip, to check that
    tracking found the animal and not debris:
      1. the clip's own manual measurement (path_stats), else
      2. (other_clips) the median 'body length (pixels)' / 'body width (pixels)' of other
         analyzed clips of the same animal in the folder (clips with a tracking warning left out, and
         clips filmed with another objective, if that is in their names: see objectives.py)
    Returns (length, width, source), or (None, None, '') if nothing is known.
    '''
    ps = loadPathStats(movie_file)
    try:
        length = float(ps.get('manual length (pixels)', np.nan))
        width = float(ps.get('manual width (pixels)', np.nan))
    except (TypeError, ValueError):
        length, width = np.nan, np.nan
    if np.isfinite(length) and length > 0:
        return length, (width if np.isfinite(width) and width > 0 else None), 'manual measurement'
    if not other_clips:
        return None, None, ''
    folder = os.path.dirname(movie_file) or '.'
    me = os.path.basename(fileStem(movie_file))
    import objectives
    lengths, widths = [], []
    for excel_file in glob.glob(os.path.join(folder, animalID(movie_file) + '_*.xlsx')):
        if os.path.basename(fileStem(excel_file)) == me or objectives.inName(excel_file) != objectives.inName(movie_file):
            continue
        other = loadPathStats(excel_file)
        if str(other.get('tracking warning', '')).strip() not in ['', 'nan']:
            continue
        try:
            l, w = float(other.get('body length (pixels)', np.nan)), float(other.get('body width (pixels)', np.nan))
        except (TypeError, ValueError):
            continue
        if np.isfinite(l) and l > 0:
            lengths.append(l)
            if np.isfinite(w) and w > 0:
                widths.append(w)
    if lengths:
        return (float(np.median(lengths)), float(np.median(widths)) if widths else None,
                'other clips of this animal (' + str(len(lengths)) + ')')
    return None, None, ''

def sizeMismatch(tracked_length, expected_length):
    ''' True if the tracked length is more than SIZE_MISMATCH times off the expected length '''
    try:
        tracked_length, expected_length = float(tracked_length), float(expected_length)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(tracked_length) and np.isfinite(expected_length)) or expected_length <= 0:
        return False
    ratio = tracked_length / expected_length
    return ratio < 1 / SIZE_MISMATCH or ratio > SIZE_MISMATCH

#### is this track obviously wrong? (analyzeTrack, trackBatch) ################
# A track is FLAGGED (and trackBatch lists the clip for clickerTracker) if any of these is true.
# Chosen from real clips (Dec 2026): 500 good Milnesium, Ramazzottius and Pseudechiniscus clips
# had no frame jumps and body lengths within about 3x of their folder's median; the bad exemplaris
# clips (tracking a speck of debris) were 16 pixels long instead of ~400 and jumped across the frame.
FOLDER_SIZE_MISMATCH = 4.0   # tracked length more than 4x off the median of the other clips in the folder
MIN_BODY_MM = 0.05           # no animal we film is shorter than 50 micrometers
MAX_JUMP_FRACTION = 0.01     # more than 1% of frames move over half a body length in one frame
MAX_BAD_FRACTION = 0.25      # more than 25% of frames lost, jumping or the wrong size (autoTracker status)

_body_length_cache = {}

def folderBodyLength(movie_file):
    '''
    median 'body length (pixels)' of the OTHER analyzed clips in the clip's folder (any animal),
    leaving out clips with a tracking warning. None if fewer than 3 such clips.
    For the first clip of an animal, when there is nothing else to compare it with.
    '''
    folder = os.path.dirname(movie_file) or '.'
    me = os.path.basename(fileStem(movie_file))
    lengths = []
    for excel_file in glob.glob(os.path.join(folder, '*.xlsx')):
        if os.path.basename(fileStem(excel_file)) == me or os.path.basename(excel_file).startswith('~$'):
            continue
        try:
            mtime = os.path.getmtime(excel_file)
        except OSError:
            continue
        cached = _body_length_cache.get(excel_file)
        if cached is None or cached[0] != mtime:
            length = np.nan
            try:
                import openpyxl
                wb = patiently(openpyxl.load_workbook, excel_file, read_only=True)
                if 'path_stats' in wb.sheetnames:
                    stats_dict = {row[0]: row[1] for row in wb['path_stats'].iter_rows(min_row=2, values_only=True) if row}
                    if str(stats_dict.get('tracking warning', '') or '').strip() in ['', 'nan']:
                        length = float(stats_dict.get('body length (pixels)', np.nan))
                wb.close()
            except Exception:
                length = np.nan
            cached = (mtime, length)
            _body_length_cache[excel_file] = cached
        if np.isfinite(cached[1]) and cached[1] > 0:
            lengths.append(cached[1])
    return float(np.median(lengths)) if len(lengths) >= 3 else None

def isClickerTrack(tracked_data):
    ''' True if the track was made by clicking (clickerTracker), not by autoTracker '''
    if 'tracked_by' in tracked_data.columns and np.any(tracked_data['tracked_by'].astype(str).values == 'clickerTracker'):
        return True
    return 'tracking_uncertainty_0' in tracked_data.columns  # older clickerTracker tracks

def trackProblems(movie_file, tracked_data, scale=None, unit=''):
    '''
    Is this autoTracker track obviously wrong (debris or another animal instead of the animal)?
    Returns a list of short reasons, empty if the track looks fine. Checks:
      size   : tracked body length more than 2x off the manual measurement; or more than 2x off
               the other clips of the same animal AND more than 4x off the other clips in the
               folder (either one alone if the other is not known); or shorter than 0.05 mm
      jumps  : more than 1% of frames move more than half a body length in one frame
      frames : more than 25% of frames lost, jumping or the wrong size (autoTracker's status)
    Tracks made by clicking (clickerTracker) and motionless animals are not checked.
    '''
    if tracked_data is None or len(tracked_data) < 2 or isClickerTrack(tracked_data) or isMotionless(tracked_data):
        return []
    problems = []
    lengths = pd.to_numeric(tracked_data['lengths'], errors='coerce').values if 'lengths' in tracked_data.columns else np.array([])
    tracked_length = float(np.nanmedian(lengths)) if np.any(np.isfinite(lengths)) else np.nan

    # size: a manual measurement is trusted on its own. Other clips can have bad tracks too
    # (not flagged yet), so a mismatch with the other clips of this animal counts only if the
    # length is also far off the other clips in the folder (when there are enough of them)
    expected_length, expected_width, source = expectedBodySize(movie_file)
    folder_length = None if source == 'manual measurement' else folderBodyLength(movie_file)
    off_animal = expected_length is not None and sizeMismatch(tracked_length, expected_length)
    off_folder = (folder_length is not None and np.isfinite(tracked_length) and tracked_length > 0 and
                  not (1 / FOLDER_SIZE_MISMATCH <= tracked_length / folder_length <= FOLDER_SIZE_MISMATCH))
    if source == 'manual measurement' and off_animal:
        problems.append('body length ' + str(int(round(tracked_length))) + ' pixels, but the manual measurement is ' +
                        str(int(round(expected_length))))
    elif (off_animal and (folder_length is None or off_folder)) or (expected_length is None and off_folder):
        problems.append('body length ' + str(int(round(tracked_length))) + ' pixels, but ' +
                        ('the animal is about ' + str(int(round(expected_length))) + ' (' + source + ')'
                         if off_animal else 'other clips here are about ' + str(int(round(folder_length)))))
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        scale = None
    if scale and scale != 1 and 'mm' in str(unit) and np.isfinite(tracked_length) and tracked_length / scale < MIN_BODY_MM:
        problems.append('body length ' + str(round(tracked_length / scale, 4)) + ' mm is too small for an animal')

    # jumps (judged with the larger of the tracked and expected length, so a tiny track does not hide them)
    body_length = np.nanmax([tracked_length, expected_length if expected_length else np.nan])
    if np.isfinite(body_length) and body_length > 0:
        x = pd.to_numeric(tracked_data['xcoords'], errors='coerce').values.astype(float)
        y = pd.to_numeric(tracked_data['ycoords'], errors='coerce').values.astype(float)
        step = np.hypot(np.diff(x), np.diff(y)) / body_length
        jumps = int(np.sum(step > 0.5))
        if jumps > MAX_JUMP_FRACTION * len(step):
            problems.append(str(jumps) + ' jumps of more than half a body length in one frame (biggest ' +
                            str(round(float(np.nanmax(step)), 1)) + ' body lengths)')

    # frames that autoTracker could not follow
    if 'tracking_status' in tracked_data.columns:
        status = tracked_data['tracking_status'].astype(str).values
        bad = np.isin(status, ['lost', 'jump', 'size'])
        if np.mean(bad) > MAX_BAD_FRACTION:
            problems.append(str(int(round(100 * np.mean(bad)))) + '% of frames lost, jumping or the wrong size')
    return problems

def isMotionless(tracked_data):
    ''' True if the clip was recorded as a motionless animal (autoTracker: tracking_status = motionless) '''
    return ('tracking_status' in tracked_data.columns and len(tracked_data) > 0 and
            bool(np.all(tracked_data['tracking_status'].astype(str).values == 'motionless')))
