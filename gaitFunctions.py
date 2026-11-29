#!/usr/bin/python
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.patches as patches
import matplotlib as mpl
import matplotlib.colors as mc
import colorsys
import pandas as pd
import numpy as np
import os
import glob
import shutil
import sys
import cv2
from scipy.stats import sem
from scipy import stats
import re
import scipy.signal
import seaborn as sns
from matplotlib.collections import PathCollection
import random
import plotStyles

#### video parameters and files associated with a video clip

def getVideoData(movie_file, printOut = True):
    # used by timeStamper
    if len(glob.glob(movie_file)) == 0:
        exit('Cannot find ' + movie_file)
    else:
        vid = cv2.VideoCapture(movie_file)
        vid_width  = int(vid.get(3))
        vid_height = int(vid.get(4))
        vid_fps = int(np.round(vid.get(5)))
        vid_frames = int(vid.get(7))
        vid.release()
        vid_length = np.around(vid_frames / vid_fps, decimals = 2)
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
    file_stem = movie_file.split('.')[0]
    excel_filename = file_stem + '.xlsx'
    glob_list = glob.glob(excel_filename)
    if len(glob_list) > 0:
        excel_file_exists = True
    else:
        excel_file_exists = False
    return excel_file_exists, excel_filename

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
    filestem = movie_file.split('.')[0]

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

def saveFirstLastFrames(movie_file, first_frame, last_frame):
    cv2.imwrite(movie_file.split('.')[0] + '_first.png', first_frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    cv2.imwrite(movie_file.split('.')[0] + '_last.png', last_frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])

def getFrameTimes(movie_file):
    needFrames = False
    # see if we can get the frame times from the excel file associated with this movie
    excel_file_exists, excel_filename = checkForExcel(movie_file)
    if excel_file_exists:
        # see if we can read the data in the pathtracking sheet
        try:
            pathtracking_df = pd.read_excel(excel_filename, sheet_name='pathtracking', index_col=None)
        except:
            needFrames = True
            
        try:
            frame_times = pathtracking_df['times'].values
        except:
            needFrames = True          
    else:
        needFrames = True
    
    # if needFrames is True, we need to run through the video, get the frames,
    # and save themn to the pathtracking sheet
    
    if needFrames:
        pathtracking_d = {}
        vid = cv2.VideoCapture(movie_file)
        fps = vid.get(5)
        frame_times = []
        frame_number = 0
        print('Getting frame times for ' + movie_file)
        while vid.isOpened():
            
            ret, frame = vid.read()
            
            if ret != True:  # no frame!
                print('... video end!')
                break
            
            frame_number += 1
            frameTime = round(float(frame_number)/fps,4)
            frame_times.append(frameTime)
            
        frame_times = np.array(frame_times)
        pathtracking_d['times'] = frame_times

        pathtracking_df = pd.DataFrame(pathtracking_d)
        
        with pd.ExcelWriter(excel_filename, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer: 
            pathtracking_df.to_excel(writer, index=False, sheet_name='pathtracking')
    
    else:
        # if needFrames is False, we can get the frames from the pathtracking_df
        frame_times = pathtracking_df['times'].values
    
    return frame_times

def superImposedFirstLast(movie_file):
    # superimpose first and last frames
    first_frame, last_frame = getFirstLastFrames(movie_file)
    combined_frame = cv2.addWeighted(first_frame, 0.3, last_frame, 0.7, 0)
    return combined_frame

### identity parameters for individual clip

def individualFromClipname(clipname):
    res = re.findall(r"[abcdefghijklmnopqrstuvwxyz_]+", clipname)[0]
    individual = clipname.split(res)[0]
    return individual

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
   if excel_file_exists:
      
      # extract the info from the identity sheet
      try:
         df = pd.read_excel(excel_filename, sheet_name='identity', index_col=None)
         info = dict(zip(df['Parameter'].values, df['Value'].values))
      except:
         exit('No identities sheet in ' + excel_filename)

      if 'species' in info.keys():
         species = info['species']
      else:
         exit('No species info in ' + excel_filename)

   else:
      exit('No excel file for ' + movie_file + ', need to track and record steps!')
   
   return species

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
        exit('I do not know what kind of animal this is')

### system and file management

def printFiles(files):
    print('Available files ... \n')
    for i,file in enumerate(files):
        print(str(i+1) + ': ' + file)

def makeSelection():
    print('\nSelect one number, OR ...')
    print('   a range of numbers (e.g. 4-7), OR ...')
    print('   a number to start analysis, and do the rest (e.g. 5-), OR ...')
    print('   a list of numbers (e.g. 4,7,8), OR ...')
    print('   type "a" to do all')
    entry = input('\nInput your selection here: ')
    return entry.rstrip()

def getSelectedFiles(selection, files):
    selection = selection.replace(' ','') # remove spaces

    if selection.lower() == 'a':
        selected_files = files
    
    elif '-' in selection:
        boundaries = selection.split('-')
        start = int(boundaries[0])-1
        if len(boundaries[1]) > 0:  
            end = int(boundaries[1])
            selected_files = files[start:end]
        else:
            selected_files = files[start:]
        
    elif ',' in selection:
        numbers = [int(x) for x in selection.split(',')]
        indices = [x-1 for x in numbers]
        selected_files = [files[x] for x in indices]
        
    else:
        index = int(selection)-1
        selected_files = [files[index]]
        
    return selected_files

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
    except:
        print('\nCould not move ' + fname + ' to ' + destination_directory)
        print('You may want to move it on your own\n')

def listDirectories():
    # list all directories in current working directory
    dirs = next(os.walk(os.getcwd()))[1]
    dirs = sorted([d for d in dirs if d.startswith('_') == False and d.startswith('.') == False])
    return dirs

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
        display list and prompt for user selection
    return: selected_file = a file selected from list
    '''
    print('\nChoose from this list : ')
    i = 1
    
    for thing in li:
        print(str(i) + ': ' + thing)
        i += 1
    entry = input('\nWhich ONE would you like? ')

    try:
        choice = int(entry)
    except:
        print('==> ' + choice + ' is not a valid selection!')
        print(' ... defaulting to first item ... ')
        choice = 1
    
    if choice > len(li):
        print('==> ' +  str(choice) + ' is invalid for list of ' + str(len(li)) + ' items!')
        print(' ... defaulting to first item ... ')
        ind = 0
    else:
        ind = choice - 1
    
    print('\nYou chose ' + li[ind] + '\n')
    return li[ind]

def selectMultipleFromList(li):
    '''
    input: li = a list
        show items in list
        prompt user to select a single item or multiple items or all
    
    return: a list of items selected
    '''
    print('\nChoose from this list (separate by commas if multiple choices): ')
    i = 1
    for thing in li:
        print(str(i) + ': ' + thing)
        i += 1
    print(str(i) + ': select ALL')

    entry = input('\nWhich number(s) do you want? ')

    if ',' in entry:  # multiple choices selected

        indices = [int(x) - 1 for x in entry.split(',')]
        choices = [li[ind] for ind in indices]

        print('You chose: ' + ' and '.join(choices))

        return choices

    else:
        choice = int(entry)
        if choice <= len(li):
            ind = choice - 1
            print('\nYou chose ' + li[ind] + '\n')
            return [li[ind]]
        else:
            print('\nYou chose them all\n')
            return li

def selectToEnd(li):
    '''
    input: li = a list
        show items in list
        prompt user to select a single item to start a sublist
    
    return: a list of items from selected item to end of list
    '''
    print()
    for i, x in enumerate(li):
        print(str(i+1) + ': ' + x)
    selection = int(input('\nSelect a file to START with: '))
    ind = selection-1
    print('\nOK we will process the following files: ')
    selected_portion = li[ind:]
    selection_index = selection
    for x in selected_portion:
        print('   ' + str(selection_index) + ': ' +  x)
        selection_index += 1
    return selected_portion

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
    arr = arr[np.logical_not(np.isnan(arr))]
    return arr

def replaceNanNone(arr):
    newarr = np.empty(len(arr), dtype=object)
    for i, val in enumerate(arr):
        try:
            np.isnan(val)
            newarr[i] = ''
        except:
            newarr[i] = val
    return newarr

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
    sos = scipy.signal.butter(pole, freq, output = 'sos')
    filtered = scipy.signal.sosfiltfilt(sos, x)
    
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
                    elif frametimes[i - (j+1)] in labeltimes:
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
    excel_file = movie_file.split('.')[0] + '.xlsx'
    try:
        pdf = pd.read_excel(excel_file, sheet_name='path_stats', index_col=None)
        path_stats_dict = dict(zip(pdf['path parameter'].values, pdf['value'].values))
    except:
        path_stats_dict = {}
    return path_stats_dict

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
    file_stem = excel_file.split('.xlsx')[0]
    excel_file_exists, excel_filename = checkForExcel(file_stem) 
    
    if excel_file_exists:
        
        try:
            df = pd.read_excel(excel_filename, sheet_name=sheet, index_col=None)
        except:
            needFrameStepper()
        
        try:
            mov_data = dict(zip(df['leg_state'].values, df['times'].values))
        except:
            needFrameStepper()

        num_feet = getNumFeet('junk', excel_filename)

        if len(mov_data) < 2 * num_feet:
            sys.exit('Need to finish tracking all legs with frameStepper.py! \n')
    else:
        import initializeClip
        try:
            initializeClip.main(file_stem + '.mov')
        except:
            initializeClip.main(file_stem + '.mp4')
        needFrameStepper()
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
        excel_file_exists, excel_filename = checkForExcel(movie_file)
    else:
        excel_file_exists = True
    
    if excel_file_exists:
        try:
            gait_df = pd.read_excel(excel_filename, sheet_name='gait_styles', index_col=None)
        except:
            # if no, report
            print(' ... no gait_styles available in ' + excel_filename + '\n'
                     ' ... be sure to run frameStepper.py and analyzePath.py ... ')
            return None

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
        excel_file_exists, excel_filename = checkForExcel(movie_file)
    else:
        excel_file_exists = True
    
    if excel_file_exists:
        try:
            step_df = pd.read_excel(excel_filename, sheet_name='step_timing', index_col=None)
        except:
            # if no, prompt to run analyzeSteps.py, and return None
            print(' ... no step timing data yet, need to run analyzeSteps.py ... ')
            return None
    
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
    excel_file_exists, excel_filename = checkForExcel(movie_file)
    
    if excel_file_exists:
    
        # load the tracked data from autoTracker
        tracked_df = pd.read_excel(excel_filename, sheet_name = 'pathtracking')
        if 'xcoords' not in tracked_df.columns:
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
        excel_file_exists, excel_file = checkForExcel(movie_file)

    # check if data in the identity sheet
    try:
        identity_df = pd.read_excel(excel_file, sheet_name='identity', index_col=None)
        identity_info = dict(zip(identity_df['Parameter'].values, identity_df['Value'].values))
    except:
        print('No data in identity sheet for ' + excel_file)
        identity_info = None
        
    return identity_info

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
            try:
                turn_directions[i] = np.mean(tracked_df.filtered_bearings.values[idx:idx+5])
                # print('getting average direction') # testing OK
                # print(tracked_df.filtered_bearings.values[idx:idx+5]) # testing OK
            except:
                turn_directions[i] = tracked_df.filtered_bearings.values[idx]
                # print('just getting first bearing') # testing OK
    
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
        identity_info = loadIdentityInfo(movie_file)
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
        identity_info = loadIdentityInfo('', excel_file)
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
        times = [float(x) for x in mov_data[leg_state].split()]
        if max(times) > latest_event:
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

def saveFrames(frame_folder, movie_file, starttimes = [], endtimes = [], 
               add_timestamp = True, framefiles_astimes = True):
    
    # check to see if frames folder exists; if not, make a folder
    flist = glob.glob(frame_folder)

    if len(flist) == 1:
        print(' ... frames already saved for ' + movie_file + '\n')
        return frame_folder

    print('Saving frames for ' + movie_file + ' . . . . ')
    print('.... creating a directory =  ' + str(frame_folder))
    os.mkdir(frame_folder)

    font = cv2.FONT_HERSHEY_SCRIPT_COMPLEX

    vid = cv2.VideoCapture(movie_file)
    fps = vid.get(5)

    print('.... saving frames!')

    base_name = movie_file.split('.')[0]
    
    frame_number = 0
    while (vid.isOpened()):
        
        ret, frame = vid.read()
        if ret: # found a frame
        
            frame_number += 1
            # Get frame time and save it in a variable
            # frameTime = int(vid.get(cv2.CAP_PROP_POS_MSEC))
            frameTime = round(float(frame_number)/fps,4)
            
            # here is where I can decide whether to save this frame
            if len(starttimes) == 0 or numberWithinRanges(frameTime, starttimes, endtimes):
            
                if add_timestamp == True:
          
                    # put the time variable on the video frame
                    frame = cv2.putText(frame, str(frameTime),
                                        (100, 100),
                                        font, 1,
                                        (55, 55, 55),
                                        4, cv2.LINE_8)
    
                # decide whether to save frame to file, with frameTime
                if frameTime > 0: # cv2 sometimes(?) assigns the last frame of the movie to time 0            
                    if framefiles_astimes:    
                        file_name = base_name + '_' + str(int(frameTime*1000)).zfill(6) + '.png'
                    else:
                        file_name = base_name + '_' + str(int(frame_number)).zfill(6) + '.png'

                    cv2.imwrite(os.path.join(frame_folder, file_name), frame)
            
        else: # no frame here
            break
    vid.release()
    return frame_folder

def numberWithinRanges(num, rangestarts, rangeends):
    # check to see if a number is within specified ranges
    for i, rangestart in enumerate(rangestarts):
        if num >= rangestart and num <= rangeends[i]:
            return True
    return False

def qcLegDict(up_down_times):
    # quality control for dictionary of up and down times for each leg 
    for leg in up_down_times.keys():
        downs = up_down_times[leg]['d']
        ups = up_down_times[leg]['u']
        problem = qcDownsUps(downs,ups)
        if len(problem) > 0:
            print('Problem for ' + leg)
            print(problem)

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
    xl = pd.ExcelFile(excel_filename)
    sheets = xl.sheet_names
    steptracking_sheets = sorted([x for x in sheets if 'steptracking' in x ])
    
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
                vals = np.array([float(x) for x in mov_data[leg].split()])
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
        print('data for this leg does not follow up-down pattern')
        sys.exit()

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
    
    excel_file = movie_file.split('.')[0] + '.xlsx'
    gait_df = loadGaitData(movie_file, excel_file)
    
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
        keys = items in the input list
        values = percentage of input list that is each item.

    '''
    dict_with_numerical_values = {}
    dict_with_proportional_values = {}
    
    # remove 'no data' from list
    li = [x for x in li if x != 'no data']
    
    # count the number of each item in the input list
    for k in li:
        if k in dict_with_numerical_values.keys():
            dict_with_numerical_values[k] += 1
        else:
            dict_with_numerical_values[k] = 1
    
    # calculate proportions of each count
    for k in dict_with_numerical_values.keys():
        dict_with_proportional_values[k] = (dict_with_numerical_values[k] / len(li)) * 100
    
    dict_with_proportional_values['no data'] = 0
    return dict_with_proportional_values

def getICPs(up_legs, swing_patterns):
    icps = np.empty(len(up_legs), dtype='object')
    for i, swings in enumerate(up_legs):
        matched_frame = False
        if swings == 'no data':
            icps[i] = 'no data'
        else:
            for pattern in swing_patterns.keys():
                if swings in swing_patterns[pattern] and matched_frame == False:
                    for combo in swing_patterns[pattern]:
                        if combo == swings:
                            # print('match', swings, pattern, combo, swing_patterns[pattern]) # testingtesting
                            icps[i] = pattern
                            matched_frame = True
            if matched_frame == False:
                # print('no match for ', list(swings)) # testingtesting
                icps[i] = 'unclassified'
    return icps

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
        coord_consistency = swings_with_icp / total_swings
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

#### General Plotting and Stats

# scatterplot and regression
def scat(ax, x, y, xlab, ylab, marker_size=5, marker_color = 'k', marker_alpha=0.8):
    r,p = stats.spearmanr(x,y)
    if p < 0.05:
        sns.regplot(ax=ax, x=x, y=y, scatter_kws={'s':marker_size,'color':marker_color}, 
                    line_kws={'color':marker_color,'linewidth':2})
    else:
        ax.scatter(x,y,s=marker_size,alpha=0.8,color=marker_color)
    print('Raw p',p)
    print(xlab + ' vs. ' + ylab + ' ρ = ' + str(np.round(r,3)) +  ', p = ', str(np.round(p,3)))
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    print('n = ' + str(len(x)))
    return ax

#### Getting specific data out of dataframes, manipulating dataframes

# function to partition a dataframe into groups based on data within a particular column
def partitionDataframe(df, col, boundaries):
    partitioned_dfs = [] # # returns a list of dataframes, based on the partition boundaries

    for i, boundary in enumerate(boundaries[:-1]):

        sub_df = df[(df[col] > boundaries[i]) & (df[col] <= boundaries[i+1])]
        partitioned_dfs.append(sub_df)

    return partitioned_dfs



# def getCompForCompType(comp_type):
#     if comp_type == 'swingswing':
#         comps = ['UpTime','UpTime']
#     elif comp_type == 'stanceswing':
#         comps = ['DownTime','UpTime']
#     elif comp_type == 'swingstance':
#         comps = ['UpTime','DownTime']
#     elif comp_type == 'stancestance':
#         comps = ['DownTime','DownTime']
#     else:
#         comps = ['UpTime','UpTime']
#     return comps  

# def offsetsForLegEvents(offsets, proportions, speeds, ref_leg_events, comp_leg_events, ref_leg_speeds, ref_leg_bodylengths):
#     for i, ref_event in enumerate(ref_leg_events[:-1]):
#         next_ref_event = ref_leg_events[i+1]
#         next_comp_idx = np.where(comp_leg_events>ref_event)[0]
#         speed_during_step = ref_leg_speeds[i]
#         length_during_step = ref_leg_bodylengths[i]
#         if len(next_comp_idx) > 0:
#             next_comp_event = comp_leg_events[next_comp_idx[0]]
#             ref_cycle = next_ref_event-ref_event
#             comp_event_offset = next_comp_event-ref_event
#             comp_event_phase_proportion = comp_event_offset / ref_cycle
# #                 print(ref_event, next_comp_event, next_ref_event, comp_event_phase_proportion) # testing
#             if comp_event_offset <= ref_cycle: 
#                 offsets.append(comp_event_offset)
#                 proportions.append(comp_event_phase_proportion)
#                 speeds.append(speed_during_step/length_during_step)
#     return offsets, proportions, speeds


# def offsetGaitstyleLabels(ax, with_text = True, fontsize = 12, markersize=15):
    
#     # add hexapod gait style labels on plot of contralateral vs. ipsilateral offsets
    
#     combos, color_dict = get_gait_combo_colors('lateral')

#     star = mpath.Path.unit_regular_star(5)
    
#     arrowup, arrowdown, cut_arrowup, cut_arrowdown = getArrowMarkers()
    
#     # circle = mpath.Path.unit_circle()
#     # cut_star = mpath.Path(
#     #     vertices=np.concatenate([circle.vertices, star.vertices[::-1, ...]]),
#     #     codes=np.concatenate([circle.codes, star.codes]))

#     tet = color_dict['tetrapod_canonical']
#     tri = color_dict['tripod_canonical']
    
#     ybuff = -0.035

#     # markers
#     ax.plot(1/3,1/3,marker=arrowup,markersize=markersize,color=tet)
#     ax.plot(1/3,2/3,marker=arrowdown,markersize=markersize,color=tet)
#     ax.plot(2/3,1/3,marker=arrowup,markersize=markersize,color=tet)
#     ax.plot(2/3,2/3,marker=arrowdown,markersize=markersize,color=tet)
#     ax.plot(1/2,1/3,marker=cut_arrowup,markersize=markersize,color=tet)
#     ax.plot(1/2,2/3,marker=cut_arrowdown,markersize=markersize,color=tet)
#     ax.plot(1/2,1/2,marker=star,markersize=markersize,color=tri)

#     if with_text:
#         # text for tetrapod
#         ax.text(0.03,1/3+ybuff,'Tetrapod\nAnterograde',color=tet, fontsize=fontsize) # lower left tetrapod
#         ax.text(0.03,2/3+ybuff,'Tetrapod\nRetrograde',color=tet, fontsize=fontsize) # upper left tetrapod

#         # text for synchronous
#         ax.text(0.03,0.85,'Synchronous',color=tet, fontsize=fontsize) # upper left synchronous
#         ax.text(0.03,0.12,'Synchronous',color=tet, fontsize=fontsize) # lower left synchronous
#         ax.text(0.71,0.85,'Synchronous',color=tet, fontsize=fontsize) # upper right synchronous
#         ax.text(0.71,0.12,'Synchronous',color=tet, fontsize=fontsize) # lower right synchronous
        
#         # text for front-->rear and rear-->front
#         ax.text(0.72,1/3+ybuff,'Tetrapod\nAnterograde',color=tet, fontsize=fontsize) # lower right
#         ax.text(0.72,2/3+ybuff,'Tetrapod\nRetrograde',color=tet, fontsize=fontsize) # upper right
        
#         # Text on colored background for asynchronous
#         t1 = ax.text(0.36,0.85,'Asynchronous',color='w', fontsize=fontsize) # upper tetrapod rectangle
#         t1.set_bbox(dict(facecolor=tet, linewidth=0))
#         t2 = ax.text(0.36,0.12,'Asynchronous',color='w', fontsize=fontsize) # lower tetrapod rectangle
#         t2.set_bbox(dict(facecolor=tet, linewidth=0))

#         # text for tripod
#         ax.text(0.32,1/2-0.01,'Tripod',color=tri, fontsize=fontsize) # Tripod
# #         ax.text(0.38,0.55,'Synchronous',color=tri) # Synchronous tripod
    
#     ax.set_xlim([0,1])
#     ax.set_ylim([0,1])
#     ax.set_xlabel('$ϕ_C$ (Normalized Phase)')
#     ax.set_ylabel('$ϕ_I$ (Normalized Phase)')
    
#     return ax

# def swingTimingProportions(offsets, proportions, speeds, step_df, ref_leg, comp_leg, comp_type = 'swingswing'):
#     '''
#     offsets = list of (ref_leg -> comp_leg offset)
#         send an empty list at start, typically fill with offsets for all legs of interest
    
#     proportions = list of (ref_leg -> comp_leg offset) / (gait cycle of ref_leg)
#         send an empty list at start, typically fill with proportions for all legs of interest
    
#     speeds = list of speeds during steps of ref_leg
#         send an empty list at start, typically fill with speeds for all legs of interest
    
#     step_df from step_timing sheet of individual clip or combined clips
    
#     ref_leg = leg ID (e.g. 'L3')
    
#     comp_leg = leg ID (e.g. 'L2')
    
#     comp_type can be swingswing or swingstance or stancestance
    
#     returns:
#     offsets (updated with data for ref_leg)
#     proportions (updated with data for ref_leg)
#     speeds (updated with data for ref_leg)
    
#     '''
    
#     comps = getCompForCompType(comp_type)
    
#     if 'uniq_id' in step_df.columns: # combined data
    
#         individuals = np.sort(np.unique(step_df['uniq_id'].values))
#         for individual in individuals:
#             individual_data = step_df[step_df['uniq_id']==individual]
#             ref_leg_events = individual_data[individual_data['legID'] == ref_leg][comps[0]].values
#             ref_leg_speeds = individual_data[individual_data['legID'] == ref_leg]['speed_during_step'].values
#             ref_leg_bodylengths = individual_data[individual_data['legID'] == ref_leg]['average_critter_length'].values
#             comp_leg_events = individual_data[individual_data['legID'] == comp_leg][comps[1]].values
#             offsets, proportions, speeds = offsetsForLegEvents(offsets, proportions, speeds, ref_leg_events, comp_leg_events, ref_leg_speeds, ref_leg_bodylengths)
            
#     else: # data from just one clip
    
#         ref_leg_events = step_df[step_df['legID'] == ref_leg][comps[0]].values
#         ref_leg_speeds = step_df[step_df['legID'] == ref_leg]['speed_during_step'].values
#         ref_leg_bodylengths = step_df[step_df['legID'] == ref_leg]['average_critter_length'].values
#         comp_leg_events = step_df[step_df['legID'] == comp_leg][comps[1]].values
#         offsets, proportions, speeds = offsetsForLegEvents(offsets, proportions, speeds, ref_leg_events, comp_leg_events, ref_leg_speeds, ref_leg_bodylengths)
    
#     return offsets, proportions, speeds

# def swingOffsetPlot(f, step_df): # used by plotClip ... but maybe replace with the coordination heatmap
    
#     anterior_offsets, opposite_offsets_lateral, opposite_offsets_rear, n_anterior_offsets, n_opposite_offsets_lateral, n_opposite_offsets_rear = getSwingOffsets(step_df)
    
#     toPlot = [anterior_offsets, opposite_offsets_lateral, opposite_offsets_rear,
#               n_anterior_offsets, n_opposite_offsets_lateral, n_opposite_offsets_rear]

#     ylabs = ['Swing Offset:\nAnterior leg (sec)',
#              'Swing Offset:\nOpposite lateral leg (sec)',
#              'Swing Offset:\nOpposite rear leg (sec)',
#              'Anterior swing offset / \n gait cycle',
#              'Opposite lateral swing offset / \n lateral gait cycle',
#              'Opposite rear swing offset / \n rear gait cycle']
    
#     #### do not need these with new version
#     # a, sc, sz, ji = boxScatterParams()
#     for i, d in enumerate(toPlot):
        
#         stuff_to_plot = toPlot[i]

#         # new 2026 version with seaborn
#         sns.boxplot(stuff_to_plot, ax=f.axes[i], width = 0.4, showfliers=False,
#                     legend=False, color = 'tab:blue')
#         sns.stripplot(stuff_to_plot, ax=f.axes[i], color='slategray', size=3, jitter=True)

#         #### old version ... scatter was not showing up over boxes
#         # bp = f.axes[i].boxplot(stuff_to_plot, patch_artist=True, showfliers=False)
#         # bp = formatBoxPlots(bp, ['tab:blue'], ['white'], ['lightsteelblue'])
        
#         # # add scatter over the boxplot
#         # xScatter = np.random.normal(1, ji, size=len(stuff_to_plot))
#         # f.axes[i].scatter(xScatter, stuff_to_plot, s=sz, c=sc, alpha = a)
        
#         # add axes labels
#         f.axes[i].set_ylabel(ylabs[i])
#         f.axes[i].set_xticks([])

#     return f


# def makeLegDict():
#     leg_dict = {}
#     legs = ['R1', 'R2', 'R3', 'R4', 'L1', 'L2', 'L3', 'L4']
#     gait_data = ['stance_times', 'swing_times', 'duty_factors', 'gait_cycles']
#     interleg_data = ['down_to_up_opposite', 'down_to_up_anterior',
#                      'down_to_down_opposite', 'down_to_down_anterior',
#                      'up_to_up_opposite', 'up_to_up_anterior']
#     for leg in legs:
#         leg_dict[leg] = {}
#         for g in gait_data:
#             leg_dict[leg][g] = []
#         for i in interleg_data:
#             leg_dict[leg][i] = []

#     return leg_dict

# # from list of leg_downs, leg_ups, get stance_times, swing_times, gait_cycles, duty_factors


# # add data from up_down_times (one video) to leg_dict (multiple videos)
# def addDataToLegDict(leg_dict, up_down_times):
#     opposite_dict, anterior_dict = getOppAndAntLeg()

#     for leg in sorted(leg_dict.keys()):
#         downs = up_down_times[leg]['d']
#         ups = up_down_times[leg]['u']

#         downs, ups, stance_times, swing_times, gait_cycles, duty_factors = getStepSummary(downs, ups)

#         if len(stance_times) == 0:
#             print('No gait data for ' + leg)

#         else:
#             leg_dict[leg]['stance_times'].extend(stance_times)
#             leg_dict[leg]['swing_times'].extend(swing_times)
#             leg_dict[leg]['gait_cycles'].extend(gait_cycles)
#             leg_dict[leg]['duty_factors'].extend(duty_factors)

#             # timing with other legs
#             # down to down (opposite, anterior)
#             # down to up (opposite, anterior)
#             # up to up (opposite, anterior)
#             opposite_leg = opposite_dict[leg]
#             anterior_leg = anterior_dict[leg]

#             ups_anterior = up_down_times[anterior_leg]['u']
#             ups_opposite = up_down_times[opposite_leg]['u']

#             downs_anterior = up_down_times[anterior_leg]['d']
#             downs_opposite = up_down_times[opposite_leg]['d']

#             # down_to_up_opposite
#             down_to_up_opposite = getIntervals(downs, ups_opposite)
#             leg_dict[leg]['down_to_up_opposite'].extend(down_to_up_opposite)

#             # down_to_up_anterior
#             down_to_up_anterior = getIntervals(downs, ups_anterior)
#             leg_dict[leg]['down_to_up_anterior'].extend(down_to_up_anterior)

#             # down_to_down_opposite
#             down_to_down_opposite = getIntervals(downs, downs_opposite)
#             leg_dict[leg]['down_to_down_opposite'].extend(down_to_down_opposite)

#             # down_to_down_anterior
#             down_to_down_anterior = getIntervals(downs, downs_anterior)
#             leg_dict[leg]['down_to_down_anterior'].extend(down_to_down_anterior)

#             # up_to_up_opposite
#             up_to_up_opposite = getIntervals(ups, ups_opposite)
#             leg_dict[leg]['up_to_up_opposite'].extend(up_to_up_opposite)

#             # up_to_up_anterior
#             up_to_up_anterior = getIntervals(ups, ups_anterior)
#             leg_dict[leg]['up_to_up_anterior'].extend(up_to_up_anterior)

#     return leg_dict


# # getIntervals =


# def choose_lateral_rear():
#     print('\nWhich leg set should we do?')
#     print('   1. rear legs')
#     print('   2. lateral legs')
#     selection = input('\nChoose one: ')
#     try: 
#         choice = int(selection)
#     except:
#         print(selection + ' is not valid, defaulting to lateral legs')
#         choice = 2  
#     if choice == 1:
#         leg_set = 'rear'
#     else:
#         leg_set = 'lateral'
#     print('You chose the ' + leg_set + ' legs')
#     return leg_set

# def plotSimulatedSteps(ax, num_legs, num_cycles, duty_factor, anterior_offset, opposite_offset):
#     # start legs from rear left
#     legs = get_leg_list(num_legs, 'leftright')
#     half_legs = int(num_legs/2)

#     # get timing of stance starts
#     stance_start = {}
#     base_time = np.arange(-3,num_cycles,1)

#     for i in np.arange(0,half_legs):
#         leg_num = 'L' + str(half_legs-i)
#         stance_start[leg_num] = base_time + (i * anterior_offset)
#         rleg = leg_num.replace('L','R')
#         stance_start[rleg] = stance_start[leg_num] + opposite_offset

#     plot_legs = list(reversed(legs))
#     leg_y = dict(zip(plot_legs,np.arange(1,len(plot_legs) + 1)))

#     stance_color, swing_color = stanceSwingColors()

#     for leg in plot_legs:
#         for stance in stance_start[leg]:
#             lowerleft_y = leg_y[leg]
#             lowerleft_x = stance
#             stance_rect = patches.Rectangle((lowerleft_x,lowerleft_y),duty_factor,1,facecolor=stance_color)
#             ax.add_patch(stance_rect)

#             lowerleft_x += duty_factor
#             swing_rect = patches.Rectangle((lowerleft_x,lowerleft_y),1-duty_factor,1,facecolor=swing_color)
#             ax.add_patch(swing_rect)
            
#     ax.set_xlabel('Gait Cycle')
#     ax.set_ylabel('Legs')
#     ax.set_yticks(np.arange(0,num_legs)+1.5, plot_legs)
#     ax.set_ylim([1,num_legs+1])

#     return ax, plot_legs, stance_start

# 

# # get dictionary of posterior legs keyed by each leg
# def getPosteriorLeg():
#     legs = ['R1', 'R2', 'R3', 'R4', 'L1', 'L2', 'L3', 'L4']
#     posteriors = ['R2','R3','R1','R1','L2','L3','L1','L1']
#     posterior_dict = dict(zip(legs, posteriors))
#     return posterior_dict

# # test if a file can be found
# # input = path to file
# def fileTest(fname):
#     file_test = glob.glob(fname)
#     if len(file_test) == 0:
#         err = 'could not find ' + fname
#         print(err)
#         sys.exit()
        
#     else:
#         print('Found ' + fname)


# # addLegToPlot is deprecated in favor of plotStepsForLegs
# # def addLegToPlot(f, a, ylev, footdown, footup, videoEnd=6.2):
# #     steps = []
# #     stepTimes = [0]
# #     stance_color, swing_color = stanceSwingColors()

# #     if footdown[0] < footup[0]:
# #         steps.append('u')
# #     else:
# #         steps.append('d')

# #     while len(footdown) > 0 and len(footup) > 0:
# #         if footdown[0] < footup[0]:
# #             steps.append('d')
# #             stepTimes.append(footdown[0])
# #             footdown = footdown[1:]
# #         else:
# #             steps.append('u')
# #             stepTimes.append(footup[0])
# #             footup = footup[1:]

# #     # deal with last step
# #     if len(footdown) > 0:
# #         steps.append('d')
# #         stepTimes.append(footdown[0])
# #     elif len(footup) > 0:
# #         steps.append('u')
# #         stepTimes.append(footup[0])

# #     lastStepTime = videoEnd
# #     stepTimes.append(lastStepTime)
# #     rectHeight = 1

# #     for i, step in enumerate(stepTimes[:-1]):
# #         if steps[i] == 'd':
# #             fc = stance_color
# #             ec = 'k'
# #         else:
# #             fc = swing_color
# #             ec = 'k'

# #         # ax.add_patch(Rectangle((1, 1), 2, 6))
# #         a.add_patch(Rectangle((stepTimes[i], ylev - rectHeight / 2), stepTimes[i + 1] - stepTimes[i], rectHeight,
# #                               edgecolor=None, facecolor=fc, fill=True, lw=1))

# #     return f, a


# # get durations of stances and swings for a leg
# # inputs = lists of times of foot-down (d) and foot-up (u)
# # can get these lists from leg_dictionary, out of getDataFromFile
# def getStancesSwings(d, u):
#     stances = []
#     swings = []

#     # get stance durations
#     if d[-1] > u[-1]:
#         # last down is greater than last up
#         # so ... going to ignore last down
#         downs = d[:-1]
#     else:
#         downs = d

#     for step in downs:
#         upstep = u[np.argmax(u > step)]
#         # print(step,upstep)
#         duration = upstep - step
#         stances.append(duration)

#     # get swing durations
#     if u[-1] > d[-1]:
#         # last up is greater than last down
#         # so ... going to ignore last up
#         ups = u[:-1]
#     else:
#         ups = u

#     for step in ups:
#         downstep = d[np.argmax(d > step)]
#         # print(step,downstep)
#         duration = downstep - step
#         swings.append(duration)

#     stances = np.array(stances)
#     swings = np.array(swings)

#     return stances, swings


# # given 2 legs ... get intervals between the down-steps of those legs
# # input = lists of times of down-steps
# def getStepIntervals(leg_down_1, leg_down_2):
#     intervals = []

#     if leg_down_1[-1] > leg_down_2[-1]:
#         # last step of leg 1 is after leg 2 ... so we will ignore it
#         leg_down_1 = leg_down_1[:-1]

#     for step in leg_down_1:
#         next_step = leg_down_2[np.argmax(leg_down_2 > step)]
#         # print(step,upstep)
#         duration = next_step - step
#         intervals.append(duration)

#     return intervals


# # boxplot of stance or swing data
# def plot_stance(leg_dict, leg_list, to_plot='stance', show_plot=True):
#     plt.style.use('fivethirtyeight')
#     box_data = []

#     for leg in leg_list:
#         stances_leg, swings_leg = getStancesSwings(np.array(leg_dict[leg]['d']), np.array(leg_dict[leg]['u']))
#         if to_plot == 'swing':
#             box_data.append(swings_leg)
#             ylab = 'Swing Time (sec)'
#         else:
#             box_data.append(stances_leg)
#             ylab = 'Stance Time (sec)'

#     if show_plot:
#         f, a = plot_box_data(leg_list, box_data, ylab, True)
#     else:
#         f, a = plot_box_data(leg_list, box_data, ylab, False)

#     return box_data, f, a


# def plot_box_data(leg_list, box_data, ylab, show_plot=True):
#     f, a = plt.subplots(1, figsize=(len(leg_list), 4), facecolor='w')
#     a.boxplot(box_data)
#     a.set_xticklabels(leg_list)
#     a.set_ylabel(ylab)
#     a.set_xlabel('legs')
#     a.set_facecolor('w')
#     plt.subplots_adjust(bottom=0.13, left=0.13)
#     if show_plot:
#         plt.show()
#     return f, a


# def save_stance_swing(data_folder, leg_list, stance_data, swing_data):
#     out_file = os.path.join(data_folder, 'stance_swing.csv')
#     with open(out_file, 'w') as o:
#         o.write('leg,datatype,data\n')
#         for i, leg in enumerate(leg_list):
#             o.write(leg + ',stance,' + ' '.join([str(round(x, 3)) for x in stance_data[i]]) + '\n')
#             o.write(leg + ',swing,' + ' '.join([str(round(x, 3)) for x in swing_data[i]]) + '\n')
#     return


# def saveStepStats(leg_dict, leg_group='first'):
#     stance_times = []
#     swing_times = []
#     gait_cycles = []
#     duty_factors = []

#     if leg_group == 'first':
#         legs = ['L3', 'L2', 'L1', 'R1', 'R2', 'R3']
#         leg_prefix = 'legs1-3_'
#     else:
#         legs = ['L4', 'R4']
#         leg_prefix = 'leg4_'

#     for leg in legs:
#         stance_times.extend(leg_dict[leg]['stance_times'])
#         swing_times.extend(leg_dict[leg]['swing_times'])
#         gait_cycles.extend(leg_dict[leg]['gait_cycles'])
#         duty_factors.extend(leg_dict[leg]['duty_factors'])

#     ofile = leg_prefix + 'stance_times' + '.csv'
#     o = open(ofile, 'w')
#     for s in stance_times:
#         o.write(str(s) + '\n')
#     o.close()

#     ofile = leg_prefix + 'swing_times' + '.csv'
#     o = open(ofile, 'w')
#     for s in swing_times:
#         o.write(str(s) + '\n')
#     o.close()

#     ofile = leg_prefix + 'gait_cycles' + '.csv'
#     o = open(ofile, 'w')
#     for s in gait_cycles:
#         o.write(str(s) + '\n')
#     o.close()

#     ofile = leg_prefix + 'duty_factors' + '.csv'
#     o = open(ofile, 'w')
#     for s in duty_factors:
#         o.write(str(s) + '\n')
#     o.close()


# def find_nearest(num, arr):
#     # given a number and an array of numbers
#     # return the number from the array that is closest to the input number
#     array = np.asarray(arr)
#     idx = (np.abs(array - num)).argmin()
#     return array[idx]




# def get_gait_combo_colors(leg_set = 'lateral'):

#     # I recoded this to swingPatternColors, currently in swingcombos.py
#     plot_styles = plotStyles.getPlotStyles()

#     if leg_set in ['rear','two', 'human', 'bipod', 2]:
#         num_legs = 2
#     if leg_set in ['lateral','six','insect', 'hexapod', 6]:
#         num_legs = 6
#     if leg_set in ['quad', 'four', 'tetrapod', 'cat', 'dog', 4]:
#         num_legs = 4

#     if num_legs == 2:
#         all_combos = ['stand','step','hop']    
#         plot_colors = ['#faa802', 'forestgreen', '#ff0303']
#     elif num_legs == 4:
#         all_combos = ['stand','walk','trot','pace','gallop','single leg','jump']
#         plot_colors = plot_styles['plot_colors'][:len(all_combos)]
#     elif num_legs == 6:
#         all_combos = ['stand','pentapod','tetrapod_canonical','tetrapod_gallop', 'tetrapod_other',
#                 'tripod_canonical','tripod_other','unclassified','other']
#         plot_colors = ['#faa802', '#c375f0', '#0273a3', '#63cbf7', '#bbe9fc',
#                        '#d22d7b', '#f7a3ca', '#2e2c2c', '#8a8a8a']
    
#     # add 'white' for no data
#     all_combos.append('no data')
#     plot_colors = np.append(plot_colors,'white')
#     combo_colors = dict(zip(all_combos, plot_colors))

#     return all_combos, combo_colors

# def percentagesPlotWithLegend(ax, groups, categories, percentages, plot_colors, ylab):  
#     '''
#     categories = list of categories for proportions 
#     plot_colors = list of colors for proportions (must be same size as proportion categories)
#     proportions = list of lists of values for each category
#     groups = list of group names (must be same length as proportions)
#     '''
    
#     barWidth = 0.5
    
#     for i, groupname in enumerate(groups):

#         for j, category in enumerate(categories):

#             if j == 0:
#                 bottom = 0

#             if i == 0: # first dataset ... plot everything at 0 value to make labels for legend
#                 ax.bar(i, 0, bottom = bottom, color = plot_colors[j],
#                        edgecolor='white', width=barWidth, label=categories[j])

#             ax.bar(i, percentages[i][j], bottom = bottom, color = plot_colors[j],
#                 edgecolor='white', width=barWidth)

#             bottom += percentages[i][j]

#     # set x tick labels
#     ax.set_xticks(np.arange(len(groups)))
#     if len(groups) > 1:
#         ax.set_xticklabels(groups)
#     else:
#         ax.set_xticks([])
    
#     # set y axis label
#     ax.set_ylabel(ylab)
#     ax.set_ylim([0,100])

#     # Add a legend
#     handles, labels = ax.get_legend_handles_labels()
#     ax.legend(reversed(handles), reversed(labels), loc='upper left', bbox_to_anchor=(1,1), ncol=1, fontsize=8)
#     return ax








# def getGaitStyleVec(excel_file, leg_set = 'lateral', sheetname = 'gait_styles'):
    
#     try:
#         gait_df = pd.read_excel(excel_file, sheet_name=sheetname)
#     except:
#         print('No gait_styles sheet in ' + excel_file)
#         return None, None
    
#     # get gait categories and colors for these categories        
#     if leg_set in ['rear','two','human']:
#         # all_combos, combo_colors = get_gait_combo_colors('rear')
#         data_column = 'gaits_rear'
        
#     elif leg_set in ['four','cat','dog','tetrapod']:
#         data_column = 'gaits'
        
#     else:
#         # all_combos, combo_colors = get_gait_combo_colors('lateral')
#         data_column = 'gaits_lateral'
        
#     times = gait_df.frametimes.values
#     gait_styles = gait_df[data_column].values
    
#     return times, gait_styles

# def gaitStyleLegend(ax, leg_set = 'lateral'):
    
#     # get the plot colors for each gait style
#     all_combos, combo_colors = get_gait_combo_colors(leg_set)
    
#     # print(all_combos)
#     # print(combo_colors)

#     for i, combo in enumerate(all_combos):
#         ax.plot([0.6,0.65],[i,i], color=combo_colors[combo], linewidth=10)
#         plt.text(0, i-0.2, combo.replace('_',' '), fontsize=8)

#     ax.set_xlim([-0.01, 0.66])
#     ax.set_ylim([-0.5, i + 0.5])
#     plt.axis('off')
#     return ax

# def tetrapod_swing_categories():
#     leg_combo_keys = ['trot','gallop','pace']
#     leg_combo_values = [['L1_R2','L2_R1'], ['L1_R1','L2_R2'], ['L1_L2','R1_R2']]
#     swing_categories = dict(zip(leg_combo_keys, leg_combo_values))
#     return swing_categories

# def define_swing_categories():
#     leg_combo_keys = ['tripod_canonical', 
#                 'tetrapod_canonical', 
#                 'tetrapod_gallop',
#                 ]    
#     # combinations should be sorted by leg name!
#     leg_combo_values = [['L1_L3_R2', 'L2_R1_R3'],
#                         ['L1_R2', 'L2_R3', 'L3_R1', 'L2_R1', 'L3_R2', 'L1_R3'],
#                         ['L1_R1', 'L2_R2', 'L3_R3']]    
#     swing_categories = dict(zip(leg_combo_keys, leg_combo_values))
#     return swing_categories

# def rearCombos(rearleg_swing_counts):
#     rear_combos = {}
    
#     if 'none' in rearleg_swing_counts.keys():  
#         rear_combos['stand'] = rearleg_swing_counts['none']
#     if 'L4_R4' in rearleg_swing_counts.keys():
#         rear_combos['hop'] = rearleg_swing_counts['L4_R4']
    
#     rear_combos['step'] = 0
#     if 'L4' in rearleg_swing_counts.keys():
#         rear_combos['step'] += rearleg_swing_counts['L4']
#     if '$4' in rearleg_swing_counts.keys():
#         rear_combos['step'] += rearleg_swing_counts['R4']
            
#     return rear_combos

# def combineDictionariesWithCommonKeys(dict_list):
#     combined_dict = {}

#     for d in dict_list:
#         for k in d.keys():
#             if k in combined_dict.keys():
#                 combined_dict[k] += d[k]
#             else:
#                 combined_dict[k] = d[k]
    
#     return combined_dict

# def get_swing_categories(swing_combination, leg_set = 'lateral'):
    
#     # this is where we can adjust gait styles
#     # for tardigrades, leg_set can be 'lateral' or 'rear'
#     # can also do other species, e.g. 'human', or 'cat', or 'dog' or 'tetrapod', or whatever . . . 
    
#     if leg_set in ['rear','two','human']:

#         if swing_combination == 'none' or swing_combination == '':
#             gait_style = 'stand'
#         elif swing_combination in ['L1_R1','L4_R4']:
#             gait_style = 'hop'
#         else: # L4 or R4
#             gait_style = 'step'

#     elif leg_set in ['four','tetrapod','cat','dog']:
        
#         swinging_legs = swing_combination.split('_')    
#         num_legs_swinging = len(swinging_legs)
        
#         if swing_combination == 'none' or swing_combination == '':
#             gait_style = 'stand'
#         elif num_legs_swinging == 1:
#             gait_style = 'walk'
#         elif swing_combination in ['L1_R2','L2_R1']:
#             gait_style = 'trot'
#         elif swing_combination in ['L1_R1','L2_R2']:
#             gait_style = 'gallop'
#         elif swing_combination in ['L1_L2','R1_R2']:
#             gait_style = 'pace'
#         elif num_legs_swinging == 3:
#             gait_style = 'unipod'
#         else:
#             gait_style = 'jump'       

#     else: # lateral legs of tardigrades, or any hexapod style gait

#         # swing_combination is a sorted string of leg names, separated by underscore
#         # e.g. 'L1_L3_R2' or 'L1_R3' (all L's comes before R's)    
#         swing_categories = define_swing_categories() # hexapod combos: tripod and tetrapod groups
        
#         # how many legs are swinging?
#         if swing_combination == 'none' or swing_combination == '':
#             num_legs_swinging = 0
#             swinging_legs = ''
#         else:
#             swinging_legs = swing_combination.split('_')    
#             num_legs_swinging = len(swinging_legs)
        
#         if num_legs_swinging == 0:
#             gait_style = 'stand'
#         elif num_legs_swinging == 1:
#             gait_style = 'pentapod'
#         elif num_legs_swinging == 2: # tetrapod!
#             if swing_combination in swing_categories['tetrapod_canonical']:
#                 gait_style = 'tetrapod_canonical'
#             elif swing_combination in swing_categories['tetrapod_gallop']:
#                 gait_style = 'tetrapod_gallop'
#             else:
#                 gait_style = 'tetrapod_other'
#         elif num_legs_swinging == 3: # tripod!
#             if swing_combination in swing_categories['tripod_canonical']:
#                 gait_style = 'tripod_canonical'
#             else:
#                 gait_style = 'tripod_other'
#         else:
#             gait_style = 'other' # 4 or more 
    
#     return gait_style


# def get_leg_swing_counts(leg_matrix, leg_set = 'lateral'):
#     # function to get dictionary of #frames swinging for combinations of legs
#     # keys = leg_combo (e.g. 'L1_R2')
#     # values = number of frames where that combination of legs = swinging simultaneously

#     leg_combos = get_leg_combos()[0]
#     if leg_set == 'rear':
#         legs = leg_combos['legs_4']
#     else:
#         legs = leg_combos['legs_lateral']

#     legs = np.array(legs)

#     # get number of frames
#     num_cols = np.shape(leg_matrix)[1]

#     # set up leg_swing_counts dictionary
#     # set count of where no legs are swinging to zero
#     leg_swing_counts = {}
#     leg_swing_counts['none'] = 0

#     for col_ind in np.arange(num_cols):

#         # in this column (frame), find indices of legs that are swinging (i.e. equal to 1)
#         one_indices = np.where(leg_matrix[:, col_ind] == 1)

#         # convert indices to leg names
#         swinging_legs = legs[one_indices]

#         # combine legs into a single string to use as a key
#         swinging_leg_key = '_'.join(sorted(swinging_legs))

#         # if this frame has no legs swinging, add one to the 'none' count
#         if len(swinging_leg_key) == 0:
#             leg_swing_counts['none'] += 1

#         # if this combo is not yet in the dictionary, 
#         else:
#             # if this combo is already in the dictionary, add one to its count
#             if swinging_leg_key in leg_swing_counts.keys():
#                 leg_swing_counts[swinging_leg_key] += 1
#             # if this combo is not yet in the dictionary, set its count to 1
#             else:
#                 leg_swing_counts[swinging_leg_key] = 1

#     return leg_swing_counts

# # given a dataframe containing step data (including a column for 'clip'
# # return metachronal lag (time between swings of hindlimbs and forelimbs)
# #     swing of foreleg step seen AFTER midleg swing AFTER hindleg swing!
# # and return normalized metachronal lag (normalized to hindlimb period)
# def get_metachronal_lag(df):
#     metachronal_lag = []  # initialize empty list
#     normalized_metachronal_lag = []  # initialize empty list
#     clips = np.unique(df['clip'].values)

#     hind_legs = ['L3', 'R3']
#     mid_legs = ['L2', 'R2']
#     fore_legs = ['L1', 'R1']

#     # go through each clip
#     for clip in clips:
#         clip_slice = df[df['clip'] == clip]

#         # go through each hind_leg
#         for leg_index, hind_leg in enumerate(hind_legs):
#             mid_leg = mid_legs[leg_index]
#             fore_leg = fore_legs[leg_index]

#             hind_steps = clip_slice[clip_slice.ref_leg == hind_leg]['down_time'].values
#             hind_swings = clip_slice[clip_slice.ref_leg == hind_leg]['up_time'].values
#             hind_periods = clip_slice[clip_slice.ref_leg == hind_leg]['gait_cycle'].values
#             mid_steps = clip_slice[clip_slice.ref_leg == mid_leg]['down_time'].values
#             fore_steps = clip_slice[clip_slice.ref_leg == fore_leg]['down_time'].values
#             fore_swings = clip_slice[clip_slice.ref_leg == fore_leg]['up_time'].values

#             # go through hind_steps
#             for i, step in enumerate(hind_steps):

#                 # get gait_cycle associated with this step
#                 hind_leg_period = hind_periods[i]

#                 # get swing_time associated with this step
#                 hind_swings_after_step = hind_swings[np.where(hind_swings > step)]
#                 if len(hind_swings_after_step) == 0:
#                     break
#                 else:
#                     hind_swing_time = hind_swings_after_step[0]

#                 # get mid_leg step AFTER the hind_leg step
#                 mid_steps_after_hind_step = mid_steps[np.where(mid_steps > step)]
#                 if len(mid_steps_after_hind_step) == 0:
#                     break
#                 else:
#                     mid_step_time = mid_steps_after_hind_step[0]

#                 # get fore_leg step AFTER this mid leg step
#                 fore_steps_after_mid_step = fore_steps[np.where(fore_steps > mid_step_time)]
#                 if len(fore_steps_after_mid_step) == 0:
#                     break
#                 else:
#                     fore_step_time = fore_steps_after_mid_step[0]

#                 # get fore_leg SWING after this fore_leg step
#                 fore_swings_after_fore_steps = fore_swings[np.where(fore_swings > fore_step_time)]
#                 if len(fore_swings_after_fore_steps) == 0:
#                     break
#                 else:
#                     fore_swing_time = fore_swings_after_fore_steps[0]

#                 # passed all the tests ... find the metachronal lag for this step
#                 lag = fore_swing_time - hind_swing_time # could also do fore_step_time - 
#                 if lag > 0:  # sometimes hindstep duration is super long, and foreleg swings before hindleg does
#                     metachronal_lag.append(np.round(lag, 3))
#                     normalized_metachronal_lag.append(np.round(lag / hind_leg_period, 3))

#     return metachronal_lag, normalized_metachronal_lag



# # prompt to remove the folder containing individual frames saved from a clip
# def removeFramesFolder(movie_file):
#     frames_folder = movie_file.split('.')[0] + '_frames'
#     fileList = glob.glob(frames_folder)
#     if frames_folder in fileList:
#         selection = input('Remove frames folder? (y) or (n): ')
#         if selection == 'y':
#             print(' ... removing ' + frames_folder + '\n')
#             shutil.rmtree(frames_folder)

# def getSavedBackgrounds(background_image_folder = 'background_images'):
#     # make folder for background images, or copy what's in there 
#     wd = os.getcwd()
#     if len(glob.glob(background_image_folder)) == 0:
#         os.mkdir(background_image_folder)
#     else:
#         print('\n ...Copying background images from ' + background_image_folder)
#         background_images = glob.glob(os.path.join(background_image_folder, '*background*png'))
#         for img in background_images:
#             imfilename = os.path.basename(img)
#             shutil.copyfile(img, os.path.join(wd,imfilename))

# def backupBackgrounds(background_image_folder, removeImages = False):
#     print('\nSaving background images to ' + background_image_folder)
#     background_images = glob.glob('*background*png')
#     if len(background_images) > 0:
#         for bi in background_images:
#             shutil.move(bi, os.path.join(background_image_folder,bi))
#         if removeImages:
#             print('... cleaning up background images ...')
#             for bi in background_images:
#                 os.remove(bi)
            

# def cleanUpTrash(movie_file):
#     fstem = movie_file.split('.')[0]
#     bg = glob.glob(fstem + '*background.png')
#     fi = glob.glob(fstem + '*first.png')
#     la = glob.glob(fstem + '*last.png')
#     for f in [bg, fi, la]:
#         if len(f) > 0:
#             os.remove(f[0])

# def getStartEndTimesFromMovie(data_folder, movie_info):
#     frameTimes = []

#     vid = cv2.VideoCapture(os.path.join(data_folder, movie_info['movie_name']))
#     while (vid.isOpened()):
    
#         ret, frame = vid.read()
#         if ret: # found a frame
#             frameTime = int(vid.get(cv2.CAP_PROP_POS_MSEC))
#             frameTimes.append(frameTime)

#         else:
#             break
#     vid.release()

#     frameTimes = [float(x)/1000 for x in frameTimes if x > 0]
#     return frameTimes[0], frameTimes[-1]



# # in a pair of experiments loaded into df1 and df2 
# # plot step parameters for each experiment for a set of legs to compare

# # error bars for stance and swing duration:
# # choose from std or sem (could also use 95%CI but need to code that)
# # sem is really small, b/c sample size (every single step for all legs being compared) is so big
# def compare_step_parameters(groups, dataframes, legs):
    
#     df1, df2 = dataframes

#     stance_color, swing_color = stanceSwingColors()

#     # get stances and swings from the two dataframes
#     stances_1 = df1[df1['ref_leg'].isin(legs)]['stance_time'].values
#     stances_2 = df2[df2['ref_leg'].isin(legs)]['stance_time'].values
#     stances = [np.mean(stances_1),np.mean(stances_2)]
#     # stance_err = [np.std(stances_1),np.std(stances_2)]
#     stance_err = [sem(stances_1),sem(stances_2)]

#     swings_1 = df1[df1['ref_leg'].isin(legs)]['swing_time'].values
#     swings_2 = df2[df2['ref_leg'].isin(legs)]['swing_time'].values
#     swings = [np.mean(swings_1),np.mean(swings_2)]
#     # swing_err = [np.std(swings_1),np.std(swings_2)]
#     swing_err = [sem(swings_1),sem(swings_2)]

#     # get gait cycles from the two dataframes
#     gait_cycles_1 = df1[df1['ref_leg'].isin(legs)]['gait_cycle'].values
#     gait_cycles_2 = df2[df2['ref_leg'].isin(legs)]['gait_cycle'].values
#     gait_cycles = [gait_cycles_1,gait_cycles_2]

#     # get duty factors from the two dataframes
#     duty_factors_1 = df1[df1['ref_leg'].isin(legs)]['duty_factor'].values
#     duty_factors_2 = df2[df2['ref_leg'].isin(legs)]['duty_factor'].values
#     duty_factors = [duty_factors_1,duty_factors_2]

#     # get metachronal lags from the two dataframes
#     ml1, nml1 = get_metachronal_lag(df1)
#     ml2, nml2 = get_metachronal_lag(df2)
#     ml = [ml1,ml2]
#     nml = [nml1,nml2]

#     # set up a figure
#     fig = plt.figure(figsize=(8,6), dpi=300, constrained_layout = True)

#     # Stance and Swing duration
#     ax1 = fig.add_subplot(321)
#     ax1.barh(groups, stances, align='center', height=.25, xerr = stance_err,
#              color=stance_color, label='stances')
#     ax1.barh(groups, swings, align='center', height=.25, left=stances, xerr = swing_err,
#              color=swing_color, label='swings')
#     ax1.set_xlabel('Stance and Swing time (sec)')
#     ax1.set_yticks(np.array(range(len(groups))))
#     ax1.set_yticklabels(groups, fontsize=10)
#     ax1.set_facecolor('lightsteelblue') #lightslategrey skyblue darkseagreen lightsteelblue

#     # Gait_cycle (aka leg period)
#     ax3 = fig.add_subplot(323)
#     bp3 = ax3.boxplot(gait_cycles, vert = False)
#     bp3 = bw_boxplot(bp3)
#     ax3.set_yticks(np.array(range(len(groups)))+1)
#     ax3.set_yticklabels(groups, fontsize=10)
#     ax3.set_xlabel('Leg Period (sec)')

#     # Duty Factor
#     ax5 = fig.add_subplot(325)
#     bp5 = ax5.boxplot(duty_factors, vert = False)
#     bp5 = bw_boxplot(bp5)
#     ax5.set_yticks(np.array(range(len(groups)))+1)
#     ax5.set_yticklabels(groups, fontsize=10)
#     ax5.set_xlabel('Duty factor')

#     # Metachronal lag
#     ax2 = fig.add_subplot(322)
#     bp2 = ax2.boxplot(ml, vert = False)
#     bp2 = bw_boxplot(bp2)
#     ax2.set_yticks(np.array(range(len(groups)))+1)
#     ax2.set_yticklabels(groups, fontsize=10)
#     ax2.set_xlabel('Metachronal lag (sec)')

#     # Normalized metachronal lag
#     ax4 = fig.add_subplot(324)
#     bp4 = ax4.boxplot(nml, vert = False)
#     bp4 = bw_boxplot(bp4)
#     ax4.set_yticks(np.array(range(len(groups)))+1)
#     ax4.set_yticklabels(groups, fontsize=10)
#     ax4.set_xlabel('Normalized metachronal lag')

#     plt.show()

# def get_paired_step_parameters(parameters, legs, groups, dataframes, size_speed_dictionaries):
       
#     print('Comparing parameters for ' + ', '.join(legs) + ' in ' + ' & '.join(groups))    
#     print(' ... looking at ' + ', '.join(parameters))
    
#     # get individuals from clip names
#     clips = np.unique(dataframes[0]['clip'])
#     individuals = np.unique(sorted([int(individualFromClipname(clipname)) for clipname in clips]))
    
#     # dictionary of different types of data for different tardigrades
#     individual_data = {} # keyed on group
    
#     for group in groups:
        
#         if group not in individual_data.keys():
#             individual_data[group] = {} # keyed on tardigrade
        
#         for individual in individuals:
#             individual_data[group][individual] = {} # keyed on data type
    
#     # go through speed / size and get the things
    
#     # go through each parameter that is in the dataframe in get info for each clip and individual
#     for parameter in parameters:
    
#         # go through each group   
#         for i, group in enumerate(groups):

#             # which dataframe are we looking at?
#             df = dataframes[i]

#             # which size & speed dictionary do we need?
#             size_speed = size_speed_dictionaries[i]

#             # get clips in df
#             clips = np.unique(df['clip'])

#             # go through each clip
#             for clip in clips:

#                 # get individual from clip name
#                 individual = int(individualFromClipname(clip))

#                 # get data from size_speed
#                 if parameter in size_speed[clip].keys():
#                     # some of this data does not exist
#                     # for example, some of the individuals do not have speed
#                     data_to_plot = size_speed[clip][parameter]
                    
#                 elif parameter == 'gait_efficiency':
#                     # gait efficiency = distance traveled per step
#                     # if speed = distance / time ... and step is time / stance (i.e. stance_time)
#                     # Then efficiency (distance / step) = speed * stance_time
#                     speed = size_speed[clip]['critter_speed']
#                     data_from_clip = df[df['clip'] == clip]
#                     gait_cycle = data_from_clip[data_from_clip['ref_leg'].isin(legs)]['stance_time']
#                     try: # some individauls lack measurements for speed
#                         data_to_plot = np.mean(speed) * np.mean(gait_cycle)
#                     except: 
#                         print('No speed for ' + clip + ', so no gait efficiency')
#                         data_to_plot = False
                    
#                 else:
#                     # get data from dataframe
#                     data_from_clip = df[df['clip'] == clip]
#                     data_to_plot = data_from_clip[data_from_clip['ref_leg'].isin(legs)][parameter]
                
#                 # need to check if there's any data before adding it to dictionary
#                 try:
#                     mean_data_to_plot = np.mean(data_to_plot)
#                 except:
#                     print('no ' + parameter + ' for ' + clip)
#                 else:
#                     # add to individual_data for this indvidual
#                     if parameter in individual_data[group][individual].keys():
#                         individual_data[group][individual][parameter].append(mean_data_to_plot)
#                     else:
#                         individual_data[group][individual][parameter] = [mean_data_to_plot]
        
#     # done with groups ... return individual data
#     return individual_data

# def paired_comparison_plot(parameters, paired_data_for_parameters, groups=[]):
     
#     # set up a figure
#     num_parameters = len(parameters)
    
#     max_plots_in_row = 4
#     if num_parameters % max_plots_in_row == 0:
#         num_rows = int(num_parameters / max_plots_in_row)
#         num_cols = max_plots_in_row
#     else: 
#         num_rows = int(num_parameters/max_plots_in_row) + 1
#         num_cols = max_plots_in_row     
    
#     f,axes = plt.subplots(num_rows, num_cols, figsize = (14,3 * num_rows), constrained_layout = True)
#     plot_colors = plotStyles.getPlotStyles()['plot_colors']
#     ms = 50 # marker size
#     fs = 14 # fontsize
#     mean_linewidth = 5
#     mean_line_offset = 0.05
#     connector_linewidth = 2
    
#     if len(groups) == 0:
#         groups = sorted(paired_data_for_parameters.keys())
#     elif len(groups) > 2:
#         print('Can only compare 2 groups!')
#         return 
#     else:
#         for group in groups:
#             if group not in paired_data_for_parameters.keys():
#                 print('No ' + group + ' in paired_data_for_parameters!')
#                 return
    
#     num_individuals = len(paired_data_for_parameters[groups[0]].keys())
#     connector_xcoords = np.zeros((num_individuals,2))
#     connector_xcoords[:,1] = 1
    
#     for p, parameter in enumerate(parameters):
        
#         connector_ycoords = np.zeros((num_individuals,2))
        
#         # go through each group
#         for g, group in enumerate(groups):                
            
#             # go through each individual
#             for t, individual in enumerate(paired_data_for_parameters[group].keys()):
                
#                 # scatter plot of values for each tardigrade, with appropriate color
#                 y_data = paired_data_for_parameters[group][individual][parameter]
#                 x_data = [g] * len(y_data)
#                 f.axes[p].scatter(x_data, y_data, s = ms, c = plot_colors[individual], alpha = 0.1)
                
#                 # horizontal line at mean value of data
#                 mean_val = np.mean(y_data)
                
#                 # homemade error bar . . . 
#                 y_err = sem(y_data)
#                 f.axes[p].plot([g,g],[mean_val-y_err, mean_val+y_err],
#                               linewidth = mean_linewidth-1, color = plot_colors[individual])
                
#                 if p == 0 and g == 0:
#                     f.axes[p].plot([g-mean_line_offset, g+mean_line_offset], [mean_val, mean_val],
#                             linewidth = mean_linewidth, color = plot_colors[individual],
#                                    label = '# ' + str(individual))
#                 else:
#                     f.axes[p].plot([g-mean_line_offset, g+mean_line_offset], [mean_val, mean_val],
#                             linewidth = mean_linewidth, color = plot_colors[individual])
                
#                 # update coordinate for a line connecting means
#                 connector_ycoords[t][g] = mean_val
                
#             if p == 0:
#                 # add legend to axis
#                 f.axes[p].legend(fontsize = fs)
        
#         # done with parameter, plot line connecting means for each individual
#         for r, ycoords in enumerate(connector_ycoords):
#             col = plot_colors[r+1]
#             f.axes[p].plot(connector_xcoords[r,:], ycoords, color = col, linewidth = connector_linewidth)
    
#     for i, parameter in enumerate(parameters):
#         f.axes[i].set_ylabel(parameters[i].replace('_',' '), fontsize = fs)
#         f.axes[i].set_xlim([-0.5, 1.5])
#         f.axes[i].set_xticks([0,1],[group.replace('_', ' ') for group in groups], fontsize = fs)
        
#     if len(parameters) < len(f.axes):
#         empty_axes = f.axes[len(parameters):]
#         for ax in empty_axes:
#             ax.axis('off')
    
#     plt.show()

# # format colors of a boxplot object
# def formatBoxPlots(bp, boxColors=[], medianColors=[], flierColors=[]):
    
#     # if no colors specified
#     if len(boxColors) == 0:
#         boxColors = ['tab:blue'] * len(bp['boxes'])
#         medianColors = ['white'] * len(bp['boxes'])
#         flierColors = ['lightsteelblue'] * len(bp['boxes'])
#     elif len(boxColors) == 1:
#         boxColors = boxColors * len(bp['boxes'])
#         medianColors = medianColors * len(bp['boxes'])
#         flierColors = flierColors * len(bp['boxes'])
        
#     baseWidth = 2
#     a = 1 # alpha
    
#     # boxes
#     for n,box in enumerate(bp['boxes']):
#         box.set( color=boxColors[n], linewidth=baseWidth, alpha=a)

#     # medians
#     for n,med in enumerate(bp['medians']):
#         med.set( color=medianColors[n], linewidth=baseWidth)

#     bdupes=[]
#     for i in boxColors:
#         bdupes.extend([i,i])

#     boxColors = bdupes
#     # whiskers
#     for n,whisk in enumerate(bp['whiskers']):
#         #whisk.set( color=(0.1,0.1,0.1), linewidth=2, alpha = 0.5)
#         whisk.set( color=boxColors[n], linewidth=baseWidth, alpha = a)

#     # caps
#     for n,cap in enumerate(bp['caps']):
#         cap.set( color=boxColors[n], linewidth=baseWidth, alpha = a)
        
#     # fliers
#     for n, flier in enumerate(bp['fliers']): 
#         flier.set(marker ='.', color = flierColors[n], alpha = a) 

#     return bp

# # single violin plot (by seaborn) with POINTS from dataframe column
# def singleViolinPoints(ax,df,col,vcolor='tab:blue',vwidth=0.8,medsize=0,
#                        pointcolor='lightsteelblue',pointsize=3,pointjitter=0.05,box=False):
    
#     if box == True:
#         vinner = 'box'
#     else:
#         vinner = None # or 'box'
    
#     d = df[col].values
#     ax = sns.violinplot(d,ax=ax,inner=vinner,width=vwidth,color=vcolor) 
    
#     if box == True: # rearrange so box on top
#         for artist in ax.lines:
#             artist.set_zorder(10)
#         for artist in ax.findobj(PathCollection):
#             artist.set_zorder(11)
    
#     if medsize > 0: # plot a larger median point
#         median_d = np.median(d)
#         plt.plot(0,median_d,marker='o',markersize=medsize,color='white',zorder=12)
    
#     ax = sns.stripplot(d,ax=ax,jitter=pointjitter,
#                        color=pointcolor,size=pointsize)
#     ax.set_ylabel(col)
#     ax.set_xticks([])
    
#     return ax 

# # single violin plot (with inner boxplot) from dataframe column
# def singleViolinBox(ax,df,col,scatter=False):
    
#     # collect data
#     data_to_plot = df[col].values
#     data_to_plot = omitNan(data_to_plot)
    
#     violin = ax.violinplot(data_to_plot, widths=0.3,
#                          showmeans=False, showextrema=False)
      
#     for pc in violin['bodies']:
#         pc.set_facecolor('lightsteelblue')
#         pc.set_edgecolor('black')
#         pc.set_alpha(1)
    
#     # add scatter over the violin
#     if scatter:
#         a = 0.7 # alpha
#         sz = 4 # size
#         sc = 'w' # [ 0.76, 0.86, 0.85 ] # 'k' 'w' # marker color
#         ji = 0.02 # jitter around midline
#         xScatter = np.random.normal(1, ji, size=len(data_to_plot))
#         ax.scatter(xScatter, data_to_plot, s=sz, facecolors=sc, edgecolors=None , alpha = a, zorder = 2)
    
#     # homemade box plot
#     q1, median, q3 = np.percentile(data_to_plot, [25, 50, 75])
#     vals = np.sort(data_to_plot)
    
#     upper_adjacent_value = q3 + (q3 - q1) * 1.5
#     upper_adjacent_value = np.clip(upper_adjacent_value, q3, vals[-1])

#     lower_adjacent_value = q1 - (q3 - q1) * 1.5
#     lower_adjacent_value = np.clip(lower_adjacent_value, vals[0], q1)
    
#     whisk_min, whisk_max = lower_adjacent_value, upper_adjacent_value
#     ax.vlines(1, whisk_min, whisk_max, color='k', linestyle='-', lw=1)
#     ax.vlines(1, q1, q3, color='k', linestyle='-', lw=8)
#     ax.plot(1,median,'sw',markersize=5)
    
#     # add axes labels
#     ax.set_ylabel(col, fontsize=12)
#     ax.set_xticks([])
    
#     ax.set_facecolor('w') # 'lightgray' or 'white'
#     ax.set_xlim([0.7,1.3])
    
#     return ax

# # single boxplot from a dataframe column
# def singleBoxplot(ax,df,col,sz=30):
    
#     # collect data
#     data_to_plot = df[col].values
#     data_to_plot = omitNan(data_to_plot)
    
#     # make boxplot
#     bp = ax.boxplot(data_to_plot, patch_artist=True, showfliers=False)
    
#     # change boxplot colors
#     # boxcolor, mediancolors, fliercolors
#     # bp = gaitFunctions.formatBoxPlots(bp, ['tab:blue'], ['white'], ['lightsteelblue']) 
# #     bp = gaitFunctions.formatBoxPlots(bp, [[0,0,0.384]] , ['lightgrey'],  ['lightsteelblue'])
# #     bp = gaitFunctions.formatBoxPlots(bp, ['forestgreen'], ['whitesmoke'], ['yellowgreen'])
#     bp = formatBoxPlots(bp, ['black'], ['whitesmoke'], ['dimgrey'])

#     # add scatter over the boxplot
#     a = 0.7 # alpha
#     sc = 'silver' # [ 0.76, 0.86, 0.85 ] # 'k' 'w' # marker color
#     ji = 0.02 # jitter around midline
#     xScatter = np.random.normal(1, ji, size=len(data_to_plot))
#     ax.scatter(xScatter, data_to_plot, s=sz, facecolors=sc, edgecolors=None , alpha = a, zorder = 2)
    
#     # add axes labels
#     ax.set_ylabel(col, fontsize=12)
#     ax.set_xticks([])
    
#     ax.set_facecolor('w') # 'lightgray' or 'white'
#     ax.set_xlim([0.7,1.3])
    
#     return ax

# # black and white boxplot
# def bw_boxplot(bp):
#     for box in bp['boxes']:
#         box.set(color ='k', linewidth = 2, linestyle ="-")

#     for whisker in bp['whiskers']:
#         whisker.set(color ='k', linewidth = 2, linestyle ="-")

#     for cap in bp['caps']:
#         cap.set(color ='k', linewidth = 2)

#     # changing color and linewidth of medians
#     for median in bp['medians']:
#         median.set(color ='k', linewidth = 2)

#     # changing style of fliers
#     for flier in bp['fliers']:
#         flier.set(marker ='.', color ='#e7298a', alpha = 0.5)
        
#     return bp

# def adjust_lightness(color, amount=0.5):
#     '''
#     INPUT PARAMETERS
#     color = color (hex or RGBA)
#     amount = how much to lighten (>1) or darken (<1) color
    
#     RETURNS
#     a lighter or darker version of the input color
#     '''
    
#     try:
#         c = mc.cnames[color]
#     except:
#         c = color
#     c = colorsys.rgb_to_hls(*mc.to_rgb(c))
#     return colorsys.hls_to_rgb(c[0], max(0, min(1, amount * c[1])), c[2])

# def colorViolinPlot(ax,data,colors,labels,inner='box',medsize=5,vwidth=0.8,pointcolor=None,
#                     pointsize=3,pointjitter=0.03):
    
#     violins = ax.violinplot(data, widths=vwidth, showmeans=False, showextrema=False)
    
#     # update colors of violins
#     for i,pc in enumerate(violins['bodies']):
#         pc.set_facecolor(colors[i])
#         pc.set_edgecolor('black')
#         pc.set_alpha(1)
        
#     # add scatter
#     if pointcolor is not None:
#         for i, d in enumerate(data):
#             xScatter = np.random.normal(i+1, pointjitter, size=len(d))
#             ax.scatter(xScatter, d, s=pointsize, facecolors=pointcolor, edgecolors=None, zorder = 2)
    
#     # homemade box plot
#     if inner == 'box':
#         boxcol = 'black'
#         medcol = 'white'
#         for i, d in enumerate(data):
#             q1, median, q3 = np.percentile(d, [25, 50, 75])
#             vals = np.sort(d)

#             upper_adjacent_value = q3 + (q3 - q1) * 1.5
#             upper_adjacent_value = np.clip(upper_adjacent_value, q3, vals[-1])

#             lower_adjacent_value = q1 - (q3 - q1) * 1.5
#             lower_adjacent_value = np.clip(lower_adjacent_value, vals[0], q1)

#             whisk_min, whisk_max = lower_adjacent_value, upper_adjacent_value
#             ax.vlines(i+1, whisk_min, whisk_max, color=boxcol, linestyle='-', lw=1)
#             ax.vlines(i+1, q1, q3, color=boxcol, linestyle='-', lw=8)
#             ax.plot(i+1,median,marker='s',color=medcol,markersize=medsize)
    
#     # x axis label
#     ax.set_xticks(np.arange(len(data)) + 1, labels)
    
#     return ax

# def colorBoxplot(ax,data_to_plot,plot_colors,labels,sz=10,color_adjust=1.6):
    
#     '''
#     INPUT PARAMETERS:
#     ax = matplotlib axis
#     data_to_plot = matrix, each column ==> a separate boxplot
#     plot_colors = list, each element = color for boxplot
#     sz = size of scattered points over each boxplot
#     color_adjust = how much to lighten (>1) or darken (<1) plot color to plot scatter points
    
#     RETURNS
#     ax, bp
#     '''

#     boxwidths = 0.7
#     ji = 0.1 * boxwidths

#     a = 0.7 # alpha for scatter
    
#     bp = ax.boxplot(data_to_plot, patch_artist=True, showfliers=False, widths=0.7)
    
#     for n, box in enumerate(bp['boxes']):
        
#         box.set(color=plot_colors[n], linewidth=2, alpha=a)
#         lighter_color = adjust_lightness(plot_colors[n],color_adjust)

#         # add scatter over the boxplot
#         sc = lighter_color 
#         xScatter = np.random.normal(n+1, ji, size=len(data_to_plot[n]))
#         ax.scatter(xScatter, data_to_plot[n], s=sz, facecolors=sc, edgecolors=None , alpha = a, zorder = 2)
        
#     for n,med in enumerate(bp['medians']):
#         med.set( color='white', linewidth=2)

#     ax.set_xticks(np.arange(len(labels))+1, labels)
    
#     ax.set_facecolor('w') # 'lightgray' or 'white'
# #     ax.set_xlim([0.85,1.15])
    
#     return ax, bp


# def pairwiseStats(pair,testtype='pair'):
    
#     if testtype == 'kw':
#         kruskal = stats.kruskal(pair[0],pair[1])
#         test='Kruskal-Wallis'
#         pval = kruskal.pvalue
#         return pval,test

#     # shapiro ... test for normal distribution!
#     # the shapiro statistic tends to be 'high' (close to 1) ... 
#     # when samples are drawn from a normal distribution 
#     normal_distribution = True
#     shapiro_threshold = 0.9
#     for d in pair:
#         shapiro = stats.shapiro(d)
#         if shapiro.statistic < shapiro_threshold:
#             normal_distribution = False
#             # print('Shapiro stat',np.round(shapiro.statistic,2),'p-val',np.round(shapiro.pvalue,2))

#     # levene ... test for equal variance!
#     # The value of the statistic tends to be high when there is a large difference in variances.
#     # if p value is 'small' the variances of the groups may not be equal
#     equal_variance = True
#     levene = stats.levene(pair[0],pair[1])
#     # print('Levene stat',np.round(levene.statistic,2),'p-val',np.round(levene.pvalue,2))
#     levene_threshold = 0.1
#     if levene.pvalue < levene_threshold:
#         equal_variance = False
        
#     if normal_distribution and equal_variance: # run a t-test
#         test = 'T-test'
#         ttest = stats.ttest_ind(pair[0],pair[1])
#         pval = ttest.pvalue
#     else:
#         test = 'Mann-Whitney U'
#         mwu = stats.mannwhitneyu(pair[0],pair[1])
#         pval = mwu.pvalue
    
#     return pval, test

    
# def whichExcelHaveSteps():
#     xls = glob.glob('*xlsx')
#     flist = []

#     for x in xls:
        
#         xl = pd.ExcelFile(x)
#         sheets = xl.sheet_names
#         for sheet in sheets:
#             if 'steptracking' in sheet:
#                 if x not in flist:
#                     flist.append(x)

#     return sorted(flist)


##### GRAVEYARD

# def get_leg_list(num_legs, leg_order = 'default'):
    
#     one_side = int(num_legs/2)
#     leg_list = []
    
#     if leg_order == 'rightleft':
#         # order is back to front left, then front to back right
#         for i in np.arange(one_side, 0, -1):
#             leg_list.append('R' + str(i))
#         for i in np.arange(1,one_side+1):
#             leg_list.append('L' + str(i))
#     elif leg_order == 'leftright':
#         # order is back to front right, then front to back left
#         for i in np.arange(one_side, 0, -1):
#             leg_list.append('L' + str(i))
#         for i in np.arange(1,one_side+1):
#             leg_list.append('R' + str(i))
#     else:
#         # order = left,right front to back
#         for i in np.arange(1,one_side+1):
#             leg_list.append('L' + str(i))
#             leg_list.append('R' + str(i))
    
#     return leg_list

# def makeMovieFromImages(searchterm, fps, outfile):
# THIS IS DUPLICATED IN makeMovieFromImages.py
#     # needs ffmpeg installed
#     cmd1 = "ffmpeg -f image2 -r "
#     # fps
#     cmd2 = " -pattern_type glob -i '"
#     # searchterm
#     cmd3 = "' -pix_fmt yuv420p -crf 20 "
#     # outfile
    
#     cmd = cmd1 + str(fps) + cmd2 + searchterm + cmd3 + outfile
#     print(cmd)

# def getSwingOffsets(step_df): # used by combineclips but I do not ever use this offset info

#     # Can use swingTimingProportions to get swing->swing or stance->swing or stance->stance offsets
#     # for *any* pair of legs ...
    
#     jnk = [] # for speeds
    
#     anterior_offsets = []
#     opposite_offsets_lateral = []
#     opposite_offsets_rear = []
    
#     n_anterior_offsets = []
#     n_opposite_offsets_lateral = []
#     n_opposite_offsets_rear = []
     
#     cruising = step_df[step_df['cruising_during_step'] == True]
#     lateral_legs = get_leg_combos()[0]['legs_lateral'] # ['L3', 'L2', 'L1', 'R1', 'R2', 'R3']
#     opposite_lateral = ['R3','R2','R1','L1','L2','L3']
#     rear_legs = get_leg_combos()[0]['rear'] # ['R4','L4']
#     opposite_rear = ['L4','R4']
#     three_two_legs = ['R3','L3','R2','L2']
#     two_one_legs = ['R2','L2','R1','L1']
    
#     anterior_legs = dict(zip(three_two_legs, two_one_legs))
#     opposite_lateral_legs = dict(zip(lateral_legs, opposite_lateral))
#     opposite_rear_legs = dict(zip(rear_legs, opposite_rear))
    
#     # swingTimingProportions(offsets, proportions, speeds, step_df, ref_leg, comp_leg, comp_type = 'swingswing')
    
#     # working
#     # get anterior offsets and normalized anterior offsets of lateral legs
#     for ref_leg in three_two_legs:
#         comp_leg = anterior_legs[ref_leg]
#         anterior_offsets, n_anterior_offsets, jnk = swingTimingProportions(anterior_offsets,
#                                                                            n_anterior_offsets,
#                                                                            jnk,
#                                                                            cruising,
#                                                                            ref_leg,
#                                                                            comp_leg,
#                                                                            'swingswing')
    
#     # get opposite offsets and normalized opposite offsets of lateral legs
#     for ref_leg in three_two_legs:
#         comp_leg = opposite_lateral_legs[ref_leg]
#         opposite_offsets_lateral, n_opposite_offsets_lateral, jnk = swingTimingProportions(opposite_offsets_lateral,
#                                                                            n_opposite_offsets_lateral,
#                                                                            jnk,
#                                                                            cruising,
#                                                                            ref_leg,
#                                                                            comp_leg,
#                                                                            'swingswing')
        
#     # get opposite offsets and normalized opposite offsets of rear legs
#     for ref_leg in rear_legs:
#         comp_leg = opposite_rear_legs[ref_leg]
#         opposite_offsets_rear, n_opposite_offsets_rear, jnk = swingTimingProportions(opposite_offsets_rear,
#                                                                            n_opposite_offsets_rear,
#                                                                            jnk,
#                                                                            cruising,
#                                                                            ref_leg,
#                                                                            comp_leg,
#                                                                            'swingswing')
                                                            
#     return anterior_offsets, opposite_offsets_lateral, opposite_offsets_rear, n_anterior_offsets, n_opposite_offsets_lateral, n_opposite_offsets_rear


# def save_stance_figures(movie_file, up_down_times):
#     legs = get_leg_combos()[0]['legs_all']
#     for x in ['stance', 'swing']:
#         box_data, f, a = plot_stance(up_down_times, legs, x, False)
#         fname = movie_file.split('.')[0] + x + '_plot.png'
#         plt.savefig(fname)

# # def save_leg_figures(movie_file, up_down_times, video_end):
# #     leg_combos = get_leg_combos()
# #     for legs in leg_combos.keys():
# #         f, a = plot_legs(up_down_times, leg_combos[legs], video_end, False)
# #         figname = movie_file.split('.')[0] + '_' + '_'.join(leg_combos[legs]) + '.png'
# #         plt.savefig(figname)


# # stats from boxplot data ... older, see above
# def statsFromBoxData(boxData,statTest,printout=True):
#     pvals = []

#     for i in range(len(boxData)):
#         for j in range(i+1,len(boxData)):
#             if statTest in ['k','kruskal','kruskalwallis','kw']:
#                 _,p = stats.kruskal(boxData[i],boxData[j])
#                 test_type = 'Kruskal-Wallis'
#                 pvals.append(p)
#             if statTest in ['t','tt','ttest']:
#                 _,p = stats.ttest_ind(boxData[i],boxData[j])
#                 test_type = 'ttest-ind'
#                 pvals.append(p)
#             # MORE STAT TESTS?
#             if printout:
#                 print('%i vs. %i: %1.3f ' % (i+1,j+1,p) + ' by ' + test_type)
#     print('')

#     return pvals

# def getSwingingLegs(gait_df): # consider moving to graveyard

#     num_frames = len(gait_df.frametimes.values)
#     up_legs = np.empty(num_frames, dtype = None)
#     have_uplegs = False

#     '''
#     The columns 'swinging_lateral' and 'swinging_rear' are deprecated 
#     after making code generally applicable to all organisms (not just tardigrades)

#     The gait_styles sheet should just have a column labeled 'swinging_leg'
#     '''

#     if 'swinging_leg' in gait_df.columns:
#         up_legs = gait_df.swinging_leg.values
#         up_legs = replaceNanNone(up_legs)
#         have_uplegs = True

#     if 'swinging_lateral' in gait_df.columns:
#         lateral_uplegs = gait_df.swinging_lateral.values
#         lateral_uplegs = replaceNanNone(lateral_uplegs)
#         if have_uplegs:
#             for i, swings in enumerate(lateral_uplegs):
#                 if swings != 'no data' and swings != '':
#                     if up_legs[i] == '':
#                         up_legs[i] = swings
#                     else:
#                         up_legs[i] = up_legs[i] + '_' + swings
#         else:
#             up_legs = lateral_uplegs
#             have_uplegs = True

#     if 'swinging_rear' in gait_df.columns:
#         rear_uplegs = gait_df.swinging_rear.values
#         rear_uplegs = replaceNanNone(rear_uplegs)
#         if have_uplegs:
#             for i, swings in enumerate(rear_uplegs):
#                 if swings != 'no data' and swings != '':
#                     if up_legs[i] == '':
#                         up_legs[i] = swings
#                     else:
#                         up_legs[i] = up_legs[i] + '_' + swings
#         else:
#             up_legs = rear_uplegs
#     return up_legs

# def boxScatterParams():
#     alpha = 0.5 # scatter alpha
#     scatter_color = 'slategray' # scatter color
#     scatter_size = 20 # scatter size
#     jitter = 0.02
#     return alpha, scatter_color, scatter_size, jitter