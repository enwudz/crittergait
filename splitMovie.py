#!/usr/bin/python
'''
Created on Fri Nov  8 16:10:19 2024

@author: iwoods

will look for clip starts and ends
    in an excel file (output of timeStamper.py) 
    in the clip times sheet
    
and will save clips based on the start and end times
will also run initalizeClip for each clip
    (if nice frame, add that to excel for clip)

assumes folders of
    original_videos
    video_archive

WANTS:

''' 
import sys
import gaitFunctions
import pandas as pd
import shutil
import glob
import os
import cv2
import initializeClip

def main(excel_file, checkClips=False):

    min_clip_duration = 2.5 # in seconds
    
    excel_path = os.path.join('original_videos',excel_file)
    print('\nLooking at ' + excel_file.split('.')[0] + '\n')
    clip_times = pd.read_excel(excel_path, sheet_name='clip times')
    clip_starts, clip_ends, proceed = get_clips(clip_times, checkClips)

    # need to think about what to do if there is only one clip ... for now, skipping the movie
    if len(clip_starts) == 1:
        print('    \nOnly one clip in ' + excel_file)
        proceed = False

    # remove clips that are too short
    clip_starts, clip_ends = removeShortClips(clip_starts, clip_ends, min_clip_duration)

    if proceed:
        save_clips(excel_file, clip_starts, clip_ends)
    else:
        print('    Skipping ' + excel_file + ' for now\n')

def removeShortClips(clip_starts, clip_ends, min_clip_duration):
    long_clip_starts = []
    long_clip_ends = []
    for i, clip_start in enumerate(clip_starts):
        clip_length = clip_ends[i] - clip_start
        if clip_length >= min_clip_duration:
            long_clip_starts.append(clip_start)
            long_clip_ends.append(clip_ends[i])
        else:
            print('Removed a clip that is ' + str(clip_length) + ' seconds')
                
    return long_clip_starts, long_clip_ends
        
def save_clips(excel_file, clip_starts, clip_ends):
    
    # get original movie
    movie_stem = excel_file.split('.')[0]
    movie_search = os.path.join('original_videos', movie_stem + '.m*')

    try:
        movie_file = glob.glob(movie_search)[0]
    except:
        exit('Could not find ' + movie_search)
    print('\nClipping up ' + movie_file)
    
    vid = cv2.VideoCapture(movie_file)
    fps = vid.get(5)
    frame_width = int(vid.get(3)) 
    frame_height = int(vid.get(4)) 
    size = (frame_width, frame_height) 
    
    # get 'nice frame' to save
    excel_path = os.path.join('original_videos',excel_file)
    info_df = pd.read_excel(excel_path, sheet_name = 'identity')
    info = dict(zip(info_df['Parameter'], info_df['Value']))    
    nice_frame = info['nice image']

    if nice_frame > 0:
        save_niceframe = True
    else:
        save_niceframe = False
    
    # initialize indices for finding and saving things
    frame_number = 0
    clip_index = 0
    
    clip_filenames = []
    
    ## stuff for timestamps
    # time_x, time_y = [0.05, 0.1] # where should we put the time label?
    # time_stamp_position = (int(time_x * frame_width), int(time_y * frame_height) )
    # font = cv2.FONT_HERSHEY_DUPLEX
    # text_size = 2
    
    need_result = True
    
    # go through movie file frame by frame
    while (vid.isOpened()):
        
        ret, frame = vid.read()
        if ret: # found a frame
        
            frame_number += 1
            frameTime = round(float(frame_number)/fps,4)
            
            ## Add timestamp
            # tsframe = cv2.putText(frame, str(frameTime).ljust(5,'0'),
            #                     time_stamp_position, # position
            #                     font, text_size,
            #                     [0,0,0], # color
            #                     4, cv2.LINE_8)     
            # result.write(tsframe) # this works
            
            if clip_index < len(clip_starts) and frameTime >= clip_starts[clip_index]:
                # we are in a new clip!
                clip_info=info

                # get movie clip filename
                clipstartstring = str(int(clip_starts[clip_index])).zfill(3)
                clipendstring = str(int(clip_ends[clip_index])).zfill(3)
                clipstring = clipstartstring + '-' + clipendstring
                clip_filestem = movie_stem + '_' + clipstring
                clip_filename = clip_filestem + '.mp4'
                clip_filenames.append(clip_filename)
                
                if need_result:
                    # make new videowriter
                    print('Working on ' + clip_filename)
                    result = cv2.VideoWriter(clip_filename,  
                                         cv2.VideoWriter_fourcc(*'avc1'), 
                                         fps, size) 
                    
                    need_result = False
                
                if frameTime >= clip_ends[clip_index]:
                    
                    # finished with frames in this clip
                    result.release()
                    
                    # make an excel file for this clip 
                    clip_info['time_range'] = clipstring
                    clip_info['file_stem'] = clip_filestem
                    clip_excel = clip_filestem + '.xlsx'
                    print_order = gaitFunctions.identityPrintOrder()
                    vals = [info[x] for x in print_order if x in print_order]
                    d = {'Parameter':print_order,'Value':vals}
                    df = pd.DataFrame(d)
                    with pd.ExcelWriter(clip_excel) as writer:
                        df.to_excel(writer, index=False, sheet_name='identity')

                    # add frame times to pathtracking tab for this clip
                    clip_info = initializeClip.get_movie_info(clip_filename, clip_info)        
                    initializeClip.make_identity_sheet(clip_excel, clip_info)
                    
                    # move to next clip
                    clip_index += 1
                    need_result = True

                else:
                    # we are still working on this clip
                    
                    # add time stamp and write frame to movie
                    # tsframe = cv2.putText(frame, str(frameTime).ljust(5,'0'),
                    #                     time_stamp_position, # position
                    #                     font, text_size,
                    #                     [0,0,0], # color
                    #                     4, cv2.LINE_8)
                    
                    # Save with opencv
                    # result.write(tsframe)
                    result.write(frame)
            
                    # is this our nice frame to save?
                    if save_niceframe and frameTime >= nice_frame:
                        fname = movie_stem + '_' + str(int(frameTime*1000)).zfill(6) + '_niceframe.png'
                        fpath = os.path.join('original_videos',fname)
                        cv2.imwrite(fpath, frame)
                        save_niceframe = False
                    
        else: # no frame here
            break
    
    vid.release()
    result.release()

    # move excel_file and movie_file to the 'video_archive' directory
    destination_directory = 'video_archive'
    currentdir = currentdir = os.getcwd()
    if os.path.isdir(destination_directory):
        print('\n... found ' + destination_directory)
    else:
        print(' ... making ' + destination_directory)
        os.makedirs(os.path.join(currentdir, destination_directory), exist_ok=True)
    print(' ... moving files to ' + destination_directory + ' ... \n')
    shutil.move(os.path.join('original_videos',excel_file), destination_directory)
    shutil.move(movie_file, destination_directory)

    # move clips to tracking_in_progress
    in_progress = 'tracking_in_progress'
    if os.path.isdir(in_progress):
        print(' ... found ' + in_progress)
    else:
        os.makedirs(os.path.join(currentdir, in_progress), exist_ok=True)
    print(' ... moving clips to ' + in_progress + '\n')
    clips = glob.glob(movie_stem + '*')
    for c in sorted(clips):
        shutil.move(c, in_progress)
    
def cleanup():
    firsts = glob.glob('*first*png')
    lasts = glob.glob('*last*png')
    allpngs = firsts + lasts
    for png in allpngs:
        os.remove(png)

def get_clips(clip_times, check=True):
    
    # clip_times is a dataframe
    proceed = True
    clip_starts = clip_times['Clip Starts'].values
    clip_ends = clip_times['Clip Ends'].values
    
    print("Here are the clip boundaries:")
    for i, start in enumerate(clip_starts):
        print('  ' +str(start)+'-'+str(clip_ends[i]))
    
    if check:
        acceptable = input('\n ... is this (a)cceptable? Or do you still (n)eed to define clip boundaries? ')
    
        if acceptable in ['y','a']:
            proceed = True
        else:
            proceed = False
    
    return clip_starts, clip_ends, proceed

if __name__== "__main__":

    if len(sys.argv) > 1:
        excel_file = sys.argv[1]
    else:
        cwd = os.getcwd()
        os.chdir('original_videos')
        excel_file = gaitFunctions.selectFile(['xlsx','xls'])
        os.chdir(cwd)
    
    if '.xls' in excel_file:
        main(excel_file)
    else:
        exit('No excel file found')