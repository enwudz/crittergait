#!/usr/bin/python
'''
Created on Fri Nov  8 16:10:19 2024

@author: iwoods

will look for clip starts and ends
    in an excel file (output of addTimestamps.py) 
    in the clip times sheet
    
and will save clips based on the start and end times
will also run initalizeClip for each clip
    (if nice frame, add that to excel for clip)

assumes folders of
    timestamp_videos
    original_videos

WANTS:

''' 
import sys
import gaitFunctions
import pandas as pd
import glob
import os
import cv2
import initializeClip

def main(excel_file, checkClips=False):

    excel_path = os.path.join('original_videos',excel_file)
    clip_times = pd.read_excel(excel_path, sheet_name='clip times')
    clip_starts, clip_ends, proceed = get_clips(clip_times, checkClips)
    
    if proceed:
        save_clips(excel_file, clip_starts, clip_ends)
    else:
        exit('Update Clip boundaries in ' + excel_file)

def save_clips(excel_file, clip_starts, clip_ends):
    
    # get original movie
    movie_stem = excel_file.split('.')[0]
    movie_search = os.path.join('original_videos', movie_stem + '.m*')

    try:
        movie_file = glob.glob(movie_search)[0]
    except:
        exit('Could not find ' + movie_search)
    print('Clipping up ' + movie_file)
    vid = cv2.VideoCapture(movie_file)
    fps = vid.get(5)
    frame_width = int(vid.get(3)) 
    frame_height = int(vid.get(4)) 
    size = (frame_width, frame_height) 
    result = cv2.VideoWriter('test.mp4',  
                         cv2.VideoWriter_fourcc(*'avc1'), 
                         fps, size) 
    
    # get 'nice frame' to save
    excel_path = os.path.join('original_videos',excel_file)
    info = pd.read_excel(excel_path, sheet_name = 'identity')
    nice_frame = info[info['Parameter']=='nice image']['Value'].values[0]
    if nice_frame > 0:
        save_niceframe = True
    else:
        save_niceframe = False
    
    # initialize indices for finding and saving things
    frame_number = 0
    clip_index = 0
    ffmpeg_index = 1 # for ffmpeg
    
    clip_filenames = []
    
    # go through movie file frame by frame
    while (vid.isOpened()):
        
        ret, frame = vid.read()
        if ret: # found a frame
        
            frame_number += 1
            frameTime = round(float(frame_number)/fps,4)
            
            if clip_index < len(clip_starts) and frameTime >= clip_starts[clip_index]:
                
                # looking at a new clip
                # get movie clip filename
                clipstartstring = str(int(clip_starts[clip_index])).zfill(3)
                clipendstring = str(int(clip_ends[clip_index])).zfill(3)
                clip_filename = movie_stem + '_' + clipstartstring + '-' + clipendstring + '.mp4'
                clip_filenames.append(clip_filename)
                
                # result = cv2.VideoWriter(clip_filename,  
                #                      cv2.VideoWriter_fourcc(*'avc1'), 
                #                      fps, size) 
                
                if frameTime >= clip_ends[clip_index]:
                    # finished with frames
                    
                    # # get movie clip filename
                    # clipstartstring = str(int(clip_starts[clip_index])).zfill(3)
                    # clipendstring = str(int(clip_ends[clip_index])).zfill(3)
                    # clip_filename = movie_stem + '_' + clipstartstring + '-' + clipendstring + '.mp4'
                    
                    # run ffmpeg
                    print('Saving clip ' + clip_filename)
                    cmd1 = "ffmpeg -f image2 -r "
                    cmd2 = " -start_number 00001 -i "
                    searchterm = 'tmp%05d.png'
                    cmd3 = " -pix_fmt yuv420p -c h264 -crf 0 "
                    
                    cmd = cmd1 + str(fps) + cmd2 + searchterm + cmd3 + clip_filename   
                    print(cmd + '\n')
                    
                    try:
                        os.system(cmd)
                    except:
                        exit('ffmpeg failed - is it installed?') 
                    
                    # run initializeClip
                    # initializeClip.main(clip_filename)
                    
                    # delete saved frames
                    old_frames = glob.glob('tmp*png')
                    for frame in old_frames:
                        os.remove(frame)
                    
                    # move to next clip
                    clip_index += 1
                    
                    # reset ffmpeg_index to 1
                    ffmpeg_index = 1
                    
                    result.release()
                    
                else:
                    # save frame
                    # print(frameTime, ffmpeg_index, clip_starts[clip_index], clip_ends[clip_index]) # testing
                    file_name = 'tmp' + str(int(ffmpeg_index)).zfill(5) + '.png'
                    cv2.imwrite(file_name, frame)
                    
                    # try to save with opencv?
                    result.write(frame)
            
                    # increase movie_index
                    ffmpeg_index += 1
                    
                    if save_niceframe and frameTime >= nice_frame:
                        fname = movie_stem + '_' + str(int(frameTime*1000)).zfill(6) + '_niceframe.png'
                        fpath = os.path.join('original_videos',fname)
                        cv2.imwrite(fpath, frame)
                        save_niceframe = False
                    
        else: # no frame here
            break
    vid.release()
    result.release()
    
    # move excel_file to original videos
    
    
    # run initializeClip on the clips
    for clip in clip_filenames:
        initializeClip.main(clip)
        
    # cleanup images
    cleanup()
    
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
    
    print("\nHere are the clip boundaries:")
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
        print('You selected ' + excel_file)
        main(excel_file)
    else:
        exit('No excel file found')