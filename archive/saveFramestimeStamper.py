#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 16:10:19 2024

@author: iwoods

WANTS: 

"""

import sys
import gaitFunctions
import glob
import pandas as pd
import os

def main(movie_file):
    
    movie_stem, movie_type = movie_file.split('.')
    
    # Check for a movie.xlsx
    excel_file, fps = check_excel(movie_file)

    # check to see if time-stamped movie already exists
    time_stamped_movie = movie_stem + '_timestamps.' + movie_type
    print('\nLooking for ' + time_stamped_movie)
    if len(glob.glob(time_stamped_movie)) > 0:
        print('\nWe have a time-stamp version of this movie.')
        print('... Use it to find the boundaries of clips, and ')
        print('... enter these boundaries into ' + excel_file + '\n')

    # no time-stamped movie yet ...  make one!    
    else:
        
        # do we already have saved frames from this movie?
        frame_folder = movie_file.split('.')[0] + '_frames'
        
        # check to see if folder exists
        if len(glob.glob(frame_folder)) > 0:
            print(' ... found a folder of frames for ' + movie_file)
            if len(glob.glob(os.path.join(frame_folder,'*.png'))) > 0:
                print(' ... already have frames for ' + movie_file)
                
                # make the timelapse movie
                movieFromImages(movie_file, fps)
                
        else: 
            # make a version of the movie with time stamps
            print("\nWe need to make a time-stamped version of the movie!")
            print("This will take a bit . . . \n")
            gaitFunctions.saveFrames(frame_folder, movie_file,
                                     framefiles_astimes=False)
            # make the movie
            movieFromImages(movie_file, fps)

            # remove the frames folder
            # remove_frames(frame_folder)
            
    # move the original video to the original_videos folder
    move_file(movie_file, 'original_videos')
    
    # remove the frames folder
    #remove_frames(frame_folder)

def move_file(filename, destination_folder):
    print('moving ' + filename + ' to ' + destination_folder)
    if len(glob.glob(destination_folder)) == 0:
        os.mkdir(destination_folder)
    try:
        os.rename(filename, os.path.join(destination_folder, filename))
    except:
        print('Could not move ' + filename)

def setup_movie(movie_file):
    
    import initializeClip
    
    print(' ... guessing identity info from filename')
    info = initializeClip.extract_info(movie_file)
    
    print(' ... getting info about the movie')
    vid_width, vid_height, vid_fps, vid_frames, vid_length = gaitFunctions.getVideoData(movie_file, False)
    
    info['width'] = vid_width
    info['height'] = vid_height
    info['fps'] = vid_fps
    info['duration'] = vid_length
    info['#frames'] = vid_frames
    info['nice image'] = 0

    excel_filename = make_identity_sheet(info)
    
    cliptimes = {}
    cliptimes['Clip Starts'] = 0
    cliptimes['Clip Ends'] = vid_length
    
    df2 = pd.DataFrame([cliptimes])
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl', mode='a') as writer:
        df2.to_excel(writer, index=False, sheet_name = 'clip times' )

def make_identity_sheet(info):
    excel_filename = info['file_stem'] + '.xlsx'
    print(' ... making an excel file: ' + excel_filename)
    print_order = gaitFunctions.identity_print_order()
    print_order.append('nice image')
    vals = [info[x] for x in print_order if x in print_order]
    d = {'Parameter':print_order,'Value':vals}
    df = pd.DataFrame(d)
    with gaitFunctions.excelWriter(excel_filename, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='identity')
    return excel_filename

def remove_frames(frame_folder):
    print('Removing frames in ' + frame_folder)
    frames = glob.glob(os.path.join(frame_folder, '*.png'))
    for frame in frames:
        os.remove(frame)
    os.rmdir(frame_folder)

def movieFromImages(movie_file, fps):

    cwd = os.getcwd()
    movie_stem, movie_type = movie_file.split('.')
    time_stamped_movie = movie_stem + '_timestamps.' + movie_type
    frame_folder = movie_stem + "_frames"
    os.chdir(frame_folder)
    
    print('\n ... Making a time-stamped movie\n')
    # needs ffmpeg installed
    
    cmd1 = "ffmpeg -f image2 -r "
    cmd2 = " -start_number 000001 -i "
    searchterm = movie_stem + '_%06d.png'
    cmd3 = " -pix_fmt yuv420p "
    
    cmd = cmd1 + str(fps) + cmd2 + searchterm + cmd3 + time_stamped_movie
    
    print(cmd + '\n')
    
    try:
        os.system(cmd)
    except:
        exit('ffmpeg failed - is it installed?') 
        
    os.chdir(cwd)
    move_file(os.path.join(frame_folder, time_stamped_movie), 'timestamped_videos')

def check_excel(movie_file):
    file_stem = movie_file.split('.')[0]
    excel_file = file_stem + '.xlsx'
    if len(glob.glob(excel_file)) > 0:
        print('I found ' + excel_file)
    else:
        print('Did not find ' + excel_file + ' ... making it now')
        setup_movie(movie_file)
    info = pd.read_excel(excel_file, sheet_name = 'identity')
    fps = info[info['Parameter']=='fps']['Value'].values[0]
    return excel_file, fps
    
if __name__== "__main__":

    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])
    
    if '.mov' in movie_file or '.mp4' in movie_file:
        print('You selected ' + movie_file)
        main(movie_file)
    else:
        exit('No movie file found')
