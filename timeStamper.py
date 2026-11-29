#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov  6 16:10:19 2024

@author: iwoods

given a movie file
    looks for an excel file, makes one if not present
    looks for a timestamped version of the movie ... makes it if not present
        the 'makes it' is accomplished with cv2 videowriter ... works on mac (and PC?)
    moves movie to 'original_videos' folder
    moves the timestamped movie to 'timestamped_videos' folder

WANTS: 

"""

import sys
import gaitFunctions
import glob
import pandas as pd
import os
import cv2

def main(movie_file):
    
    movie_stem, movie_type = movie_file.split('.')
    
    # Check for a movie.xlsx
    excel_file, fps = check_excel(movie_file)
    
    # check to see if time-stamped movie already exists
    time_stamped_movie = movie_stem + '_timestamps.' + movie_type
    print('\nLooking for ' + time_stamped_movie)
    if len(glob.glob(os.path.join('timestamped_videos', time_stamped_movie))) > 0:
        print('\nWe have a time-stamp version of this movie.')
        print('... Use it to find the boundaries of clips, and ')
        print('... enter these boundaries into ' + excel_file + '\n')

    # no time-stamped movie yet ...  make one!    
    else:
        
        # make a version of the movie with time stamps
        print("\nWe need to make a time-stamped version of the movie!")
        print("This will take a bit . . . \n")

        vid = cv2.VideoCapture(movie_file)
        fps = vid.get(5)
        frame_width = int(vid.get(3)) 
        frame_height = int(vid.get(4)) 
        size = (frame_width, frame_height) 

        time_x, time_y = [0.05, 0.1] # where should we put the time label?
        time_stamp_position = (int(time_x * frame_width), int(time_y * frame_height) )
        font = cv2.FONT_HERSHEY_DUPLEX
        text_size = 2
    
        result = cv2.VideoWriter(time_stamped_movie,  
                            cv2.VideoWriter_fourcc(*'avc1'), 
                            fps, size) 
        
        # go through movie file frame by frame
        frame_number = 0
        while (vid.isOpened()):
            
            ret, frame = vid.read()
            if ret: # found a frame
            
                frame_number += 1
                frameTime = round(float(frame_number)/fps,4)

                # Add timestamp
                tsframe = cv2.putText(frame, str(frameTime).ljust(5,'0'),
                                    time_stamp_position, # position
                                    font, text_size,
                                    [200,207,21], # color 0 0 0 for black
                                    4, cv2.LINE_8)
                
                # Save with opencv
                result.write(tsframe)

            else: # no frame here
                break
                vid.release()
                result.release()

    # move the original video to the original_videos folder
    gaitFunctions.moveFile(movie_file, 'original_videos')

    # move the excel file to the original_videos folder
    gaitFunctions.moveFile(excel_file, 'original_videos')

    # move the timestamped video to timestamped_videos folder
    gaitFunctions.moveFile(time_stamped_movie, 'timestamped_videos')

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
    info['collector'] = ''

    excel_filename = make_identity_sheet(info)
    
    cliptimes = {}
    cliptimes['Clip Starts'] = 0
    cliptimes['Clip Ends'] = vid_length
    
    df2 = pd.DataFrame([cliptimes])
    with pd.ExcelWriter(excel_filename, engine='openpyxl', mode='a') as writer:
        df2.to_excel(writer, index=False, sheet_name = 'clip times' )

def make_identity_sheet(info):
    excel_filename = info['file_stem'] + '.xlsx'
    print(' ... making an excel file: ' + excel_filename)
    print_order = gaitFunctions.identityPrintOrder()
    print_order.insert(1,'collector')
    print_order.append('nice image')
    vals = [info[x] for x in print_order if x in print_order]
    d = {'Parameter':print_order,'Value':vals}
    df = pd.DataFrame(d)
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='identity')
    return excel_filename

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
