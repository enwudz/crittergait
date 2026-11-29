import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import cv2
import gaitFunctions
import manualCritterMeasurement

def main():
    excels = sorted(glob.glob('*.xlsx'))
    gaitFunctions.printFiles(excels)
    selection = gaitFunctions.makeSelection()
    selected_files = gaitFunctions.getSelectedFiles(selection, excels)
    doMeasurements(selected_files)    

def doMeasurements(selected_files):

    for excel in selected_files:
    
        print()
        
        # read pathtracking data
        pathtracking = pd.read_excel(excel, sheet_name = 'pathtracking')
        lengths = pathtracking['lengths'].values
        widths = pathtracking['widths'].values
    
        # read path_stats data
        path_stats = pd.read_excel(excel, sheet_name = 'path_stats')
        path_parameters = list(path_stats['path parameter'].values)
        values = list(path_stats['value'].values)
        path_stats_dict = dict(zip(path_parameters, values))
    
        # has this one already been measured? (manual_length already in path_stats if so)
        if 'manual length (pixels)' in path_parameters and path_stats_dict['manual length (pixels)'] > 0:
            # already measured this one
            print('Already have manual measurements:', excel)
            continue
        
        # was this one manually tracked (lengths same in each frame if so)
        elif np.all(lengths == lengths[0]):
            print('Manually tracked: ', excel)
            print(' ... adding manual measurements to path_stats sheet')
    
            # add to path_stats tab
            path_stats_dict['manual length (pixels)'] = lengths[0]
            path_stats_dict['manual width (pixels)'] = widths[0]
            path_parameters = list(path_stats_dict.keys())
            values = [path_stats_dict[k] for k in path_parameters]
    
            # update path_stats tab in excel
            d = {'path parameter':path_parameters,'value':values}
            df = pd.DataFrame(d)
            with pd.ExcelWriter(excel, if_sheet_exists='replace', engine='openpyxl', mode='a') as writer:
                df.to_excel(writer, index=False, sheet_name='path_stats')
           
            continue
            
        else:
            print('Need to measure:', excel)
    
            # get the frame to measure
            target = np.median(lengths)
            tolerance = target * 0.01
            mask = np.isclose(lengths, target, atol=tolerance)
            midpoint = lengths.size // 2
            if len(mask) > 0:
                true_indices = np.where(mask==True)[0]
                try:
                    framenum = np.argmin(np.abs(true_indices-midpoint))
                except:
                    framenum = midpoint
            else:
                framenum = midpoint
            # print(framenum, lengths[framenum], target) # testing
    
            movie_file = glob.glob(excel.split('.')[0] + '.m*')[0]
    
            manual_length, manual_width = manualCritterMeasurement.main(movie_file, framenum)
    
            print(' ... adding manual measurements to path_stats sheet')
    
            # add to path_stats tab
            path_stats_dict['manual length (pixels)'] = manual_length
            path_stats_dict['manual width (pixels)'] = manual_width
            path_parameters = list(path_stats_dict.keys())
            values = [path_stats_dict[k] for k in path_parameters]
    
            # update path_stats tab in excel
            d = {'path parameter':path_parameters,'value':values}
            df = pd.DataFrame(d)
            with pd.ExcelWriter(excel, if_sheet_exists='replace', engine='openpyxl', mode='a') as writer:
                df.to_excel(writer, index=False, sheet_name='path_stats')

if __name__== "__main__":
    main()