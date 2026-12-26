#!/usr/bin/python
import manualCritterMeasurement
import pandas as pd
import numpy as np
from pathlib import Path
import gaitFunctions
import glob
import os
import cv2

def main(selection='getfolder'): # getfolder or all or single

    if selection == 'single': # just one image to measure
        image_file = gaitFunctions.selectFile(['png','jpg','jpeg'])
        img = cv2.imread(image_file)
        manualCritterMeasurement.measureLengthWidth(img,True)
        exit()

    # collect what we already have done, and figure out what we still need to do
    measurements = glob.glob('measured_images.xlsx')
    already_measured = []
    already_measured_paths = []
    
    # if excel file, import into pandas dataframe
    # get list of images from the excel file
    # filter images for those that do not yet have measurements
    if len(measurements) == 1:
        excel_file = measurements[0]
        print('found', excel_file)
        df = pd.read_excel(excel_file)

        # load values into vectors so we can use them later . . .
        image_files = df['Image'].values
        image_paths = df['Path'].values
        lengths = df['Length'].values
        widths = df['Width'].values
        imwidths = df['Image Width'].values
        imheights = df['Image Height'].values
        
        for i, image in enumerate(image_files):
            if lengths[i] > 0: # already measured
                already_measured.append(image)
                already_measured_paths.append(image_paths[i])
        
    # if no excel file, make an empty pandas dataframe
    else:
        print('no excel file yet ... will make one')
        image_files = np.array([])
        image_paths = np.array([])
        lengths = np.array([])
        widths = np.array([])
        imwidths = np.array([])
        imheights = np.array([])
        df = pd.DataFrame(columns = ['Image','Path','Length','Width','Image Width','Image Height'])

    # select a particular folder (and get all images in folder)
    if selection == 'getfolder': 
        selected_folder = selectFolder()
        imgpaths = getImagesInFolder(selected_folder)

    # get everything in current folder ... and the folders within that folder
    if selection == 'all':
        imgpaths = getAllImages()

    # compare image list with already_measured ... add unmeasured images to need_to_measure
    delimiter = os.sep
    imgnames = [x.split(delimiter)[1] for x in imgpaths]
    need_to_measure = [x for x in imgnames if x not in already_measured]
    need_to_measure_paths = [x for x in imgpaths if x not in already_measured_paths]

    # set lengths and widths of need_to_measure to 0
    new_lengths = np.zeros(len(need_to_measure))
    new_widths = np.zeros(len(need_to_measure))
    new_imwidths = np.zeros(len(need_to_measure))
    new_imheights = np.zeros(len(need_to_measure))

    for i,img_path in enumerate(need_to_measure_paths):
        print('measuring', img_path)
        img = cv2.imread(img_path)

        # get dimensions of images
        imheight, imwidth = img.shape[:2]
        new_imheights[i] = imheight
        new_imwidths[i] = imwidth

        # measure length and width
        l, w = manualCritterMeasurement.measureLengthWidth(img)
        if l > 15 and w > 15: # measure less than this to skip
            new_lengths[i] = l
            new_widths[i] = w

        # option to (q)uit ?
        keep_going = input('Keep going? (n) to stop:   ')
        if keep_going == 'n':
            break
    
    # append new stuff to old stuff . . . 
    image_files = np.append(image_files, need_to_measure)
    image_paths = np.append(image_paths, need_to_measure_paths)
    lengths = np.append(lengths, new_lengths) 
    widths = np.append(widths, new_widths)
    imwidths = np.append(imwidths, new_imwidths)
    imheights = np.append(imheights, new_imheights)
    
    # save dataframe to file
    df['Image'] = pd.Series(image_files)
    df['Path'] = pd.Series(image_paths)
    df['Length'] = pd.Series(lengths)
    df['Width'] = pd.Series(widths)
    df['Image Width'] = pd.Series(imwidths)
    df['Image Height'] = pd.Series(imheights)
    df.to_excel('measured_images.xlsx',index=False)

def getAllImages():
    images = []
    extensions = ['png','jpg','jpeg']

    # get any images in this folder
    for extension in extensions:
        images.extend(glob.glob('*' + extension))
    # print(len(images), 'images in this folder')

    # search for images in all folders within this folder
    dir_path = Path(".")
    folders = [f.name for f in dir_path.iterdir() if f.is_dir()]
    for folder in folders:
        images_here = []
        for extension in extensions:
            images_here.extend(glob.glob(os.path.join(folder, '*' + extension)))
        # print(len(images_here), 'images in', folder)
        images.extend(images_here)

    return sorted(images)

def selectFolder():
    dir_path = Path(".")
    folders = [f.name for f in dir_path.iterdir() if f.is_dir()]
    selected_folder = gaitFunctions.selectOneFromList(folders)
    return selected_folder

def getImagesInFolder(folder):
    images = []
    for extension in ['png','jpg','jpeg']:
        images.extend(glob.glob(os.path.join(folder,'*' + extension)))
    return sorted(images)

if __name__== "__main__":   
    main()

# images = sorted(glob.glob('*.png'))
#print(images)

# outfile = input('Enter name for output file:  ')
# outfile = outfile.split('.')[0]
# outfile += '.csv'
# print('saving data to ' + outfile)
# measurements = []

# for image in images[:3]:
#     D = measureImage.main(image, False)
#     measured_value = image + ',' + str(D)
#     print(measured_value)
#     measurements.append(measured_value)

# o = open(outfile,'w')
# for measurement in measurements:
#     o.write(measurement + '\n')

# o.close()
