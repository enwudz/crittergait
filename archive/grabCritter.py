# -*- coding: utf-8 -*-
"""
Created on Sat Nov  9 21:38:08 2024

@author: iwoods

Given an image of an animal, asks user to draw line from tail to head
rotates image and crops it ... crop options:
    manually specify size
    crop according to 'species standards'
    crop according to image resolution
 
saves cropped in cropped_images (filename has length of animal in µm)
    if multiple 'takes' from an image, old image is overwritten ... do not love

Wishlist:
    open background image and rotate/crop as above
    find contours
    grab critter only ==> background transparent

"""

import sys
import glob
import gaitFunctions
import os
import cv2
import math
import measureImage
import numpy as np

def main(image_file, savecropped=True, crop_option='image'):

    # crop_option is image (based on image resolution), species (based on species), or manual
    
    ### pixThreshold and savetransparent are only if we want to get rid of background . . . 
    # pixThreshold=12
    # savetransparent=False
    
    #### see if the cropped 'niceframe' png already exists ... if so, rename it?
    cropped_folder = 'cropped_images'
    checkFolder(cropped_folder)
    # movie_stem = os.path.split(image_file)[1].split('niceframe')[0][:-8] # klugey!
    movie_stem = image_file.split('.')[0]
    cropped_image = movie_stem + '_cropped'
    movie_extension = image_file.split('.')[1]
    cropped_images = [x for x in os.listdir(cropped_folder) if cropped_image in x]
    if len(cropped_images) > 0:
        from datetime import datetime
        cropped_image = cropped_images[0]
        oldfile = os.path.join(cropped_folder, cropped_image)
        print('\nAlready have a cropped image ... will save a timestamped version and do another\n')
        c_time = os.path.getctime(oldfile)
        dt_c = datetime.fromtimestamp(c_time)
        timestamp = dt_c.strftime('_%Y%m%d--%H-%M-%S.')
        newfilename = movie_stem + timestamp + movie_extension
        newfile = os.path.join(cropped_folder, newfilename)
        os.rename(oldfile, newfile)

    #### Crop the niceframe image based on a drawn line
    # open image and draw a line from tail to head
    im = cv2.imread(image_file)
    print('\nDraw a line from tail to head\n')
    distance, (tail, head) = measureImage.main(image_file, False)
    midpoint = halfwaypoint(tail,head)   
    
    # from this line, extract the angle of rotation from anterior UP
    bearing = bearingOfLine(tail, head)
    rotation_angle = gaitFunctions.changeInBearing(0, bearing)
    
    #### ROTATE IMAGE
    # rotate the image around the center of the line
    rotated, newcenter = rotateAroundPoint(im, midpoint, rotation_angle)
    # gaitFunctions.displayFrame(rotated)

    #### CROP OPTIONS
    
    ## CROP IMAGE BASED ON MAX SIZE FOR SPECIES
    # crop the image from the center of the line to crop offsets
    # look for species-specific crop size, based on max length and width
    if crop_option in ['species']:
        species, length, width, scale = getSpecies(image_file)
        # this is based hard-coded typical lengths for species ... but scaled to image size
        # print(species, length, width, scale) # testing

    ## CROP IMAGE BASED ON IMAGE RESOLUTION
    elif crop_option in ['image','resolution']:
        # get # of pixels in longer side
        longer_side = np.max(np.shape(im))
        length = int(0.65 * longer_side/2) # based on a big Milnesium
        width = int(3/7 * length) # original

    ## OR SPECIFY CROP SIZE MANUALLY
    else:
        length = 798  # length 650 for jove paper fig2; 798 in 'nice image' crops
        width = int(684/1596 * length)
        print('cropping to', length*2, width*2)

    height_multiplier = 1 # can engineer in some buffer
    width_multiplier = 1 # can engineer in some buffer
    crop_height_offset = int(height_multiplier * length) # if cropping by species length
    # crop_height_offset = int(distance/2 * height_multiplier) # if cropping by drawn line
    crop_width_offset = int(width_multiplier * width)
    cropped = cropAroundPoint(rotated, newcenter, crop_height_offset, crop_width_offset)
    gaitFunctions.displayFrame(cropped) # testing
    
    #### SAVE CROPPED IMAGE
    if savecropped:
        if '/' in image_file:
            cropped_filename = image_file.split('/')[1].split('.')[0] + '_cropped.png'
        else:
            cropped_filename = image_file.split('.')[0] + '_cropped.png'
        print('saving ' + cropped_filename)
        cv2.imwrite(os.path.join(cropped_folder, cropped_filename), cropped)
        
    # #### Getting the critter off the background . . .     
    # ''' option to grab the critter only, on a transparent background
    # ... this means that we need the background image ''' 

    # ## check for background image
    # # get time from filename
    # niceframe_time = int(np.round(int(image_file.split('_niceframe')[0].split('_')[-1])/1000))
    # if len(glob.glob('background_images')) > 0:
    #     try:
    #         files = os.listdir('background_images')
    #         background_images = [x for x in files if movie_stem in x]
    #         for bimg in background_images:
    #             time_ranges = bimg.split('-')
    #             start_time = int(time_ranges[0].split('_')[-1])
    #             end_time = int(time_ranges[1].split('_')[0])
    #             # print(start_time, niceframe_time, end_time) # testing
    #             if start_time <= niceframe_time and end_time >= niceframe_time:
    #                 print('Background image is ' + bimg)
    #                 back_img_file = bimg
            
    #     except:
    #         nobackground(movie_stem)
    # else:
    #     nobackground(movie_stem)
        
    # ## rotate and crop background image with parameters from above
    # background_image = cv2.imread(os.path.join('background_images',back_img_file))
    # rotated_background, newcenter = rotateAroundPoint(background_image, midpoint, rotation_angle)
    # cropped_background = cropAroundPoint(rotated_background, newcenter, crop_height_offset, crop_width_offset)
    # # gaitFunctions.displayFrame(cropped_background) # testing
    
    # ## find difference image between tardi and background
    # gray_im = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    # gray_bg = cv2.cvtColor(cropped_background, cv2.COLOR_BGR2GRAY)
    # diff = cv2.absdiff(gray_bg, gray_im)
    # # gaitFunctions.displayFrame(diff) # testing
    
    # # convert difference to binary image
    # _,diffbw = cv2.threshold(diff, pixThreshold, 255, cv2.THRESH_BINARY)
    # # gaitFunctions.displayFrame(diffbw) # testing
    
    # # blur the binary image ... this can get rid of 'holes' within contours
    # kernelSize = (21,21) # higher kernel = more blurry, slower (was 21,21 in autoTracker)
    # blurred_diff = cv2.medianBlur(diffbw, kernelSize[0])
    # # threshold again to omit pixels of intensity < 255 (from the blur)
    # _,final_diff = cv2.threshold(blurred_diff, 120, 255,cv2.THRESH_BINARY)
    # gaitFunctions.displayFrame(final_diff) # testing
    
    # # find contours on the thresholded binary image
    # contours, hierarchy = cv2.findContours(final_diff, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # # if more than one contour, make a decision about which contour is the target object
    # # decision can be based on area of target
    # if len(contours) > 1:
    #     target_ind = getTargetObject(contours, distance)
    #     target_contours = contours[target_ind]
    # else:
    #     target_contours = contours
    
    # # Create a mask image filled with zeros
    # mask = np.zeros(final_diff.shape, dtype=np.uint8)
    
    # # Draw the contours on the mask image
    # # target_contours = biggifyContour(target_contours,1.1)
    # cv2.drawContours(mask, target_contours, -1, (255, 255, 255), cv2.FILLED)
    
    # colored_mask = cv2.bitwise_and(cropped, cropped, mask=mask)    
    # gaitFunctions.displayFrame(colored_mask) # testing
    
    # # save grabbed tardi!
    # if savetransparent:
    #     transparent_folder = 'cropped_transparent'
    #     checkFolder(transparent_folder)
    #     cropped_filename = movie_stem + '_' + str(int(distance/scale*1000)) + '_transparent.png'
    #     print('saving ' + cropped_filename)
    #     cv2.imwrite(os.path.join(transparent_folder, cropped_filename), colored_mask)

def biggifyContour(contour,factor):
    # print(contour) # it is a list of coordinates ... not sure how to increase size in all dimensions
    return contour

def getTargetObject(contours, tardipixellength):
    estimated_area = 2 * tardipixellength ** 2 * np.pi
    
    # find the contour with the closest area
    areas = np.array([cv2.contourArea(cnt) for cnt in contours])
    closest_in_area = np.argmin(np.abs(areas - estimated_area))
    
    # best_guess = contours[closest_in_area]
    return closest_in_area

def checkFolder(foldername):
    if os.path.isdir(foldername):
        print('Found ' + foldername)
    else:
        os.mkdir(foldername)

def getScale():
    if len(glob.glob('*scale.txt')) > 0:
        scaleFile = glob.glob('*scale.txt')[0]
        with open(scaleFile,'r') as f:
            stuff = f.readlines()
            for thing in stuff:
                if '=' in thing:
                    scale = float(thing.split('=')[1])
                else:
                    scale = float(thing)
    else:
        print('no scale found, setting scale to 1')
        scale = 1
    return scale

def getSpecies(filename):
    scale = getScale()
    lengths,widths = getMeasurements()
    species = lengths.keys()
    thisspecies = ''
    for spec in species:
        if spec.lower() in filename.lower():
            thisspecies = spec
            return spec, lengths[spec]*scale/1000, widths[spec]*scale/1000, scale
    if len(thisspecies) == 0:
        # assume exemplaris
        spec = 'exemplaris'
        return spec, lengths[spec]*scale/1000, widths[spec]*scale/1000, scale

def getMeasurements():
    # hard coded here from https://docs.google.com/spreadsheets/d/1-QG0SuwL57GakHWnazbbndqLlZzBGiJ6hnOT4bY1zMM/edit?usp=sharing
    tardi_species = ['Minibiotus',
        'Echiniscus',
        'Macrobiotus',
        'convergens',
        'Mesobiotus',
        'Ramazzottius',
        'Xerobiotus',
        'Paramacrobiotus',
        'Unk',
        'Milnesium',
        'exemplaris']
    max_lengths = [173, # minibiotus
        191, # echiniscus
        373, # macro
        326, # convergens
        259, # meso
        331, # rama
        349, # xero
        539, # para
        510, # unk
        598, # miln
        326] # exemplaris
    max_widths = [47, # mini
        99, # echi
        114, # macro
        78, # convergens
        69, # meso
        114, # rama
        107, # xero
        141, # para
        128, # unk
        152, # miln
        109] # exem
    lengths = dict(zip(tardi_species, max_lengths))
    widths = dict(zip(tardi_species, max_widths))
    return lengths, widths
    
def cropAroundPoint(im, point, height_offset, width_offset):
    x,y = point
    
    # crop around point
    ybot = y - height_offset
    ytop = y + height_offset
    xbot = x - width_offset
    xtop = x + width_offset
    
    cropped = im[ybot:ytop, xbot:xtop]  
    return cropped

def rotateAroundPoint(im, point, rotate_angle):
    
    x,y = point
    
    # get center of image
    (h, w) = im.shape[:2]
    (cX, cY) = (w // 2, h // 2)
    
    # get offset of point (centroid) from center of image
    x_centroid_offset = x - cX
    y_centroid_offset = y - cY
    
    # pad image to twice max dimension
    padded = padImage(im, 100)
    # gaitFunctions.displayFrame(padded)
    
    # find new centroid after padding
    (padded_h, padded_w) = padded.shape[:2]
    (padded_cX, padded_cY) = (padded_w // 2, padded_h // 2)
    new_x = int(padded_cX + x_centroid_offset)
    new_y = int(padded_cY + y_centroid_offset)
    
    M = cv2.getRotationMatrix2D((new_x, new_y), rotate_angle, 1.0)
    rotated = cv2.warpAffine(padded, M, (padded_w, padded_h))
    
    return rotated, (new_x, new_y)
    

def padImage(image, pad_percentage):
    old_image_height, old_image_width, channels = image.shape
    multiplier = 1 + pad_percentage / 100
       
    new_image_height = int(multiplier * old_image_height)
    new_image_width = int(multiplier * old_image_width)
    
    # print('padding image. Was ' + str(old_image_width) + 'x' + str(old_image_height))
    # print('Now: ' +  str(new_image_width) + 'x' + str(new_image_height))
    
    # compute center offset
    x_center = (new_image_width - old_image_width) // 2
    y_center = (new_image_height - old_image_height) // 2
    
    # make blank image black or white
    #color = (0,0,0) # black
    color = (255,255,255) # white
    padded = np.full((new_image_height,new_image_width, channels), color, dtype=np.uint8)
    
    padded[y_center:y_center+old_image_height, x_center:x_center+old_image_width] = image
    
    return padded

def bearingOfLine(p1, p2):
    """
    Calculates the angle of a line between two points.
    
    Args:
      p1 (tuple): The coordinates of the first point (x1, y1).
      p2 (tuple): The coordinates of the second point (x2, y2).
    
    Returns:
      float: The angle of the line in degrees.
    """
    
    x_diff = p2[0] - p1[0]
    y_diff = p2[1] - p1[1]
    degrees =  math.degrees(math.atan2(y_diff, x_diff))
    
    if degrees < 0:
        bearing = 360+degrees+90
    else:
        bearing = degrees+90
    if bearing > 360:
        bearing = bearing-360

    return bearing

def halfwaypoint(point1,point2):
    midx = (point1[0] + point2[0])/2
    midy = (point1[1] + point2[1])/2
    return (midx, midy)

def nobackground(movie_stem):
    print('\nCould not find background image for ' + movie_stem)
    print('Track the movie first, if you want to grab the critter only')
    sys.exit()

if __name__== "__main__":
    
    if len(sys.argv) > 1:
        image_file = sys.argv[1]
    else:
        flist = sorted(glob.glob('*png'))
        image_file = gaitFunctions.selectOneFromList(flist)

    main(image_file)
