#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 17 10:30:53 2022

@author: iwoods

usage: python initializeClip.py movie_file.mov 
    ... if no movie file provided it will ask you which .mov to choose
    
This program will:
    make an excel file with same name as the video clip, with .xlsx extension

It tries to extract info from the filename
    ... and adds the info to the 'identity' sheet
    ... and reports the info
    ... asks if looks good, invites user to go in and fix/add more

"""
import sys
import gaitFunctions
import pandas as pd
import numpy as np
import re

def main(movie_file, printme = True):
    
    # is there already an excel file for this clip?
    excel_file_exists, excel_filename = gaitFunctions.checkForExcel(movie_file)

    needFrames = False
        
    # if there is a file, extract the info from the identity sheet
    if excel_file_exists:
        print('... found an excel file for this clip!')
        df = gaitFunctions.readExcel(excel_filename, sheet_name='identity', index_col=None)
        info = dict(zip(df['Parameter'].values, df['Value'].values))
        
        if '#frames' not in info.keys():
            needFrames = True
        if 'species' not in info.keys():
            info = extract_info(movie_file)
            needFrames = True

    # if there is no file ... guess info from the filestem, and make a file!
    else:      
        
        print('... no file yet - guessing info from file stem')
        info = extract_info(movie_file)

        print('... making an excel file: ' + excel_filename)
        df = pd.DataFrame([info])
        with gaitFunctions.excelWriter(excel_filename) as writer:
            df.to_excel(writer, index=False, sheet_name='identity')
        needFrames = True
    
    if needFrames:
        
        info = get_movie_info(movie_file, info)        
        make_identity_sheet(excel_filename, info)  
    
    if printme:
        # print the info we have, and invite user to modify the file
        print_order = gaitFunctions.identityPrintOrder()
        
        print('\nHere is info we have:')
        printed = []
        for thing in print_order:
            if thing in info.keys():
                print(' ' + thing + ': ' + str(info[thing]))
            else:
                print(' ' + thing + ': unknown')
            printed.append(thing)
            
        # what if there are things in the excel file that are not in print_order?
        for k in info.keys():
            if k not in printed:
                print(' ' + k  + ': ' + str(info[k]))
        print('\n If any of that needs to be changed, feel free to edit ' + excel_filename + '\n')

    return info

def get_movie_info(movie_file, info):
    # get info for movie file
    vid_width, vid_height, vid_fps, vid_frames, vid_length = gaitFunctions.getVideoData(movie_file, False)
    info['width'] = vid_width
    info['height'] = vid_height
    info['fps'] = vid_fps
    info['duration'] = vid_length
    
    # get and save frame times for movie if not already there
    frame_times = gaitFunctions.getFrameTimes(movie_file)
    info['#frames'] = len(frame_times)
    return info

def make_identity_sheet(excel_filename, info):
    print_order = gaitFunctions.identityPrintOrder()
    vals = [info[x] for x in print_order if x in print_order]
    d = {'Parameter':print_order,'Value':vals}
    df = pd.DataFrame(d)
    with gaitFunctions.excelWriter(excel_filename, if_sheet_exists='replace', engine='openpyxl', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='identity')

def guessTreatment(s):
    
    s = s.lower()
    
    drugs = ['control', 'caffeine', 'alcohol', 'nicotine', 'disulfiram', 
             'lead', 'simvastatin','fipronil','picrotoxin', 'pravastatin',
            'drug', 'rotenone']
    conditions = ['control', 'wildtype', 'embryo', 'juvenile', ' adult']
    species = ['exemplaris', 'ramazzottius','milnesium','macrobiotus',
               'minibiotus','xerobiotus','paramacrobiotus','echiniscus',
               'convergens']
    styles = ['slowwalking','mediumwalking','fastwalking',
              'slowrunning','mediumrunning','fastrunning']
    
    treatment = 'unknown'
    
    for drug in drugs:
        if drug in s:
            if '_' in s: # parse to get dose of drug
                stuff = s.split('_')
                for thing in stuff:
                    if drug in thing:
                        if len(thing) > len(drug):
                            treatment = thing
                        else:
                            treatment = drug
            else:
                treatment = drug
            
    for condition in conditions:
        if condition in s:
            treatment = condition
                       
    for sp in species:
        if sp in s:
            treatment = sp
            
    if 'walking' in s or 'running' in s:
        for style in styles:
            if style in s:
                treatment = style
            
    if 'day' in s:
        daypos = s.find('day')
        daynumber = s[daypos+3:daypos+4]
        if len(re.findall('[0-9]', daynumber)) > 0:
            treatment = 'day' + daynumber
            
    return treatment

def guessIdentity(s):
    
    s = s.lower()
    initials = 'unknown'
    
    if '_' in s:
        things = s.split('_')
        for thing in things:
            if len(thing) == 2 and len(re.findall('[a-z]{2}', thing)) > 0:
                return thing
            
        # sometimes initials are 3 characters long!
        for thing in things:
            if len(thing) == 3 and len(re.findall('[a-z]{3}', thing)) > 0:
                return thing
        
    return initials

def getSpeciesLegs():

    twolegs = ['human','biped']
    fourlegs = gaitFunctions.getTetrapods()
    sixlegs = gaitFunctions.getInsects()
    tardigrades = gaitFunctions.getTardigrades() 
    eightlegs = tardigrades + ['spider','octopus','octopod']

    legspecies = [twolegs, fourlegs, sixlegs, eightlegs]
    legnums = [2,4,6,8]

    critters = []
    num_legs = []

    for i, specieslist in enumerate(legspecies):
        critters.extend(specieslist)
        num_legs.extend( [legnums[i]] * len(specieslist) )

    return dict(zip(critters,num_legs))

def guessSpecies(s):
    
    s = s.lower()
    individual_number = 'unknown'

    species_legs = getSpeciesLegs()

    # if we cannot identify the species, do unknown as the default, with 8 legs
    species = 'unknown'
    legs = 8
    
    # extract criter from filename
    for critter in species_legs.keys():
        if critter in s:
            species = critter
            
            # get the individual number
            if '#' in s:
                s=s.replace('#','')
            
            havecritternumber = False
            for i in np.arange(3,0,-1):
                if havecritternumber == False:
                    numsearch = critter + '[0-9]' * i
                    # print(numsearch) # testing
                    numfound = re.findall(numsearch,s)
                    if len(numfound) > 0:
                        individual_number = numfound[0].replace(critter,'')
                        havecritternumber = True
                      
            # get the number of legs
            legs = species_legs[critter]
            
    return species, legs, individual_number
    
def guessTimeRange(s):
    
    if '-' in s:
        for i in np.arange(5,0,-1):
            numsearch = '[0-9]' * i + '-' + '[0-9]' * i
            foundnum = re.findall(numsearch, s)
            if len(foundnum) > 0:
                return foundnum[0]
    else:
        return 'unknown'
    
def guessDate(s):
    mon = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
    fullmonths = ['january','february','march','april','may','june','july','august','september','october','december']
    allmonths = fullmonths + mon 

    s = s.lower()
    
    month = 'unknown'
    for m in allmonths:
        date = 'unknown'
        if m in s:
            month = m
            for i in [2,1]:
                datesearch = '[0-9]' * i + m
                founddate = re.findall(datesearch, s)
                if len(founddate) > 0:
                    date = founddate[0].replace(m,'')
                    return month, date
                else:
                    datesearch = m + '[0-9]' * i
                    founddate = re.findall(datesearch, s)
                    if len(founddate) > 0:
                        date = founddate[0].replace(m,'')
                        return month, date
    return month, date
    
def parseDashedName(file_stem):
    '''
    Get identity info from a file name like 20260607-s08-t09_036-060
        date = 20260607, sample = s08, individual = t09, time range = 036-060
    The clip times after '_' are NOT part of the individual ID.
    '''
    months = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
    if '_' in file_stem:
        name_part, time_part = file_stem.split('_', 1)
    else:
        name_part, time_part = file_stem, ''

    month, date, individual_number, sample_number = 'unknown', 'unknown', 'unknown', ''
    for thing in name_part.split('-'):
        if re.fullmatch(r'[0-9]{8}', thing):  # year month day
            if 1 <= int(thing[4:6]) <= 12:
                month = months[int(thing[4:6])]
                date = int(thing[6:])
        elif re.fullmatch(r't[0-9]+', thing):  # tardigrade / individual
            individual_number = thing
        elif re.fullmatch(r's[0-9]+', thing):  # sample
            sample_number = thing

    time_part = time_part.split('_')[-1]   # 20270105-s01-t01_4x_000-010: the objective comes first (objectives.py)
    time_range = time_part if re.fullmatch(r'[0-9]+(\.[0-9]+)?-[0-9]+(\.[0-9]+)?', time_part) else ''

    info = {}
    info['month'] = month
    info['date'] = date
    info['treatment'] = '' # can change later to species name
    info['initials'] = ''
    info['individualID'] = individual_number
    info['time_range'] = time_range
    info['file_stem'] = file_stem
    info['species'] = 'tardigrade' # leave as is
    info['num_legs'] = 8
    info['sample_number'] = sample_number
    return info

def extract_info(movie_file):
    file_stem = movie_file.split('.')[0]
    info = {}

    # if more than one '-' in file stem, assume it is in the format
    #   20260510-s01-t05            (date-sample-tardigrade)
    #   20260510-s01-t05-v01        (... -video)
    #   20260510-s01-t05_036-060    (... _clip start-end, in seconds, from splitMovie)
    dashes = file_stem.count('-')
    if dashes > 1:
        info = parseDashedName(file_stem)

    else:
    
        treatment = guessTreatment(file_stem)
        initials = guessIdentity(file_stem)
        species, legs, individual_number = guessSpecies(file_stem)
        timerange = guessTimeRange(file_stem)
        month, date = guessDate(file_stem)
        
        info['month'] = month
        info['date'] = date
        info['treatment'] = treatment
        info['initials'] = initials
        info['individualID'] = individual_number
        info['time_range'] = timerange
        info['file_stem'] = file_stem
        info['species'] = species
        info['num_legs'] = legs
        info['sample_number'] = ''
    
    return info
    
    
    
if __name__== "__main__":

    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])
     
    print(movie_file)    
    
    if '.mov' in movie_file or '.mp4' in movie_file:
        main(movie_file)
    else:
        sys.exit('No movie file found')
        
        
        