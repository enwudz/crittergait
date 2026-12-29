#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The scale (pixels per mm) of a clip, from the microscope objective it was filmed with and the size of the picture.

Most animals are filmed at 10x. trackBatch asks ONCE per batch of new clips (ask): Enter = all 10x, or type the
animals that are not. The answers are saved in objectives.txt in the folder with the clips, one line per animal:

    20261216-s01-t02 = 4x

and analyzeTrack saves the scale and the objective in each clip's path_stats sheet.
An animal filmed at BOTH 4x and 10x: put the objective in the name of each movie, right after the animal:

    20270105-s01-t01_4x.mov   20270105-s01-t01_10x.mov   (clips: 20270105-s01-t01_4x_000-010.mp4)

These clips are never asked about: the name wins over objectives.txt. All of them count as the same animal.

To correct an answer: edit objectives.txt, then run analyzeTrack (step 5) again on those clips, and
analyzeSteps (step 8) if they have steps. objectives.txt wins over a scale saved before.

The scales are for the Olympus CK2 with the AmScope MU-1803 HS camera. Pictures of any other size
(other cameras) are not touched by this: they use scale.txt or a micrometer image, as before.
"""

import glob
import os

import gaitFunctions

FILE = 'objectives.txt'
USUAL = '10x'

# pixels per mm. 4x and 10x: micrometer images of 15 Jan 2025, measured again 29 Dec 2026.
# 20x: twice the 10x scale, not checked with a micrometer image from this camera
SCALES = {(2456, 1842): {'4x': 820., '10x': 2036., '20x': 4072.},
          (1228, 922): {'4x': 410., '10x': 1018., '20x': 2036.},
          (4912, 3684): {'4x': 1640., '10x': 4072., '20x': 8144.}}

def inName(movie_file):
    ''' the objective in the name of a clip: 20270105-s01-t01_4x_000-010.mp4 -> '4x'; None if it is not there '''
    found = [normal(part) for part in gaitFunctions.fileStem(os.path.basename(movie_file)).split('_')[1:]
             if part.lower() in ['4x', '10x', '20x']]
    return found[0] if found else None

def pictureSize(movie_file):
    ''' (width, height) of a video in pixels; (0, 0) if it cannot be read '''
    import cv2
    vid = cv2.VideoCapture(movie_file)
    size = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH)), int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid.release()
    return size

def load(folder='.'):
    ''' {animal: objective} saved in this folder '''
    path = os.path.join(folder, FILE)
    if not os.path.exists(path):
        return {}
    saved = {}
    with open(path) as f:
        for line in f:
            if '=' in line and not line.startswith('#'):
                animal, objective = [part.strip() for part in line.rsplit('=', 1)]
                saved[animal] = normal(objective)
                if saved[animal] is None:
                    raise ValueError(FILE + ': "' + objective + '" is not an objective (4x, 10x or 20x)')
    return saved

def save(answers, folder='.'):
    ''' add {animal: objective} to the ones saved in this folder '''
    saved = dict(load(folder), **answers)
    path = os.path.join(folder, FILE)
    with open(path, 'w') as f:
        f.write('# microscope objective of each animal (see objectives.py)\n')
        f.writelines(animal + ' = ' + saved[animal] + '\n' for animal in sorted(saved))

def normal(objective):
    ''' '4', '4x', '4X' -> '4x'; None if it is not one of our objectives '''
    objective = objective.strip().lower().rstrip('x') + 'x'
    return objective if objective in ['4x', '10x', '20x'] else None

def scaleOf(movie_file):
    ''' (pixels per mm, objective) if the objective is in the name of the clip or saved for this animal, and the picture size is known, else (None, None) '''
    objective = inName(movie_file) or load(os.path.dirname(movie_file) or '.').get(gaitFunctions.animalID(movie_file))
    if objective is None:
        return None, None
    scales = SCALES.get(pictureSize(movie_file))
    return (scales[objective], objective) if scales else (None, None)

def fromOtherClips(animal, size):
    ''' the objective of an animal that has other clips here with a scale already, or None '''
    for path in sorted(glob.glob(glob.escape(animal) + '_*.xlsx')):
        if inName(path):
            continue   # filmed at more than one: says nothing about clips without the objective in their name
        try:
            scale = float(gaitFunctions.loadPathStats(path).get('scale'))
        except (TypeError, ValueError):
            continue
        for objective, value in SCALES[size].items():
            if abs(scale - value) < .01 * value:
                return objective
    return None

def folderScale():
    ''' the number in the *scale.txt file here, or None '''
    for path in glob.glob('*scale.txt')[:1]:
        with open(path) as f:
            for line in f:
                try:
                    return float(line.split('=')[-1])
                except ValueError:
                    pass
    return None

def usual(size):
    ''' the objective that Enter stands for: 10x, unless the scale file in this folder is for another one '''
    scale = folderScale()
    if scale is None:
        return USUAL
    for objective, value in SCALES[size].items():
        if abs(scale - value) < .01 * value:
            return objective
    print('\nNOTE: the scale file here says ' + str(scale) + ' pixels per mm, which is not the scale of any objective ' +
          'at ' + str(size[0]) + ' x ' + str(size[1]) + '. It is not used for these clips.')
    return USUAL

def parse(entry, animals, default):
    '''
    the answer -> {animal: objective} for all animals, or None if it is not valid.
        ''                 all default          '4x'         all 4x
        '4x 2,5'           animals 2 and 5      '4x 2; 20x 7-9'
    '''
    answers = {animal: default for animal in animals}
    done = set()
    for part in [p.strip() for p in entry.split(';') if p.strip()]:
        words = part.split(None, 1)
        objective = normal(words[0]) if words[0].lower().endswith('x') else None
        if objective is None:
            return None
        chosen = numbers(words[1], len(animals)) if len(words) > 1 else range(len(animals))
        if chosen is None or done & set(chosen):
            return None
        done |= set(chosen)
        answers.update({animals[i]: objective for i in chosen})
    return answers

def numbers(entry, n):
    ''' '2,5' or '7-9' or '2, 7-9' or '2 5' -> [indices from 0], or None if not valid '''
    chosen = []
    try:
        for part in entry.replace('- ', '-').replace(' -', '-').replace(',', ' ').split():
            ends = [int(x) for x in part.split('-')]
            chosen.extend(range(ends[0], ends[-1] + 1))
            if len(ends) > 2 or ends[-1] < ends[0]:
                return None
    except ValueError:
        return None
    return [x - 1 for x in chosen] if chosen and min(chosen) >= 1 and max(chosen) <= n else None

def ask(files):
    '''
    Ask once for the objectives of the animals in these clips, except the animals that were answered
    before or that have other clips here with a scale.
    Returns the clips this cannot help with (picture size of another camera, or not readable).
    '''
    saved, groups, others = load(), {}, []
    for f in files:
        size = pictureSize(f)
        if size not in SCALES:
            others.append(f)
        elif not inName(f) and gaitFunctions.animalID(f) not in saved:
            groups.setdefault(gaitFunctions.animalID(f), []).append(size)
    known = {animal: fromOtherClips(animal, sizes[0]) for animal, sizes in groups.items()}
    known = {animal: objective for animal, objective in known.items() if objective}
    if known:
        save(known)
        print('\nSame objective as their other clips here: ' + ', '.join(a + ' (' + known[a] + ')' for a in sorted(known)))
    groups = {animal: sizes for animal, sizes in groups.items() if animal not in known}
    if not groups:
        return others
    animals = sorted(groups)
    default = usual(groups[animals[0]][0])
    print('\nNew animals here:')
    for i, animal in enumerate(animals):
        n = len(groups[animal])
        print('  ' + str(i + 1).rjust(3) + '  ' + animal + '  (' + str(n) + ' clip' + ('s' if n > 1 else '') + ')')
    example = '4x' if default != '4x' else '10x'
    while True:
        entry = input('Filmed at ' + default + '? Enter = yes, all of them. If not, type the others, like  ' +
                      example + ' 2,5  : ').strip()
        answers = parse(entry, animals, default)
        if answers is not None:
            break
        print('... not clear. Type the objective, then the numbers of the animals:  ' + example + ' 2,5   or   4x 2; 20x 7-9')
    save(answers)
    for objective in ['4x', '10x', '20x']:
        chosen = [a for a in animals if answers[a] == objective]
        if chosen:
            print('... ' + objective + ': ' + (', '.join(chosen) if objective != default else str(len(chosen)) + ' animal' + ('s' if len(chosen) > 1 else '')))
    print('... saved in ' + FILE + ' (edit it there if one is wrong)')
    return others
