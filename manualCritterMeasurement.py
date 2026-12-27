#!/usr/bin/python
"""
Measure the length and width of an animal by hand, on a close-up of one video frame.

usage:
    python manualCritterMeasurement.py clip.mp4            measure the clip
    python manualCritterMeasurement.py clip.mp4 120        measure on frame 120

Which frame is measured:
    1. the frame number given (counting from 1), or else
    2. the frame measured last time (row 'manual measurement frame' in path_stats), or else
    3. the best frame from the tracking data (autoTracker): the animal stretched out,
       straight and near the center (see chooseMeasurementFrame), or else
    4. (no tracking data yet) you choose: first frame, last frame, or a frame number

The frame opens zoomed in on the animal (measureZoomed): drag a line for the LENGTH,
press Enter, then a line for the WIDTH, press Enter (r = redo, s = skip).

Run on its own, the results are saved: 'manual length (pixels)', 'manual width (pixels)'
and 'manual measurement frame' rows in the path_stats sheet, and the frame in measured_frames/.
Then analyze the path of the clip again (trackBatch step 5), so that its speeds use the new length.
Other scripts (autoTracker, clickerTracker, rotaZoomer) call main() or
measureClip(). Distances are in pixels: a micrometer image at the same magnification
converts them to real distances.
"""
import os
import cv2
import sys
import math
import gaitFunctions
import numpy as np
import pandas as pd

MEASURED_FOLDER = 'measured_frames'

def main(movie_file, frame_to_measure=-1, save=False):
    '''
    Measure the animal in movie_file; returns (length, width) in pixels, or (0, 0) if skipped.
    frame_to_measure : frame number counting from 1, or -1 to choose (see the top of this file)
    save : True = also save to path_stats and measured_frames/ (as when run on its own)
    '''
    frame_index = frame_to_measure - 1 if frame_to_measure > 0 else None
    result = measureClip(movie_file, frame_index=frame_index, save=save)
    if result is None:
        return 0, 0
    return result

def measureClip(movie_file, frame_index=None, save=True):
    '''
    Choose a frame (if frame_index is None), measure it on a close-up, and (if save)
    record the results in path_stats and measured_frames/.
    frame_index counts from 0 (the first frame of the movie).
    Returns (length, width) in pixels, or None if skipped.
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    clip_name = os.path.basename(os.path.splitext(movie_file)[0])
    pathtracking = loadSheet(excel_file, 'pathtracking')
    if pathtracking is not None and 'xcoords' not in pathtracking.columns:
        pathtracking = None
    path_stats = loadPathStats(excel_file)

    vid = cv2.VideoCapture(movie_file)
    frame_width, frame_height, num_frames = int(vid.get(3)), int(vid.get(4)), int(vid.get(7))
    vid.release()

    if frame_index is None:
        saved_frame = path_stats.get('manual measurement frame', np.nan) if path_stats else np.nan
        if pd.notna(saved_frame) and 0 < int(saved_frame) <= num_frames:
            frame_index = int(saved_frame) - 1
            print('Measuring the same frame as last time: frame ' + str(frame_index + 1))
        elif pathtracking is not None:
            frame_index = chooseMeasurementFrame(pathtracking, frame_width, frame_height)
            print('Best frame to measure (stretched out, straight, near the center): frame ' + str(frame_index + 1))
        else:
            frame_index = askForFrame(num_frames)
            if frame_index is None:
                return None
    frame = getFrame(movie_file, frame_index)
    if frame is None:
        print('Could not read frame ' + str(frame_index + 1) + ' of ' + movie_file)
        return None

    # zoom in on the animal if we know where it is; otherwise show the whole frame
    if pathtracking is not None and frame_index < len(pathtracking):
        center = (pathtracking['xcoords'].values[frame_index], pathtracking['ycoords'].values[frame_index])
        box_size = min(1.6 * pathtracking['lengths'].values[frame_index], max(frame_width, frame_height))
    else:
        center = (frame_width / 2, frame_height / 2)
        box_size = max(frame_width, frame_height)

    result = measureZoomed(frame, center, box_size, title=clip_name + '   frame ' + str(frame_index + 1))
    if result is None:
        print(' ... skipped')
        return None
    length, width, length_line, width_line = result
    print(' ... length ' + str(round(length, 1)) + ' pixels, width ' + str(round(width, 1)) + ' pixels')

    if save:
        if path_stats:
            path_stats['manual length (pixels)'] = round(length, 2)
            path_stats['manual width (pixels)'] = round(width, 2)
            path_stats['manual measurement frame'] = frame_index + 1
            savePathStats(excel_file, path_stats)
            print(' ... saved in the path_stats sheet of ' + excel_file)
        else:
            print(' ... no path_stats sheet yet (run autoTracker first), so not saved in ' + excel_file)
        saveMeasuredFrame(clip_name, frame, length_line, width_line, center, box_size)
    return length, width

def askForFrame(num_frames):
    ''' no tracking data: ask which frame to measure; returns frame index (from 0) or None '''
    print('\nNo tracking data for this clip yet, so choose a frame to measure:')
    print('   f = first frame,  l = last frame,  or a frame number (1 to ' + str(num_frames) + ')')
    while True:
        entry = input('Which frame? ').strip().lower()
        if entry in ['f', 'first', '']:
            return 0
        if entry in ['l', 'last']:
            return num_frames - 1
        if entry in ['q', 's']:
            return None
        try:
            number = int(entry)
            if 1 <= number <= num_frames:
                return number - 1
        except ValueError:
            pass
        print('==> please enter f, l, or a number from 1 to ' + str(num_frames))

def chooseMeasurementFrame(pathtracking, frame_width, frame_height):
    '''
    Choose the frame to measure, from the tracking data (one row per frame).
    Returns the row number (0 = first frame of the movie).

    Candidates: tracking status ok (when available), and the animal at least
    0.6 body lengths from every edge of the picture.
    'Stretched out' frames: length within 10% of the 95th percentile length
    (the animal near its longest; much longer is probably touching debris).
    Among those, the best score:
        length / 95th percentile length          (stretched out)
      + fill / best fill   (fill = area / (length x width) of the outline:
                            high when straight, low when curled)
      + 0.5 x closeness to the center of the picture
    '''
    lengths = pathtracking['lengths'].values.astype(float)
    widths = pathtracking['widths'].values.astype(float)
    areas = pathtracking['areas'].values.astype(float)
    x = pathtracking['xcoords'].values.astype(float)
    y = pathtracking['ycoords'].values.astype(float)

    ok = np.ones(len(lengths), bool)
    if 'tracking_status' in pathtracking.columns:
        ok &= pathtracking['tracking_status'].values == 'ok'
    elif 'path_status' in pathtracking.columns:  # older clips: judged from the path by analyzeTrack
        ok &= pathtracking['path_status'].values == 'ok'
    body_length = np.median(lengths[ok]) if ok.any() else np.median(lengths)
    margin = 0.6 * body_length
    ok &= (x > margin) & (x < frame_width - margin) & (y > margin) & (y < frame_height - margin)
    if not ok.any():
        ok = np.ones(len(lengths), bool)

    p95 = np.percentile(lengths[ok], 95)
    stretched = ok & (lengths >= 0.9 * p95) & (lengths <= 1.1 * p95)
    if not stretched.any():
        stretched = ok

    fill = areas / np.maximum(lengths * widths, 1)
    center = 1 - np.hypot(x - frame_width / 2, y - frame_height / 2) / np.hypot(frame_width / 2, frame_height / 2)
    score = np.minimum(lengths / p95, 1) + fill / fill[stretched].max() + 0.5 * center
    score[~stretched] = -np.inf
    return int(np.argmax(score))

def getFrame(movie_file, frame_index):
    ''' frame number frame_index of the movie (0 = first frame) '''
    vid = cv2.VideoCapture(movie_file)
    vid.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = vid.read()
    if not ret:  # if jumping to the frame fails, read up to it
        vid.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for i in range(frame_index + 1):
            ret, frame = vid.read()
    vid.release()
    return frame if ret else None

def loadSheet(excel_file, sheet):
    try:
        return gaitFunctions.readExcel(excel_file, sheet_name=sheet)
    except Exception:
        return None

def loadPathStats(excel_file):
    ''' path_stats sheet as a dictionary (empty if there is none) '''
    df = loadSheet(excel_file, 'path_stats')
    if df is None:
        return {}
    return dict(zip(df['path parameter'].values, df['value'].values))

def savePathStats(excel_file, path_stats):
    df = pd.DataFrame({'path parameter': list(path_stats.keys()), 'value': list(path_stats.values())})
    with gaitFunctions.excelWriter(excel_file, if_sheet_exists='replace', engine='openpyxl', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='path_stats')

def saveMeasuredFrame(clip_name, frame, length_line, width_line, center, box_size):
    '''
    measured_frames/<clip>_measured_frame.png : the frame as it is
    measured_frames/<clip>_measured_lines.png : a close-up with the measurement lines drawn on it
    '''
    os.makedirs(MEASURED_FOLDER, exist_ok=True)
    cv2.imwrite(os.path.join(MEASURED_FOLDER, clip_name + '_measured_frame.png'), frame)
    marked = frame.copy()
    thickness = max(2, int(box_size / 300))
    for line, color in [(length_line, (0, 200, 0)), (width_line, (200, 0, 200))]:
        p1, p2 = [tuple(int(round(v)) for v in point) for point in line]
        cv2.line(marked, p1, p2, color, thickness)
    half = int(box_size / 2)
    y0, x0 = max(int(center[1]) - half, 0), max(int(center[0]) - half, 0)
    cv2.imwrite(os.path.join(MEASURED_FOLDER, clip_name + '_measured_lines.png'),
                marked[y0:y0 + int(box_size), x0:x0 + int(box_size)])

#### the close-up measuring window ##########################################

def putFitted(image, text, y, font_scale, color, thickness, margin=15):
    ''' write text at height y, shrinking it if needed so it fits across the image '''
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_width = cv2.getTextSize(text, font, font_scale, thickness)[0][0]
    available = image.shape[1] - 2 * margin
    if text_width > available:
        font_scale = font_scale * available / text_width
    cv2.putText(image, text, (margin, y), font, font_scale, color, thickness, cv2.LINE_AA)

def measureZoomed(frame, center, box_size, title='', max_display=900):
    '''
    Measure the LENGTH, then the WIDTH, of an animal on a close-up of one frame.

    frame : the full video frame
    center : (x, y) of the animal in the frame (pixels)
    box_size : side of the square around the animal to show (pixels, full size)
    title : shown at the top of the window (e.g. the clip name)

    In the window: drag a line (mouse), then
        Enter or d = accept this line    r = redo this line    s = skip this clip

    Returns (length, width, length_line, width_line) in FULL-SIZE pixels, where each
    line is ((x1, y1), (x2, y2)) in the frame, or None if skipped.
    '''
    height, width = frame.shape[:2]
    half = int(box_size / 2)
    x0 = int(min(max(center[0] - half, 0), max(width - box_size, 0)))
    y0 = int(min(max(center[1] - half, 0), max(height - box_size, 0)))
    crop = frame[y0:y0 + int(box_size), x0:x0 + int(box_size)]
    scale = max_display / max(crop.shape[:2])
    zoomed = cv2.resize(crop, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)

    def toFrame(point):  # window coordinates -> full-size frame coordinates
        return (x0 + point[0] / scale, y0 + point[1] / scale)

    results = {}
    window = 'measure the animal'
    for part, color, hint in [('length', (0, 160, 0), 'drag from the tip of the head to the end of the body'),
                              ('width', (180, 0, 180), 'drag across the widest part of the body')]:
        state = {'start': None, 'end': None, 'dragging': False}

        def onMouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                state['start'], state['end'], state['dragging'] = (x, y), (x, y), True
            elif event == cv2.EVENT_MOUSEMOVE and state['dragging']:
                state['end'] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and state['dragging']:
                state['end'], state['dragging'] = (x, y), False

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, onMouse)
        while True:
            shown = zoomed.copy()
            for done_part, (line, done_color) in results.items():  # lines already accepted
                cv2.line(shown, line[0], line[1], done_color, 3)
            cv2.rectangle(shown, (0, 0), (shown.shape[1], 150), (255, 255, 255), -1)
            putFitted(shown, title, 40, 1.0, (0, 0, 0), 2)
            putFitted(shown, part.upper() + ': ' + hint, 88, 1.1, color, 3)
            putFitted(shown, 'Enter = accept    r = redo    s = skip this clip', 132, 0.9, (80, 80, 80), 2)
            if state['start'] is not None and state['end'] != state['start']:
                cv2.line(shown, state['start'], state['end'], color, 3)
                d = math.dist(toFrame(state['start']), toFrame(state['end']))
                label = '{:.0f} pixels'.format(d)
                label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0][0]
                label_x, label_y = state['end'][0] + 12, state['end'][1]
                if label_x + label_width > shown.shape[1] - 5:  # no room on the right: put it on the left, above the line
                    label_x, label_y = max(5, state['end'][0] - 12 - label_width), state['end'][1] - 25
                label_y = min(max(label_y, 180), shown.shape[0] - 10)  # below the text at the top
                cv2.putText(shown, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
            cv2.imshow(window, shown)
            key = cv2.waitKey(20) & 0xFF
            if key in [13, 10, ord('d')]:
                if state['start'] is not None and state['end'] != state['start']:
                    results[part] = ((state['start'], state['end']), color)
                    break
            elif key == ord('r'):
                state['start'], state['end'] = None, None
            elif key in [ord('s'), ord('q'), 27]:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
                return None
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    lines = {part: (toFrame(line[0]), toFrame(line[1])) for part, (line, color) in results.items()}
    return (math.dist(*lines['length']), math.dist(*lines['width']), lines['length'], lines['width'])

if __name__== "__main__":

    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4','mov'])

    if '.mov' not in movie_file.lower() and '.mp4' not in movie_file.lower():
        sys.exit('No movie file found')
    print('... measuring the animal in ' + movie_file)

    frame_number = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    length, width = main(movie_file, frame_to_measure=frame_number, save=True)
    if length > 0:
        print('Length', np.round(length, 2))
        print('Width', np.round(width, 2))
