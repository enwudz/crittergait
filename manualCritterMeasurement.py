#!/usr/bin/python
"""
Measure the length and width of an animal by hand, on a close-up of one video frame.

usage:
    python manualCritterMeasurement.py clip.mp4            measure the clip
    python manualCritterMeasurement.py clip.mp4 120        measure on frame 120
    python manualCritterMeasurement.py bodies              only the body LENGTH, in every clip here with hand leg 4
                                                           marks and no hand length yet (trackBatch step b; see below)
    python manualCritterMeasurement.py bodies clip.mp4 ... only the body length, in these clips

Which frame is measured:
    1. the frame number given (counting from 1), or else
    2. the frame measured last time (row 'manual measurement frame' in path_stats), or else
    3. the best frame from the tracking data (autoTracker): the animal stretched out,
       straight and near the center (see chooseMeasurementFrame), or else
    4. (no tracking data yet) you choose: first frame, last frame, or a frame number

The frame opens zoomed in on the animal (measureZoomed): drag a line for the LENGTH,
press Enter, then a line for the WIDTH, press Enter (r = redo, s = skip).
If the animal is cut off or curled:  - / + = zoom out / in    n / b = a later / an earlier frame

Run on its own, the results are saved: 'manual length (pixels)', 'manual width (pixels)'
and 'manual measurement frame' rows in the path_stats sheet, and the frame in measured_frames/.
Then analyze the path of the clip again (trackBatch step 5), so that its speeds use the new length.
Other scripts (autoTracker, clickerTracker, rotaZoomer) call main() or
measureClip(). Distances are in pixels: a micrometer image at the same magnification
converts them to real distances.

Body lengths of many clips (bodies, December 2026): one line per clip, from the tip of the head to the end of
the body, without the hind legs. For leg 4 lengths in body lengths, and for body size. Saved in a sheet of its own
(body_length), NOT as 'manual length (pixels)': that one changes the speeds in body lengths, the group cruise speed
and the cruise bouts, and with only some clips of a species measured, two kinds of length would be mixed there.
The leg 4 lengths marked by hand (sheet leg4_length) are worked out again with the new body length.
In the window:  Enter = accept   r = redo   n = another frame   s = skip this clip   q = stop (run it again to carry on)
"""
import os
import cv2
import sys
import math
import gaitFunctions
import numpy as np
import pandas as pd
from windowTools import windowSpace, uiScale

MEASURED_FOLDER = 'measured_frames'
BODY_SHEET = 'body_length'
FRAME_STEP = 5          # n and b in the measuring window: this many frames later or earlier
BANNER = 150            # height of the instructions above the picture in the measuring window
SIZE_DIFFERENCE = .15   # hand and tracked body length differ by more than this fraction: say so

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
    measured = measureFrames(movie_file, frame_index, pathtracking, num_frames, clip_name)
    if measured is None:
        print(' ... skipped')
        return None
    result, frame_index, frame, center, box_size = measured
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

def measureFrames(movie_file, frame_index, pathtracking, num_frames, title, note=''):
    '''
    Measure the animal on a close-up of frame frame_index (0 = first), or of another frame:
    n and b in the window go FRAME_STEP frames later or earlier.
    note : added to the title at the top of the window
    Returns (result of measureZoomed, frame_index, frame, center, box_size), or None if skipped
    '''
    while True:
        frame = getFrame(movie_file, frame_index)
        if frame is None:
            print('Could not read frame ' + str(frame_index + 1) + ' of ' + movie_file)
            return None
        center, box_size = closeUp(movie_file, pathtracking, frame_index, frame.shape[1], frame.shape[0])
        result = measureZoomed(frame, center, box_size, other_frames=True,
                               title=title + '   frame ' + str(frame_index + 1) + note)
        if result is None:
            return None
        if result in ('later', 'earlier'):
            step = FRAME_STEP if result == 'later' else -FRAME_STEP
            frame_index = min(max(frame_index + step, 0), num_frames - 1)
            continue
        return result, frame_index, frame, center, box_size

def closeUp(movie_file, pathtracking, frame_index, frame_width, frame_height):
    '''
    (center, box_size) of the close-up: 1.6 body lengths around the animal. The body length is the
    tracked one, or else the expected one (gaitFunctions.expectedBodySize). The whole frame
    if the position or the length is not known.
    '''
    whole = (frame_width / 2, frame_height / 2), max(frame_width, frame_height)
    if pathtracking is None or frame_index >= len(pathtracking):
        return whole
    center = (float(pathtracking['xcoords'].values[frame_index]), float(pathtracking['ycoords'].values[frame_index]))
    if not np.isfinite(center).all():
        return whole
    length = float(pathtracking['lengths'].values[frame_index]) if 'lengths' in pathtracking.columns else np.nan
    if not length > 0:
        length = gaitFunctions.expectedBodySize(movie_file)[0]
    if not length:
        return whole
    return center, min(1.6 * length, whole[1])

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

def chooseMeasurementFrame(pathtracking, frame_width, frame_height, not_near=(), apart=10):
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
    not_near: frames shown already; the choice is at least 'apart' frames away from them (None if there is none left)
    '''
    lengths = pathtracking['lengths'].values.astype(float)
    widths = pathtracking['widths'].values.astype(float)
    areas = pathtracking['areas'].values.astype(float)
    x = pathtracking['xcoords'].values.astype(float)
    y = pathtracking['ycoords'].values.astype(float)

    if np.isnan(lengths).all():   # clicked on the center, not measured: judge from the position only
        lengths, widths, areas = np.ones(len(x)), np.ones(len(x)), np.ones(len(x))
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
    for shown in not_near:
        score[max(shown - apart + 1, 0):shown + apart] = -np.inf
    if len(not_near) and not np.isfinite(score).any():
        return None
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

#### body length only, in many clips #########################################

def handBodyLength(excel_file):
    ''' the body length (pixels) in the body_length sheet, or None '''
    df = gaitFunctions.readSheet(excel_file, BODY_SHEET)
    if df is None or 'measure' not in df:
        return None
    value = pd.to_numeric(dict(zip(df['measure'], df['value'])).get('body length (pixels)'), errors='coerce')
    return float(value) if value > 0 else None

def bodiesToMeasure(movies):
    ''' the clips with leg 4 marks by hand, but no body length by hand (in body_length or in path_stats) '''
    import clipSummary
    status = {m: (clipSummary.get(m) or {}).get('status', {}) for m in movies}
    return [m for m in movies if status[m].get('legs_measured') and not status[m].get('body_measured')]

def measureBody(movie_file, number=''):
    '''
    Measure the body length of one clip and save it (see the top of this file).
    Returns ('save', 'skip', 'quit' or 'no data', message)
    '''
    excel_file = os.path.splitext(movie_file)[0] + '.xlsx'
    clip_name = os.path.basename(os.path.splitext(movie_file)[0])
    path = gaitFunctions.readSheet(excel_file, 'pathtracking')
    if path is None or not {'xcoords', 'ycoords', 'lengths', 'widths', 'areas'} <= set(path.columns):
        return 'no data', 'no tracked path'
    vid = cv2.VideoCapture(movie_file)
    frame_width, frame_height = int(vid.get(3)), int(vid.get(4))
    vid.release()

    shown = []
    while True:
        frame_index = chooseMeasurementFrame(path, frame_width, frame_height, shown)
        if frame_index is None:   # all good frames were shown: start again with the best one
            print(' ... no other good frame: back to the first one')
            shown = []
            continue
        shown.append(frame_index)
        frame = getFrame(movie_file, frame_index)
        if frame is None:
            return 'no data', 'could not read frame ' + str(frame_index + 1)
        center, box_size = closeUp(movie_file, path, frame_index, frame_width, frame_height)
        result = measureZoomed(frame, center, box_size, body_only=True,
                               title=number + clip_name + '   frame ' + str(frame_index + 1))
        if result != 'frame':
            break
    if isinstance(result, str):
        return result, ''
    length, line = result
    return 'save', saveBody(movie_file, excel_file, path, frame_index, frame, length, line, center, box_size)

def saveBody(movie_file, excel_file, path, frame_index, frame, length, line, center, box_size):
    ''' the body length -> sheet body_length, a picture, and the leg 4 lengths in body lengths. Returns a message '''
    import leg4Length
    clip_name = os.path.basename(os.path.splitext(movie_file)[0])
    scale = float(pd.to_numeric(loadPathStats(excel_file).get('scale'), errors='coerce'))
    tracked = float(np.nanmedian(path['lengths'].values))
    rows = [('body length (pixels)', round(length, 2)), ('body length (um)', 1000 * length / scale if scale > 0 else np.nan),
            ('tracked length (pixels)', tracked), ('hand / tracked', round(length / tracked, 4)),
            ('frame', frame_index + 1), ('time (s)', float(path['times'].values[frame_index]))]
    rows += [(name, round(float(v), 1)) for name, v in zip(['head x', 'head y', 'rear x', 'rear y'], [v for point in line for v in point])]
    rows += [('scale (pixels per mm)', scale), ('measured on', pd.Timestamp.now().strftime('%Y-%m-%d'))]

    folder = os.path.join(os.path.dirname(movie_file), MEASURED_FOLDER)
    os.makedirs(folder, exist_ok=True)
    before = pd.Timestamp.now().strftime('_before_%Y%m%d_%H%M%S.csv')
    old = gaitFunctions.readSheet(excel_file, BODY_SHEET)
    if old is not None:   # measured before: keep the old one
        old.to_csv(os.path.join(folder, clip_name + '_body_length' + before), index=False)
    with gaitFunctions.excelWriter(excel_file, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        pd.DataFrame(rows, columns=['measure', 'value']).to_excel(writer, index=False, sheet_name=BODY_SHEET)
        rescaled = leg4Length.rescale(writer.book, length, 'hand (' + BODY_SHEET + ' sheet)')

    marked = frame.copy()
    p1, p2 = [tuple(int(round(v)) for v in point) for point in line]
    cv2.line(marked, p1, p2, (0, 200, 0), max(2, int(box_size / 300)))
    y0, x0 = [max(int(c - box_size / 2), 0) for c in (center[1], center[0])]
    cv2.imwrite(os.path.join(folder, clip_name + '_body_length.png'), marked[y0:y0 + int(box_size), x0:x0 + int(box_size)])

    text = '{:.0f} pixels'.format(length) + (', {:.0f} um'.format(1000 * length / scale) if scale > 0 else '') + \
           ' ({:+.1f}% compared with the tracked length)'.format(100 * (length / tracked - 1))
    if abs(length / tracked - 1) > SIZE_DIFFERENCE:
        text += '   check: that is a big difference'
    return text + ('' if rescaled else '   (no leg 4 lengths by hand in this clip)')

def measureBodies(movies):
    ''' the body length of each clip, one after the other. Returns {movie: (result, message)} '''
    print('\nBody length in {} clip{}: drag a line from the tip of the head to the end of the body, without the hind legs'.format(
        len(movies), '' if len(movies) == 1 else 's'))
    results = {}
    for i, movie in enumerate(movies):
        results[movie] = measureBody(movie, '{} of {}   '.format(i + 1, len(movies)))
        result, message = results[movie]
        print('{} of {}  {}: {}'.format(i + 1, len(movies), os.path.basename(movie), message if result == 'save' else
              {'skip': 'skipped', 'quit': 'stopped', 'no data': 'not measured: ' + message}[result]), flush=True)
        if result == 'quit':
            break
    return results

#### the close-up measuring window ##########################################

def putFitted(image, text, y, font_scale, color, thickness, margin=15):
    ''' write text at height y, shrinking it if needed so it fits across the image '''
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_width = cv2.getTextSize(text, font, font_scale, thickness)[0][0]
    available = image.shape[1] - 2 * margin
    if text_width > available:
        font_scale = font_scale * available / text_width
    cv2.putText(image, text, (margin, y), font, font_scale, color, thickness, cv2.LINE_AA)

def measureZoomed(frame, center, box_size, title='', max_display=900, body_only=False, other_frames=False):
    '''
    Measure the LENGTH, then the WIDTH, of an animal on a close-up of one frame.

    frame : the full video frame
    center : (x, y) of the animal in the frame (pixels)
    box_size : side of the square around the animal to show (pixels, full size)
    title : shown at the top of the window (e.g. the clip name)
    body_only : only the LENGTH, without the hind legs, with two more keys: n = another frame, q = stop.
        Returns (length, length_line), or 'skip', 'frame' or 'quit'
    other_frames : two more keys, n = a later frame, b = an earlier one. Returns 'later' or 'earlier' for these

    In the window: drag a line (mouse), then
        Enter or d = accept this line    r = redo this line    s = skip this clip
        - = zoom out    + = zoom in

    Returns (length, width, length_line, width_line) in FULL-SIZE pixels, where each
    line is ((x1, y1), (x2, y2)) in the frame, or None if skipped.
    '''
    height, width = frame.shape[:2]
    max_display = min(max_display, max(300, int((windowSpace()[1] - 20) * uiScale()) - BANNER))  # fit the screen
    view = {}   # the part of the frame shown: x0, y0, scale, picture

    def setView(size):
        size = int(min(max(size, 50), max(width, height)))
        x0 = int(min(max(center[0] - size // 2, 0), max(width - size, 0)))
        y0 = int(min(max(center[1] - size // 2, 0), max(height - size, 0)))
        crop = frame[y0:y0 + size, x0:x0 + size]
        scale = max_display / max(crop.shape[:2])
        view.update(size=size, x0=x0, y0=y0, scale=scale, picture=cv2.resize(
            crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA))

    def toFrame(point):  # window coordinates -> full-size frame coordinates
        return (view['x0'] + point[0] / view['scale'], view['y0'] + (point[1] - BANNER) / view['scale'])

    def toWindow(point):
        return (int(round((point[0] - view['x0']) * view['scale'])),
                int(round((point[1] - view['y0']) * view['scale'])) + BANNER)

    setView(box_size)
    results = {}
    window = 'measure the animal'
    parts = [('length', (0, 160, 0), 'drag from the tip of the head to the end of the body'),
             ('width', (180, 0, 180), 'drag across the widest part of the body')]
    keys = 'Enter = accept   r = redo   - / + = zoom out / in   ' + ('n / b = later / earlier frame   ' if other_frames else '') + 's = skip'
    if body_only:
        parts = [('length', (0, 160, 0), 'tip of the head to the end of the body, NOT the hind legs')]
        keys = 'Enter = accept   r = redo   - / + = zoom out / in   n = another frame   s = skip   q = stop'
    for part, color, hint in parts:
        state = {'start': None, 'end': None, 'dragging': False}

        def onMouse(event, x, y, flags, param):   # the line is kept in frame pixels, so it stays put when zooming
            point = toFrame((x, max(y, BANNER)))
            if event == cv2.EVENT_LBUTTONDOWN:
                state['start'], state['end'], state['dragging'] = point, point, True
            elif event == cv2.EVENT_MOUSEMOVE and state['dragging']:
                state['end'] = point
            elif event == cv2.EVENT_LBUTTONUP and state['dragging']:
                state['end'], state['dragging'] = point, False

        cv2.namedWindow(window)
        cv2.setMouseCallback(window, onMouse)
        while True:
            picture = view['picture']
            shown = np.full((picture.shape[0] + BANNER, picture.shape[1], 3), 255, np.uint8)
            shown[BANNER:] = picture   # below the instructions, so they don't cover the animal
            for done_part, (line, done_color) in results.items():  # lines already accepted
                cv2.line(shown, toWindow(line[0]), toWindow(line[1]), done_color, 3)
            if state['start'] is not None and state['end'] != state['start']:
                start, end = toWindow(state['start']), toWindow(state['end'])
                cv2.line(shown, start, end, color, 3)
                label = '{:.0f} pixels'.format(math.dist(state['start'], state['end']))
                label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0][0]
                label_x, label_y = end[0] + 12, end[1]
                if label_x + label_width > shown.shape[1] - 5:  # no room on the right: put it on the left, above the line
                    label_x, label_y = max(5, end[0] - 12 - label_width), end[1] - 25
                label_y = min(max(label_y, BANNER + 30), shown.shape[0] - 10)  # below the text at the top
                cv2.putText(shown, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3, cv2.LINE_AA)
            putFitted(shown, title, 40, 1.0, (0, 0, 0), 2)
            putFitted(shown, part.upper() + ': ' + hint, 88, 1.1, color, 3)
            putFitted(shown, keys, 132, 0.9, (80, 80, 80), 2)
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
                return None if not body_only else 'skip' if key == ord('s') else 'quit'
            elif body_only and key == ord('n'):
                return 'frame'
            elif other_frames and key in [ord('n'), ord('b')]:
                return 'later' if key == ord('n') else 'earlier'
            elif key in [ord('-'), ord('_')] and not state['dragging']:
                setView(view['size'] * 1.3)
            elif key in [ord('+'), ord('=')] and not state['dragging']:
                setView(view['size'] / 1.3)
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    lines = {part: line for part, (line, color) in results.items()}
    if body_only:
        return math.dist(*lines['length']), lines['length']
    return (math.dist(*lines['length']), math.dist(*lines['width']), lines['length'], lines['width'])

if __name__== "__main__":

    if sys.argv[1:2] == ['bodies']:
        import trackBatch
        movies = sys.argv[2:] or bodiesToMeasure(trackBatch.clips())
        done = measureBodies(movies) if movies else {}
        sys.exit('\n{} of {} clips measured'.format(sum(r[0] == 'save' for r in done.values()), len(movies)) if movies else
                 'No clips here with hand leg 4 marks and no hand body length')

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
