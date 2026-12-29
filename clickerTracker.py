#!/usr/bin/env python3
'''
Track an animal by clicking on it, for clips where autoTracker does not work.

usage:
    python clickerTracker.py clip.mp4

How it works:
    1. Choose how often to click (default every 0.5 s) and what to click:
         head and tail (default): two clicks per frame. Gives the position (the
             midpoint), the body length and the direction the head points, as
             autoTracker does, so frameStepper can show the animal head-up.
         center: one click per frame. Gives the position only.
    2. One window shows the frames to click, fitted to the screen, with the path so far.
       After the clicks on a frame, the next frame comes up.
         b / Backspace   back to the previous frame (its clicks are cleared)
         r               redo the clicks on this frame
         x               the animal can't be seen in this frame: skip it
         z               zoom in (2x, 4x, 8x) around the animal, and back out
       Head and tail: after the first frame's clicks, the view zooms in on the animal
       (the view about 2.5 body lengths tall) and follows it from frame to frame; z changes the zoom.
         m               measure the animal's width on this frame (afterwards)
         q               quit (the clicks so far are kept: run again to carry on)
       The clicks are saved as you go in <clip>_clicks.json, so you can stop and carry on later.
    3. The frames between clicks are filled in (straight lines between the clicked points).
    4. Measure the width of the animal on one frame (zoomed in), for the body area.
       (Center clicks: measure the length too.) In the measuring window, n and b show a later
       or an earlier frame, and - and + zoom out and in. s skips it: the clip then keeps the
       length and width it had, if it was measured before.
    5. Save the pathtracking sheet (same columns as autoTracker: times, xcoords, ycoords,
       areas, lengths, widths, tracking_status, body_bearing, head_x, head_y, head_from),
       then run analyzeTrack.

tracking_status is 'ok' for clicked frames and the frames between them, and 'lost'
around frames marked x and before the first / after the last click.
'''

import json
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd

import gaitFunctions
import initializeClip
import manualCritterMeasurement
from windowTools import windowSpace, placeWindow, uiScale

## PARAMETERS TO ADJUST
DEFAULT_INTERVAL = 0.5   # seconds between clicked frames
ZOOMS = [1, 2, 4, 8]      # zoom levels (z cycles through them)
AUTO_ZOOM_LENGTHS = 2.5   # head and tail: after the first clicks, zoom so the view is this many body lengths tall
#######################

DARK = (40, 40, 40)
GREEN = (40, 180, 40)
MAGENTA = (200, 40, 200)
BLUE = (200, 90, 0)
RED = (0, 0, 220)
PATH = (0, 200, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

def main(movie_file, interval=None, mode=None, replace='ask'):
    '''
    Track movie_file by clicking. interval = seconds between clicked frames,
    mode = 'headtail' or 'center' (None = ask). Returns True if tracking was saved.
    replace = what to do if the clip already has tracking data: 'ask', or True (replace it,
    e.g. a bad autoTracker track flagged by analyzeTrack)
    '''
    # excel file and frame times
    excel_exists, excel_file = gaitFunctions.checkForExcel(movie_file)
    if not excel_exists:
        initializeClip.main(movie_file)
    if hasTracking(excel_file) and replace is not True:
        answer = input('\n' + movie_file + ' already has tracking data. Replace it by clicking? [y/N]: ').strip().lower()
        if not answer.startswith('y'):
            return False
    times = np.array(gaitFunctions.getFrameTimes(movie_file), dtype=float)
    num_frames = len(times)
    duration = times[-1] - times[0] if num_frames > 1 else 0
    fps = (num_frames - 1) / duration if duration > 0 else 30

    # saved clicks from last time?
    clicks_file = os.path.splitext(movie_file)[0] + '_clicks.json'
    saved = loadClicks(clicks_file)
    if saved and saved.get('num_frames') == num_frames:
        done = sum(1 for c in saved['clicks'].values() if c)
        answer = input('Carry on from last time (' + str(done) + ' of ' + str(len(saved['frames'])) +
                       ' frames clicked, every ' + str(saved['interval']) + ' s, ' + saved['mode'] + ')? [Y/n]: ').strip().lower()
        if answer.startswith('n'):
            saved = None
    else:
        saved = None

    if saved:
        interval, mode, frames = saved['interval'], saved['mode'], saved['frames']
        clicks = {int(k): v for k, v in saved['clicks'].items()}
        measure_frame = saved.get('measure_frame')
    else:
        if mode is None:
            answer = input('\nClick (h)ead and tail, or the (c)enter of the animal? [h]: ').strip().lower()
            mode = 'center' if answer.startswith('c') else 'headtail'
        if interval is None:
            interval = askInterval(duration, mode)
        frames = framesToClick(times, interval)
        clicks = {}
        measure_frame = None

    print('\n' + str(len(frames)) + ' frames to click, every ' + str(interval) + ' s (' + movie_file + ')')
    clicker = Clicker(movie_file, frames, times, mode, clicks, measure_frame)
    clicker.save = lambda: saveClicks(clicks_file, num_frames, interval, mode, frames, clicker.clicks, clicker.measure_frame)
    finished = clicker.run()
    clicker.save()
    if not finished:
        print('Stopped. The clicks are saved: run clickerTracker again on this clip to carry on.')
        return False

    # fill in the frames between clicks
    df = pathFromClicks(times, clicker.frames, clicker.clicks, mode)
    if df['xcoords'].isna().all():
        print('No frames were clicked: nothing saved')
        return False

    # measure the width (and the length, for center clicks)
    measure_at = clicker.measure_frame if clicker.measure_frame is not None else bestFrame(df, clicker)
    known = gaitFunctions.expectedBodySize(movie_file, other_clips=False)  # measured before?
    writePathtracking(excel_file, df)  # first, so the clicks are not lost
    print('\nMeasure the animal on frame ' + str(measure_at + 1) + ': drag a line for the LENGTH, Enter, then the WIDTH, Enter')
    print('   (animal cut off or curled: - / + zoom out / in, n / b a later / an earlier frame)')
    note = ''
    if known[0]:
        note = '   (s = keep the saved length, {:.0f} pixels)'.format(known[0])
        print('   This clip was measured before ({:.0f} pixels long): press s to keep that'.format(known[0]))
    measured = manualCritterMeasurement.measureFrames(movie_file, measure_at, df, num_frames,
                                                      os.path.splitext(os.path.basename(movie_file))[0], note)
    length, width = 0, 0
    if measured is not None:
        (length, width), measure_at = measured[0][:2], measured[1]
        print(' ... length ' + str(round(length, 1)) + ' pixels, width ' + str(round(width, 1)) + ' pixels')
    elif known[0]:
        print(' ... skipped: the saved length is kept')
    else:
        print(' ... skipped: no length for this clip yet, so no speeds in body lengths. To measure it later:')
        print('     python manualCritterMeasurement.py ' + movie_file + '   and then trackBatch step 5')
    if mode == 'center':
        df['lengths'] = float(length) if length > 0 else known[0] or np.nan
    df['widths'] = width if width > 0 else known[1] or np.nan
    df['areas'] = math.pi * 0.25 * df['lengths'] * df['widths']
    writePathtracking(excel_file, df)
    print('Saved the clicked track in ' + excel_file)

    # keep the measurement in path_stats, and analyze (after the measurement is saved, so the speeds use it)
    import analyzeTrack
    if not gaitFunctions.loadPathStats(movie_file):
        analyzeTrack.main(movie_file)  # makes path_stats
        analyzed = True
    else:
        analyzed = False
    if length > 0 and width > 0:
        path_stats = gaitFunctions.loadPathStats(movie_file)
        if path_stats:
            path_stats['manual length (pixels)'] = round(length, 2)
            path_stats['manual width (pixels)'] = round(width, 2)
            path_stats['manual measurement frame'] = measure_at + 1
            manualCritterMeasurement.savePathStats(excel_file, path_stats)
            analyzed = False
    if not analyzed:
        analyzeTrack.main(movie_file)
    if os.path.exists(clicks_file):
        os.rename(clicks_file, clicks_file.replace('_clicks.json', '_clicks_done.json'))
    return True

#### choosing frames ##########################################################

def askInterval(duration, mode):
    per_frame = 2 if mode == 'headtail' else 1
    while True:
        n = int(duration / DEFAULT_INTERVAL) + 1
        entry = input('Click every how many seconds? [' + str(DEFAULT_INTERVAL) + ' = ' + str(n) + ' frames, ' +
                      str(n * per_frame) + ' clicks]: ').strip()
        if entry == '':
            return DEFAULT_INTERVAL
        try:
            value = float(entry)
            if value > 0:
                return value
        except ValueError:
            pass
        print('==> please enter a number of seconds, e.g. 0.5')

def framesToClick(times, interval):
    ''' frame indices about interval seconds apart, including the first and the last frame '''
    targets = np.arange(times[0], times[-1], interval)
    frames = sorted(set(int(np.argmin(np.abs(times - t))) for t in targets) | {len(times) - 1})
    return frames

#### the clicking window ######################################################

class Clicker:
    '''
    One window: the frame to click (fitted to the screen) under a banner with the
    instructions. clicks = {frame index: [[hx, hy], [tx, ty]] (head and tail), or
    [[x, y]] (center), or [] (not visible)}, in full-size pixels.
    '''

    def __init__(self, movie_file, frames, times, mode, clicks, measure_frame):
        self.movie_file = movie_file
        self.frames = frames
        self.times = times
        self.mode = mode
        self.needed = 2 if mode == 'headtail' else 1
        self.clicks = clicks
        self.measure_frame = measure_frame
        self.pending = []
        self.message = ''
        self.confirm_quit = False
        self.redraw = True
        self.zoom = 1
        self.auto_zoomed = False         # zoomed in on the animal once its length is known (head and tail)
        self.view = (0.0, 0.0, 1.0)      # (left, top) of the view in full-size pixels, and screen pixels per pixel
        self.window = 'clickerTracker: ' + os.path.basename(movie_file)
        self.position = next((i for i, f in enumerate(frames) if f not in clicks), len(frames))
        self.loadFrames()

        space_width, space_height = windowSpace()  # the screen less the menu bar, Dock and title bar
        self.ui = uiScale()
        self.banner_height = int(96 * self.ui)
        max_width = space_width * self.ui
        max_height = (space_height - 20) * self.ui - self.banner_height
        self.scale = min(max_width / self.frame_width, max_height / self.frame_height, 1.0 * self.ui)
        self.display_size = (int(self.frame_width * self.scale), int(self.frame_height * self.scale))
        self.autoZoom()  # carrying on from saved clicks: zoom in straight away

    def loadFrames(self):
        ''' read the frames to click, once, and keep them as JPEGs '''
        print('Reading ' + str(len(self.frames)) + ' frames ...')
        vid = cv2.VideoCapture(self.movie_file)
        self.frame_width, self.frame_height = int(vid.get(3)), int(vid.get(4))
        wanted = set(self.frames)
        self.jpgs = {}
        i = 0
        last = max(self.frames)
        while i <= last:
            if not vid.grab():
                break
            if i in wanted:
                ok, frame = vid.retrieve()
                if ok:
                    self.jpgs[i] = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            i += 1
        vid.release()
        missing = [f for f in self.frames if f not in self.jpgs]
        if missing:  # the movie has fewer frames than expected
            print('(could not read ' + str(len(missing)) + ' frames at the end of the movie)')
            self.frames = [f for f in self.frames if f in self.jpgs]

    # ---- drawing
    def picture(self):
        frame_index = self.frames[self.position]
        image = cv2.imdecode(self.jpgs[frame_index], cv2.IMREAD_COLOR)
        # the view: the whole frame, or (zoomed in) a part of it around the animal
        s = self.scale * self.zoom
        view_w, view_h = self.display_size[0] / s, self.display_size[1] / s
        if self.zoom == 1:
            left, top = 0.0, 0.0
        else:
            cx, cy = self.lastCenter()
            left = min(max(cx - view_w / 2, 0), self.frame_width - view_w)
            top = min(max(cy - view_h / 2, 0), self.frame_height - view_h)
        self.view = (left, top, s)
        crop = image[int(top):int(top + view_h), int(left):int(left + view_w)]
        image = cv2.resize(crop, self.display_size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        k = self.ui
        # the path so far (centers of the clicked frames before this one)
        centers = [self.toScreen(center(self.clicks[f])) for f in self.frames[:self.position]
                   if self.clicks.get(f)]
        for a, b in zip(centers[:-1], centers[1:]):
            cv2.line(image, a, b, PATH, max(1, int(2 * k)), cv2.LINE_AA)
        # the previous clicked frame, as a hint
        previous = [f for f in self.frames[:self.position] if self.clicks.get(f)]
        if previous:
            for j, point in enumerate(self.clicks[previous[-1]]):
                color = GREEN if (self.needed == 2 and j == 0) else MAGENTA if self.needed == 2 else BLUE
                cv2.circle(image, self.toScreen(point), int(9 * k), color, max(1, int(k)), cv2.LINE_AA)
        # the clicks on this frame
        points = self.pending if self.pending else (self.clicks.get(frame_index) or [])
        for j, point in enumerate(points):
            color = GREEN if (self.needed == 2 and j == 0) else MAGENTA if self.needed == 2 else BLUE
            cv2.circle(image, self.toScreen(point), int(6 * k), color, -1, cv2.LINE_AA)
        if len(points) == 2:
            cv2.line(image, self.toScreen(points[0]), self.toScreen(points[1]), GREEN, max(1, int(2 * k)), cv2.LINE_AA)
        if frame_index in self.clicks and self.clicks[frame_index] == [] and not self.pending:
            cv2.putText(image, 'not visible', (int(20 * k), int(40 * k)), FONT, 1.0 * k, RED, max(1, int(2 * k)), cv2.LINE_AA)
        return np.vstack([self.banner(), image])

    def banner(self):
        k = self.ui
        banner = np.full((self.banner_height, self.display_size[0], 3), 245, np.uint8)
        frame_index = self.frames[self.position]
        clicked = sum(1 for f in self.frames if f in self.clicks)
        if self.needed == 2:
            what = 'click the HEAD' if len(self.pending) == 0 else 'now click the TAIL'
        else:
            what = 'click the CENTER of the animal'
        title = '{}   (frame {} of {}, {:.2f} s)'.format(what, frame_index + 1, len(self.times), self.times[frame_index])
        cv2.putText(banner, title, (int(14 * k), int(32 * k)), FONT, 0.85 * k,
                    GREEN if len(self.pending) == 0 else MAGENTA, max(1, int(2 * k)), cv2.LINE_AA)
        progress = '{} of {} frames done'.format(clicked, len(self.frames))
        size = cv2.getTextSize(progress, FONT, 0.6 * k, max(1, int(k)))[0][0]
        cv2.putText(banner, progress, (self.display_size[0] - size - int(14 * k), int(30 * k)), FONT, 0.6 * k,
                    DARK, max(1, int(k)), cv2.LINE_AA)
        keys = 'b = back    r = redo    x = not visible    z = zoom' + (' ({:g}x)'.format(self.zoom) if self.zoom > 1 else '') + \
               '    m = measure on this frame    q = quit (clicks kept)'
        cv2.putText(banner, keys, (int(14 * k), int(60 * k)), FONT, 0.55 * k, DARK, max(1, int(k)), cv2.LINE_AA)
        if self.message:
            cv2.putText(banner, self.message, (int(14 * k), int(86 * k)), FONT, 0.55 * k, RED, max(1, int(k)), cv2.LINE_AA)
        elif self.measure_frame is not None:
            cv2.putText(banner, 'measuring on frame ' + str(self.measure_frame + 1), (int(14 * k), int(86 * k)),
                        FONT, 0.55 * k, BLUE, max(1, int(k)), cv2.LINE_AA)
        return banner

    def toScreen(self, point):
        left, top, s = self.view
        return (int(round((point[0] - left) * s)), int(round((point[1] - top) * s)))

    def lastCenter(self):
        '''
        where to zoom in: the last clicked frame before this one (so the view stays put while
        clicking head and tail), else this frame's clicks, else the middle
        '''
        previous = [f for f in self.frames[:self.position] if self.clicks.get(f)]
        if previous:
            return center(self.clicks[previous[-1]])
        frame_index = self.frames[self.position] if self.position < len(self.frames) else None
        if self.clicks.get(frame_index):
            return center(self.clicks[frame_index])
        if self.pending:
            return self.pending[0]
        return (self.frame_width / 2, self.frame_height / 2)

    def autoZoom(self, body_lengths=AUTO_ZOOM_LENGTHS):
        '''
        head and tail: zoom in so the view is about body_lengths (2.5) of the animal tall, using
        the body length from the last frame clicked; only once, so a zoom chosen with z is kept
        '''
        if self.auto_zoomed or self.needed != 2:
            return
        clicked = [f for f in self.frames if len(self.clicks.get(f) or []) == 2]
        if not clicked:
            return
        head, tail = self.clicks[clicked[-1]]
        length = float(np.hypot(head[0] - tail[0], head[1] - tail[1]))
        self.auto_zoomed = True
        if length < 1:
            return
        wanted = self.display_size[1] / (self.scale * body_lengths * length)
        wanted = min(round(wanted, 1), max(ZOOMS))
        if wanted >= 1.2:
            self.zoom = wanted
            self.message = 'zoomed in {:g}x on the animal (z to change)'.format(self.zoom)

    # ---- input
    def onMouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.position >= len(self.frames):
            return
        y = y - self.banner_height
        if y < 0:
            return
        left, top, s = self.view
        self.pending.append([round(left + x / s, 1), round(top + y / s, 1)])
        self.message = ''
        self.confirm_quit = False
        if len(self.pending) == self.needed:
            self.clicks[self.frames[self.position]] = self.pending
            self.pending = []
            self.save()
            self.move(1)
            self.autoZoom()
        self.redraw = True

    def move(self, step):
        self.pending = []
        self.position = min(max(self.position + step, 0), len(self.frames))

    def run(self):
        ''' returns True when every frame has been clicked (or marked not visible) '''
        if self.position >= len(self.frames):
            return True
        cv2.namedWindow(self.window)
        placeWindow(self.window)
        cv2.setMouseCallback(self.window, self.onMouse)
        self.redraw = True
        while True:
            if self.position >= len(self.frames):
                cv2.destroyWindow(self.window)
                cv2.waitKey(1)
                return True
            if self.redraw:
                cv2.imshow(self.window, self.picture())
                self.redraw = False
            key = cv2.waitKey(30) & 0xFF
            if key == 255:
                # window closed with the mouse
                if cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) < 1:
                    return False
                continue
            self.redraw = True
            if key != ord('q'):
                self.confirm_quit = False
            if key in (ord('b'), 8, 127):  # back
                self.message = ''
                if self.pending:
                    self.pending = []
                else:
                    self.move(-1)
                    self.clicks.pop(self.frames[self.position], None)
                    self.save()
            elif key == ord('r'):
                self.pending = []
                self.clicks.pop(self.frames[self.position], None)
                self.save()
            elif key == ord('x'):
                self.clicks[self.frames[self.position]] = []
                self.save()
                self.move(1)
            elif key == ord('z'):
                self.zoom = next((z for z in ZOOMS if z > self.zoom), 1)  # next level up, after 8x back to 1x
                self.auto_zoomed = True
                self.message = ''
            elif key == ord('m'):
                self.measure_frame = self.frames[self.position]
                self.message = 'the animal will be measured on this frame'
                self.save()
            elif key == ord('q'):
                if self.confirm_quit:
                    cv2.destroyWindow(self.window)
                    cv2.waitKey(1)
                    return False
                self.confirm_quit = True
                self.message = 'press q again to stop (the clicks so far are kept)'

#### from clicks to a path ####################################################

def center(points):
    return [float(np.mean([p[0] for p in points])), float(np.mean([p[1] for p in points]))]

def pathFromClicks(times, frames, clicks, mode):
    '''
    a row for every frame: positions filled in between the clicked frames
    (straight lines, by time), tracking status, and for head and tail clicks,
    the body length, the head position and the direction the head points
    '''
    clicked = [f for f in frames if clicks.get(f)]
    n = len(times)
    df = pd.DataFrame({'times': times})
    if len(clicked) == 0:
        df['xcoords'] = np.nan
        return df
    t = times[clicked]

    def fill(values):
        return np.interp(times, t, values)  # held constant before the first / after the last click

    centers = np.array([center(clicks[f]) for f in clicked])
    df['xcoords'] = np.round(fill(centers[:, 0]), 1)
    df['ycoords'] = np.round(fill(centers[:, 1]), 1)
    df['areas'] = np.nan
    if mode == 'headtail':
        head = np.array([clicks[f][0] for f in clicked], dtype=float)
        tail = np.array([clicks[f][1] for f in clicked], dtype=float)
        hx, hy, tx, ty = fill(head[:, 0]), fill(head[:, 1]), fill(tail[:, 0]), fill(tail[:, 1])
        df['lengths'] = np.round(np.hypot(hx - tx, hy - ty), 1)
    else:
        df['lengths'] = np.nan
    df['widths'] = np.nan

    # status: ok between clicked frames; lost before the first / after the last click,
    # and between the clicked frames on either side of a frame marked not visible
    status = np.array(['ok'] * n, dtype=object)
    status[:clicked[0]] = 'lost'
    status[clicked[-1] + 1:] = 'lost'
    for f in frames:
        if f in clicks and clicks[f] == []:
            before = [c for c in clicked if c < f]
            after = [c for c in clicked if c > f]
            status[(before[-1] + 1) if before else 0:(after[0]) if after else n] = 'lost'
    df['tracking_uncertainty_0'] = status != 'ok'
    df['tracking_status'] = status
    df['tracked_by'] = 'clickerTracker'  # so analyzeTrack does not check it like an autoTracker track

    if mode == 'headtail':
        # body bearing as in autoTracker: direction the head points, 0 = up, 90 = right
        df['body_bearing'] = np.round(np.degrees(np.arctan2(hx - tx, -(hy - ty))) % 360, 1)
        df['head_x'] = np.round(hx, 1)
        df['head_y'] = np.round(hy, 1)
        head_from = np.array(['interpolated'] * n, dtype=object)
        head_from[clicked] = 'clicked'
        df['head_from'] = head_from
    return df

def bestFrame(df, clicker):
    ''' a clicked frame to measure on: the animal stretched out (head and tail), or the middle one '''
    clicked = [f for f in clicker.frames if clicker.clicks.get(f)]
    if clicker.mode == 'headtail' and len(clicked) > 2:
        lengths = df['lengths'].values[clicked]
        target = np.percentile(lengths, 90)
        return clicked[int(np.argmin(np.abs(lengths - target)))]
    return clicked[len(clicked) // 2]

def hasTracking(excel_file):
    try:
        return 'xcoords' in gaitFunctions.readExcel(excel_file, sheet_name='pathtracking', nrows=0).columns
    except Exception:
        return False

def writePathtracking(excel_file, df):
    with gaitFunctions.excelWriter(excel_file, engine='openpyxl', if_sheet_exists='replace', mode='a') as writer:
        df.to_excel(writer, index=False, sheet_name='pathtracking')

#### saving clicks as you go ##################################################

def saveClicks(clicks_file, num_frames, interval, mode, frames, clicks, measure_frame):
    with open(clicks_file, 'w') as f:
        json.dump({'num_frames': num_frames, 'interval': interval, 'mode': mode, 'frames': frames,
                   'clicks': {str(k): v for k, v in clicks.items()}, 'measure_frame': measure_frame}, f)

def loadClicks(clicks_file):
    if not os.path.exists(clicks_file):
        return None
    try:
        with open(clicks_file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

if __name__ == "__main__":
    if len(sys.argv) > 1:
        movie_file = sys.argv[1]
    else:
        movie_file = gaitFunctions.selectFile(['mp4', 'mov'])
    print('Movie is ' + movie_file)
    main(movie_file)
