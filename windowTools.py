#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Small helpers for the OpenCV windows (frameStepper, clipMarker):
    screenSize()   size of the screen (in points)
    windowSpace()  room for a window's content (in points): the screen less the menu
                   bar, the Dock and the title bar, so a window can fill it
    placeWindow()  put a window at the top left of that space
    uiScale()      pixels per point (2 on a Mac Retina screen): OpenCV shows one image
                   pixel per screen pixel, so images are drawn this much bigger
    fitWidth()     resize a strip drawn in points to the screen's pixels
    wrapText()     split text into lines that fit a width
"""

import os
import subprocess
import sys
import cv2

import re
import numpy as np

_screen = None
_scale = None

def macDisplay():
    '''
    ((width, height) in points, pixels per point) of the main display on a Mac, or None.
    From system_profiler: "Resolution: 3024 x 1964 Retina" and "UI Looks like: 1512 x 982"
    '''
    if sys.platform != 'darwin':
        return None
    try:
        out = subprocess.run(['system_profiler', 'SPDisplaysDataType'], capture_output=True,
                             text=True, timeout=15).stdout
    except Exception:
        return None
    pixels = re.search(r'Resolution:\s*(\d+)\s*x\s*(\d+)', out)
    looks = re.search(r'UI Looks like:\s*(\d+)\s*x\s*(\d+)', out)
    if not pixels:
        return None
    pixel_size = (int(pixels.group(1)), int(pixels.group(2)))
    point_size = (int(looks.group(1)), int(looks.group(2))) if looks else pixel_size
    return point_size, max(1.0, pixel_size[0] / point_size[0])

def uiScale():
    '''
    screen pixels per point: 2 on a Retina Mac, otherwise 1.
    Set the environment variable UI_SCALE (e.g. 2) to choose it yourself.
    '''
    global _scale
    if _scale is None:
        try:
            _scale = float(os.environ['UI_SCALE'])
        except (KeyError, ValueError):
            mac = macDisplay()
            _scale = mac[1] if mac else 1.0
    return _scale

def fitWidth(image, width, scale):
    ''' resize a strip drawn in points (banner, timeline) to the screen's pixels '''
    if scale == 1 and image.shape[1] == width:
        return image
    return cv2.resize(image, (width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)

def screenSize(default=(1440, 900)):
    '''
    (width, height) of the screen, in points.
    Set the environment variable SCREEN_SIZE (e.g. 1920x1080) to choose it yourself.
    On a Mac, from system_profiler; otherwise from tkinter (run in a separate process
    so it can't upset the OpenCV windows).
    '''
    global _screen
    if _screen is not None:
        return _screen
    setting = os.environ.get('SCREEN_SIZE', '')
    if 'x' in setting:
        try:
            _screen = tuple(int(v) for v in setting.lower().split('x')[:2])
            return _screen
        except ValueError:
            pass
    mac = macDisplay()
    if mac:
        _screen = mac[0]
        return _screen
    try:
        code = 'import tkinter as t; r = t.Tk(); r.withdraw(); print(r.winfo_screenwidth(), r.winfo_screenheight())'
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10).stdout.split()
        _screen = (int(out[0]), int(out[1]))
    except Exception:
        _screen = default
    return _screen

_visible = None
TITLE_BAR = 30  # points: height of a window's title bar, plus a little room

def macVisibleFrame():
    '''
    The part of the main screen not covered by the menu bar or the Dock, on a Mac:
    (left, bottom, width, height) in points, measured from the bottom-left corner of
    the screen (so bottom = height of a Dock at the bottom), or None.
    '''
    if sys.platform != 'darwin':
        return None
    code = ('ObjC.import("AppKit"); var v = $.NSScreen.mainScreen.visibleFrame; '
            '[v.origin.x, v.origin.y, v.size.width, v.size.height].join(" ")')
    try:
        out = subprocess.run(['osascript', '-l', 'JavaScript', '-e', code], capture_output=True,
                             text=True, timeout=10).stdout.split()
        values = [int(round(float(v))) for v in out]
        return tuple(values) if len(values) == 4 and values[2] > 0 and values[3] > 0 else None
    except Exception:
        return None

def visibleArea():
    '''
    (left, bottom, width, height) in points of the screen space a window can use
    (on a Mac: without the menu bar and the Dock). Elsewhere, or if that can't be
    found: the whole screen less 110 points of height, as before.
    '''
    global _visible
    if _visible is None:
        mac = None if 'SCREEN_SIZE' in os.environ else macVisibleFrame()
        if mac:
            _visible = mac
        else:
            width, height = screenSize()
            _visible = (0, 0, width, height - 110 + TITLE_BAR)
    return _visible

def windowSpace():
    ''' (width, height) in points available for the CONTENT of a window (the image shown) '''
    left, bottom, width, height = visibleArea()
    return width - 30, height - TITLE_BAR

def placeWindow(name):
    '''
    Put an OpenCV window at the top left of the usable screen space.
    On a Mac, OpenCV measures the window position from the top of the space above
    the Dock, not from the top of the screen, so the window lands lower by the height
    of the Dock: move it up by that much. Set WINDOW_Y (points) to place it yourself.
    '''
    left, bottom, width, height = visibleArea()
    try:
        y = int(os.environ['WINDOW_Y'])
    except (KeyError, ValueError):
        y = -bottom if sys.platform == 'darwin' else 0
    cv2.moveWindow(name, left + 5, y)

def wrapText(text, width, scale, thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    '''
    lines of text that fit within width pixels. Breaks between groups separated by
    3 or more spaces (like "d = down   u = up") when it can, otherwise between words.
    '''
    fits = lambda s: cv2.getTextSize(s, font, scale, thickness)[0][0] <= width
    if fits(text):
        return [text]
    groups = [g.strip() for g in text.split('   ') if g.strip()]
    lines, line = [], ''
    for group in groups:
        candidate = (line + '     ' + group) if line else group
        if fits(candidate):
            line = candidate
            continue
        if line:
            lines.append(line)
        if fits(group):
            line = group
            continue
        line = ''  # a group too long for one line: break it between words
        for word in group.split():
            candidate = (line + ' ' + word) if line else word
            if fits(candidate) or not line:
                line = candidate
            else:
                lines.append(line)
                line = word
    if line:
        lines.append(line)
    return lines
