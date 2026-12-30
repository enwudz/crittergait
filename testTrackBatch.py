#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests of the parts of trackBatch that decide what is done, and of saving. No videos or windows needed:
it makes small Excel files in a temporary folder. Takes a few seconds.

usage:
    python testTrackBatch.py
"""

import contextlib
import io
import os
import pickle
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

import autoStepper
import clipSummary
import frameStepper
import gaitFunctions
import leg4Engagement
import stepChecker
import trackBatch

CLIP = '20990101-s01-t01_000-010'
LEGS = ['L1', 'R1', 'L2', 'R2', 'L3', 'R3', 'L4', 'R4']

def legMarks(first, stride=1., stance=.6, end=9.5):
    downs = np.round(np.arange(first, end, stride), 3)
    return list(downs), [round(d + stance, 3) for d in downs if d + stance < end]

def makeClip(clip=CLIP, marks=None, species='tardigrade'):
    ''' an Excel file with a path, one tracked bout and its step analysis; marks: {leg: (downs, ups)} to replace '''
    times = np.round(np.arange(1, 221) / 22, 4)
    legs = dict({leg: legMarks(.2 + .1 * i) for i, leg in enumerate(LEGS)}, **(marks or {}))
    steps = pd.DataFrame({'leg_state': [leg + s for leg in legs for s in ['_down', '_up']],
                          'times': [' '.join(str(float(t)) for t in part) for leg in legs for part in legs[leg]]})
    timing = [(leg, d) for leg in legs for d in legs[leg][0][:-1]]
    with pd.ExcelWriter(clip + '.xlsx') as writer:
        for sheet, table in {
                'identity': pd.DataFrame({'Parameter': ['species', 'num_legs'], 'Value': [species, 8]}),
                'pathtracking': pd.DataFrame({'times': times, 'xcoords': 1., 'speed': 50., 'lengths': 100., 'stops': 0}),
                'path_stats': pd.DataFrame({'path parameter': ['body length (pixels)', 'cruise bout timing'], 'value': [100, '0.1-9.9']}),
                'steptracking_0-10': steps,
                'step_timing': pd.DataFrame(timing, columns=['legID', 'DownTime']),
                'step_stats': pd.DataFrame({'leg': LEGS}), 'gait_styles': pd.DataFrame({'frametimes': times})}.items():
            table.to_excel(writer, index=False, sheet_name=sheet)

def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)

def same(a, b):
    ''' the same summary (arrays compared as text) '''
    return repr(sorted(a.items(), key=str)) == repr(sorted(b.items(), key=str))

#### the tests ###############################################################

def testSummaries():
    makeClip()
    movie = CLIP + '.mp4'
    first = clipSummary.get(movie)
    excel = os.path.abspath(CLIP + '.xlsx')
    fast, slow = clipSummary._FastBook, clipSummary._SlowBook
    try:
        import python_calamine
        clipSummary._FastBook = slow
        assert same(first, clipSummary.read(movie, excel)), 'the two Excel readers do not give the same summary'
        assert python_calamine
    except ImportError:
        print('  (python-calamine is not installed: only openpyxl tested)')
    finally:
        clipSummary._FastBook = fast

    # the next launch: from the saved summaries, without opening the Excel file
    clipSummary.save()
    clipSummary._folders.clear()
    read, clipSummary.read = clipSummary.read, None
    try:
        assert same(first, clipSummary.get(movie))
    finally:
        clipSummary.read = read
    # damaged, or from another version of the scripts: read again
    saved = clipSummary._saveFile(os.getcwd())
    other = pickle.load(open(saved, 'rb'))
    other['code'] = 'another version'
    for content in [b'not a pickle', pickle.dumps(other), b'']:
        with open(saved, 'wb') as f:
            f.write(content)
        clipSummary._folders.clear()
        assert same(first, clipSummary.get(movie))
    # an Excel file that cannot be read is reported, and not remembered
    with open('bad.xlsx', 'wb') as f:
        f.write(b'not an Excel file')
    assert clipSummary.get('bad.mp4') is None and len(clipSummary.problems) == 1
    assert trackBatch.clipStatus('bad.mp4')['excel'] and not trackBatch.clipStatus('bad.mp4')['tracked']
    clipSummary.problems.clear()
    os.remove('bad.xlsx')

def testOutOfDate():
    ''' step 8 notices when marks changed, a bout is skipped, or cruise bouts changed '''
    import analyzeSteps
    makeClip()
    movie, excel, sheet = CLIP + '.mp4', CLIP + '.xlsx', 'steptracking_0-10'
    status = lambda: (trackBatch.clipStatus(movie)['steps_current'], trackBatch.outOfDate(movie))
    assert status() == (True, False), 'analyzed before fingerprints were saved'
    # clips analyzed before fingerprints: cruise bouts that changed since, and a results sheet that is missing
    timing = gaitFunctions.readExcel(excel, sheet_name='step_timing')
    timing['UpTime'], timing['cruising_during_step'] = timing.DownTime + .6, True
    autoStepper.writeSheets(excel, {'step_timing': timing})
    assert status() == (True, False), 'all steps are inside the cruise bout'
    stats = gaitFunctions.readExcel(excel, sheet_name='path_stats')
    for bouts in ['0.1-5', None]:
        autoStepper.writeSheets(excel, {'path_stats': stats.assign(value=[100, bouts])})
        assert status() == (False, True), 'steps are called cruising outside the cruise bouts'
    autoStepper.writeSheets(excel, {'path_stats': stats, 'step_timing': timing.assign(cruising_during_step=False)})
    assert status() == (False, True), 'steps inside a cruise bout are called not cruising'
    autoStepper.writeSheets(excel, {'step_timing': timing}, remove=['gait_styles'])
    assert status() == (False, True), 'a results sheet is missing'

    makeClip()
    feet = frameStepper.loadFootData(excel, sheet)
    feet['L2'].remove(feet['L2'][4])
    feet['L2'].remove(feet['L2'][4])
    frameStepper.saveFootData(excel, sheet, feet, LEGS)
    assert status() == (False, True), 'a step was removed'

    stats = gaitFunctions.readExcel(excel, sheet_name='path_stats')
    marks, _ = gaitFunctions.loadUpDownData(excel, sheet)
    code = pd.DataFrame([[sheet, analyzeSteps.marksFingerprint(marks, stats)]], columns=['bout', 'fingerprint'])
    autoStepper.writeSheets(excel, {clipSummary.ANALYSIS_SHEET: code})
    assert status() == (True, False), 'analyzed again'
    leg, t = 'R3', feet['R3'][-1][0]
    feet[leg][-1] = (round(t - .045, 3), feet[leg][-1][1])
    frameStepper.saveFootData(excel, sheet, feet, LEGS)
    assert status() == (False, True), 'the last mark moved'
    autoStepper.writeSheets(excel, {clipSummary.ANALYSIS_SHEET: code})
    feet[leg][-1] = (t, feet[leg][-1][1])
    frameStepper.saveFootData(excel, sheet, feet, LEGS)
    assert status() == (True, False), 'and back'
    stats.loc[1, 'value'] = '0.1-5'
    autoStepper.writeSheets(excel, {'path_stats': stats})
    assert status() == (False, True), 'the cruise bouts changed'

def testShortBout():
    ''' step 8 keeps a clip where a leg has no complete step (short bout), and reports a clip with bad marks '''
    import analyzeSteps
    clip = '20990102-s01-t01_000-010'
    movie, excel = clip + '.mp4', clip + '.xlsx'

    def analyze(marks):
        makeClip(clip, marks)
        path = gaitFunctions.readExcel(excel, sheet_name='pathtracking')
        for column in ['ycoords', 'distance', 'turns', 'areas', 'filtered_bearings']:
            path[column] = 0.
        stats = gaitFunctions.readExcel(excel, sheet_name='path_stats')
        stats.loc[len(stats)] = ['scale', 100]
        autoStepper.writeSheets(excel, {'pathtracking': path, 'path_stats': stats})
        saves, move = [], gaitFunctions._moveIntoPlace
        gaitFunctions._moveIntoPlace = lambda *args: (saves.append(args), move(*args))
        try:
            quiet(analyzeSteps.main, movie)
        finally:
            gaitFunctions._moveIntoPlace = move
        assert len(saves) == 1, 'step 8 should save once'
        return gaitFunctions.readExcel(excel, sheet_name='step_timing')

    timing = ['legID', 'DownTime', 'UpTime', 'gait', 'cruising_during_step']
    everything = analyze({})
    for leg in ['L2', 'R3', 'L3']:
        steps = analyze({leg: ([3.], [1., 6.])})
        others = everything[everything.legID != leg].reset_index(drop=True)
        assert steps[timing].equals(others[timing]), leg + ' has no complete step: the other legs should not change'
        assert {'step_stats', 'gait_styles', clipSummary.ANALYSIS_SHEET} <= set(pd.ExcelFile(excel).sheet_names)
        assert trackBatch.clipStatus(movie)['steps_current'], 'step 8 should not ask for this clip again'
    for bad in [([], []), ([1., 2., 3.], [1.5]), ([3.], [1., 4., 6.])]:
        try:
            analyze({'L2': bad})
        except SystemExit as problem:
            assert 'L2' in str(problem.code)
            assert 'step_timing' not in pd.ExcelFile(excel).sheet_names, 'old results should not stay'
        else:
            raise AssertionError('bad marks should be reported: ' + str(bad))

def testEngagement():
    ''' leg 4: walking, floating (up for a long time), dragging (only very short stances) '''
    short = np.round(np.arange(.5, 9.5, .5), 3)
    for name, marks, expected in [
            ('walking', {}, 'engaged'),
            ('floating', {'L4': ([.3, 8.], [1., 9.]), 'R4': ([.3, 8.], [1., 9.])}, 'floating'),
            ('dragging', {leg: (list(short), [round(t + .0455, 3) for t in short]) for leg in ['L4', 'R4']}, 'dragging'),
            ('no marks', {'L4': ([], []), 'R4': ([], [])}, leg4Engagement.NO_MARKS)]:
        makeClip(marks=marks)
        rows = leg4Engagement.boutTable([CLIP + '.mp4'])
        assert [row['leg 4'] for row in rows] == [expected], name + ': ' + str(rows)
        share = leg4Engagement.notEngagedShare(rows)['20990101-s01-t01']
        assert np.isnan(share) if name == 'no marks' else share == (0 if name == 'walking' else 100)
    # one leg tucked in (one up on the first frame), the other steps just before and after the marks of legs 1-3
    makeClip(marks={'L4': ([.05, 1.1, 9.95], [.6, 1.6]), 'R4': ([], [.05])})
    rows = leg4Engagement.boutTable([CLIP + '.mp4'])
    assert rows[0]['leg 4'] == 'floating', str(rows)
    assert leg4Engagement.inside([.05, 9.95], rows).all(), 'all steps of leg 4 belong to its bout: ' + str(rows)

def testSettings():
    ''' every species gets its own settings, and none is tracked with those of another '''
    for name, row in [('exemplaris', 'H. exemplaris'), ('Minibiotus sp. a', 'Minibiotus'), ('Milnesium_unknown', 'Milnesium'),
                      ('Ramazzottius sp. b1', 'Ramazzottius'), ('Pseudechiniscus sp. a', 'Pseudechiniscus'),
                      ('Echiniscus sp. b', None), ('Diphascon sp. a', 'Diphascon'), ('Macrobiotus sp. a', None),
                      ('Macrobiotus sp. f', 'Macrobiotus sp. f'), ('Macrobiotus_sp._f', 'Macrobiotus sp. f'),
                      ('Macrobiotus sp. f1', None), ('Macrobiotus', None), ('Paramacrobiotus sp. a', None), ('tracking_in_progress', None)]:
        assert autoStepper.rowOf(name) == row, name
    for settings in autoStepper.SPECIES.values():
        assert os.path.exists(settings.model) and (settings.leg4 in ['same', 'by hand'] or
                                                    settings.leg4 in autoStepper.LEG4_MODELS and os.path.exists(settings.leg4))
    folder = os.path.abspath('Minibiotus sp. a')
    os.makedirs(folder, exist_ok=True)
    clip = os.path.join(folder, CLIP + '.mp4')
    assert autoStepper.settingsFor(clip, 'tardigrade')[0] == 'Minibiotus'   # from the folder
    assert autoStepper.settingsFor(clip, 'exemplaris')[0] == 'H. exemplaris'  # the Excel file wins
    try:
        autoStepper.settingsFor(CLIP + '.mp4', 'unknown')
        raise AssertionError('tracked without settings')
    except autoStepper.NoSettings:
        pass
    with open(autoStepper.SPECIES_FILE, 'w') as f:
        f.write('H. exemplaris\n')
    assert autoStepper.settingsFor(CLIP + '.mp4', 'unknown')[0] == 'H. exemplaris'
    os.remove(autoStepper.SPECIES_FILE)

@contextlib.contextmanager
def busyFolder(times):
    ''' the next `times` copies to or from the folder fail, as when OneDrive is busy; waiting takes no time '''
    copy, sleep, left = shutil.copyfile, time.sleep, [times]
    def fail(*args, **kwargs):
        if left[0] > 0:
            left[0] -= 1
            raise TimeoutError(60, 'Operation timed out')
        return copy(*args, **kwargs)
    shutil.copyfile, time.sleep = fail, lambda seconds: None
    try:
        yield
    finally:
        shutil.copyfile, time.sleep = copy, sleep

def testSaving():
    ''' when OneDrive is busy: try again; the window stays open until the marks are saved '''
    makeClip()
    excel, sheet = CLIP + '.xlsx', 'steptracking_0-10'
    with busyFolder(3):
        quiet(autoStepper.writeSheets, excel, {'note': pd.DataFrame({'a': [1]})})
    assert 'note' in gaitFunctions.excelFile(excel).sheet_names

    class Stepper(frameStepper.FrameStepper):   # the window without its pictures
        def __init__(self):
            self.excel_file, self.sheet, self.legs, self.feet = excel, sheet, LEGS, frameStepper.loadFootData(excel, sheet)
            self.unsaved, self.unsaved_checks, self.save_problem, self.message = True, False, '', ''
            self.flags, self.accepted = [], []
    stepper = Stepper()
    stepper.feet['L1'].pop()
    left = len(stepper.feet['L1'])
    with busyFolder(1000):
        assert not quiet(stepper.save) and stepper.unsaved and 'NOT SAVED YET' in stepper.save_problem
    assert len(frameStepper.loadFootData(excel, sheet)['L1']) == left + 1
    assert stepper.save() and not stepper.unsaved and stepper.save_problem == ''
    assert len(frameStepper.loadFootData(excel, sheet)['L1']) == left

    # a file that cannot be opened is a problem, never 'no marks'
    read, sleep = pd.read_excel, time.sleep
    def refuse(*args, **kwargs):
        raise PermissionError(1, 'Operation not permitted')
    pd.read_excel, time.sleep = refuse, lambda seconds: None
    try:
        quiet(frameStepper.loadFootData, excel, sheet)
        raise AssertionError('an unreadable file was taken for one without marks')
    except PermissionError:
        pass
    finally:
        pd.read_excel, time.sleep = read, sleep
    assert frameStepper.loadFootData(excel, 'steptracking_50-60') == {}

def testUndo():
    ''' stepChecker: o takes back every kind of change, one at a time, and what is saved is what is shown '''
    makeClip()
    excel, sheet = CLIP + '.xlsx', 'steptracking_0-10'
    times = np.arange(0, 10, .05)
    stepper = stepChecker.StepChecker(CLIP + '.mp4', excel, sheet, LEGS, times, times, None, None, 100, LEGS)
    marks = {leg: stepper.feet[leg] for leg in ['L1', 'R2']}
    stepper.setChecks([dict(number=i + 1, leg=leg, time=marks[leg][m][0], question='right frame?', done='', seconds=0.)
                       for i, (leg, m) in enumerate([('L1', 2), ('L1', 5), ('R2', 3)])])
    stepper.since = time.time()
    stepper.nextFlag()
    state = lambda: ({leg: list(m) for leg, m in stepper.feet.items() if m}, [c['done'] for c in stepper.checks],
                     stepper.current['number'], stepper.finished, stepper.inserting, stepper.leg, stepper.position)
    press = lambda keys: [stepper.onKey(ord(k)) for k in keys]
    first = state()
    press('o')
    assert state() == first and 'nothing to undo' in stepper.message
    # step back and move the mark, next, delete a mark, skip, all checks done, back, insert a step
    states = []
    for around, key in [('n', 'm'), ('', 'k'), ('', 'x'), ('', 'c'), ('', 'k'), ('', 'c'), ('', 'a'), ('b', 'i'), ('', 'd'), ('nn', 'u')]:
        press(around)
        before = state()
        press(key)
        if state()[:5] != before[:5]:
            states.append((key, before))
    assert {key for key, _ in states} >= set('mkxcaidu'), states
    assert len(states) == len(stepper.history)
    for key, before in reversed(states):
        press('o')
        assert state() == before, key
        assert stepper.message.startswith('undone: ' + stepper.UNDO[key]), stepper.message
    assert state()[0] == first[0] and state()[1] == first[1]
    press('o')
    assert 'nothing to undo' in stepper.message
    assert stepper.save()
    saved = frameStepper.loadFootData(excel, sheet)
    assert {leg: m for leg, m in saved.items() if m} == first[0]
    # a mark added by mistake: gone after undo, also when it was saved in between
    press('k')
    press('nm')
    stepper.save()
    press('o')
    stepper.save()
    assert {leg: m for leg, m in frameStepper.loadFootData(excel, sheet).items() if m} == first[0]

def toyJob(movie, what):
    print('working on ' + movie)
    if what == 'exit':
        raise SystemExit('no path')
    if what == 'ask':
        input('a question')
    if what == 'fail':
        raise ValueError('went wrong')

def testBodyLength():
    ''' a body length by hand (step b) gets its own sheet: leg 4 lengths follow it, path_stats does not change '''
    import leg4Length
    import manualCritterMeasurement as mcm
    clip = '20990103-s01-t01_000-010'
    makeClip(clip)
    movie, excel = clip + '.mp4', clip + '.xlsx'
    assert mcm.bodiesToMeasure([movie]) == [], 'no leg 4 marks: nothing to measure'
    rows = [('L4 beyond crease (body lengths)', .2), ('L4 beyond crease (pixels)', 20.), ('method', 'by hand'),
            ('body length (pixels)', 100.), ('body length from', 'body length'), ('scale (pixels per mm)', 500.)]
    with pd.ExcelWriter(excel, engine='openpyxl', mode='a') as writer:
        pd.DataFrame(rows, columns=['measure', 'value']).to_excel(writer, index=False, sheet_name=leg4Length.SHEET)
    assert mcm.bodiesToMeasure([movie]) == [movie]
    before = {s: gaitFunctions.readSheet(excel, s) for s in ['path_stats', 'pathtracking', 'step_timing']}
    path = pd.DataFrame({'times': [0., .1], 'lengths': 100.})
    quiet(mcm.saveBody, movie, excel, path, 1, np.zeros((200, 200, 3), np.uint8), 80., ((10, 50), (90, 50)), (50, 50), 160)
    for sheet, table in before.items():
        assert table.equals(gaitFunctions.readSheet(excel, sheet)), sheet + ' should not change'
    legs = gaitFunctions.readSheet(excel, leg4Length.SHEET)
    values = dict(zip(legs['measure'], legs['value']))
    assert abs(float(values['L4 beyond crease (body lengths)']) - .25) < 1e-9 and float(values['L4 beyond crease (pixels)']) == 20
    assert mcm.handBodyLength(excel) == 80 and mcm.bodiesToMeasure([movie]) == []

def testMeasuringWindow():
    ''' the close-up shows the whole animal in a clip clicked on its center (no tracked length), and can be moved and zoomed '''
    import cv2
    import clickerTracker
    import manualCritterMeasurement as mcm
    clip = '20990104-s01-t01_000-010'
    makeClip(clip)
    movie, excel = clip + '.mp4', clip + '.xlsx'
    # the animal: a dark bar 652 pixels long, moving up 10 pixels per frame
    head = lambda i: 700 - 10 * i
    def frameAt(movie_file, i):
        frame = np.full((1842, 2456, 3), 230, np.uint8)
        frame[head(i):head(i) + 652, 850:1000] = 20
        return frame
    path = clickerTracker.pathFromClicks(np.arange(41) / 22, [0, 20, 40], {i: [[925, head(i) + 326]] for i in [0, 20, 40]}, 'center')
    assert path['lengths'].isna().all()
    shown, keys, mouse = [], [], {}
    def key(wait):
        action = keys.pop(0) if keys else 's'
        if isinstance(action, str):
            return ord(action)
        for event, point in zip([cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP], [action[0], action[1], action[1]]):
            mouse['do'](event, *point, 0, None)
        return 255
    fakes = dict(namedWindow=lambda *a: None, destroyAllWindows=lambda: None, imshow=lambda w, image: shown.append(image),
                 setMouseCallback=lambda w, do: mouse.update(do=do), waitKey=lambda wait: key(wait) if wait > 1 else 255)
    real, get = {name: getattr(cv2, name) for name in fakes}, mcm.getFrame
    def bar():   # (top, bottom, left, right) of the animal in the picture shown last
        rows, columns = np.nonzero(shown[-1][mcm.BANNER:, :, 0] < 60)
        return rows.min() + mcm.BANNER, rows.max() + mcm.BANNER, columns.min(), columns.max(), shown[-1].shape
    try:
        for name, fake in fakes.items():
            setattr(cv2, name, fake)
        mcm.getFrame = frameAt
        for known in [None, 652.]:   # no length at all: the whole frame. Measured before: a close-up
            if known:
                table = gaitFunctions.readSheet(excel, 'path_stats')
                table.loc[len(table)] = ['manual length (pixels)', known]
                with pd.ExcelWriter(excel, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                    table.to_excel(writer, index=False, sheet_name='path_stats')
            keys[:] = ['s']
            assert quiet(mcm.measureFrames, movie, 20, path, 41, clip) is None
            top, bottom, left, right, shape = bar()
            assert mcm.BANNER < top and bottom < shape[0] - 1, 'the whole animal is in the picture, below the text'
            assert (bottom - top > 300) == bool(known)
            x = (left + right) // 2
            keys[:] = [((x, top), (x, bottom)), '+', '-', 'd', ((left, 500), (right, 500)), 'd']
            (length, width, *_), frame, *_ = quiet(mcm.measureFrames, movie, 20, path, 41, clip)
            assert abs(length - 652) < 8 and abs(width - 150) < 8 and frame == 20, (length, width, frame)
        keys[:] = ['n', 'n', 'b', ((x, 300), (x, 700)), 'd', ((x, 300), (x + 90, 300)), 'd']
        assert quiet(mcm.measureFrames, movie, 20, path, 41, clip)[1] == 20 + mcm.FRAME_STEP
        keys[:] = ['b'] * 9 + ['s']                        # not before the first frame
        assert quiet(mcm.measureFrames, movie, 20, path, 41, clip) is None
        assert mcm.chooseMeasurementFrame(path, 2456, 1842) > 0
    finally:
        mcm.getFrame = get
        for name, function in real.items():
            setattr(cv2, name, function)

def testParallel():
    ''' several clips at once: one that fails does not stop the others '''
    readable, trackBatch.movieReadable = trackBatch.movieReadable, lambda movie: movie != 'broken.mp4'
    try:
        jobs = [('a.mp4', 'ok'), ('b.mp4', 'fail'), ('c.mp4', 'exit'), ('d.mp4', 'ask'), ('e.mp4', 'ok'), ('broken.mp4', 'ok')]
        results = dict(quiet(trackBatch.runParallel, 'test', toyJob, jobs))
    finally:
        trackBatch.movieReadable = readable
    assert results['a.mp4'] == results['e.mp4'] == 'ok', results
    assert results['b.mp4'] == 'ValueError: went wrong' and results['c.mp4'] == 'exited: no path', results
    assert results['d.mp4'].startswith('EOFError') and results['broken.mp4'].startswith('cannot read'), results

def testObjectives():
    ''' one question for a batch of new clips; the scale follows from the objective and the picture size '''
    import builtins
    import analyzeTrack
    import objectives
    animals = ['20990201-s01-t0' + str(i) for i in range(1, 6)]
    clips = [a + times for a in animals for times in ['_000-010.mp4', '_012-020.mp4']]
    asked = []
    def answer(*replies):
        replies = list(replies)
        asked.clear()
        def reply(question=''):
            asked.append(question)
            return replies.pop(0)
        builtins.input = reply
    parse = lambda entry: objectives.parse(entry, animals, '10x')
    assert set(parse('').values()) == {'10x'} and set(parse('4x').values()) == {'4x'}
    assert list(parse('4x 2,5').values()) == ['10x', '4x', '10x', '10x', '4x'] == list(parse('4X 2 5').values())
    assert list(parse('4x 1; 20x 3-4').values()) == ['4x', '10x', '20x', '20x', '10x']
    for wrong in ['2,5', '5x 1', '4x 6', '4x 0', '4x a', '4x 2; 20x 2', 'x', 'y']:
        assert parse(wrong) is None, wrong
    size, ask, here = objectives.pictureSize, builtins.input, os.getcwd()
    os.makedirs('objectives')
    os.chdir('objectives')
    objectives.pictureSize = lambda f: (2456, 1842)
    try:
        answer('2', '4x 2')                              # not clear, so it asks again
        quiet(trackBatch.checkScale, clips)
        assert len(asked) == 2 and 'Filmed at 10x?' in asked[0], asked
        scale = lambda f, stats={}: quiet(analyzeTrack.getScale, stats, f)
        assert scale(clips[0]) == (2036, '1 mm', '10x') and scale(clips[2]) == (820, '1 mm', '4x')
        assert scale(clips[2], {'scale': 1018, 'unit': 'mm'})[0] == 820     # a wrong scale saved before
        assert scale('20990202-s01-t01_000-010.mp4', {'scale': 1018, 'unit': 'mm', 'objective': np.nan}) == (1018, 'mm', '')
        answer()
        quiet(trackBatch.checkScale, clips)                # answered already: no question
        assert not asked
        # a folder with a 20x scale file: Enter means 20x there. A number that fits no objective is not used
        for number, expected in [('4072', 4072), ('1018', 2036)]:
            os.remove('objectives.txt')
            with open('my_scale.txt', 'w') as f:
                f.write('mm=' + number)
            answer('')
            quiet(trackBatch.checkScale, clips)
            assert len(asked) == 1 and scale(clips[0])[0] == expected, (asked, scale(clips[0]))
        # a new clip of an animal that has a scale: no question
        makeClip('20990203-s01-t01_000-010')
        book = pd.read_excel('20990203-s01-t01_000-010.xlsx', sheet_name=None)
        book['path_stats'].loc[len(book['path_stats'])] = ['scale', 820]
        with pd.ExcelWriter('20990203-s01-t01_000-010.xlsx') as writer:
            for sheet, table in book.items():
                table.to_excel(writer, index=False, sheet_name=sheet)
        answer()
        quiet(trackBatch.checkScale, ['20990203-s01-t01_012-020.mp4'])
        assert not asked and scale('20990203-s01-t01_012-020.mp4')[0] == 820
        # an animal filmed at both, with the objective in the names: no question, each clip its own scale, one animal,
        # and its size at 4x is not expected at 10x
        both = ['20990205-s01-t01_4x_000-010', '20990205-s01-t01_10x_000-010']
        answer()
        quiet(trackBatch.checkScale, [b + '.mp4' for b in both])
        assert not asked and [scale(b + '.mp4')[::2] for b in both] == [(820, '4x'), (2036, '10x')]
        assert {gaitFunctions.animalID(b + '.mp4') for b in both} == {'20990205-s01-t01'}
        makeClip(both[0])
        length = lambda name: gaitFunctions.expectedBodySize(name + '.mp4')[0]
        assert length('20990205-s01-t01_4x_012-020') and length(both[1]) is None
        answer('')
        quiet(trackBatch.checkScale, ['20990205-s01-t01_030-040.mp4'])   # not in the name: asked, as usual
        assert len(asked) == 1 and scale('20990205-s01-t01_030-040.mp4')[0] == 2036 and scale(both[0] + '.mp4')[0] == 820
        import initializeClip
        assert initializeClip.parseDashedName(both[0])['time_range'] == '000-010' == initializeClip.parseDashedName('20990205-s01-t01_000-010')['time_range']
        answer()
        # another camera: the scale file, as before; without one, one question for a number
        objectives.pictureSize = lambda f: (1024, 768)
        quiet(trackBatch.checkScale, ['20990204-s01-t01_000-010.mp4'])
        assert not asked and scale('20990204-s01-t01_000-010.mp4') == (1018, 'mm', '')
        os.remove('my_scale.txt')
        answer('783')
        quiet(trackBatch.checkScale, ['20990204-s01-t01_000-010.mp4'])
        assert len(asked) == 1 and scale('20990204-s01-t01_000-010.mp4') == (783, '1 mm', '')
    finally:
        objectives.pictureSize, builtins.input = size, ask
        os.chdir(here)

def main():
    here = os.getcwd()
    folder = tempfile.mkdtemp(prefix='crittergait_test_')
    clipSummary.saveFolder = lambda: os.path.join(folder, 'saved')
    os.chdir(folder)
    try:
        for test in [testSummaries, testOutOfDate, testShortBout, testEngagement, testSettings, testSaving, testUndo, testBodyLength, testMeasuringWindow, testParallel, testObjectives]:
            test()
            print('ok   ' + test.__name__)
    finally:
        os.chdir(here)
        shutil.rmtree(folder, ignore_errors=True)
    print('all tests passed')

if __name__ == '__main__':
    main()
