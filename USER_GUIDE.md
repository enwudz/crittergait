# mycode: Animal Tracking & Gait Analysis — User Guide

*Last updated Nov 28, 2026*

## What this code does

The code takes videos of walking animals (mostly tardigrades, plus insects, tetrapods and humans) and measures two things: how the whole animal moves (path, speed, turns, stops) and how each leg moves (when each foot goes down and up, and how the legs are coordinated). It is the continuation of the published `gait` repository, copied here in Oct 2024.

Two scripts do the actual tracking:

- **autoTracker.py** tracks the whole animal automatically. It finds the animal in every frame by subtracting the background.
- **frameStepper.py** tracks the legs by hand. You step through frames and press a key each time a foot touches down or lifts up.

Everything else prepares the video for those two scripts, analyzes what they record, or makes plots and movies.

## Setup

- Python 3 with `opencv-python`, `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn` and `openpyxl`. Making movies from frames also needs `ffmpeg`.
- Run the scripts from inside the folder that holds your movies. They search the current folder (`*.mov`, `*.mp4`, `*.xlsx`), so the code folder needs to be on your `PYTHONPATH`, or you call the scripts by their full path.
- Most scripts take a movie as an argument (`python autoTracker.py clip.mov`). With no argument, they list the movies in the folder and ask you to choose.

## The core idea: one clip, one Excel file

Each movie clip gets an Excel workbook with the same name (`clip.mov` → `clip.xlsx`). Each stage of the pipeline reads earlier sheets and adds its own, so the workbook holds the complete record for that clip.

| Sheet | Written by | Contents |
| --- | --- | --- |
| `identity` | timeStamper / initializeClip | initials, species, treatment, individual, fps, #frames, size; guessed from the filename, so edit it if the guess is wrong |
| `pathtracking` | autoTracker or clickerTracker, then analyzeTrack | per-frame time, x, y, area, length, width, tracking uncertainty; analyzeTrack then adds smoothed coordinates, speed, bearings, stops and turns |
| `path_stats` | analyzeTrack | clip summary: scale, body size, distance, speed, explore index, # turns and stops, cruise bouts and their timing |
| `steptracking_<start>-<end>` | frameStepper | foot-down and foot-up times for each leg in one cruise bout |
| `step_timing`, `step_stats`, `gait_styles` | analyzeSteps | per-step kinematics (stance, swing, duty factor, offsets), per-leg averages, and the gait style in every frame |
| `coordination` | coordination.py | inter-leg coordination measures |

The number of legs comes from the species in the identity sheet: 2 for human or biped, 4 for tetrapods, 6 for insects, and 8 for tardigrades and spiders (also 8 when the species is unknown). Legs are named L1, R1, L2, R2 … from front to back.

## The pipeline, in order

The easiest way to run it is **trackBatch.py** (`python trackBatch.py` in the folder with your clips). Its menu stays open until you press **q**:

- **The menu:** steps are grouped by stage. Each shows how many clips are done (e.g. `2 of 4 done`), and the menu suggests the next step.
- **Status:** **s** shows a table of every clip (tracked, analyzed, measured, steps, steps analyzed). `python trackBatch.py status` prints the same table and stops.
- **Choosing clips:** the list marks clips that are done (✓) or need an earlier step first. Then **n** = every clip not done yet, **a** = all, **3**, **2-5**, **5-**, **1,3,7**, or Enter to go back. Clips that aren't ready for a step are skipped with a note. A typing mistake just asks again.
- **Questions up front:** for autoTracker it asks once at the start (redo or skip tracked clips, playback, scale), then runs without stopping.
- **Problems:** if a clip fails, or its movie file can't be read, the batch carries on. A summary at the end lists any problems, and every run is recorded in `trackBatch_log.txt`. Ctrl-C stops the batch and goes back to the menu.
- **One-off tools:** **8** (frameStepper) asks for one clip. **p** opens plotClip for every analyzed clip in one window.

| # | Script | What it does |
| --- | --- | --- |
| 1 | timeStamper | For each raw video, creates the Excel file and a copy of the video with the time stamped on each frame. Moves the files into `original_videos/` and `timestamped_videos/`. **You then watch the time-stamped video and type clip start/end times into the 'clip times' sheet, plus a 'nice image' time to use for measurement.** |
| 2 | splitMovie | Cuts the clips out of each original video. Drops clips shorter than 2.5 s and runs initializeClip on each one. Skips any video that has only one clip. |
| 3 | grabCritter | Optional. Opens the 'nice' frame, asks you to draw a line from tail to head, then rotates and crops the image. Saves it to `cropped_images/` with the body length (µm) in the filename. |
| 4 | autoTracker (+ analyzeTrack) | Automatic whole-animal tracking (details below). trackBatch runs analyzeTrack immediately afterward. |
| 5 | batchclipManualMeasurements | Manual length and width measurement, stored in `path_stats`. |
| 6 | analyzeTrack | Smooths the path (filtfilt) and works out speed, bearing, stops, turns, cruise bouts and the explore index. Default thresholds: a **stop** is moving less than 0.03 body lengths in 0.3 s (from 0.1 body lengths/s); a **turn** is a change of at least 28° in 0.3 s; a **cruise bout** is at least 3 s with no stop or turn. Asks for a scale (from a micrometer image, a `*scale.txt` file, or typed in) the first time. Cruising can be defined for a **group** of animals (below). |
| 7 | plotClip | All plots for a clip in **one window**. Click the buttons on the left or press **1–9, 0** to change the plot, and use **←/→** or the buttons to move between clips. **s** saves the current plot and **a** saves all of them, to `plots/<clip>_<plot>.png`. Run `python plotClip.py` to browse every tracked clip in the folder, or `python plotClip.py all save` to save every plot for every clip without opening a window. Plots that need step data are greyed out until you've run frameStepper and analyzeSteps. |
| 8 | clickerTracker | Fallback when autoTracker fails: you click the animal every Nth frame and it fills in the frames between. |
| 9 | frameStepper | Manual leg tracking (details below). |
| 10 | analyzeSteps | Turns up/down times into step kinematics and gait styles. |

After all the clips are processed:

- **combineClips.py** merges every clip workbook in the folder into one file, with sheets for `path_summaries`, `step_timing`, `step_summaries`, `gait_summaries` and `gait_speeds`.
- **compareGroups.py** plots comparisons between treatments or individuals from that combined file.
- **combineCoordination.py** adds coordination measures to the combined file.

### Group definition of cruising (analyzeTrack)

**Standard definition:** a cruise bout is at least 3 s with no stops and no turns.

**Group definition**, for a folder of animals: a cruise bout is at least 3 continuous seconds at or above **80% of the average speed of the active individuals in the group**, with no stops and no turns. It's calculated like this:

1. **Standard analysis:** every clip is analyzed the standard way first.
2. **Pool by animal:** clips of the same animal are pooled, using the date-sample-tardigrade part of the name.
3. **Each animal's average speed:** body lengths/s, over the frames when it isn't stopped.
4. **Active animals:** those that moved at least 1 body length in total, along the smoothed path over all their clips. This means very slow animals still count.
5. **Cruise speed:** 80% of the mean of the active animals' averages.
6. **Re-analysis:** every clip is analyzed again with that cruise speed. Speed is measured over the same 0.3 s windows used to find stops.

**Running it:** in trackBatch, choose **6** (analyzeTrack), choose the clips (**a** for the whole folder), then **g**. From the command line, run `python analyzeTrack.py group` in the folder.

**What it saves:**
- **`cruise_speed.txt`:** the cruise speed. Every later analyzeTrack run in that folder uses it, including the automatic run after autoTracker. Delete it to go back to the standard definition.
- **`group_cruise_speed.xlsx`:** a summary, plus a table of every individual (clips, distance moved in body lengths, % of frames moving, average speed while moving, active or not). Useful for methods.
- **For each clip:** `path_stats` records the `cruise definition` and `cruise speed threshold`, and `pathtracking` has a `too_slow` column (frames below the cruise speed).

If you add clips to the folder later, run the group step again, because the group average will change.

## autoTracker.py, in detail

*Rewritten Nov 2026.*

**Run:** `python autoTracker.py clip.mov [threshold|auto] [false] [noanalyze]`, or step 4 in trackBatch.
- `auto` (the default) chooses the pixel threshold from each video; give a number to set it yourself.
- `false` turns off the playback at the end.
- `noanalyze` skips analyzeTrack, which otherwise runs automatically after tracking.

From Python: `autoTracker.main(clip, difference_threshold='auto', showTracking=True, animal_area=None, animal_xy=None, analyze=True, redo='ask')`.

**In trackBatch,** all the questions come up front: redo or skip clips that are already tracked, whether to play back each clip, and the scale if there's no `scale.txt` or micrometer image. The scale is saved as `scale.txt` (`1 mm=1234`), which analyzeTrack reads. After that, the batch runs without stopping. With playback off, it also doesn't ask you to click on the animal.

**How it works:**

1. **Background.** The per-pixel *mode* of 100 frames spaced evenly through the clip, saved as `background_images/<clip>_background.png` and reused on later runs (delete it to rebuild). Frames are first brought to the same overall brightness, so light changes during the clip don't make a patchy background. Mode beats median for grainy animals like tardigrades: a pixel under the animal keeps changing value, so the empty-background value stays the most common one.
2. **Brightness matching.** Each frame's overall brightness is matched to the background before comparing, so lamp drift or flicker isn't mistaken for movement.
3. **Half size.** Frames at least 720 px high or wide are processed at half size (`detection_scale`). This is about 3.5× faster for this step, gives the same position within about 1 px, and results are saved in full-size pixels.
4. **Pixel threshold** (if `auto`). On 20 sample frames it tries thresholds from 4 to 80. *Low* is where noise stops adding extra objects; *high* is the last threshold before the animal starts breaking up. It uses the geometric middle (about 3 s).
5. **Find objects (pass 1).** For every object in every frame: centroid, area, length, width, body-axis angle, and whether it touches the edge of the picture. Progress is printed.
6. **Learn the animal's size** from the video (median of the largest object in each frame), so this works for any species. Override it with `animal_area`.
7. **Choose the animal (pass 2).** Only objects from 1/3× to 3× the animal's area count, so specks are ignored. It picks the path over the whole clip with the best combination of right size, small moves, and movement along the body axis. Walking animals move along their body axis and drifting debris usually doesn't. If another animal-sized object is present and playback is on, it asks you to click on the animal; `animal_xy=(x, y)` does the same without asking.
8. **Merged with debris.** In frames where the object is much bigger than usual, the position is filled in from the frames before and after.
9. **Head.** While the animal moves, the head is the end pointing the way it's going; while it's stopped, the head direction carries over from the previous frame.
10. **Save, then analyze.** Results go to the `pathtracking` sheet, then analyzeTrack runs.
11. **Playback** (if on) comes after the analysis. It shows the track, labels **stop** and **turn** frames, and puts red rings on flagged frames. The arrow showing which way the animal is heading appears only during cruise bouts (at least 3 s of walking with no stops or turns, the same bouts frameStepper uses). Without analyzeTrack, the arrow appears only while the animal is moving.

**Output** (`pathtracking` sheet):

| column | meaning |
| --- | --- |
| `times, xcoords, ycoords, areas, lengths, widths` | as before (centroid and size in pixels) |
| `tracking_uncertainty_<threshold>` | True if the frame is not ok |
| `tracking_status` | ok, lookalike, ambiguous, size, edge, jump or lost (below) |
| `body_bearing` | direction the head points, same convention as `bearings` (0 = up in the picture, 90 = right) |
| `head_x, head_y` | position of the front end |
| `head_from` | `moving` (from movement), `carried` (from the previous frame) or `unknown` (the animal never moved, so head and tail may be swapped) |

analyzeTrack keeps all of these columns when it adds its own.

**Tracking confidence** is the percentage of frames whose status is `ok`:

| status | meaning |
| --- | --- |
| lookalike | another animal-sized object is somewhere in the frame, so the track *might* be on the wrong object (no longer counted once you've clicked on the animal or given `animal_xy`) |
| ambiguous | another animal-sized object is within one body length |
| size | the object is much bigger or smaller than this animal usually is (tolerance learned from the clip, at least ±25%); if bigger, the position is interpolated |
| edge | the animal touches the edge of the picture, so it's partly out of view and its position and size are off |
| jump | the animal moved more than half a body length in one frame |
| lost | no animal-sized object was found; the position is interpolated |

**Testing changes:** `python testAutoTracker.py clip.mp4` takes a clip that tracks cleanly and makes nine harder versions of it: specks, an animal-sized lookalike far away, a lookalike crossing the animal, low contrast, high contrast, noise, flicker, and the animal walking out of view. It checks that the track stays on the animal and that frames are flagged when they should be. It takes about 2 minutes for a 5-second clip; add `keep` to keep the test videos. Run it after changing autoTracker.

**Limits:**

- If the animal barely moves during the clip, it can end up in the background.
- When debris lies on the animal for a long time, the interpolated positions are only a straight-line guess.
- The heading check is no help while the animal is stopped, or if debris drifts along its own long axis.
- A nearly white background can't show the animal if the light gets brighter, because it saturates.

## frameStepper.py, in detail

**Run:** `python frameStepper.py clip.mov [resize%]`, or step 9 in trackBatch, which resizes to 200%. You must run autoTracker and analyzeTrack first, because the script needs the cruise bouts from `path_stats`.

**Workflow:**

1. It looks for a folder of PNG frames: `<clip>*_rotacrop` (rotated and cropped by rotaZoomer, with the animal facing up) first, then `<clip>*_frames` (plain frames). Frame filenames end in the time in ms, and that is where the recorded times come from.
2. If no folder exists, it asks whether to save frames from the **w**hole movie or only the **c**ruise bouts, and whether to save them **r**otated/cropped or **u**nprocessed.
3. If there is more than one cruise bout, you choose one. Its data go in the sheet `steptracking_<start>-<end>`, using whole seconds.
4. You choose a leg from the list of legs not yet tracked, step through the frames, and mark events.
5. The data are saved after each leg. When all the legs are done, you can redo any of them.

**Keys** (click into the image window first):

| Key | Action |
| --- | --- |
| n / p | next / previous frame |
| f | forward 5 frames |
| b / e | beginning / end |
| d | foot **down** (start of stance) |
| u | foot **up** (start of swing) |
| x | undo the last d/u |
| q or Esc | finish this leg |

Pressing d twice in a row (or u twice) is ignored, so the states must alternate. On exit, `qcDownsUps` warns about any up/down sequence that does not alternate. A leg with no marks is saved as down at 0 and up at the end of the clip.

**Saved format:** two columns, `leg_state` (for example `L1_down`) and `times` (seconds, separated by spaces).

**Known issues (things to improve):**

- A clip with **no cruise bouts** crashes the script, because it tries to split an empty 'cruise bout timing'. The 'track whole movie' branch is never reached. Workaround: `analyzeTrack.main(clip, all_cruise=True)`.
- If a bout ends at or after the last saved frame, finding the end frame fails with an IndexError. The final frame of each bout is also left out.
- Sheet names use whole seconds, so two bouts that start and end in the same seconds would overwrite each other.
- Pressing **p** on the first frame wraps around to the last frame. Pressing **x** with nothing left to undo can crash.
- Redoing a leg replaces all of its data. There is no way to edit a single step.
- When data are reloaded, the times are read back as one string, not a list. This only works because the string round-trips unchanged.
- The window is destroyed and recreated on every keypress, which is slow and flickers.
- You have to look up every leg in a separate pass through the frames.

## Script inventory

This is based on what imports what and how recently each script was updated. It is not based on records of what you actually run, so check the last group before deleting anything.

**Core pipeline (run through trackBatch):** timeStamper, splitMovie, grabCritter, autoTracker, analyzeTrack, batchclipManualMeasurements, plotClip, clickerTracker, frameStepper, analyzeSteps, plus combineClips and compareGroups.

**Shared libraries (not run directly):** gaitFunctions (about 4,200 lines; almost every script depends on it), initializeClip, plotStyles, measureImage, manualCritterMeasurement, and rotaZoomer (which also runs on its own to make videos where the animal stays fixed).

**Newer coordination analysis and modeling (2025–26):** coordination, combineCoordination, stepSimulator (simulates stepping from duty factor and ipsilateral/contralateral offsets), griddedICPs, and the notebooks *Coordination Quantification* and *Visualize Coordination*.

**Figures and movies:** demoTracking (path overlay on video), legAnimator, boxWalker and walkaPalooza (animations of gait style and leg state), makeMovieFromImages (an ffmpeg wrapper), and the notebooks *side by side movie*, *makeTardiPlots* and *comparison plots*.

**Probably superseded or one-off (candidates to archive):**

- saveFramestimeStamper.py and saveFramesSplitMovie.py: older versions of timeStamper and splitMovie.
- runClip.py: the driver used before trackBatch; almost every line is commented out.
- retrack.py: has one test filename hard-coded.
- legacyStepTracking.py: a one-time conversion of old single-sheet step data into per-bout sheets.
- batchRename.py: the search and replace strings are hard-coded.
- batchMeasurement.py: measures still images; batchclipManualMeasurements now does this job.
- cruiseSummaries.py: chooses the best cruise bouts across clips.
- qcStepTracking.py: compares two rounds of step tracking. It imports `scipy.stats.stats`, which newer SciPy versions have removed.

**Minor bug in trackBatch:** typing anything other than a number at the first menu crashes it, because the error message refers to a variable that was never set.
