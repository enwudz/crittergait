# crittergait

Video-based tracking of walking animals, from whole-body paths to individual leg movements.

crittergait follows a walking animal through a video clip and measures its locomotion: path, speed, stops, turns and cruising, then the timing of every step of every leg, step kinematics, interleg coordination and gait styles. It was built for tardigrades, but the tracking learns the animal's size from each video, and the leg analysis works for 2-, 4-, 6- and 8-legged animals.

crittergait is the continuation of [enwudz/gait](https://github.com/enwudz/gait), which holds the code exactly as used in Anderson et al. (2024) (see [Citation](#citation)). Use gait to reproduce that paper, and crittergait for new work.

## What's new since gait

- **Automatic tracking that copes with real videos.**
  - The pixel threshold and the animal's size are learned from each clip.
  - The animal is told apart from drifting debris by its size, smooth path and heading.
  - Each frame is labeled ok, lookalike, ambiguous, size, edge, jump or lost, and the tracking confidence is the percentage of ok frames.
  - Head direction is recorded, and brightness changes are corrected for.
- **Faster:** the background is built in seconds instead of minutes, objects are found at half resolution, and step plots draw about 13× faster.
- **Group definition of cruising:** at least 3 s at or above 80% of the average speed of the active animals in a folder.
- **trackBatch:** one menu for the whole pipeline. It shows what's done for each clip, runs batches without stopping, carries on past failed clips, and keeps a log.
- **plotClip:** every plot for every clip in one window, with buttons and keyboard shortcuts.
- **Marking clips in the video:** `clipMarker.py` suggests where each clip starts (stage still again, animal in view) and ends (animal touches an edge), lets you check and change the clips on a timeline, then cuts them. No more typing clip times into Excel.
- **More preparation tools:** cut videos into clips from saved clip times, crop images of the animal.
- **Measuring by hand on a chosen frame:** one frame per clip is chosen automatically (the animal stretched out, straight and centred) and shown zoomed in for measuring.
- **Faster leg tracking (frameStepper):** frames are read straight from the movie (no folder of saved frames), shown rotated head-up and zoomed in from the tracking data, in one window where holding a key scrolls. A step diagram shows every leg, and **j** jumps to just before the next expected foot-down or foot-up.
- **Choosing bouts for step tracking:** `cruiseSummaries.py` picks cruise bouts so each animal gets up to 20 completed steps while cruising (at least 18), pooled across its clips, choosing the bouts closest to the animal's average speed while moving. trackBatch works through them with frameStepper.
- **Automatic step tracking (autoStepper, stepChecker):** the planned bouts can be tracked automatically. You then check only the marks it was unsure about, plus a few random ones, and approve them before they are used. Each species has its own row of settings, and a species without a row is not tracked.
- **Tracking by clicking:** `clickerTracker.py` clicks head and tail (or center) every 0.5 s in one zoomable window, saves as you go so you can carry on later, and gives the same columns as autoTracker, including head direction.
- **Coordination analysis and step simulation:** `coordination.py`, `stepSimulator.py`.
- **A test for the tracker:** `testAutoTracker.py`.

## Requirements

- Python 3
- `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `opencv-python`, `openpyxl`
- [`ffmpeg`](https://ffmpeg.org/), only for turning saved frames into movies

```bash
pip install numpy pandas scipy matplotlib seaborn opencv-python openpyxl
```

Optional: `pip install python-calamine` makes the first launch of trackBatch in a folder faster (it reads Excel files more quickly). Everything works without it.

The interactive tools open windows, so run them on a computer with a display.

## Quick start

Put the code folder on your `PYTHONPATH` (or call the scripts by their full path), go to a folder of videos, and run:

```bash
python trackBatch.py
```

The menu is in three sections. For each step it shows how many clips (or bouts) are done, and it suggests the next step:

```
══════════════════════════════════════════════════════════════════════

  1   DIVIDE ORIGINAL VIDEOS INTO CLIPS
  ────────────────────────────────────────────────────────────────────
     1  clipMarker     mark the clips in raw videos, then cut them
     2  splitMovie     cut clips using the 'clip times' sheet
     t  timeStamper    old way: time-stamp videos, type clip times

  2a  TRACK MOTION IN THE CLIPS
  ────────────────────────────────────────────────────────────────────
     3  autoTracker    track the path, then analyze it
     4  clickerTracker track by clicking (flagged or untracked clips)
     5  analyzeTrack   analyze paths (stop speed, group cruising)
     6  manual sizer   measure length and width on a chosen frame
     7  grabCritter    crop the measured frame of the animal

     p  plotClip       look at the paths: track, speed, turns, stops

  2b  TRACK STEPS IN CRUISE BOUTS (10-15 s per animal)
  ────────────────────────────────────────────────────────────────────
     8  choose bouts   choose the cruise bouts to track steps in
     a  autoStepper    track the chosen bouts automatically, then k
     k  stepChecker    quick check of automatic steps, then approve
     9  frameStepper   record leg up/down times in the chosen bouts
     m  leg4Length     mark leg 4 at full stretch: crease, then tip
    10  analyzeSteps   step timing and gait styles

     g  plotClip       look at the steps: steps, coordination, gaits

══════════════════════════════════════════════════════════════════════
     r  run everything that does not need you      s  status of every clip      q  quit
```

Step **8** (`cruiseSummaries.py`) chooses cruise bouts from each animal's clips (closest to its average speed while moving first) so that it gets up to 20 completed steps while cruising (at least 18), and saves the plan in `step_tracking_plan.csv`. Step **9** works through the plan one bout at a time. When an animal has finished its bouts but still has fewer than 18 completed steps, more of its bouts are added to the plan automatically (if it has any left).

To choose clips, type **n** (every clip not done yet), **a** (all), **3**, **2-5**, **5-** or **1,3,7**. `python trackBatch.py status` prints a table of what has been done for each clip. **r** runs all the steps that need no answers from you, then lists what is waiting for you.

Each script also runs on its own, for example:

```bash
python autoTracker.py clip.mp4            # track (threshold chosen automatically), then analyze
python plotClip.py                        # browse the plots for every clip in this folder
python analyzeTrack.py group              # group definition of cruising for this folder
python frameStepper.py clip.mp4           # record leg down/up times, frame by frame
python analyzeSteps.py clip.mp4           # step kinematics and gait styles
python combineClips.py                    # combine all clips in a folder into one workbook (and one picture per animal)
```

## How it works

Every clip (`clip.mp4` or `clip.mov`) gets an Excel workbook with the same name (`clip.xlsx`). Each step adds sheets to it:

| Sheet | Made by | Contents |
|---|---|---|
| `identity` | clipMarker or timeStamper / initializeClip | date, sample, individual, species, fps, frames, from the file name; check and edit |
| `pathtracking` | autoTracker or clickerTracker, then analyzeTrack | position, size, heading and tracking status in each frame; speed, stops, turns |
| `path_stats` | analyzeTrack | clip summary: distance, speed, stops, turns, cruise bouts, tracking confidence |
| `steptracking_<start>-<end>` | frameStepper | leg down and up times for one cruise bout |
| `autosteps_<start>-<end>`, `auto_checks`, `auto_bouts` | autoStepper | automatic leg times waiting for a check (not used in analyses), and what to check |
| `step_source` | stepChecker | which steptracking sheets were tracked automatically, and how much was corrected |
| `step_timing`, `step_stats`, `gait_styles` | analyzeSteps | every step's kinematics, per-leg averages, gait style in each frame |
| `step_analysis` | analyzeSteps | which step marks were analyzed, so trackBatch can tell when they have changed |

File names like `20260607-s08-t09_036-060.mp4` (date, sample, individual, clip start-end in seconds) are read automatically. Clips of the same individual are grouped by the part before the underscore.

The full pipeline, every setting, the tracking statuses and the known limits are in the **[user guide](USER_GUIDE.md)**.

## Scripts

| Stage | Scripts |
|---|---|
| Run everything | `trackBatch.py` |
| Prepare videos | `clipMarker.py` (mark clips in the video, with suggestions), `splitMovie.py`, `timeStamper.py`, `initializeClip.py` |
| Track the path | `autoTracker.py`, `clickerTracker.py`, `analyzeTrack.py` |
| Measure the animal | `batchclipManualMeasurements.py` (frame chosen automatically), `manualCritterMeasurement.py`, `measureImage.py`, `grabCritter.py` |
| Steps and coordination | `cruiseSummaries.py` (choose bouts), `stepProgress.py` (strides tracked and possible per animal), `autoStepper.py` and `stepChecker.py` (automatic, then a quick check), `frameStepper.py`, `analyzeSteps.py`, `leg4Length.py`, `leg4Engagement.py` (bouts where leg 4 floats or drags), `coordination.py`, `combineCoordination.py` |
| Combine and compare | `combineClips.py`, `critterPortraits.py` (one picture per animal), `compareGroups.py` |
| Plots and movies | `plotClip.py`, `demoTracking.py`, `rotaZoomer.py`, `boxWalker.py`, `walkaPalooza.py`, `legAnimator.py`, `makeMovieFromImages.py` |
| Simulation | `stepSimulator.py`, `griddedICPs.py` |
| Shared code | `gaitFunctions.py`, `plotStyles.py`, `clipSummary.py` (remembers what is in each Excel file) |
| Testing | `testAutoTracker.py`, `testTrackBatch.py` |

An older script is kept for reference: `qcStepTracking.py`. The user guide says what it does. Scripts that are no longer used are in `archive/`.

## Testing the tracker

After changing `autoTracker.py`, run:

```bash
python testAutoTracker.py clip.mp4
```

on a clip that tracks cleanly. The script makes nine harder versions of the clip: specks, animal-sized debris, low and high contrast, noise, flicker, and the animal walking out of view. It checks that the track stays on the animal and that problem frames are flagged.

After changing `trackBatch.py`, `clipSummary.py`, `autoStepper.py` or how marks are saved, run `python testTrackBatch.py` (a few seconds, needs no video).

## Citation

If you use this code, please cite:

```
Anderson EM, Houck SG, Conklin CL, Tucci KL, Rodas JD, Mori KE, Armstrong LJ,
Illingworth VB, Lo T-W, Woods IG (2024) Comparative analysis of tardigrade
locomotion across life stage, species, and disulfiram treatment.
PLoS ONE 19(9): e0310738. https://doi.org/10.1371/journal.pone.0310738
```

Step-by-step protocols for data collection and the original scripts are on protocols.io:
https://dx.doi.org/10.17504/protocols.io.kxygxy8nwl8j/v1
