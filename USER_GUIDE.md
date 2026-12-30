# mycode: Animal Tracking & Gait Analysis — User Guide

*Last updated Dec 27, 2026*

## What this code does

The code takes videos of walking animals (mostly tardigrades, plus insects, tetrapods and humans) and measures two things: how the whole animal moves (path, speed, turns, stops) and how each leg moves (when each foot goes down and up, and how the legs are coordinated). It is the continuation of the published `gait` repository, copied here in Oct 2024.

Two scripts do the actual tracking:

- **autoTracker.py** tracks the whole animal automatically. It finds the animal in every frame by subtracting the background.
- **frameStepper.py** tracks the legs by hand. You step through frames (shown rotated head-up and zoomed in) and press a key each time a foot touches down or lifts up.

Everything else prepares the video for those two scripts, analyzes what they record, or makes plots and movies.

## Setup

- Python 3 with `opencv-python`, `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn` and `openpyxl`. Making movies from frames also needs `ffmpeg`.
- Optional: `python-calamine` reads Excel files faster, which shortens the first launch of trackBatch in a folder.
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
| `step_analysis` | analyzeSteps | a fingerprint of the marks and cruise bouts that were analyzed, so trackBatch can tell when they have changed |
| `coordination` | coordination.py | inter-leg coordination measures |

The number of legs comes from the species in the identity sheet: 2 for human or biped, 4 for tetrapods, 6 for insects, and 8 for tardigrades and spiders (also 8 when the species is unknown). Legs are named L1, R1, L2, R2 … from front to back.

## The pipeline, in order

The easiest way to run it is **trackBatch.py** (`python trackBatch.py` in the folder with your clips).

**Which folder?** Put new raw videos in a main folder (e.g. `videos_tardigrade/`). clipMarker is the only step that makes folders there: the clips go to `tracking_in_progress/`, and each raw video (with its Excel file) goes to `video_archive/` (by way of `original_videos/`). You can start trackBatch in the main folder or in the folder with the clips; it finds the other one and says which folders it is using:
- steps **1, 2, t** (raw videos) work in the main folder (if you start in `tracking_in_progress/`, `original_videos/` or `video_archive/`, the folder above it);
- steps **3–8, p, g** (clips) work in the folder you started in if it has clips (or a `step_tracking_plan.csv`), otherwise in `tracking_in_progress/` of the main folder. So a folder of clips such as `tracked_clips_otus/Milnesium/` works as before. Its menu stays open until you press **q**:

- **The menu:** steps are grouped in three sections: **1** divide the original videos into clips, **2a** track motion in the clips (and look at it), **2b** track steps in cruise bouts (and look at them). Each shows how many clips are done (e.g. `2 of 4 done`), and the menu suggests the next step.
- **Status:** **s** shows a table of every clip (tracked, analyzed, measured, steps, steps analyzed, legs measured). `python trackBatch.py status` prints the same table and stops.
- **Everything that does not need you:** **r** tracks and analyzes the paths, tracks the steps of the bouts in the plan (step a) and analyzes steps (step 8), one after the other and without questions. It shows the list first and asks once. At the end it lists what is waiting for you, such as step k.
- **Speed:** trackBatch remembers what it read from each Excel file, and reads a file again only when it has changed. The saved summaries are in your computer's cache folder (on a Mac `~/Library/Caches/crittergait`), not in OneDrive. You can delete them at any time.
- **Choosing clips:** the list marks clips that are done (✓) or need an earlier step first. Then **n** = every clip not done yet, **a** = all, **3**, **2-5**, **5-**, **1,3,7**, or Enter to go back. Clips that aren't ready for a step are skipped with a note. A typing mistake just asks again.
- **Questions up front:** for autoTracker it asks once at the start (redo or skip tracked clips, playback, scale), then runs without stopping.
- **Problems:** if a clip fails, or its movie file can't be read, the batch carries on. A summary at the end lists any problems, and every run is recorded in `trackBatch_log.txt`. Ctrl-C stops the batch and goes back to the menu.
- **One-off tools:** **7** (frameStepper) does one bout at a time. **p** opens plotClip on the path plots for every analyzed clip, and **g** on the step plots for every clip with analyzed steps.

| key | Script | What it does |
| --- | --- | --- |
| 1 | clipMarker | Marks the clips in each raw video and cuts them (details below). Makes the Excel file, moves the video to `original_videos/`, then runs splitMovie. |
| 2 | splitMovie | Cuts the clips out of each original video, using the 'clip times' sheet of its Excel file in `original_videos/`. Drops clips shorter than 2.5 s and runs initializeClip on each one. Skips a video that has only one clip in a timeStamper file (usually means the times weren't typed in yet); clipMarker cuts single clips. |
| t | timeStamper | The old way: makes the Excel file and a copy of the video with the time stamped on each frame, in `original_videos/` and `timestamped_videos/`. You then watch the time-stamped video, type clip start/end times into the 'clip times' sheet, and run splitMovie. |
| 3 | autoTracker (+ analyzeTrack) | Automatic whole-animal tracking (details below). analyzeTrack runs automatically afterward. |
| 4 | clickerTracker | Fallback when autoTracker fails: you click the animal (head and tail, or its center) every 0.5 s, and it fills in the frames between (details below). The menu counts the clips whose autoTracker tracks were **flagged as bad** (see *Bad tracks* below); choose **f** to do all of them. A flagged track is replaced without asking. |
| 5 | analyzeTrack | Smooths the path (filtfilt) and works out speed, bearing, stops, turns, cruise bouts and the explore index. Default thresholds: a **stop** is moving less than 0.03 body lengths in 0.3 s (from 0.1 body lengths/s); a **turn** is a change of at least 28° in 0.3 s; a **cruise bout** is at least 3 s with no stop or turn. **% cruising** is the percentage of frames that are in cruise bouts (combineClips pools these over all of an individual's clips). The scale comes from the objective (see **The scale** under autoTracker) or, for other cameras, from a `*scale.txt` file, a micrometer image, or typed in. Cruising can be defined for a **group** of animals (below). |
| p | plotClip | All plots for a clip in **one window**. Click the buttons on the left or press **1–9, 0** to change the plot, and use **←/→** or the buttons to move between clips. **s** saves the current plot and **a** saves all of them, to `plots/<clip>_<plot>.png`. Run `python plotClip.py` to browse every tracked clip in the folder, or `python plotClip.py all save` to save every plot for every clip without opening a window. Plots that need step data are greyed out until you've run frameStepper and analyzeSteps. |
| 6 | choose bouts (cruiseSummaries) | Chooses which cruise bouts to track steps in, so that each animal gets up to **20 completed steps** while cruising (at least 18) (details below). Saves the plan in `step_tracking_plan.csv`. |
| 7 | frameStepper | Manual leg tracking in the bouts of the plan, one bout at a time (details below). |
| m | leg4Length | You mark the length of each rear leg at full stretch (just before that leg lifts off), without the claws, the same way in every taxon. Choose **n** for every clip that still needs it: each clip with steps, but only **one clip per animal** for *H. exemplaris* and *Ramazzottius* (the clip with the most rear-leg steps, at about 22 frames per second). For up to 3 steps of the left leg, then of the right leg: trace the crease where the leg joins the body, from one edge of the leg to the other (often a curve that bends in towards the body), click the tip where the claws start, then Return. The base is halfway along the crease, so this gives the length **beyond the crease**. *Pseudechiniscus*: ignore the see-through flap. *Milnesium*: the crease runs straight across, from the inner end of the crack between the legs. *Milnesium* often hops, so the window shows pictures just before a hop, when both legs are stretched: mark the left and then the right leg in the same picture, for up to 3 hops. In clips with fewer hops it goes on with the steps where the two legs lift off closest together, and says so. **n** = another step, **m** = this leg cannot be seen, **k** skips a clip, **q** stops; run **m** again to carry on. Saved in the sheet `leg4_length`, with a picture in `leg_measures/<clip>_leg4_length.jpg`. Marking again keeps the old sheet in `leg_measures/`. For *H. exemplaris* and *Ramazzottius* the step then offers to add **automatic** lengths to every clip that has none (no windows): **beyond the trunk** (from where the leg leaves the part of the body that stays still) and **beyond the gap** (from the level of the end of the gap between the two rear legs). They go in their own sheet, `leg4_length_auto`. Compare taxa only with the same kind of length: beyond the crease. frameStepper starts leg4Length by itself after a clip (automatic for those two taxa, by hand for the others); stepChecker does not. **r** (only in a folder with the clips of the repeat trial) starts round 2 of that trial, `python leg4Length.py repeat`: the same legs in the same frames, without your first marks; it then compares the two rounds (`leg_measures/leg4_repeat.png`). For how far apart the legs are and the angle between them, run `python legMeasure.py`. |
| b | bodyLength (manualCritterMeasurement) | The body length by hand in many clips, for leg 4 lengths in body lengths and for body size. **n** = every clip with leg 4 marks by hand and no body length by hand. Each clip opens on a frame where the animal is stretched out and straight: drag **one line from the tip of the head to the end of the body, without the hind legs**, then Enter (**r** = redo, **n** = another frame, **s** = skip, **q** = stop; run **b** again to carry on). Saved in the sheet `body_length`, with a picture in `measured_frames/<clip>_body_length.png`. The lengths in `leg4_length` are worked out again with it; the marks stay. It does **not** change speeds, cruise bouts or step tracking: those keep the length they had, so that all clips of a species use the same kind. Also `python manualCritterMeasurement.py bodies`. |
| 8 | analyzeSteps | Turns up/down times into step kinematics and gait styles. The menu says how many clips are **out of date**: their marks, skipped bouts or cruise bouts changed after the last analysis. **n** includes them. (Clips analyzed before Dec 26, 2026 have no fingerprint; for those it compares the steps themselves.) Bouts marked skipped in `step_tracking_plan.csv` are left out (a clip whose bouts are all skipped gets its old `step_timing`, `step_stats` and `gait_styles` removed). A rear leg held up for a whole bout (no touchdowns) just gets no steps, with a note; any other leg without a complete step still stops the clip as a tracking problem. |
| g | plotClip | The same window as **p**, opened on the step plots, for the clips with analyzed steps. |

**Measuring one clip by hand** (rarely needed: autoTracker finds the animal's size itself, and asks you to measure when it can't): run `python manualCritterMeasurement.py clip.mp4`. It chooses a frame where the animal is stretched out, straight and near the center, and shows it zoomed in. Drag a line for the length and press Enter, then do the same for the width (**r** = redo, **s** = skip). The results go in `manual length (pixels)` and `manual width (pixels)` in `path_stats`, and pictures in `measured_frames/`. Then run step **5** on that clip, so its speeds use the new length. This changes the speeds and cruise bouts of that clip; for a body length that does not, use step **b**.

After all the clips are processed:

- **combineClips.py** merges every clip workbook in the folder into one file, with sheets for `path_summaries`, `step_timing`, `step_summaries`, `gait_summaries` and `gait_speeds`, and the rear leg lengths in `leg4_length` (one row per clip) and `leg4_summaries` (one row per animal, averaged over its clips). Steps and gait frames from bouts skipped in `step_tracking_plan.csv` are left out, even if a clip's `step_timing` was made before the skip. **Only cruising counts (Dec 2026), the same for every species:** the step averages, metachronal lag measures, gait style percentages, and tetrapod/tripod coordination strength and consistency use only steps with `cruising_during_step` and frames inside cruise bouts. `step_timing` and `gait_speeds` still have every tracked step and frame (`cruising_during_step` and `cruising` say which ones count). An animal with no cruising steps stays in the summaries, with blank values.
- **Leg 4 not engaged (Dec 2026), the same rule for every species.** In some bouts the rear legs float or drag instead of walking. A bout counts as not engaged when, for a third or more of it, leg 4 goes longer than one stride of legs 1-3 (the animal's median) without a real stance (longer than 2 frames). It is *floating* if long swings alone reach a third, otherwise *dragging*. combineClips leaves leg 4 of those bouts out of the leg 4 averages (legs 1-3 stay in), marks them in the column `leg4_engaged` of `step_timing`, lists every bout in the sheet `leg4_engagement` (start and end = the first and last mark of all legs), and gives each animal's `% of tracked time leg 4 not engaged` in `step_summaries`. `python leg4Engagement.py` prints the table for a folder. combineClips also warns about clips whose step analysis is out of date.
- **Portraits (critterPortraits.py).** combineClips also saves one picture of each animal in `critter_portraits/`, so you can look at their appearance and morphology at a glance. Animals that already have a picture are skipped (delete `<animal>_portrait.png` to make a new one). Run `python critterPortraits.py` to make just the portraits.
  - **Same size for every animal:** the animal is turned head-up along its long axis and cropped to 1.3 × the length of the biggest *Milnesium* (598 µm), which is 0.78 × 0.33 mm, then saved at 684 × 1596 pixels (the size of the old 'nice image' crops). So pictures from different species, folders and magnifications are at the same scale. An animal too long for the crop gets a warning.
  - **Choosing the frame:** from all of the animal's clips, frames where tracking is ok, the crop fits inside the picture, and the tracked length is within 10% of the animal's 95th percentile length. The 40 frames that are longest and fill their outline best are then measured in the picture itself, and each gets a score from 0 to 1: **extension** (length ÷ the longest of these frames), **focus** (variance of the Laplacian over the animal ÷ the sharpest of these frames), **straight** (how little the midline wanders from a straight line; 0 at 5% of body length), and **clean** (how little of the background around the animal has other objects on it, moving or not; 0 at 2%). The portrait is the frame with the highest total among frames with extension ≥ 0.95.
  - `portrait_info.csv` lists the clip, frame, time and scores of each portrait, and `all_portraits.png` shows every portrait side by side.
- **compareGroups.py** plots comparisons between treatments or individuals from that combined file: box plots (with Kruskal-Wallis p values for two groups) of any column in path_summaries, step_summaries or gait_summaries; stacked bars of gait styles for each group; and, from step_timing, step parameters, left vs. right, speed vs. step parameters, the coordination heat map (coordination.py) and metachronal lag.
- **The `coordination` sheet** of the combined file (one row per individual) is made by combineClips. To redo just that sheet, run `python combineClips.py coordination folder_combined.xlsx`.
  - **Coordinated legs** (L1–L3, R1–R3 in a tardigrade): for every step, the phase offset of the next swing of the leg in front (ipsilateral) and of the opposite leg (contralateral), as a fraction of the step cycle, plus the duty factor. A comparison is recorded only if both the step of the reference leg and the swing of the leg it is compared with are in cruising steps (`cruising_during_step`); the same goes for the special legs. A leg with no usable cruising steps is left out and the other legs are still analyzed. Idealized coordination patterns (ICPs: tripod, tetrapod, wave …) sit on a grid of multiples of 1/(number of coordinated legs). The sheet gives the counts at each grid point, the densest point of the data, the % of steps within 0.15 of it (`% steps near densest point`, formerly 'top icp percentage'), the nearest grid point, and the **3D coordination index** (1 − mean distance to the densest (contralateral, ipsilateral, duty factor) point; duty factor counts as much as each offset, set by `'duty factor weight'` in `coordination.setupParameters`), and the **2D coordination index** (the same from the two offsets only, so it does not depend on speed through duty factor). Both are also given per clip and averaged.
  - **Special legs** (tardigrade 4th legs): contralateral offset vs. duty factor (consistency index = fraction of steps within 0.15 of the densest point), and the **coordinated swing index**: the fraction of their swings during which the 'coordinated' leg (R3 for L4, L3 for R4) is also swinging for at least 40% of the swing.
  - The species of each clip comes from the clip's own excel file (identity sheet), so keep the clip files in the folder with the combined file. Steps and per-step values are saved as plain lists of numbers.


### Marking clips (clipMarker)

`python clipMarker.py` (choose a video) or `python clipMarker.py movie.mp4`. A clip starts when the stage has been moved and the background is still again, with the animal fully in view. It ends when the animal first touches an edge of the picture, or when the background starts moving again.

**Suggestions.** The first time you open a video, it is read once at small size (about 45 s for a 2-minute video), and the results are saved in `clip_marker_cache/` so opening it again is quick. Two measures find when the background is moving:
- a big change between the second before and the second after (the stage moved, or the focus changed);
- slow drift (the stage still settling), lasting at least 8 frames. Shorter blips are flicker or video compression, so they are ignored.

In each still stretch, a suggested clip is a run of frames where the animal is in view and not touching an edge. The animal is the largest thing that differs from that stretch's background, and it must cover at least 0.4% of the picture. Only runs of at least 2.5 s are suggested.

**Checking the clips, one at a time.** Each clip plays from its start and pauses at its end.
- The banner at the top says which clip you are on and whether it is **checked** (green) or **NOT CHECKED YET** (orange), with the keys you need right now. The video has a matching green or orange border while you are inside a clip, and no border between clips.
- The timeline has two rows. **stage** (grey) shows when the background is moving. **clips** shows numbered clips: orange = not checked, green = checked, and a blue outline for the clip you are on. The red line is where you are now.
- **Enter**: the clip is OK. It is marked checked and the next unchecked clip plays.
- **j**: jump to the end of the clip (paused), without waiting for it to play. Use it right after **Enter** to check that the background has not moved and the animal is fully in view at the end. **j** again jumps back to the start (then **space** plays it, **r** replays it).
- **[** and **]**: move the start or end of the clip to the current frame. (Use the arrow keys first: ← → one frame, ↓ ↑ one second.)
- **x**: delete the clip (**u** = undo). **a**: add a clip starting here (between clips), then go to its end and press **]**.
- **n / p**: next or previous clip. **r**: replay this clip. **space**: play or pause. **+ / -**: faster or slower. You can also click or drag on the timeline. **h**: show all the keys.

**When all clips are checked:** **c** cuts the clips (press **y** to confirm). **w** saves the clip times only, so you can cut them later with splitMovie (step 2). **q** quits without saving. Clips shorter than 2.5 s are left out.

The video and its Excel file go to `original_videos/` and then `video_archive/`, and the clips (with their own Excel files) go to `tracking_in_progress/`. If you open a video that already has clip times saved in `original_videos/`, those clips are shown (as checked) instead of the suggestions.

### Group definition of cruising (analyzeTrack)

**Standard definition:** a cruise bout is at least 3 s with no stops and no turns.

**Group definition**, for a folder of animals: a cruise bout is at least 3 continuous seconds at or above **80% of the average speed of the active individuals in the group**, with no stops and no turns. It's calculated like this:

1. **Standard analysis:** every clip is analyzed the standard way first.
2. **Pool by animal:** clips of the same animal are pooled, using the date-sample-tardigrade part of the name.
3. **Each animal's average speed:** body lengths/s, over the frames when it isn't stopped.
4. **Active animals:** those that moved at least 1 body length in total, along the smoothed path over all their clips. This means very slow animals still count.
5. **Cruise speed:** 80% of the mean of the active animals' averages.
6. **Re-analysis:** every clip is analyzed again with that cruise speed. Speed is measured over the same 0.3 s windows used to find stops.

**Running it:** in trackBatch, choose **5** (analyzeTrack), choose the clips (**a** for the whole folder), then **g**. From the command line, run `python analyzeTrack.py group` in the folder.

**What it saves:**
- **`cruise_speed.txt`:** the cruise speed. Every later analyzeTrack run in that folder uses it, including the automatic run after autoTracker. Delete it to go back to the standard definition.
- **`group_cruise_speed.xlsx`:** a summary, plus a table of every individual (clips, distance moved in body lengths, % of frames moving, average speed while moving, active or not). Useful for methods.
- **For each clip:** `path_stats` records the `cruise definition` and `cruise speed threshold`, and `pathtracking` has a `too_slow` column (frames below the cruise speed).

If you add clips to the folder later, run the group step again, because the group average will change.

## autoTracker.py, in detail

*Rewritten Nov 2026.*

**Run:** `python autoTracker.py clip.mov [threshold|auto] [false] [noanalyze]`, or step 3 in trackBatch.
- `auto` (the default) chooses the pixel threshold from each video; give a number to set it yourself.
- `false` turns off the playback at the end.
- `noanalyze` skips analyzeTrack, which otherwise runs automatically after tracking.

From Python: `autoTracker.main(clip, difference_threshold='auto', showTracking=True, animal_area=None, animal_xy=None, analyze=True, redo='ask')`.

**In trackBatch,** all the questions come up front: redo or skip clips that are already tracked, whether to play back each clip, and which objective the new animals were filmed with (see **The scale** below). After that, the batch runs without stopping. With playback off, it also doesn't ask you to click on the animal.

**The scale (4x, 10x or 20x):** trackBatch lists the new animals and asks **one** question for the whole batch.
- **Enter** = all of them were filmed at 10x.
- If not, type only the others: `4x 2,5` (animals 2 and 5), or `4x 2; 20x 7-9`.
- The scale then comes from the objective and the picture size (`objectives.py`). At 2456 x 1842: 4x = 820, 10x = 2036, 20x = 4072 pixels per mm (20x not yet checked with a micrometer).
- The answers are saved in `objectives.txt` in the folder with the clips, and each clip's `path_stats` gets the `scale` and the `objective`. Clips analyzed before keep their scale, and new clips of an animal that has a scale are not asked about.
- **Wrong answer?** Edit `objectives.txt`, then run step 5 on those clips again (and step 8 if they have steps).
- **Same animal at both 4x and 10x?** Put the objective in the name of each movie: `20270105-s01-t01_4x.mov` and `20270105-s01-t01_10x.mov`. The clips keep it in their names, get the right scale without a question, and still count as one animal.
- If the folder has a `*scale.txt` for another objective, Enter means that objective, and the question says so.
- Pictures of any other size (other cameras) use `scale.txt` (`1 mm=1234`) or a micrometer image, as before.

**How it works:**

1. **Background.** The per-pixel *mode* of 100 frames spaced evenly through the clip, saved as `background_images/<clip>_background.png` and reused on later runs (delete it to rebuild). Frames are first brought to the same overall brightness, so light changes during the clip don't make a patchy background. Mode beats median for grainy animals like tardigrades: a pixel under the animal keeps changing value, so the empty-background value stays the most common one.
2. **Brightness matching.** Each frame's overall brightness is matched to the background before comparing, so lamp drift or flicker isn't mistaken for movement.
3. **Half size.** Frames at least 720 px high or wide are processed at half size (`detection_scale`). This is about 3.5× faster for this step, gives the same position within about 1 px, and results are saved in full-size pixels.
4. **Pixel threshold** (if `auto`). On 20 sample frames it tries thresholds from 4 to 80. *Low* is where noise stops adding extra objects; *high* is the last threshold before the animal starts breaking up. It uses the geometric middle (about 3 s). Thresholds so high that the animal has vanished, leaving only crumbs whose size changes wildly, are not used.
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

**Motionless animals.** An animal that never moves becomes part of the background image, so autoTracker cannot see it and may follow a speck of debris instead (or find nothing at all). After learning the animal's size from the video, autoTracker compares it with the expected body length: the clip's manual measurement, or else the median body length of other analyzed clips of the same animal. If neither exists (an animal's first clip, not yet measured), it asks whether to measure the animal now: click on it, then measure its length and width on a close-up (saved as the manual measurement, so the check can run). If the moving object is more than 2x smaller or larger than that (or nothing moves), it warns that the animal may be motionless and asks: **m** = click on the animal and measure its length and width on a close-up (saved as the manual measurement), then save a still track with `tracking_status` = `motionless`; **t** = track anyway; **s** = skip. Without playback (batch runs) it tracks anyway if something moves, so the track gets flagged as bad (below) and listed for clickerTracker; if nothing moves, it skips the clip. analyzeTrack reports a motionless clip as no movement, no cruising (`motionless` = yes in path_stats), and the group cruise speed leaves it out. analyzeTrack also checks old tracks: if the tracked length is more than 2x off the manual length, it writes a `tracking warning` in path_stats, and nothing in the clip counts as moving or cruising until it is tracked again.

**Bad tracks.** After every autoTracker track, analyzeTrack checks whether the track is obviously wrong (`trackProblems` in gaitFunctions). It is **flagged** if any of these is true:
- **wrong size**: the tracked body length is more than 2x off the manual measurement; or more than 2x off the other clips of the same animal *and* more than 4x off the other clips in the folder (either alone if the other is not known); or shorter than 0.05 mm.
- **jumps**: more than 1% of frames move more than half a body length in one frame (a walking tardigrade moves about 0.1 body length per frame at most).
- **lost frames**: more than 25% of frames are lost, jumping or the wrong size.

A flagged clip gets `tracking warning` = `BAD TRACK: <reasons>` in path_stats. Nothing in it counts as moving or cruising, the group cruise speed leaves it out, and trackBatch shows it as **!** in the status table and lists it for step 4 (clickerTracker). Tracks made by clicking are not checked this way. The thresholds are at the top of the *is this track obviously wrong?* section of gaitFunctions.py. They were chosen from about 500 good Milnesium, Ramazzottius and Pseudechiniscus clips (none flagged) and three bad H. exemplaris clips that followed a speck of debris (16 pixels long instead of 400; all flagged).

To check clips tracked before this check existed, run step 5 (analyzeTrack) on them.

**Testing changes:** `python testAutoTracker.py clip.mp4` takes a clip that tracks cleanly and makes nine harder versions of it: specks, an animal-sized lookalike far away, a lookalike crossing the animal, low contrast, high contrast, noise, flicker, and the animal walking out of view. It checks that the track stays on the animal and that frames are flagged when they should be. It takes about 2 minutes for a 5-second clip; add `keep` to keep the test videos. Run it after changing autoTracker.

**Limits:**

- If the animal barely moves during the clip, it can end up in the background.
- When debris lies on the animal for a long time, the interpolated positions are only a straight-line guess.
- The heading check is no help while the animal is stopped, or if debris drifts along its own long axis.
- A nearly white background can't show the animal if the light gets brighter, because it saturates.

## clickerTracker.py, in detail

**Run:** `python clickerTracker.py clip.mp4`, or step 4 in trackBatch. For clips that autoTracker can't follow (debris touching the animal, poor contrast).

1. **What to click, and how often.** Click the **head and then the tail** (default: two clicks per frame), or just the **center** (one click). Head and tail give the position (the midpoint), the body length and the direction the head points, as autoTracker does, so frameStepper can show the animal head-up. By default you click every 0.5 s (the first and last frames are always included); it tells you how many clicks that is, and you can change it.
2. **Clicking.** One window shows each frame fitted to the screen, with the path so far and the previous frame's clicks as faint circles. After the clicks on a frame, the next frame comes up. **b** (or Backspace) goes back a frame, **r** redoes this frame, **x** marks the animal as not visible, **z** zooms in (2×, 4×) around the animal, **m** chooses this frame for measuring, **q** (twice) stops.
3. **Stopping and carrying on.** The clicks are saved as you go in `<clip>_clicks.json`. Run clickerTracker on the clip again and it offers to carry on where you stopped.
4. **Filling in.** The frames between clicks are filled in along straight lines, by time. `tracking_status` is **ok** for clicked frames and the frames between them, and **lost** around frames marked **x** and before the first / after the last click.
5. **Measuring.** The animal is measured on one frame, zoomed in (drag the length, Enter, then the width, Enter): the frame chosen with **m**, or else a clicked frame where it is stretched out. If the animal is cut off or curled there, **-** and **+** zoom out and in, and **n** and **b** go to a later or an earlier frame. **s** skips the measurement: a clip that was measured before keeps its saved length and width. The width (and, for center clicks, the length) gives the body size and area. The measurement is saved in `path_stats`, as with the manual sizer.
6. **Saving.** The `pathtracking` sheet has the same columns as autoTracker's, and analyzeTrack runs right away. In trackBatch, plotClip then opens on the clip so you can check the track.

## Choosing bouts for step tracking (cruiseSummaries.py), in detail

**Run:** step 6 in trackBatch, or `python cruiseSummaries.py [min max]` in the folder (default 18 20 completed steps; add `s` for seconds). Run autoTracker and analyzeTrack first: the cruise bouts come from `path_stats`.

Leg tracking is slow, so the aim is a fixed amount of step data during cruising for each animal: up to **20 completed steps**, and at least **18**. Cruising itself is defined by analyzeTrack, best with the **group definition** for the folder (step 5, then **g**: the speed threshold comes from the average speed of all the animals in the folder). The plan says which definition the clips use.

Clips are pooled by animal (the part of the file name before the underscore, as in combineClips), so the steps add up across all of an animal's clips: most clips have less than 10 s of cruising, and the plan usually combines bouts from several clips. For each animal:

1. Bouts that already have step tracking (a `steptracking_` sheet) count first, whether or not they were in a plan.
2. The other bouts are ranked by how close their speed is to the **animal's average speed while moving** (every frame of all its clips in which it isn't stopped, in body lengths per second: the same speed the group cruise speed is based on), so the steps tracked are typical of how that animal walks.
3. In that order, whole bouts are added while they fit within the maximum. A bout too long to fit gives just its **middle part** (what is still needed): animals are often just starting, stopping or turning at the ends of a bout.

**Completed steps (Dec 2026).** An animal's progress is its number of completed cruising steps: for each of legs 1-3 on both sides, the whole step cycles (touch-down, lift-off, next touch-down) whose stance is inside a cruise bout, added up over its tracked sheets; then the median of those six legs. A tracked piece starts and ends in the middle of a stride, so a piece N strides long gives about N - 1 completed steps, and the bouts to do are counted that way too. Before, progress was cruising seconds divided by the stride period, which overstated animals tracked in many short pieces. The `steps` column of the plan has the completed steps in each tracked bout, or about how many to expect from a bout to do.

**Strides, per animal (Dec 2026).** Strides are turned into seconds with **its own stride period**: measured from its own step tracking once it has 10+ steps, or else the group's stride length (body lengths per stride) divided by the animal's speed. Slow animals step slowly (new *H. exemplaris*: 1.0-1.8 s per stride), so they get longer pieces and more seconds. Long bouts are split into segments of about 4 strides, 5 strides apart, kept at least 1 stride from each end of the bout and centred in it. When part of a long bout is tracked already, the rest of it can still be planned: new segments stay 5 strides from the tracked part, and the stretches in between are used only for animals that would otherwise miss their minimum.

Animals with less cruising (in all their clips) than their minimum (18 strides x their stride period) get **no step tracking planned**; bouts they already have step tracking in stay in the plan.

**Only cruising counts (Dec 2026), the same for every species.** Steps count toward an animal's target only if they are inside its cruise bouts (`cruising (sec)` in the plan is the cruising part of each bout), and analyzeSteps marks a step as cruising (`cruising_during_step`) only if its whole stance is inside a cruise bout. Before, a step slower than the group cruise speed still counted if it had no stop or turn. After the group cruise speed changes, run analyzeSteps again (step 8) so the steps use the new cruise bouts.

The plan is shown for each animal (✓ done, … started, ▸ to do, ✗ skipped), with its completed steps, about how many it will have after the bouts to do, the seconds planned, the seconds tracked, the seconds of cruising in all of its clips, its average speed while moving, and the speed of each bout. Animals without enough cruising for the minimum are listed at the end. You can change the minimum and maximum before the plan is made. trackBatch saves the plan in `step_tracking_plan.csv` (one row per bout: animal, clip, start, end, duration, speed, the cruise bout it comes from, status, sheet name).

**Step 7** lists the bouts in the plan, with their status brought up to date from the Excel files (**done** = every leg has marks, **started** = some legs do). **Enter** opens frameStepper on the next bout to do (started bouts first), a number opens that bout, **x3** skips bout 3 (for example, if the legs can't be seen), **o** opens any clip that's not in the plan, and **b** goes back to the menu. **More bouts are added by themselves (Dec 2026):** when all of an animal's planned bouts are done (or skipped) and it still has fewer than 18 completed steps, trackBatch adds more of its bouts to the plan, chosen as in step 6, and they show up in steps **a** and **7**. If it has no bouts left, the menu says so next to the animal. Bouts already in the plan don't change. After a skip you can also run step 6 again to choose another bout right away. Skipped rows always stay in the plan as skipped, and nothing else is offered from the same cruise bout unless part of that bout is tracked. This works for a bout that already has step marks too (for example, legs that drag): its steptracking sheet stays in the Excel file, but the bout is no longer in the plan. Step 6 also tells you when there are animals with new analyzed clips that aren't in the plan yet.

You can track more than the plan asks for, such as a whole bout instead of its middle piece (choose the clip with **o** in step 7). Step 7 counts it right away and drops a planned piece that is at least half inside it; the plan does not have to be made again.

**Checking progress:** in any folder of tracked clips, run `python cruiseSummaries.py progress`. For each animal it lists the completed cruising strides tracked so far, about how many more its untracked cruise bouts would give, and the total (potential), with a status: ✓ enough (18 or more), … in progress, ▸ not started, ✗ too little cruising (all of its bouts together would not reach 18) or ✗ no cruising. It counts strides the same way as the plan, works with or without a `step_tracking_plan.csv`, and changes nothing. It warns if some Excel files could not be read (for example, not downloaded from OneDrive yet).

### Automatic step tracking (steps a and k)

Instead of tracking every bout by hand (step 7), autoStepper can track the bouts in the plan, and you check only the marks it is unsure about. In a timed trial (one *H. exemplaris*, 18 strides, Dec 2026) this took 13 s per stride instead of 49 s, and before any check all 132 marks of a bout also tracked by hand were found within 2 frames (97% within 1).

1. **Step a (autoStepper)** tracks the bouts in the plan that have no marks yet, for the animals you choose. The marks go in the sheet `autosteps_<start>-<end>`, which no other script uses. Bouts with marks made by hand are left alone. Three clips are tracked at the same time; ctrl-C stops after the clips under way.
2. **Step k (stepChecker)** opens the bouts of one animal in the frameStepper window, one after the other, and goes straight to each mark to check: the doubtful ones (about 1 in 10 marks) and some picked at random. The question is at the top. The leg to check is also written beside the animal, on that leg's side and at about its height (green = foot down on this frame, orange = foot up), with a purple dot beside it while you are on the frame to check (the purple triangle). **left / right** look around, **m** moves the nearest mark of that leg to the frame you're on and clears the check, **k** = right (or fixed), next check (from any frame, no need to go back to the triangle), **a** = previous check, **o** = undo (takes back the last change or jump and returns you to that frame; press it again for the one before, back to when the bout was opened), **q** saves and closes. All frameStepper keys work too (**i** then **u** and **d** inserts a missed step, or just one of them if that's all that is missing at the start or end of a bout; **x** deletes the mark on this frame). Adding or deleting marks clears the check too: then **k** goes to the next one. You can stop at any point and carry on later.
3. **Approve.** When the last check of the animal is done, it lists what you changed and asks whether to use the marks. **y** copies them to normal `steptracking_` sheets, so analyzeSteps (step 8) uses them, and records in the sheet `step_source` that they were tracked automatically, how many checks there were, and how many marks were moved, added or deleted. **Enter** leaves them waiting. **h** throws them away, so you can track these bouts by hand. The tracker's own marks stay in the `autosteps_` sheets.

**The tally of random marks (Dec 2026).** The marks picked at random stand for all the marks you didn't check. Step **k** shows, for each taxon in the folder, how they did over all the animals checked so far: how many were on the right frame, within 1 and within 2 frames, how many you moved earlier or later, and the average move for foot down and foot up. It warns you if the moves go mostly one way in 3 or more animals: then the tracker may need correcting. To see it at any time, run `python stepChecker.py tally` in the folder. The results are saved in the sheet `random_marks` of each clip, also for bouts you track by hand instead (**h**). You see the tracker's mark while you check, so the tally may look a little better than a blind check would.

If an animal still has fewer than 18 completed steps after approving, trackBatch adds more of its bouts to the plan (see step 7 above): run **a** and **k** again for that animal.

**What to expect.** Marks found within 2 frames of marks made by hand, in animals the tracker had not seen, before any check: *H. exemplaris* 94% (81% in a blurry video), Ramazzottius 95%, Milnesium 96% (legs 1-3), Pseudechiniscus 90%. Pseudechiniscus gets many more checks (about 1 in 3 marks). The rear legs of Milnesium are left out: track them by hand in step 7 after the check. The tracker learned from videos with 22 frames per second. For a new species, first track a slow, a medium and a fast animal by hand, and compare.

**Settings for each species.** The table `SPECIES` near the top of autoStepper.py has one row per species: which version of the tracker, how leg 4 is done, and which marks to check. *Minibiotus* has its own version plus a separate model for leg 4, and so do *Diphascon* and *Macrobiotus* sp. f (that species only, not the other *Macrobiotus*). For the legs 1-3 of these three, step k asks only where a step may be missing or extra (`timing_checks=False`), not whether each doubtful mark is on the right frame: in 59 checked *Minibiotus* bouts, 60 of the 281 marks asked about were off, 59 of them by 1 or 2 frames. The species comes from the clip's `identity` sheet. If that only says tardigrade or unknown, it comes from `tracker_species.txt` in the clips' folder, or else from the folder's name (such as `Minibiotus sp. a`). If none of these is in the table, step a asks which row to use and saves your answer in `tracker_species.txt`, or tracks nothing. To add a species, test the tracker on the three animals tracked by hand, then add a row.

## frameStepper.py, in detail

**Run:** `python frameStepper.py clip.mp4`, or step 7 in trackBatch (which opens it on the bouts chosen in step 6). Run autoTracker and analyzeTrack first: frameStepper uses the cruise bouts from `path_stats`, and the path and body direction from `pathtracking`.

**How it works:**

1. **Which part of the clip.** From trackBatch, the bout in the plan. On its own, with one cruise bout, it uses that bout. With several, you choose one, or the whole clip. With none, it uses the whole clip. Data go in the sheet `steptracking_<start>-<end>` (whole seconds).
2. **Frames.** The frames of the bout are read straight from the movie once (a few seconds) and kept in memory as JPEGs, about 0.5 MB per frame. No folder of PNG frames is made, and old `_frames` / `_rotacrop` folders are not needed any more.
3. **View.** The animal is shown **rotated head-up and zoomed in**, centred on its smoothed position and turned by its smoothed body direction (`body_bearing`; older clips use `filtered_bearings`). This does on the fly what rotaZoomer used to save to a folder. **v** switches to the whole frame, and **z** changes the zoom (1.2, 0.9, 1.6 or 2.4 body lengths from top to bottom). Both windows fill the screen; on a Retina Mac they are drawn at full resolution (2 pixels per point). If the size is guessed wrong, set it yourself, e.g. `SCREEN_SIZE=1512x982 UI_SCALE=2 python frameStepper.py clip.mp4`.
4. **One window, always open.** Holding down **n** or **→** scrolls through the frames.
5. **Step diagram** under the picture: one row per leg, ordered outside to inside to outside (L4 L3 L2 L1 R1 R2 R3 R4); the number beside each leg is the key that chooses it, so keys 1–8 match the legs from left to right. Dark = swing (up), white = stance (down), grey = not tracked yet. The leg you are tracking is outlined in blue, with its marks (green = down, orange = up). A dashed blue line shows where its next event is expected. Click the diagram to go to that time.
6. **Jumping ahead (j).** After you mark a down, the next up should come about one stance duration later. After an up, the next down should come about one swing duration later. **j** jumps to just before that time (about 20% early), so you only need a few **n** presses to find the exact frame. The expected durations are the median of the ones already marked for this leg. Until the leg has its own, they come from the legs already tracked.
7. **Saving.** Data are saved when you switch legs, when you press **s**, and when you quit. Earlier data for the bout are loaded, so you can stop and come back, or fix single marks. If the file cannot be saved (OneDrive busy, or the file open in Excel), it tries again; if it still fails, a red **NOT SAVED YET** message appears and the window stays open. Press **s** to try again.
8. **Quality control (c).** As you mark, frameStepper checks the bout and puts a **magenta triangle** on the step diagram wherever something deserves a second look; the banner shows how many there are. **c** goes to the next one (switching legs if needed) and says what's odd. The checks:
   - **all legs:** downs and ups that don't alternate (for example after deleting a mark), and marks outside the bout (for example from before the cruise bouts were redefined; these can't be seen in the window)
   - **coordinated legs only** (all legs except the rear legs of tardigrades, which often just touch down briefly): a stance or swing of 2 frames or less, or under 35% of the usual one; a step cycle (down to down) under 60% of that leg's usual cycle (an extra or misplaced mark?) or over 160% (a missed step?); and no marks for more than 1.2 usual cycles at the start or end of the bout

   "Usual" is the median over the coordinated legs marked so far (for cycles, the leg's own median once it has 3 cycles). These are hints, not errors: a real stumble gets flagged too, so when the marks are right, press **k**: the flag becomes an open triangle, **c** skips it, and it stays checked next time (saved in a `step_checks` sheet in the Excel file, which retrack keeps). **k** again un-marks it. If the marks there change, the check runs again. The thresholds are the `QC_` settings near the top of frameStepper.py. When you quit, the remaining flags are listed in the terminal.

**Keys:**

| Key | Action |
| --- | --- |
| n  .  → | next frame (hold to scroll) |
| p  ,  ← | previous frame |
| f  ↑ / ↓ | forward / back 5 frames |
| b / e | beginning / end |
| space, [ ] | play / pause, slower / faster (0.1× to 1×) |
| d | foot **down** at this frame (start of stance) |
| u | foot **up** at this frame (start of swing) |
| x | delete the mark at this frame (or the last one added) |
| c | go to the next thing to check (magenta triangles) |
| k | the flagged marks here are right: stop flagging them (k again undoes) |
| j | jump to just before the next expected down or up |
| 1–8, Tab | choose a leg (Tab = next leg not done yet) |
| v / z | rotated or whole-frame view / zoom |
| s, h, q or Esc | save now, show all keys, save and quit |

Downs and ups must alternate. A **d** right after another down (or a **u** right after an up) is refused, with a message saying where the other one is. A leg on the ground that never moves: mark **d** on the first frame and **u** on the last. A leg held up or tucked in for the whole bout: mark only **u**, on the first frame. Don't leave it without marks: leg 4 would then count as engaged, and analyzeSteps stops.

**Saved format:** same as before. Two columns, `leg_state` (for example `L1_down`) and `times` (seconds, separated by spaces, in whole milliseconds).

## Script inventory

This is based on what imports what and how recently each script was updated. It is not based on records of what you actually run, so check the last group before deleting anything.

**Core pipeline (run through trackBatch):** clipMarker, splitMovie, timeStamper (old way), autoTracker, analyzeTrack, plotClip, clickerTracker, cruiseSummaries, autoStepper and stepChecker (automatic step tracking and its check), frameStepper, leg4Length, legMeasure, leg4Engagement, analyzeSteps, plus combineClips (which runs critterPortraits) and compareGroups.

**Shared libraries (not run directly):** gaitFunctions (about 2,200 lines, every function in use; almost every script depends on it), initializeClip, plotStyles, clipSummary (reads each clip's Excel file once and remembers what trackBatch needs), windowTools (screen size and text wrapping for the frameStepper and clipMarker windows), measureImage, manualCritterMeasurement, and rotaZoomer (runs on its own to make videos where the animal stays fixed; frameStepper no longer needs its frame folders).

**Newer coordination analysis and modeling (2025–26):** coordination, stepSimulator (simulates stepping from duty factor and ipsilateral/contralateral offsets), griddedICPs, and the notebooks *Coordination Quantification* and *Visualize Coordination*.

**Figures and movies:** demoTracking (path overlay on video), legAnimator, makeMovieFromImages (an ffmpeg wrapper), and the notebooks *side by side movie*, *makeTardiPlots* and *comparison plots*. The box movies (boxWalker, walkaPalooza) are in `archive/`.

**Probably superseded or one-off (candidates to archive):**

- qcStepTracking.py: compares two trackings of the same clip (two people, or one person twice). Copy the clip's movie and excel file under a new name, track the legs in both with frameStepper and run analyzeSteps on both, then `python qcStepTracking.py round1.xlsx round2.xlsx`. Shows foot-down and foot-up times of round 1 vs. round 2 (Pearson r and mean difference for each leg), step parameters of each leg set, and gait styles with a difference score and the % of frames that agree.
