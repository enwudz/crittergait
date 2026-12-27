# Archive

Old scripts that are no longer used (moved here December 26 and 27, 2026). They are kept for reference only and are not updated.

| script | what it did | use instead |
|---|---|---|
| saveFramesSplitMovie.py | save the frames of each clip as pictures | frameStepper.py reads the movie itself |
| saveFramestimeStamper.py | time-stamp a video through saved frames | timeStamper.py |
| batchRename.py | rename clips and their Excel files | |
| retrack.py | track a clip again but keep its steps | trackBatch.py, step 3 |
| legacyStepTracking.py | convert step tracking from old Excel files | |
| runClip.py | all steps for one clip | trackBatch.py |
| batchMeasurement.py | measure many still images by hand | manualCritterMeasurement.py, one clip at a time |
| boxWalker.py | movie: one box per leg, colored while it swings | |
| walkaPalooza.py | movie: step diagram, animal and boxes side by side (needs boxWalker.py) | |
| batchclipManualMeasurements.py | measure the length and width of many clips (was trackBatch step 6) | manualCritterMeasurement.py, one clip at a time |
| grabCritter.py | rotate and crop a measured frame (was trackBatch step 7) | critterPortraits.py |

Merged into other scripts on December 27, 2026: combineCoordination.py is now `combineClips.py coordination`, stepProgress.py is `cruiseSummaries.py progress`, and leg4Repeat.py is `leg4Length.py repeat`.

To run one of them, move it back next to the other scripts first (it needs gaitFunctions.py).
