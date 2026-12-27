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
| batchMeasurement.py | measure many clips by hand | trackBatch.py, step 6 |
| boxWalker.py | movie: one box per leg, colored while it swings | |
| walkaPalooza.py | movie: step diagram, animal and boxes side by side (needs boxWalker.py) | |

Merged into other scripts on December 27, 2026: combineCoordination.py is now `combineClips.py coordination`, stepProgress.py is `cruiseSummaries.py progress`, and leg4Repeat.py is `leg4Length.py repeat`.

To run one of them, move it back next to the other scripts first (it needs gaitFunctions.py).
