# README teaser

Remakes the teaser: brain (scroll, orientations, ortho, 5 scans × 3 volunteers grid),
then a beating heart (still, play, window/level and colormap while it plays).

1. `uv run python scripts/teaser/build_data.py <data> <sunnybrook_short_axis.npy>` — downloads
   three CC0 volunteers (OpenNeuro ds000221) into `brains.nii.gz` (x, y, z, scan, volunteer)
   and writes `heart.npy`. The Sunnybrook stack is (slice, frame, y, x); see below.
2. `uv run python scripts/teaser/record.py <data> <takes>` — loads the files themselves (the brain keeps its NIfTI orientation), headless Chromium at 2x, two takes.
3. `uv run python scripts/teaser/encode.py <takes> out.mp4` (or `.avif`) — crossfades and loops.

The heart is Sunnybrook Cardiac Data (CC0) case SCD0000101, short-axis series 300, slice 5,
from the DICOMs ([Kaggle mirror](https://www.kaggle.com/datasets/bilayet5821/sunnybrook-cardiac-dataset)).
Cite: Radau P, Lu Y, Connelly K, Paul G, Dick AJ, Wright GA. Evaluation Framework for Algorithms
Segmenting Short Axis Cardiac MRI. The MIDAS Journal, https://hdl.handle.net/10380/3070.
