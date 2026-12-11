# README teaser

Remakes `docs/teaser.avif`.

1. `uv run python scripts/teaser/build_data.py /tmp/teaser` — downloads one CC0 volunteer
   (OpenNeuro ds000221) and writes `brain.nii.gz` (5 scans of the same head, 4D).
2. Load it into a viewer on port 8765 in a headless-safe way (see the double-fork recipe
   in the repo notes) and write the viewer URL to a file.
3. `uv run python scripts/teaser/record.py <url_file> <frames_dir>` — drives headless
   Chromium at 2x, captures every painted frame. Adds the caption and pointer overlay.
4. `uv run python scripts/teaser/encode.py <frames_dir> docs/teaser.avif`
