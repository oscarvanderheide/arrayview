"""Frames from record.py -> animated AVIF (constant 25 fps, AV1).

    uv run python scripts/teaser/encode.py <frames_dir> docs/teaser.avif [crf]
"""
import json, os, subprocess, sys
d, out = sys.argv[1], os.path.abspath(sys.argv[2]); crf = sys.argv[3] if len(sys.argv) > 3 else "46"
fr = json.load(open(os.path.join(d, "frames.json")))
with open(os.path.join(d, "list.txt"), "w") as f:
    for i, (t, fn) in enumerate(fr):
        f.write(f"file '{fn}'\nduration {(fr[i + 1][0] - t) if i + 1 < len(fr) else 0.5:.4f}\n")
    f.write(f"file '{fr[-1][1]}'\n")
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-i", "list.txt",
                "-vf", "fps=25,format=yuv420p", "-c:v", "libsvtav1", "-crf", crf, "-preset", "5",
                "-svtav1-params", "tune=0", out], cwd=d, check=True)
print(out, os.path.getsize(out) / 1e6, "MB")
