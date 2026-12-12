"""Takes from record.py -> one looping video. Each take is resampled to a
constant 30 fps from its frame timestamps; brain crossfades into heart, and the
end fades back into the first brain frame so the loop has no jump.

    uv run python scripts/teaser/encode.py <out_dir> <video.mp4|video.avif>
"""
import json, os, subprocess, sys

D, OUT = sys.argv[1], os.path.abspath(sys.argv[2])
W, H, FPS, FADE = 1080, 660, 30, 0.4


def render(take):
    d = os.path.join(D, take)
    fr = json.load(open(os.path.join(d, "frames.json")))
    with open(os.path.join(d, "list.txt"), "w") as f:
        for i, (t, fn) in enumerate(fr[:-1]):
            f.write(f"file '{fn}'\nduration {fr[i + 1][0] - t:.4f}\n")
        f.write(f"file '{fr[-1][1]}'\n")
    out = os.path.join(D, take + ".mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-i", "list.txt",
                    "-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos,format=yuv420p", "-c:v", "libx264",
                    "-crf", "12", "-preset", "fast", out], cwd=d, check=True)
    return out, fr[-1][0] - fr[0][0]


(a, da), (b, db) = render("brain"), render("heart")
fc = (f"[0:v]split[a][first];[first]trim=end_frame=1,tpad=stop_mode=clone:stop_duration={FADE + 0.1}[l];"
      f"[a][1:v]xfade=transition=fade:duration={FADE}:offset={da - FADE:.3f}[ab];"
      f"[ab][l]xfade=transition=fade:duration={FADE}:offset={da + db - 2 * FADE:.3f},format=yuv420p[out]")
codec = (["-c:v", "libsvtav1", "-crf", "40", "-preset", "5", "-svtav1-params", "tune=0"] if OUT.endswith(".avif")
         else ["-c:v", "libx264", "-crf", "18", "-preset", "slow", "-movflags", "faststart"])
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", a, "-i", b,
                "-filter_complex", fc, "-map", "[out]", *codec, OUT], check=True)
dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", OUT],
                     capture_output=True, text=True).stdout.strip()
print(OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB", dur, "s")
