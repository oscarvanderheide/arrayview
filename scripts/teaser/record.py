"""Record the README teaser in two takes, brain then heart. Drives the viewer
in headless Chromium at 2x and captures every painted frame with the CDP
screencast. Writes <out>/brain/ and <out>/heart/, each with frames.json.

    uv run python scripts/teaser/record.py <data_dir> <out_dir>
"""
import base64, json, math, os, subprocess, sys, time, urllib.request
from playwright.sync_api import sync_playwright

DATA, OUT = sys.argv[1], sys.argv[2]
W, H, DPR = 1080, 660, 2
EXE = os.path.expanduser("~/Library/Caches/ms-playwright/chromium_headless_shell-1243/"
                         "chrome-headless-shell-mac-arm64/chrome-headless-shell")

POINTER = r"""
(() => {
  const p = document.createElement('div');
  p.style.cssText = 'position:fixed;left:0;top:0;pointer-events:none;z-index:2147483647';
  p.innerHTML = '<svg width="23" height="23"><path d="M3 2 L3 19 L8 15 L11 22 L14 20 L11 14 L18 14 Z" '
    + 'fill="white" stroke="black" stroke-width="1.3" stroke-linejoin="round"/></svg>';
  document.body.appendChild(p);
  addEventListener('mousemove', e => p.style.transform = `translate(${e.clientX-3}px,${e.clientY-2}px)`, true);
  const st = document.createElement('style');
  st.textContent = `
  #demo-end{position:fixed;inset:0;z-index:2147483646;display:flex;flex-direction:column;
    align-items:center;justify-content:center;gap:22px;background:rgba(17,18,20,.9);opacity:0;
    transition:opacity .6s ease;pointer-events:none;font:400 15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#a4a7ad}
  #demo-end.on{opacity:1}
  #demo-end .cmd{font:500 22px/1 ui-monospace,Menlo,monospace;color:#fff;background:#232529;
    border:1px solid #3a3d42;border-radius:10px;padding:16px 24px}
  #demo-end .cmd .p{color:#6f737a;margin-right:12px}
  #demo-end .more{text-align:center;max-width:560px}`;
  document.head.appendChild(st);
  const end = document.createElement('div'); end.id = 'demo-end';
  end.innerHTML = '<div class="cmd"><span class="p">$</span>uvx arrayview your_file</div>' +
    '<div class="more">That was the short tour. There is a lot more in there.</div>';
  document.body.appendChild(end);
  window.__demoEnd = () => { end.classList.add('on'); p.style.opacity = 0; };
})();
"""


class Take:
    def __init__(self, page, name):
        self.p, self.k, self.m = page, page.keyboard, page.mouse
        self.dir = os.path.join(OUT, name)
        os.makedirs(self.dir, exist_ok=True)
        for f in os.listdir(self.dir):
            os.remove(os.path.join(self.dir, f))
        self.frames = []
        self.pos = [W * 0.65, H * 0.6]

    def w(self, ms):
        self.p.wait_for_timeout(ms)

    def start(self):
        self.k.press("Shift+D")  # expanded dimbar: slice/size for every dim
        self.w(600)
        self.p.evaluate(POINTER)
        self.m.move(*self.pos)
        self.cdp = self.p.context.new_cdp_session(self.p)

        def on_frame(ev):
            fn = f"{len(self.frames):05d}.jpg"
            with open(os.path.join(self.dir, fn), "wb") as fh:
                fh.write(base64.b64decode(ev["data"]))
            self.frames.append((ev["metadata"]["timestamp"], fn))
            try:
                self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
            except Exception:  # a late frame after the page closed
                pass

        self.cdp.on("Page.screencastFrame", on_frame)
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "everyNthFrame": 1,
                                               "maxWidth": W * DPR, "maxHeight": H * DPR})

    def stop(self):
        self.w(300)
        self.cdp.send("Page.stopScreencast")
        # the screencast goes quiet on a still page: pin the last frame's end
        self.frames.append((time.time(), self.frames[-1][1]))
        json.dump(self.frames, open(os.path.join(self.dir, "frames.json"), "w"))
        print(self.dir, len(self.frames), "frames", round(self.frames[-1][0] - self.frames[0][0], 1), "s")

    def follow(self, path, dur):
        t0 = time.monotonic()
        while True:
            u = min(1.0, (time.monotonic() - t0) / dur)
            x, y = path(u)
            self.m.move(x, y)
            self.pos[:] = [x, y]
            if u >= 1.0:
                return
            time.sleep(0.012)

    def go(self, x, y, dur=0.5, arc=14):
        x0, y0 = self.pos
        ease = lambda u: 0.5 - 0.5 * math.cos(math.pi * u)
        self.follow(lambda u: (x0 + (x - x0) * ease(u), y0 + (y - y0) * ease(u) - arc * math.sin(math.pi * u)), dur)

    def scroll(self, n, every=28):
        for _ in range(abs(n)):
            self.m.wheel(0, 100 if n > 0 else -100)
            self.w(every)

    def key(self, k, after=0):
        self.k.press(k)
        if after:
            self.w(after)

    def pane(self):
        """Centre of the biggest canvas on the page (the main pane)."""
        return self.p.evaluate("""() => { let b = null, a = 0;
          for (const c of document.querySelectorAll('canvas')) { const r = c.getBoundingClientRect();
            if (r.width * r.height > a && r.width > 0 && r.width < innerWidth * 0.9 && getComputedStyle(c).visibility !== "hidden") { a = r.width * r.height; b = r; } }
          return [b.left + b.width / 2, b.top + b.height / 2, b.width, b.height]; }""")


def brain_take(t):
    t.m.move(W * 0.52, H * 0.5)
    t.scroll(-16)  # open on the ventricles
    # walk through the grid once off camera, so it appears at once on camera
    for k in ("l", "Shift+ArrowRight", "l", "Shift+ArrowDown", "h", "h"):
        t.key(k, 700)
    for n in (-16, 26, -10):
        t.scroll(n, 40)
    t.w(500)
    for k in ("Shift+ArrowUp", "Shift+ArrowLeft", "h", "h"):
        t.key(k, 700)
    t.m.move(*t.pos)
    t.w(1200)
    t.start()
    t.w(400)

    # scroll through slices
    t.go(W * 0.52, H * 0.5, 0.6)
    t.scroll(-14)
    t.w(200)
    t.scroll(30)
    t.w(200)
    t.scroll(-16)
    t.w(600)

    # the other two orientations
    t.key("o", 1100)
    t.scroll(-6, 50); t.scroll(6, 50)
    t.w(300)
    t.key("o", 1100)
    t.scroll(8, 50); t.scroll(-8, 50)
    t.w(300)
    t.key("o", 900)

    # three planes at once, big one on the left
    t.key("v", 1000)
    cx, cy, pw, ph = t.pane()
    t.go(cx, cy, 0.45)
    t.m.down()
    t.follow(lambda u: (cx + 0.12 * pw * math.sin(2 * math.pi * u), cy - 0.14 * ph * math.sin(4 * math.pi * u)), 2.6)
    t.m.up()
    t.w(500)
    t.key("v", 900)

    # five scans across, then three volunteers down
    t.go(W * 0.5, H * 0.62, 0.5)
    t.key("Shift+ArrowRight", 2000)  # leaving ortho left the scan dim active
    t.key("l", 300)
    t.key("Shift+ArrowDown", 1600)
    # back to the slice dim and scroll all fifteen at once
    t.key("h", 150)
    t.key("h", 400)
    t.scroll(-14, 60)
    t.w(200)
    t.scroll(22, 60)
    t.w(200)
    t.scroll(-8, 60)
    t.w(1400)
    t.stop()


def heart_take(t):
    t.start()
    cx, cy, pw, ph = t.pane()
    t.w(300)
    t.go(cx + pw * 0.22, cy + ph * 0.18, 1.6)  # the still heart
    t.w(400)
    t.key("Space", 2200)  # beat

    # window / level while it plays. The triangle is 60 px tall and maps the
    # whole range, so the moves are small but walk the dot across it.
    t.p.evaluate("_dmenuZeroFloorVminUnlocked = true")  # let left/right move the level
    x0, y0 = cx + pw * 0.22, cy + ph * 0.12  # off the heart, so the triangle does not cover it
    t.go(x0, y0, 0.6)
    t.m.down()
    t.w(500)
    ease = lambda v: 0.5 - 0.5 * math.cos(math.pi * v)
    keys = [(0.0, 0, 0), (0.18, 0, 18), (0.42, 7, 18), (0.72, -6, 18), (1.0, 0, 7)]  # (u, dx, dy)
    def wl(u):
        for (u0, x_0, y_0), (u1, x_1, y_1) in zip(keys, keys[1:]):
            if u <= u1:
                v = ease((u - u0) / (u1 - u0))
                return x0 + x_0 + (x_1 - x_0) * v, y0 + y_0 + (y_1 - y_0) * v
    t.follow(wl, 5.0)
    t.w(500)
    t.m.up()
    t.w(600)

    # colormap while it plays
    t.go(cx + pw * 0.3, cy - ph * 0.3, 0.7)
    t.key("c", 600)
    t.key("c", 550)
    t.key("Enter", 2200)
    t.p.evaluate("__demoEnd()")
    t.w(4500)
    t.stop()


PORT = 8878


def load(path):
    req = urllib.request.Request(f"http://localhost:{PORT}/load", json.dumps({"filepath": path}).encode(),
                                 {"content-type": "application/json"})
    return f"http://localhost:{PORT}/?sid=" + json.load(urllib.request.urlopen(req))["sid"]


def main():
    # load the files themselves, so the brain keeps its NIfTI orientation
    server = subprocess.Popen([sys.executable, "-c", f"from arrayview._launcher import _serve_empty; _serve_empty({PORT})"])
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://localhost:{PORT}/ping"); break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as pw, pw.chromium.launch(executable_path=EXE) as b:
            for name, fn in [("brains.nii.gz", brain_take), ("heart.npy", heart_take)]:
                page = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=DPR)
                page.goto(load(os.path.join(os.path.abspath(DATA), name)))
                page.wait_for_timeout(4000)
                fn(Take(page, name.split(".")[0].rstrip("s")))
                page.close()
    finally:
        server.terminate()
        server.wait()


main()
