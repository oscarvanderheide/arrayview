"""Record the README teaser: drive the viewer in headless Chromium, capture
every painted frame with the CDP screencast, write frames + timestamps."""
import base64, json, math, os, sys, time
from playwright.sync_api import sync_playwright

URL = open(sys.argv[1]).read().split()[0]
OUT = sys.argv[2]
W, H, DPR = 960, 560, 2
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    os.remove(os.path.join(OUT, f))

OVERLAY = r"""
(() => {
  const st = document.createElement('style');
  st.textContent = `
  #demo-cap{position:fixed;left:26px;top:22px;display:flex;flex-wrap:wrap;align-items:center;gap:10px;max-width:250px;
    z-index:2147483647;pointer-events:none;opacity:0;transform:translateY(6px);
    transition:opacity .45s ease, transform .45s ease;font:500 15px/1.2 system-ui,-apple-system,"Segoe UI",sans-serif;color:#e8e8e8}
  #demo-cap.on{opacity:1;transform:none}
  #demo-cap .k{min-width:30px;height:30px;padding:0 9px;box-sizing:border-box;border-radius:7px;
    display:inline-flex;align-items:center;justify-content:center;background:#2a2c30;
    border:1px solid #4a4d53;border-bottom-width:3px;font:600 14px/1 ui-monospace,Menlo,monospace;color:#fff}
  #demo-cap .k.down{transform:translateY(2px);border-bottom-width:1px;background:#3a3d42}
  #demo-cap .t{letter-spacing:.01em}
  #demo-cap .s{flex-basis:100%;color:#a4a7ad;font-weight:400;font-size:13px;line-height:1.45}
  #demo-end{position:fixed;inset:0;z-index:2147483646;display:flex;flex-direction:column;
    align-items:center;justify-content:center;gap:22px;background:rgba(17,18,20,.9);opacity:0;
    transition:opacity .6s ease;pointer-events:none;font:400 15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#a4a7ad}
  #demo-end.on{opacity:1}
  #demo-end .cmd{font:500 22px/1 ui-monospace,Menlo,monospace;color:#fff;background:#232529;
    border:1px solid #3a3d42;border-radius:10px;padding:16px 24px}
  #demo-end .cmd .p{color:#6f737a;margin-right:12px}
  #demo-end .more{text-align:center;max-width:560px}
  #demo-ptr{position:fixed;left:0;top:0;width:22px;height:22px;z-index:2147483647;pointer-events:none;
    opacity:0;transition:opacity .3s}
  #demo-ptr.on{opacity:1}
  #demo-ptr svg{display:block;filter:drop-shadow(0 1px 1.5px rgba(0,0,0,.6))}
`;
  document.head.appendChild(st);
  const cap = document.createElement('div'); cap.id = 'demo-cap'; document.body.appendChild(cap);
  const ptr = document.createElement('div'); ptr.id = 'demo-ptr';
  ptr.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22"><path d="M3 2 L3 18 L7.5 14 L10.5 20.5 L13.2 19.3 L10.3 13 L16 13 Z" fill="#fff" stroke="#000" stroke-width="1.4" stroke-linejoin="round"/></svg>';
  document.body.appendChild(ptr);
  const end = document.createElement('div'); end.id = 'demo-end';
  end.innerHTML = '<div class="cmd"><span class="p">$</span>uvx arrayview your_file</div>' +
    '<div class="more">That was the short tour. There is a lot more in there.</div>';
  document.body.appendChild(end);
  addEventListener('mousemove', e => { ptr.style.transform = `translate(${e.clientX-3}px,${e.clientY-2}px)`; }, true);
  window.__demo = {
    cap(keys, text, sub) {
      const k = keys.map(x => `<span class="k">${x}</span>`).join('');
      cap.innerHTML = k + `<span class="t">${text}</span>` + (sub ? `<span class="s">${sub}</span>` : '');
      cap.classList.add('on');
    },
    hide() { cap.classList.remove('on'); },
    press(on) { cap.querySelectorAll('.k').forEach(k => k.classList.toggle('down', on)); },
    end(on) { end.classList.toggle('on', on); },
    ptr(on) { ptr.classList.toggle('on', on); },
  };
})();
"""

frames = []  # (timestamp, filename)


def main():
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--force-device-scale-factor=2"])
        pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=DPR)
        pg.goto(URL)
        pg.wait_for_timeout(4500)
        # set-up the clip should not show
        for k in ("v", "g", "v"):
            pg.keyboard.press(k)
            pg.wait_for_timeout(1200)
        pg.keyboard.press("h")  # back to the slice dim
        pg.evaluate("_dmenuZeroFloorVminUnlocked = true")
        pg.wait_for_timeout(800)
        pg.evaluate(OVERLAY)
        pg.mouse.move(W - 60, H - 120)
        pg.wait_for_timeout(300)

        cdp = pg.context.new_cdp_session(pg)

        def on_frame(ev):
            n = len(frames)
            fn = f"{n:05d}.png"
            with open(os.path.join(OUT, fn), "wb") as fh:
                fh.write(base64.b64decode(ev["data"]))
            frames.append((ev["metadata"]["timestamp"], fn))
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "png", "maxWidth": W * DPR,
                                          "maxHeight": H * DPR, "everyNthFrame": 1})
        w = pg.wait_for_timeout
        js = pg.evaluate
        kb, ms = pg.keyboard, pg.mouse
        pos = [W - 60, H - 120]

        def follow(path, dur):
            """Move the mouse along path(u), u in 0..1, in real time."""
            t0 = time.monotonic()
            while True:
                u = min(1.0, (time.monotonic() - t0) / dur)
                x, y = path(u)
                ms.move(x, y)
                pos[:] = [x, y]
                if u >= 1.0:
                    return
                time.sleep(0.012)

        def glide(x, y, dur=0.4):
            x0, y0 = pos
            ease = lambda u: u * u * (3 - 2 * u)
            follow(lambda u: (x0 + (x - x0) * ease(u), y0 + (y - y0) * ease(u)), dur)

        def key(k, hold=110):
            js("__demo.press(true)")
            kb.press(k)
            w(hold)
            js("__demo.press(false)")

        def part(keys, text, sub=None):
            js(f"__demo.cap({json.dumps(keys)}, {json.dumps(text)}, {json.dumps(sub)})")
            w(650)

        def gap(ms_=1200):
            js("__demo.hide()")
            w(ms_)

        def wheel(n, dy, every=0.035):
            for _ in range(n):
                ms.wheel(0, dy)
                time.sleep(every)

        # keep the browser painting so the screencast has a first frame
        w(1000)

        # 1 — scroll through slices
        js("__demo.ptr(true)")
        glide(W / 2 + 40, H / 2 + 20, 0.5)
        part(["scroll"], "Scroll through slices")
        wheel(28, -100)
        w(350)
        wheel(44, 100)
        w(350)
        wheel(16, -100)
        w(900)
        gap()

        # 2 — three planes
        part(["v"], "Three planes at once")
        key("v")
        w(1000)
        # drag the crosshair around inside the axial (left) pane
        cx, cy = W * 0.37, H * 0.45
        glide(cx, cy, 0.35)
        ms.down()
        follow(lambda u: (cx + 0.09 * W * math.sin(2 * math.pi * u),
                          cy - 0.16 * H * math.sin(4 * math.pi * u)), 2.6)
        ms.up()
        w(900)
        key("v")
        w(900)
        gap()

        # 3 — switch between scans (4th dim)
        part(["click"], "Pick another dimension", "in the bar at the top")
        glide(593, 31, 0.5)
        ms.down(); w(90); ms.up()
        w(500)
        glide(W / 2 + 40, H / 2 + 20, 0.45)
        part(["↑"], "Step through it", "here: five scans of the same volunteer")
        for _ in range(4):
            key("ArrowUp")
            w(950)
        for _ in range(4):
            key("ArrowDown", 70)
            w(230)
        w(800)
        gap()

        # 4 — side by side
        part(["s"], "Side by side")
        key("s")
        w(1300)
        part(["s", "3"], "Hold s to choose how many")
        js("__demo.press(true)")
        kb.down("s")
        w(900)
        kb.press("3")
        w(700)
        kb.up("s")
        js("__demo.press(false)")
        w(1500)
        gap()

        # 5 — window / level, on the grey image
        key("s")  # back to one image
        w(800)
        glide(W / 2, H / 2, 0.4)
        part(["click", "hold"], "Window / level", "drag up and down for the window,<br>left and right for the level")
        ms.down()
        w(500)
        x0, y0 = W / 2, H / 2
        def wl(u):
            # down into the triangle, sweep the level both ways, settle
            ease = lambda v: v * v * (3 - 2 * v)
            if u < 0.2:   # down: narrow the window
                return x0, y0 + 22 * ease(u / 0.2)
            if u < 0.75:  # level both ways, deep in the triangle
                v = (u - 0.2) / 0.55
                return x0 + 11 * math.sin(2 * math.pi * v), y0 + 22 - 4 * math.sin(math.pi * v)
            v = ease((u - 0.75) / 0.25)  # back up to a mild setting
            return x0 + 3 * v, y0 + 22 - 17 * v
        follow(wl, 5.0)
        w(400)
        ms.up()
        w(1200)
        gap()

        # 6 — colormap
        glide(W * 0.80, H * 0.16, 0.4)
        part(["c"], "Change the colormap")
        key("c")
        w(900)
        for _ in range(3):
            key("c")
            w(800)
        key("Enter")
        w(1800)
        gap(600)

        # 7 — end card
        js("__demo.ptr(false)")
        js("__demo.end(true)")
        w(6000)
        # the screencast goes quiet on a still page: pin the last frame's end
        frames.append((time.time(), frames[-1][1]))

        cdp.send("Page.stopScreencast")
        b.close()
    with open(os.path.join(OUT, "frames.json"), "w") as fh:
        json.dump(frames, fh)
    print(len(frames), "frames", frames[-1][0] - frames[0][0], "s")


main()
