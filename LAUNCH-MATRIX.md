# Launch matrix

Every way ArrayView can be asked to show something, and whether that way is
actually known to work. **Most rows say "never verified". That is the point of
this file** — it marks where any claim about ArrayView is a guess. Rows get
verified as work reaches them; an unverified row is not a task, it is a warning.

**Current priorities: the VS Code rows — CLI (rows 1-4) and Explorer clicks
(rows 19-20).**

## How to use it

Before changing launch, display, or server code:

1. Name the rows you are changing.
2. Name the rows you could plausibly break (same call site, same window target,
   or same environment).
3. After the change, re-check those rows and update the Status column with the
   date and the evidence label.

Evidence labels, as in `AGENTS.md`: `real host` (the actual target machine),
`real process` (a real launch, not the target environment), `component` (test
doubles), `unavailable` (could not be tested). **Never upgrade a label without
re-running the check.** A row's status is about the *last time it was seen
working*, not about whether the code looks right.

Display success means the requested array's **first rendered frame**. A process
starting, a port answering, a tab opening, or a socket connecting is not success.

## The dimensions

These multiply into thousands of combinations. The table below lists the ones
that actually occur, not the cross-product.

- **Call site** — CLI (`arrayview` console script), Python (`arrayview.view()`),
  VS Code Explorer click (`arrayview.openFile` / `arrayview.openFolder`),
  empty server (`--serve`).
- **Window target** — `vscode` (built-in browser tab over a forwarded port),
  `native` (PyWebView desktop window), `browser` (system browser), inline
  (Jupyter IFrame), `none` (returns a URL, opens nothing).
- **Environment** — local desktop, VS Code remote tunnel, VS Code Remote SSH,
  plain SSH, Jupyter local, Jupyter remote.
- **OS** — Linux, macOS, Windows.
- **Storage** — fast local disk, slow network mount (NFS, SMB).
- **Array** — small, large (progress reporting path), directory/collection.
- **Lifecycle** — cold start (no server yet), warm repeat, several viewers at
  once, close one, close all, shutdown with no orphans.

`window` resolution, from `_resolve_window_mode`: explicit `--window` wins, then
`--browser`, then config, then `vscode` if launched from a VS Code terminal;
`native` is rewritten to `vscode` under VS Code remote.

## The table

### 2026-11-23 arrays in SSH FS folders (opener 0.15.81)

New row 23. A click on an array in an SSH FS workspace folder (`ssh://name/path`)
used to look for the file on the local disk. The opener now starts ArrayView on
that machine over ssh (`name`, or its entry in `arrayview.sshHosts`), forwards a
free local port to it, and shows the newest session for that file through the
ordinary open-preview request.

- Rows that share the changed entry point: 19-22 (Explorer clicks). The only
  change for them is an early branch on the document's scheme; none of them was
  re-run.
- Not covered: a server left running on the other machine after the tab closes,
  two clicks on the same file in quick succession (the session is picked as
  "newest for this path"), and hosts where ssh asks for a password.

### 2026-11-19 Windows: spawned server always "did not claim port"

Rows changed: every Windows launch that spawns a background server (CLI
`arrayview <file>`, `--serve`, Python `view()`). The launcher waited for the
listener's pid to equal the child it started. On Windows a venv's `python.exe`
(uvx, uv, `python -m venv`) is a launcher that runs the real interpreter as its
child, so the pids never matched and every launch failed on any port. `/ping`
now also reports `ppid`; the wait accepts either. Reported from a local VS Code
terminal on Windows with `uvx arrayview`. Evidence: `component` (Linux, a
middle process spawning the server as its child, as the Windows launcher
does); `real process` for the unchanged Linux CLI `--window none` path.
Windows host: `unavailable` — needs a re-run on the colleague's machine.

### 2026-11-18 shared machines and network homes (opener 0.15.78–0.15.80)

Trigger: a colleague (Linux PC, NFS home also mounted on roodnoot) used Remote
SSH into roodnoot while another user's VS Code on roodnoot forwarded port 8000
to an ArrayView on a third machine. Every assumption that a port, a forward or
`~/.arrayview` is private to one user on one machine failed.

- Window registrations carry `host`; only their own host judges or deletes
  them; the opener restores its registration if an older opener deletes it.
- In-flight request recovery only touches this window's (or a same-host
  window's) requests; young `.tmp` writes are left alone.
- Explorer clicks only reuse a server with this uid and hostname, found via the
  per-user instance registry, not "whatever is on 8000".
- Python reuse requires same uid **and** hostname; with the requested port held
  by someone else it reuses the user's own registered server.
- Remote VS Code windows skip a foreign-held port like local ones (the old
  "remote must keep the requested port" refusal is gone).
- The SSH relay refuses another local user's server.

Rows touched: 6, 21 (Remote SSH), tunnel rows, Explorer clicks (local and
remote), plain-SSH relay. Evidence: `component` (planner, registry and opener
unit tests). Real-host recheck: the colleague's setup after release.
Server owner check (same day, after the above): on Linux every request and
WebSocket except `GET /ping` is refused (403 / close 4403) when the client end
of the loopback connection belongs to another non-root uid (sock_diag lookup,
~15 µs; /proc/net/tcp fallback). No URL or viewer change. Not enforced on
macOS/Windows or when the owner is unknowable (container port maps, non-loopback
clients); `ARRAYVIEW_ALLOW_OTHER_USERS=1` turns it off. Evidence: `real process`
(server faking a foreign owner: /sessions, /load, page, ::1 and WebSocket all
refused, /ping open; owned server: load, page, metadata, WebSocket fine) and
the browser suite (78 pass; the 2 failures also fail with the check off).
Remote SSH / tunnel forwarders are the user's own processes, so those rows
should be unaffected — not yet seen on a real host.

### 2026-11-11 several arrays always open as one stack — CLI, Python, Julia, MATLAB

Rows changed: every CLI row when several files come with `--overlay`,
`--compare` or `--watch` (they now stack like plain files instead of using the
per-array compare); Python `view(a, b, ...)` with `overlay=` or arrays of
different sizes, in-process and on a running server (the running-server path
used to drop `overlay=` silently); Julia/PythonCall with several arrays,
`overlay=` or `rgb=` (was: one array only, overlay and rgb dropped); the MATLAB
wrapper (several arrays, all `view()` options, returns handles). Rows that
could break: single-file CLI launches, `--match` with pattern overlays,
single-array Julia. No display or opener code changed.

- `real process`: `uv run arrayview a.npy b.npy --overlay mask.npy --window
  browser` on a new server and again on the running one (3 files): first frame
  side by side, mask on every pane; mixed sizes show the mask only where it
  fits. `a.npy --compare b.npy`: two panes. `w1.npy w2.npy --watch`:
  overwriting w2 on disk redrew pane 2 only. Single file + overlay unchanged.
  `a.npy small.npy --overlay mask.npy --watch --window none`: loaded and
  released, no server left (row 11).
- `real process`: Python script `view(a, small, c)` and `view(a, b,
  overlay=m)` in-process, and `view(a, small, a*2, overlay=m)` against a
  standing `_serve_empty` server: first frame, three panes, per-array
  `update` redrew its pane, a wrong-size `update` refused.
- `real process`: real `julia` + PythonCall, `av.view(a, small, b; overlay=m,
  voxel_size=(1,1,3), window="browser")`: first frame, three panes, overlay,
  `h[2].update(...)` redrew pane 3. Single-array Julia call re-checked. A name
  with a non-ASCII character no longer breaks the server start in a C locale.
- `unavailable`: MATLAB (did not start in batch mode on this machine), every
  VS Code display row, native window. Their statuses below are unchanged.

### 2026-11-10 first image read at load time; opener 0.15.75 takes its own click at once

Python, every row that loads a file or collection through the server (1-4, 16,
18-20, 23-25, 35): the slice the viewer opens on is read as soon as the session
exists instead of when the tab asks for it. Rows that could break: the same —
a wrong guess of the opening view costs one extra slice read; launches with
their own starting view, RGB, ragged collections and the array picker are left
alone.

- `real process`: CLI-launched server, headless Chromium, cold SMB `.nii`
  files. Click-like open through a leased viewer port: viewer asks -> image
  sent 6-12 ms (real host before: ~430 ms), image on screen, 0 failed requests.
  Cold single file, cold `--match` (9 files), and both launched again from the
  CLI against the running server: 10-62 ms, image on screen. Servers exited on
  their own. `tests/test_first_slice_warmup.py`.
- `real host`: **not run**; statuses below unchanged. Check:
  `uv run python scripts/first_image_wait.py <day>`.

Opener 0.15.75, rows 19-20, 30 (Explorer click with the server running): the
window takes the request it has just written instead of waiting for its own
file watcher (a fixed 100 ms). Could break: the same rows, and 29/31 if a
request were taken by the wrong window — the request is still claimed by
rename and still carries its window id. `component` only (`node --check`,
bundle test). `real host`: **not run** — needs install + window reload.

### 2026-11-09 viewer port answers `Connection: close`; faster collection scan

Rows 1-4, 16, 19-20, 23-26, 29, 35 (every VS Code tunnel tab: they all load
from the private viewer port). The port now closes each HTTP connection after
its response, so VS Code's browser proxy has no idle connection to reuse after
the server has dropped it — the measured cause of blank tabs on a port idle
for more than ~30 s (29-46 % of such launches, 774 launches Oct 1 - Nov 9).
Rows that could break: the same ones (page, script, status reports and the
WebSocket all cross that port). Rows 5-15, 17, 21-22 do not use a viewer port.

- `real process`: `tests/test_viewer_port.py`; a CLI-launched SMB `.nii`
  loaded through a leased viewer port in headless Chromium, first frame and
  scrolling, 0 failed requests.
- `component`: Node replica of VS Code's proxy pooling, before and after.
- `real host`: **not run**. Until it is, every status below is unchanged.
  Check: reused-port blank rate in `~/.arrayview/extension.log` after the
  server has been restarted on this code.

`--match` on NIfTI (rows 2, 20 with collections): plain `.nii` headers are read
in one read instead of through `nibabel.load`. `real process`: cold
`uv run arrayview --match "<53 SMB files>" --window browser`, headless, first
frame 3.63 s → 2.10 s, same collection summary printed.

### 2026-10-12 loading screens and click handover (opener 0.15.66–0.15.70)

Rows 19–20 (Explorer clicks) and every integrated-browser row: the opening
progress moved from a notification to the status bar (a notification over
the built-in browser paused it and stalled first frames), the click tab is
plain / "Starting ArrayView", and the viewer shows its loading screen only
after 0.6 s.

- `real host`: owner clicked arrays (small and large_array.npy) in the VS Code
  tunnel window after reloading to 0.15.70 and confirmed the sequence. CLI
  launches from the window's terminal environment rendered on attempt 0.
- `real process`: headless Chromium state captures for quick, large local and
  SMB opens; browser suite passes.
- Not exercised: folder clicks (20), local VS Code / Remote SSH (6, 21–22).

### 2026-10-12 early viewer connection

The page head now opens the viewer's WebSocket while the viewer script is
still downloading; the viewer adopts it if the address matches. Affects every
WebSocket viewer: rows 1–4, 16, 19–20, 23–26, 29, 35 (tunnel), 5–10 and
21–22 (browser, native, other VS Code), 12–14 (Jupyter). Jupyter proxy pages
(34), HTTP transport and the relay hedge skip it and connect as before.

- `real host`: VS Code tunnel, public CLI from the window's own terminal
  environment, fresh working-tree server on port 8962: small.npy (cold start,
  23), then medium.npy and maps.nii (289 MB) while earlier tabs stayed open
  (24, 25) all rendered on navigation attempt 0. Page-side navigation→first
  frame: 0.71 → 0.50 s (first open) and 0.46 → 0.30–0.36 s (repeat).
- `real process`: headless Chromium against a real served session; browser
  suite (23 tests) passes.
- Not exercised: Explorer clicks (19–20), Julia (35), Jupyter (12–14),
  native (8–10), Remote SSH (6, 21).

### 2026-09-16 bounded background checks

Branch `fix/tunnel-background-checks` changes the integrated-browser viewer's
background pings only. Affected consumers: rows 1–4, 16, 19–20, 24–26,
29–30, 32, and new Julia/PythonCall row 35. Cold startup (23) shares the viewer;
ordinary browser, native, and inline viewers (5–10, 12–15, 21–22, 34) must keep
ignoring integrated-browser warming. No opener, forwarding, ownership, or
render-mode routing changes are included.

- `real process`: real served Chromium pages reproduced the old failure:
  repeated background checks occupied six HTTP connections; two existing
  viewers with six stalled checks prevented a third navigation from loading.
  Six regression cases now cancel checks before headers or during a partial
  body, render the third array without closing either older page, and suppress
  further background checks on the failed page. A fresh working viewer warms
  normally; a non-integrated viewer does not warm. This is not evidence of
  induced fault recovery on the physical Mac tunnel.
- `real host`: two Julia/PythonCall public calls through the actual Mac/Linux
  tunnel, using the patched server on port 8124, rendered in distinct tabs on
  attempt 0. Correlated requests `fb54c053df2144cd9a8468148b9d1861` and
  `89fc84e8eee64795a14d1c97a45574e7` reached first frame at
  19:19:12.528Z and 19:19:15.262Z; callers returned successfully. The owned
  test server was stopped; its main and delivery ports closed while the
  original Julia process and server on 8123 stayed running.
- `unavailable`: induction of the original stalled Mac tunnel, idle recurrence,
  CLI/Explorer rechecks, cold launch, user-driven display close/session release,
  and other IDE/environment rows. Their older status is retained below.
  With user approval the original server on 8123 was replaced by patched
  persistent server PID 235567. Two further `real host` Julia/PythonCall calls
  rendered on attempt 0 at 19:23:11.504Z and 19:23:14.178Z (requests
  `ccfd76a4df084f84abb285d9dbcd2d72` and
  `f498768ea6e54e0cb998a8f4a8da73de`). Julia PID 14024 remains alive.
  The editable PythonCall installation requires no release or reinstall.

### Measuring a launch: do not trust the phase journal for a breakdown

The viewer's `navigation-arrived` / `script-loaded` / `ws-open` /
`metadata-loaded` / `frame-rendered` phases are reported to the backend
through **one serialized chain** (`_launchPhaseTail` in `_viewer.html`): each
report waits for the previous report's HTTP round trip. Over a tunnel that is
~100-150 ms per link, so the recorded phases are spaced roughly one round trip
apart **no matter when the events actually happened**. The totals are real; the
gaps between phases are an artifact, and a 2026-09-07 breakdown built from them
was wrong.

To measure for real, drive the page with a browser and read client-side
`performance.now()` marks, and put a latency proxy in front of the server to
imitate the tunnel. Both helper scripts are in the 2026-09-07 work: a TCP relay
adding a fixed one-way delay, plus a Playwright script recording page arrival,
socket creation, socket open, first send, first frame bytes, and first painted
pixels. At a 120 ms round trip a warm cached launch paints ~475 ms after
navigation starts, of which ~3 round trips are network and ~100 ms is the
client.

### 2026-09-07 launch-speed changes — rows touched

Three changes on branch `perf/faster-launch` touch every row that starts a
server process or loads the viewer page; none changes *what* opens or *when*
in the launch order, only how soon each step can happen:

- **Terminal launch no longer imports IPython to ask "am I in a notebook?"**
  and no longer retries a health ping on a port nobody listens on. Rows 1-11,
  19-24. Evidence: `real process` (traced CLI launches on this host; the time
  before the launch plan exists fell from ~400-500 ms to ~165 ms).
- **The viewer page is served in two parts**: a ~48 KB (gzipped) per-launch
  page and one immutable `viewer-<hash>.js` the browser keeps across launches.
  Every row that shows the page: 1-10, 12-22, 34. Evidence: `real process`
  (headless Chromium: first load 400 KB, second load 0 bytes for the script,
  first frame rendered both times); `component` for the private tunnel route
  `/_av/<tab>/<nav>` (browser tests). Rows 1-4 need a `real host` re-check —
  that route is the one desktop-tunnel launches actually use, and the same
  check will show whether the page's animation library now loads there (it
  404'd under that route before this change).
- **A spawned server answers `/ping` before its web framework has imported**
  (`_bootstrap_app.py`); other requests wait in line and are served the moment
  the real app attaches. Rows 1-11, 19-24 (every spawned daemon; `--serve` and
  in-process `view()` servers are unchanged). Evidence: `real process` — traced
  spawns answered `/ping` at ~180-350 ms instead of ~600-670 ms, a page request
  sent during boot was served 0.6 s after spawn, and a forced framework-import
  failure still answered `/ping` and then exited with code 1 (so the launcher
  reports the failure as before). Row 11 (`--window none`) re-verified
  `real process` 2026-09-07 with the full load-register-release cycle.

- **The page carries the array's description** (`BOOT_METADATA`), so the viewer
  no longer waits for the server to push the same thing over the socket it has
  just opened. It waits only for the socket to open, which it must do anyway.
  Every row that shows the viewer page. Evidence: `component` (browser through
  a 120 ms latency proxy: first painted pixels ~535 ms → ~475 ms warm). Falls
  back to the push whenever the description is not already known — a
  still-loading session, an unknown sid, no sid — because that path is also the
  only one that can report read progress while a file loads.
  **Ordering constraint, learned by breaking it:** everything after the first
  render in the viewer's boot assumes the socket is already open. Letting the
  first render fire later from the socket's own open handler interleaved it
  with compare-mode entry and left an invalid-compare launch stuck with no
  visible canvas (1 in 6 runs; main 0 in 6). Boot therefore waits for the open.
  Re-checked 2026-09-07 `real host` by the user on a desktop tunnel: a warm
  CLI launch, `--kill`, and a cold CLI launch after that kill all rendered
  their first frame and reported ready (rows 1, 23, 24, 27, 28). The
  invalid-compare path was **not** re-checked on a real host; it is covered
  by `test_invalid_compare_url_falls_back_to_base_view` (10/10 after the fix).

Re-checked 2026-09-07 `real host` by the user: rows 1 and 24 (public CLI
launch from a tunnel terminal, twice in a row) work; reported as "maybe a bit
faster", not instant. A request log on the real host then showed the built-in
browser re-downloading the script on every launch, because under the private
route its relative address contained the per-launch tab key. With absolute
addresses on that route (same day, `real host`): the second launch fetched
the page only, no script and no animation library. Still not re-checked on a real host after these changes:
rows 2-4, 8-10 (native window waits on the same daemon), 23 (cold start).

Status is **`never verified`** unless a dated entry says otherwise.

### 2026-09-25 playback transport change

WebSocket compression was disabled at all four server start sites. This affects
WebSocket viewers in CLI, Python, notebook, and IDE rows (1–10, 12–22, 23–26,
29–32, 34); no display routing or ownership policy changed. With the actual
`large_array.npy` (256×256×192×4×4), a real served Chromium process at
120 steps/s showed 18–19 displayed FPS before and 50–56 after. A spawned CLI
server's main and extra viewer ports showed 57 and 58 FPS after the change,
with the array's first frame visibly rendered. Two repeat loads also rendered.
This is `real process` evidence; tunnel throughput and the actual IDE browser's
FPS remain `unavailable`, so no IDE display row is upgraded on this measurement.
The public VS Code CLI launch returned successfully, but its IDE frame was not
independently captured. The public `--window browser` launch failed at display
handoff before a frame (row 5), separately from the measured frame transport.
The no-display CLI command loaded and released this file before and after the
change (`real host`, row 11). Test servers on ports 8192–8195 were stopped.

2026-11-07 several files always stack: changes the CLI multi-file route (rows 5
and 11, and every display row's multi-file launch). Two to four plain files now
load as one stack like five or more, and the viewer opens a stack of 2-4 side by
side (`--mode ortho` / `qmri` become rows per pane, as before). Plain files with
`--overlay`/`--rgb`/`--watch` still take the old compare route. Seen working
2026-11-07 `real process`: `uv run arrayview a0.npy a1.npy [a2.npy] --window
browser` and `a0..a5.npy`, plus `--mode ortho` and `--match ... --overlay gt=...`,
opened in headless Chromium through the `BROWSER` hand-off; first frame rendered
side by side (two, three) or single (six). Row 11 `real host`: `uv run arrayview
a0.npy r1.npy --window none --port 8779` (different shapes) loaded and released,
no server left. VS Code tab rows not exercised.

2026-10-31 more-than-four-files order fix: changes the CLI stack route for rows
5 and 11, and the shared `/load` route that could affect rows 4 and 20. Before
the fix, `uvx arrayview <5 .nii files> --window browser --port 8765` (0.51.0)
printed the typed order but displayed the files sorted by path. After it, the same
command through `uv run`, driven in headless Chromium on the real host (`real
process`, not a VS Code tab), rendered a first frame, and pixel values at all five
stack positions matched the files in the typed order. Row 11 re-run `real host`.
Rows 4, 5 and 20 are not upgraded: their GUI boundaries were not exercised.

2026-10-12 network collection fix: rows 4 and 20 are affected by allowing
`--match` collections to follow the existing direct-loading default. The shared
`/load` route also affects collection loading into any existing display. Their
GUI boundaries remain `unavailable` for this fix. Row 11 is the real-host gate:
`uv run arrayview --match '/smb/user/oheide/DS-Data/Radiotherapie/Research/Project/MRSTAT/studies/securo/recons/SEC_00*/low_rank/parameter_maps.nii' --window none --port 8237`
loaded and released nine cases, twice, and reported no remaining server.
The original command without the separate port reached an already-running
older server and reproduced its collection refusal; it was left untouched.
Focused CLI and `/load` tests (`component`) cover default direct access,
explicit direct access, and enabled staging for direct and nested mounts,
plus ordinary local collections. Single-file display routing is unchanged.

### 2026-10-15 mode-combination cleanup (branch cleanup/mode-combinations)

Rows changed: none directly. Two edits sit near launch code:

- The viewer's start-up for **several arrays plus `--mode`** now opens the
  comparison in that mode (`--mode ortho` → compare 3-plane, `--mode qmri` →
  compare qMRI) instead of dropping the other arrays. It runs after the first
  frame path, so it can affect every row's multi-array launch. Seen working
  2026-10-15 `real process`: `uv run arrayview a.npy b.npy --mode ortho
  --window browser` on Linux, opened in a headless browser through the
  `BROWSER` hand-off, first frame rendered in compare 3-plane with file names.
  Single-array launches unchanged (same headless check).
- The process-liveness check used for VS Code window registrations and the
  extension-install lock no longer calls `os.kill(pid, 0)` on Windows (signal
  0 is Ctrl+C there, so every window looked dead). Linux/macOS take the same
  path as before. Windows evidence: `component` only (unit test with the
  Windows branch forced); no Windows host was available. Rows that could be
  affected on Windows: any VS Code terminal launch on a Windows desktop (not
  yet a row) and row 10.

### 2026-10-20 Windows robustness pass (static review, no Windows host)

Rows changed: row 10 and every Windows launch that is not yet a row. Linux
and macOS behaviour is unchanged by each edit below; each Windows branch is
`component` evidence only.

- `.npy` files whose first view is not cheap from disk, and gzip NIfTI, read
  without `os.pread`/`os.preadv` (Windows has neither; the load raised).
- `arrayview stop` / `instances` and the startup lock share one per-user
  folder on Windows instead of a folder per process.
- The CLI replaces unencodable characters on Windows output instead of
  raising, and background servers start without a console window.
- VS Code registration/settings files are read and written as UTF-8.
- Server ports are bound exclusively on Windows, so a second server can no
  longer bind a port another one already holds.

Linux recheck the same day, `real process`: `uv run arrayview <file>
--window browser` against a running server, opened in headless Chromium at
100 %, 125 % and 150 % display scaling; first frame rendered in every mode
tried, no page errors.

### CLI

| # | Environment | Window | Array / storage | Status |
|---|-------------|--------|-----------------|--------|
| 1 | VS Code tunnel, Linux | vscode tab | small, fast local | **0.15.59: verified 2026-08-21 `real host`** — the public CLI launch rendered on navigation attempt 0 in the intended tab; the opening notification ended on the correlated first frame. |
| 2 | VS Code tunnel, Linux | vscode tab | small, fast local, **first open after ~1 min idle** | **0.15.59: verified 2026-08-21 `real host`** — the first launch after about 16 minutes idle rendered on attempt 0. Separately, the 0.15.58 diagnostic reproduced a lost idle navigation and proved attempt 3 could recover with the byte-identical address in the same tab at 5.76 s. |
| 3 | VS Code tunnel, Linux | vscode tab | large (88 MB, 4-D), fast local | **0.15.53: verified 2026-08-18 `real host`** — four large-array launches across two five-launch batches rendered on their first navigation; a ~3.25 s load was retained without replacement |
| 4 | VS Code tunnel, Linux | vscode tab | slow network mount (NFS/SMB) | **0.15.53: 2026-08-18 `component`; no network-mount launch was exercised**. Previous design verified 2026-08-11 `real host`, by the user |
| 5 | VS Code tunnel, Linux | browser | any | **failed 2026-09-25 `real host`** — `uv run arrayview large_array.npy --window browser --port 8187` reached display handoff, then reported that the array kept failing to load; no first frame was observed. Unrelated to WebSocket compression; this row remains open. |
| 6 | VS Code Remote SSH | vscode tab | small, fast local | **verified 2026-11-17 `real host`, by the user** — `uv run arrayview` (demo) from a Remote-SSH window (macOS laptop → roodnoot over devtunnel-forwarded port 22) rendered in the VS Code tab. Before opener 0.15.77 every launch failed with "Another ArrayView backend now owns this port": the readiness probe pinged the client-side `asExternalUri` address (laptop 8001), which does not exist on the remote host where the extension runs. Probes now use the backend URL. **Failed 2026-11-18 `real host`, colleague on Linux** with a network home shared by her own PC: the PC's local VS Code opener deleted the remote window's registration (pid checked on the wrong machine) → "terminal opened before its window reloaded". Fixed in opener 0.15.78 (registrations carry the host; `component` evidence only, real-host recheck pending release). |
| 7 | plain SSH, no VS Code | browser | small | never verified |
| 36 | Rex terminal on a remote host (Rex app on the Mac) | native window on the Mac via `arrayview rex setup` helper; Cmd-click link as backup | small (demo, 64×64×8 npy) | **verified 2026-11-21 `real host`, by the user** — GitHub Codespace in a Rex remote terminal, no SSH variables: `uv run arrayview` prints the link and returns; the Mac helper sees the launch and opens a tabbed native window with the tutorial (user saw it). A second launch (`arrayview second.npy`) opened as a new tab in that window (user saw it). Closing the window closed the forward, and the remote server then exited. Without the helper, Cmd-clicking the printed link renders in the browser (seen with the earlier build). The server now waits 10 min for a first viewer (was 20 s). Rex has no action for opening a link on the Mac from the remote, which is why the helper exists. |
| 8 | local desktop Linux | native window | small | never verified |
| 9 | local desktop macOS | native window | small | **verified 2026-11-06 `real host`** — `uv run arrayview --window native` (no file, opens the demo with overlays) and `uv run arrayview a.npy --window native` both rendered their first frame in a native window from a macOS terminal. Before the fix the no-file demo opened in the browser because overlay views skipped the native window. |
| 10 | local desktop Windows | native window | small | never verified |
| 11 | any | none | any | **verified 2026-11-07 `real host`** — two-file stack of different shapes: `uv run arrayview a0.npy r1.npy --window none --port 8779` loaded and released, no server left. Earlier: **verified 2026-10-31 `real host`** — five-file stack: `uv run arrayview <5 .nii files> --window none --port 8767` loaded and released, reporting that no server remained. Earlier: **verified 2026-09-25 `real host`** — `uv run arrayview large_array.npy --window none --port 8188` loaded and released the 1.6 GB array before and after the change, reporting that no server remained. This mode is a safe loader, not a URL for later viewing. |

### Python `arrayview.view()`

| # | Environment | Window | Array / storage | Status |
|---|-------------|--------|-----------------|--------|
| 12 | Jupyter local | inline IFrame | small | never verified |
| 13 | Jupyter remote (VS Code tunnel) | inline IFrame | small | **2026-08-19 `real host`: works — the array renders in the cell.** Root cause: a cell's output renders in a webview on the VS Code *client*, which has no listener on this host's `localhost` and no devtunnel cookie, so a private forward answers it with a GitHub sign-in redirect and the cell stays black. Measured directly: `curl` of the forwarded address from this host returns `302` to `.../auth/github`. The viewer *tab* is immune because VS Code fetches that page itself, remote-side, over the private route — which is why the tab kept working throughout and why three earlier sessions concluded "webview sandbox blocks it". It is not a sandbox: nothing is blocked, the address simply does not resolve to the backend. Fix: inline requests (only) ask the opener to publish that one port, restoring the pre-2026-07-29 `remote.tunnel.privacypublic` promotion verbatim (`resolvePublicTunnelBase` in `extension.js`, opener v0.15.57), over a dedicated `public-port-request-*.json` signal that does not touch the tab pipeline. Two obstacles found on the way, both fixed: (1) the `jupyter-server-proxy` relative-URL route was picked inside VS Code's own notebook, which has no Jupyter page to resolve it against — the page now picks the route from its own origin, because gating it in Python on `_in_vscode_terminal()` regressed a `jupyter lab` started from a VS Code terminal and opened in a browser (row 34); (2) `_viewer_port_url` / `_server_id_for_url` probed the loading-page stub instead of the backend on cold starts (row 16). Standing hazard: publishing needs a free forwarded-port slot, and VS Code auto-forwards every listening port it notices (MATLAB, kernel zmq, its own server), which exhausted this tunnel's `PortsPerTunnel` limit and produced a silent 26s black cell. Measured with Microsoft's `devtunnel` CLI: the cap is **10 ports per tunnel**, and 6 of the 10 were orphaned registrations no VS Code window showed (`devtunnel port list <tunnel>` names them; `ss` says nothing listens). That limit message is now shown in the cell instead of swallowed, and `remote.autoForwardPortsSource` is `output` on this host so process-scan forwarding stops refilling the tunnel |
| 14 | Jupyter any | native / browser | small | never verified |
| 15 | plain Python, local desktop | native (auto) | small | never verified |
| 16 | plain Python, VS Code tunnel terminal | vscode tab | small | **2026-08-19 `real host`, fixed** — the correlated port lease (`_viewer_port_url`, `_server_id_for_url`) was probing the loading-page stub instead of the real backend on every cold start over a tunnel: the stub answers any path including `/ping` with placeholder HTML, so the lease's JSON parse failed (or, once that was patched, `_server_id_for_url` silently returned `None` from the same stub-probing bug, making `expectedServerId` empty and the lease 400). Reproduced 100% on a cold kernel/process start; fixed by unwrapping the loading-page URL before probing. Confirmed against the user's live tunnel kernel, cold start, 4/4 |
| 17 | any | `window=False` | any | **verified 2026-09-26 `real process`** — `view(vol, window=False, port=8767, index=..., cmap=..., vmin=..., vmax=...)` returned a URL and opened nothing; a headless browser on that URL rendered the first frame with the requested starting view. |
| 18 | any | multiple arrays (2-4 handles) | any | **2026-11-11 `real process`** — same-shape arrays now stack like CLI files. `view(a, b, window=False, port=8791)` (in-process server) and the same call against an already-running server on 8794 each returned two handles in under 0.2 s; headless Chromium on the URL rendered both panes side by side named "1 · a" / "2 · b"; `hb.update(...)` changed only the second pane; closing both handles worked. Different shapes (`view(a, c)`) still open the old compare. Display rows 12–16 (inline, native, VS Code tab) were not re-run. Earlier: verified 2026-08-06 `real host` as a compare group |
| 35 | Julia/PythonCall, Linux host with macOS VS Code tunnel client | vscode tab | small, fast local | **2026-09-16 `real host`** — `using PythonCall; av=pyimport("arrayview"); av.view(rand(Float32,32,32); name="Activated loading check", port=8123)` exercised twice after activation on the original port: two distinct tabs, first frame and successful caller return on attempt 0. Two earlier calls on patched test port 8124 also passed. Stalled-route recovery remains `real process`, not induced on this host. |

### VS Code Explorer click

| # | Environment | Window | Array / storage | Status |
|---|-------------|--------|-----------------|--------|
| 19 | VS Code tunnel, Linux | vscode tab | small, fast local | **0.15.53: 2026-08-18 `component`; no Explorer-click launch was exercised**. Previous design verified 2026-08-06 `real host`, by the user |
| 20 | VS Code tunnel | vscode tab | folder / collection | **current handoff change: 2026-08-14 `component`; real-host revalidation unavailable**. A valid collection passed on the previous design 2026-08-06 `real host`; misleading invalid-collection errors remain separate |
| 21 | VS Code Remote SSH | vscode tab | small | never verified |
| 22 | VS Code local (no remote) | vscode tab | small | never verified |
| 23 | VS Code local window, file in an SSH FS folder on another machine (opener 0.15.81) | vscode tab | small `.npy` on roodnoot | **2026-11-23 `real host`, by the user**: one click on a 5x64x256x256 array showed it in a tab. Mac window, SSH FS 1.27.0, ssh through a shared connection. Repeat clicks, closing the tab and shutdown of the server on the other machine were not checked |
| 37 | File manager right-click → Open With, local desktop Linux (`arrayview --install-desktop`) | default for a launch with no terminal | small | **2026-12-02 `component`** — installed into a scratch `XDG_DATA_HOME`: `.npy .npz .nii .nii.gz .mat .h5 .tif .pt .gipl .gipl.gz` all list ArrayView (`gio mime`), `.tar.gz` does not, previous double-click apps kept, uninstall removes every file. The click itself and the first frame: `unavailable` (no display on this host), never verified. |
| 38 | Finder right-click → Open With, macOS (`arrayview --install-desktop`, wrapper app in `~/Applications`) | default for a launch with no terminal | small | never verified — written on Linux, never run on a Mac |
| 39 | Explorer right-click → Open with, Windows (`arrayview --install-desktop`, per-user registry) | default for a launch with no terminal | small | never verified — written on Linux, never run on Windows |

### Lifecycle (cuts across every row above)

| # | Case | Status |
|---|------|--------|
| 23 | Cold start — no server running yet | **0.15.53: verified 2026-08-18 `real host`** — the second five-launch batch began from no ArrayView server and rendered normally |
| 24 | Warm repeat — second array within ~10 s | **2026-09-16 `real host`** — two Julia/PythonCall calls with the patched viewer and opener 0.15.60 rendered on attempt 0, about three seconds apart. CLI-specific evidence remains 2026-08-18. |
| 25 | Several viewers open at once | **2026-09-16 `real host`** — two patched Julia/PythonCall viewers rendered in distinct tabs alongside the existing user views. `real process`: a third served Chromium viewer renders after stalled checks in two older viewers are cancelled. Five-viewer CLI evidence remains 2026-08-18. |
| 26 | Close one viewer, others keep working | **0.15.53: verified 2026-08-18 `real host`** — closing the middle of five released exactly that array while the same window and the other four viewers stayed alive; closing the rest released every session and the temporary server shut down automatically |
| 27 | `--kill` / shutdown leaves no orphan processes | **verified 2026-08-06 `real host`** — after `--kill`: no daemon processes, no listening ports (cold-start ports included), no stale claims, registry empty. A normal launch creates exactly one server. **But**: the server is `persist`ent by design, so it outlives the command that started it — including one interrupted mid-launch — and is only stopped explicitly. It stays discoverable via `arrayview instances` and killable, so it is a managed server rather than an orphan; a server from an *earlier session* was still running today and was found and stopped the same way |
| 28 | Repeat launch after `--kill` | **verified 2026-08-06 `real host`** — 5/5 clean, this is the cold-start path |
| 29 | Two+ windows open, terminal launch opens in **the window the terminal is in** | **0.15.53: verified 2026-08-18 `real host`** — with two Tunnel windows registered, all ten test launches were claimed only by the initiating window and rendered there in distinct tabs |
| 30 | Two+ windows open, Explorer click opens in **the window clicked in** | partially verified 2026-08-06 `real host` — clicks landed in the clicking window throughout; not tested with two windows side by side. Separately: sound on this host (the click writes to its own window's file), but on any platform with no IPC hook (documented: local macOS) the click wrote a filename **no window watches**, costing ~12 s per click before it fell back. Seen 2026-10-12 `real host` in a colleague's log (Linux, no IPC hook, server already running). 0.15.63 fixed the filename, but 2026-10-12 `real host` (same colleague) showed the window then refusing the request as remote-only, so the ~12 s stayed. Fixed in 0.15.64: the click marks its request remote-only only on a remote host — 2026-10-12 `real process` (fast path against a running server; request written unmarked); not yet re-seen on that host |
| 31 | Two+ windows, an unfocused window must not claim another's launch | **not reachable** — the focus guard protects a broadcast path that current Python never writes; safety comes from every request being targeted, not from focus |
| 32 | Two+ windows, one alive but **not responding** | **0.15.58 diagnostic: same-tab, same-address recovery verified 2026-08-20 `real host`** for a lost idle navigation; the backend stayed healthy and the first frame rendered after attempt 3. A genuinely wedged sibling-window takeover remains failed/unbuilt, and guided reload remains the bounded final fallback. |
| 33 | Two windows, each with its own server on its own port | never verified — and **not a state the code maintains**: the instance registry has no concept of a window, so a second window silently reuses the first window's server unless `--port` is passed explicitly |
| 34 | classic Jupyter server on a remote (SSH), opened in the user's own browser | inline IFrame via `jupyter-server-proxy` | small | **2026-08-19 `component`** — the page picks the relative `/proxy/<port>/` route from its own `http` origin. Regressed and fixed the same day: a Python-side gate on `_in_vscode_terminal()` also fired for this row, because `jupyter lab` started from a VS Code terminal has VS Code in its process ancestry and is indistinguishable from a VS Code notebook kernel from Python. Verified by rendering the HTML for both origins, not against a real remote browser — an actual user runs this daily, so a `real host` check is worth doing. `ARRAYVIEW_JUPYTER_PROXY=1\|0` overrides |

## Known-bad rows, in priority order

1. **Row 32** — a wedged window now *announces itself* and the CLI explains it,
   but nothing takes over the launch it already claimed, so that one launch is
   still lost. A takeover needs a heartbeat in the claim journal; the detection
   landed first because it is what the user actually lacked.
2. **Row 25** — no ceiling was found at 24 open viewers. Nothing still closes
   viewer tabs, so a ceiling presumably exists somewhere higher; it has not been
   observed and should not be designed against until it is.
3. A blank tab has three unrelated causes — a stale forward, a forward that does
   not exist yet, and the tab ceiling — and they look identical from outside.
   Check `browserTabsOpen=` and whether any viewer is connected before
   theorising about any of them.
4. Everything marked `never verified` is a claim nobody has checked.

## Risks the current fixes introduce

Both 2026-08-06 fixes are narrow, but neither is free. Re-check these rows before
trusting them.

**The idle nudge** (server asks one connected viewer to make a few connections
while nothing is being opened):

- Rows 12-15 (Jupyter, native, plain browser): the nudge is sent to whichever
  viewer the server picks, and only a VS Code integrated-browser viewer acts on
  it — everything else ignores the message. Harmless, but **untested against a
  Jupyter or native viewer**, and it does mean a non-VS-Code deployment sends a
  message every 15 s that nobody uses.
- **Known gap, mixed environments**: the server stops at the first viewer that
  *accepts* the message, not the first that can act on it. With a Jupyter viewer
  and a VS Code viewer on one server, the nudge may keep going to the Jupyter one
  and the VS Code path would silently stop being protected — the exact failure
  shape as the oldest-socket bug, which took a five-run measurement to catch.
  Not built: the scenario is rare, and it should be fixed by having the viewer
  declare it can act rather than by guessing.
- Row 25: adds a small burst of short-lived connections. It is one burst total
  regardless of tab count, which is why it was built this way, but it is still
  connections against a ceiling that has not been located.

**The private viewer port** (the running server leases one extra port to tunnel
launches):

- Explorer clicks and terminal launches now acquire the same port lease using
  the same request identity. Port acquisition failure stops with an explicit
  message instead of silently returning to the known-stale main port.
- That fast path still **hardcodes port 8000** and silently declines when the
  daemon is on any other port. Unfixed, and unrelated to the flicker.
- Rows 6 and 21 (Remote SSH): **guarded 2026-08-06** — the swap is now tunnel
  only. Under SSH the main port is forwarded because it is printed to the
  terminal and given port attributes; an ephemeral port gets neither, so it
  would have taken new risk for a benefit never measured there.
- Rows 11 and 17 (`--window none`, `window=False`): unaffected — the swap only
  happens on the VS Code signal path, and those return the original URL.
- Rows 5, 7, 8-10, 12-15 (browser, native, Jupyter): unaffected, same reason.
- Rows 23-26: the singleton, overlapping handoffs, exact lease consumption,
  abandoned-launch expiry, close-during-handoff, and reconnect grace have
  component coverage. Their real tunnel boundary remains open.
- Row 27 (orphans): the extra port lives in the existing process and dies with
  it. Component coverage proves bounded abandoned-lease cleanup; real-host
  final cleanup has not been re-observed for this design.
- `doctor`, `instances`, `--kill` and the registry all still record the main
  port only. A viewer served from an extra port is still owned by that process,
  so stopping works — but any tool that assumes "the port in the registry is the
  port the viewer uses" is now wrong.

## Where the work is logged

This file is **not** a log. It records only the current status of each row.

Everything tried — hypotheses, experiments, measurements, dead ends, and
reverted changes — goes in `plans/tunnel/LOG.md`, newest at the end. Read it
before forming a theory about launch or display behaviour; it already contains
several that were tested and disproven, and re-deriving them is how the same
wrong fix keeps getting proposed. Record failures there as carefully as
successes, with the evidence label.
