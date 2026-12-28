#!/usr/bin/env python3
"""FrameForge GUI: build a character dataset from anime videos.
Server layout and helpers reused from EasyTrainer (gui/kohya_gui.py)."""
import argparse, json, os, secrets, shutil, sys, tempfile, threading, time, urllib.parse, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WEB_DIR = os.path.join(HERE, "web")
CFG = {"host": "127.0.0.1", "port": 7860, "token": "", "colab": os.path.isdir("/content"), "tunnel_url": ""}
LOG = []


def log(msg, lvl="info"):
  LOG.append([time.strftime("%H:%M:%S"), lvl, msg])
  print(msg, flush=True)


# --------------------------------------------------------------------------
# Extraction engine
# --------------------------------------------------------------------------
VIDEO_EXT = {".mp4", ".mkv", ".avi", ".webm", ".mov"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def best_frames(cap, change, max_gap, stop):
  """Read EVERY frame. Group frames showing the same drawing and yield the
  sharpest one of each group as (index, frame). Nothing is skipped by time."""
  import cv2
  import numpy as np
  limit = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 24) * max_gap))
  anchor, best, start, i = None, None, 0, -1
  while not stop.is_set():
    ok, bgr = cap.read()
    if not ok:
      break
    i += 1
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
    score = cv2.Laplacian(cv2.resize(gray, None, fx=0.5, fy=0.5), cv2.CV_64F).var()
    if anchor is None or np.abs(small - anchor).mean() > change or i - start >= limit:
      if best:
        yield best[1], best[2]
      anchor, best, start = small, None, i
    if best is None or score > best[0]:
      best = (score, i, bgr)
  if best and not stop.is_set():
    yield best[1], best[2]


def find_boxes(frame, mode):
  """Return [(label, box)]. "any" also keeps half bodies and close-ups."""
  from imgutils.detect import detect_halfbody, detect_heads, detect_person
  if mode != "any":
    fn = {"person": detect_person, "halfbody": detect_halfbody, "head": detect_heads}[mode]
    return [(mode, b) for b, _, _ in fn(frame)]
  found = [("person", b) for b, _, _ in detect_person(frame)]
  # add half bodies and heads only where no larger box already covers them
  for label, fn in (("halfbody", detect_halfbody), ("head", detect_heads)):
    for b, _, _ in fn(frame):
      area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
      covered = any(max(0, min(b[2], o[2]) - max(b[0], o[0])) *
                    max(0, min(b[3], o[3]) - max(b[1], o[1])) / area > 0.7 for _, o in found)
      if not covered:
        found.append((label, b))
  return found


class Engine:
  def __init__(self, work, log, demo=False):
    self.work, self.log, self.demo = Path(work), log, demo
    self.dirs = {k: self.work / k for k in ("videos", "refs", "dataset")}
    for d in self.dirs.values():
      d.mkdir(parents=True, exist_ok=True)
    self.stop_flag = threading.Event()
    self.lock = threading.Lock()
    self.status, self.progress, self.saved, self.current = "idle", 0.0, 0, ""
    self.groups = []

  def check_dupes(self, limit=6):
    """Group look-alike results, sharpest first. Nothing is deleted."""
    import cv2
    import imagehash
    import numpy as np
    from PIL import Image
    groups = []
    for n in self.files("dataset"):
      with Image.open(self.dirs["dataset"] / n) as im:
        h = imagehash.phash(im)
        sharp = cv2.Laplacian(np.array(im.convert("L")), cv2.CV_64F).var()
      g = next((g for g in groups if h - g[0] <= limit), None)
      if g is None:
        g = (h, [])
        groups.append(g)
      g[1].append((sharp, n))
    self.groups = [[n for _, n in sorted(g[1], reverse=True)] for g in groups if len(g[1]) > 1]
    self.log(f"Duplicate check: {len(self.groups)} groups found")

  def files(self, kind):
    ext = VIDEO_EXT if kind == "videos" else IMAGE_EXT
    return sorted(f.name for f in self.dirs[kind].iterdir() if f.suffix.lower() in ext)

  def start(self, opts):
    with self.lock:
      if self.status == "running":
        raise RuntimeError("Extraction is already running.")
      if not self.files("videos") or not self.files("refs"):
        raise RuntimeError("Add at least one video and one reference image.")
      self.status, self.progress, self.saved = "running", 0.0, 0
      self.stop_flag.clear()
    threading.Thread(target=self._run, args=(opts,), daemon=True).start()

  def _run(self, o):
    try:
      (self._demo if self.demo else self._extract)(o)
      self.log(f"{'Stopped' if self.stop_flag.is_set() else 'Done'}: {self.saved} images saved", "ok")
      self.current = "Checking duplicates"
      self.check_dupes()
    except Exception as e:  # noqa: BLE001
      self.log(f"Extraction failed: {type(e).__name__}: {e}", "error")
    finally:
      self.status, self.current = "idle", ""

  def _demo(self, o):
    import random
    from PIL import Image, ImageDraw, ImageFilter
    stamp = int(time.time())
    for i in range(11):
      if self.stop_flag.wait(0.2):
        return
      d = [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6][i]
      rnd = random.Random(d + 3)
      img = Image.new("RGB", (384, 512), (235, 230, 245))
      pen = ImageDraw.Draw(img)
      for _ in range(7):
        x, y, r = rnd.randrange(384), rnd.randrange(512), rnd.randrange(50, 150)
        pen.ellipse((x - r, y - r, x + r, y + r), fill=tuple(rnd.randrange(60, 220) for _ in range(3)))
      if i in (1, 2, 4, 7):
        img = img.filter(ImageFilter.GaussianBlur(1.5))
      img.save(self.dirs["dataset"] / f"demo_{stamp}_{i:02d}.png")
      self.saved, self.progress = i + 1, (i + 1) / 11

  def _extract(self, o):
    import cv2
    import numpy as np
    from PIL import Image
    from imgutils.metrics import ccip_default_threshold, ccip_difference, ccip_extract_feature
    from imgutils.upscale import upscale_with_cdc

    self.log("Reading references (models download on first run)")
    refs = [ccip_extract_feature(str(self.dirs["refs"] / n)) for n in self.files("refs")]
    limit = o["threshold"] or ccip_default_threshold()
    videos = self.files("videos")
    for v, name in enumerate(videos):
      self.current = name
      self.log(f"Processing {name}")
      cap = cv2.VideoCapture(str(self.dirs["videos"] / name))
      fps = cap.get(cv2.CAP_PROP_FPS) or 24
      total = max(1, cap.get(cv2.CAP_PROP_FRAME_COUNT))
      for i, bgr in best_frames(cap, o["change"], o["max_gap"], self.stop_flag):
        self.progress = (v + min(1, i / total)) / len(videos)
        frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        for n, (label, box) in enumerate(find_boxes(frame, o["crop"])):
          if self.stop_flag.is_set():
            break
          x0, y0, x1, y1 = box
          dx, dy = (x1 - x0) * o["pad"], (y1 - y0) * o["pad"]
          crop = frame.crop((max(0, int(x0 - dx)), max(0, int(y0 - dy)),
                   min(frame.width, int(x1 + dx)), min(frame.height, int(y1 + dy))))
          if x1 - x0 < o["min_w"] or y1 - y0 < o["min_h"]:
            continue
          if cv2.Laplacian(np.array(crop.convert("L")), cv2.CV_64F).var() < o["blur"]:
            continue
          feat = ccip_extract_feature(crop)
          if float(np.median([ccip_difference(feat, r) for r in refs])) > limit:
            continue
          if o["upscale"] and max(crop.size) < o["target"]:
            crop = upscale_with_cdc(crop, silent=True)
          crop.thumbnail((o["target"], o["target"]), Image.LANCZOS)
          crop.save(self.dirs["dataset"] / f"{Path(name).stem}_{i:07d}_{n}_{label}.png")
          self.saved += 1
      cap.release()
      if self.stop_flag.is_set():
        return
    self.progress = 1.0


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
  server_version = "FrameForgeGUI/1.0"

  def log_message(self, fmt, *args):  # keep the console quiet
    pass

  def _send(self, code, body, ctype="application/json", extra=None):
    if isinstance(body, (dict, list)):
      body = json.dumps(body).encode()
    elif isinstance(body, str):
      body = body.encode()
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    for k, v in (extra or {}).items():
      self.send_header(k, v)
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _json_body(self):
    n = int(self.headers.get("Content-Length") or 0)
    if n > 2_000_000:
      raise ValueError("Request too large")
    raw = self.rfile.read(n) if n else b"{}"
    return json.loads(raw or b"{}")

  def _authed(self, u):
    """With a public tunnel, everything needs the secret token (via ?token= once, then a cookie)."""
    tok = CFG["token"]
    if not tok:
      return True
    cookies = dict(c.strip().split("=", 1) for c in (self.headers.get("Cookie") or "").split(";") if "=" in c)
    if secrets.compare_digest(cookies.get("aset", ""), tok):
      return True
    q = urllib.parse.parse_qs(u.query).get("token", [""])[0]
    if q and secrets.compare_digest(q, tok):
      self._send(302, b"", "text/plain", {"Location": u.path or "/",
                 "Set-Cookie": f"aset={tok}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=2592000"})
      return False
    self._send(401, "Unauthorized. Open the full link (with ?token=...) printed by the notebook.", "text/plain")
    return False

  def _host_ok(self):
    if CFG["colab"] or CFG["host"] not in ("127.0.0.1", "localhost"):
      return True
    host = (self.headers.get("Host") or "").split(":")[0]
    return host in ("127.0.0.1", "localhost", "[::1]")

  def do_GET(self):
    if not self._host_ok():
      return self._send(403, {"error": "bad host"})
    u = urllib.parse.urlparse(self.path)
    if not self._authed(u):
      return
    q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
    if u.path in ("/", "/index.html"):
      with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
        return self._send(200, f.read(), "text/html; charset=utf-8")
    if u.path == "/api/poll":
      n = int(q.get("l", 0))
      return self._send(200, {"status": MAKER.status, "progress": MAKER.progress, "current": MAKER.current,
                              "work": str(MAKER.work), "groups": [g for g in ([n for n in x if n in MAKER.files("dataset")] for x in MAKER.groups) if len(g) > 1], "log": LOG[n:],
                              **{k: MAKER.files(k) for k in MAKER.dirs}})
    if u.path == "/api/image" and q.get("name") in MAKER.files("dataset"):
      return self._send(200, (MAKER.dirs["dataset"] / q["name"]).read_bytes(), "image/png")
    if u.path == "/api/download":
      return self._download()
    return self._send(404, {"error": "not found"})

  def _download(self):
    with tempfile.TemporaryFile() as tmp:
      with zipfile.ZipFile(tmp, "w") as z:
        for n in MAKER.files("dataset"):
          z.write(MAKER.dirs["dataset"] / n, n)
      size = tmp.tell()
      tmp.seek(0)
      self.send_response(200)
      self.send_header("Content-Type", "application/zip")
      self.send_header("Content-Length", str(size))
      self.send_header("Content-Disposition", 'attachment; filename="dataset.zip"')
      self.end_headers()
      shutil.copyfileobj(tmp, self.wfile)

  def _upload(self, q):
    kind = q.get("kind")
    name = os.path.basename(q.get("name", "").replace("\\", "/"))
    ext = os.path.splitext(name)[1].lower()
    if kind not in ("videos", "refs") or ext not in (VIDEO_EXT if kind == "videos" else IMAGE_EXT):
      return self._send(400, {"error": "Unsupported file type."})
    left = int(self.headers.get("Content-Length") or 0)
    part = MAKER.dirs[kind] / (name + ".part")
    with open(part, "wb") as f:
      while left > 0:
        chunk = self.rfile.read(min(left, 1 << 20))
        if not chunk:
          break
        f.write(chunk)
        left -= len(chunk)
    if left:
      part.unlink()
      return self._send(400, {"error": "Upload was interrupted."})
    part.replace(MAKER.dirs[kind] / name)
    log(f"Added {name}")
    return self._send(200, {"ok": True})

  def do_POST(self):
    if not self._host_ok():
      return self._send(403, {"error": "bad host"})
    if self.headers.get("X-Requested-With") != "frameforge-gui":
      return self._send(403, {"error": "missing header"})
    u = urllib.parse.urlparse(self.path)
    if not self._authed(u):
      return
    try:
      if u.path == "/api/upload":
        return self._upload({k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()})
      body = self._json_body()
      if u.path == "/api/start":
        MAKER.start(dict(
          crop=body.get("crop", "any"), upscale=bool(body.get("upscale", True)),
          change=max(0.5, float(body.get("change") or 6)), max_gap=max(0.1, float(body.get("max_gap") or 2)), threshold=float(body.get("threshold") or 0),
          pad=float(body.get("pad") or 0.08), blur=float(body.get("blur") or 0),
          min_w=int(body.get("min_w") or 0), min_h=int(body.get("min_h") or 0), target=max(256, int(body.get("target") or 1024))))
      elif u.path == "/api/dupes":
        if MAKER.status == "running":
          raise RuntimeError("Wait for extraction to finish.")
        MAKER.check_dupes(int(body.get("limit") or 6))
      elif u.path == "/api/stop":
        MAKER.stop_flag.set()
      elif u.path == "/api/delete":
        kind, name = body.get("kind"), body.get("name")
        if MAKER.status == "running" or kind not in MAKER.dirs or name not in MAKER.files(kind):
          raise RuntimeError("Can't remove that file right now.")
        (MAKER.dirs[kind] / name).unlink()
      else:
        return self._send(404, {"error": "not found"})
      return self._send(200, {"ok": True})
    except Exception as e:
      return self._send(400, {"error": str(e)})


def main():
  ap = argparse.ArgumentParser(description="FrameForge GUI")
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=7860)
  ap.add_argument("--root", default=None, help="folder for videos, refs and dataset")
  ap.add_argument("--demo", action="store_true")
  ap.add_argument("--no-browser", action="store_true")
  ap.add_argument("--tunnel", action="store_true", help="Cloudflare quick tunnel (token protected)")
  ap.add_argument("--url-file", default=None)
  a = ap.parse_args()

  global MAKER
  CFG.update(host=a.host, port=a.port)
  drive = "/content/drive/MyDrive"
  root = a.root or (os.path.join(drive, "FrameForge") if os.path.isdir(drive) else os.path.expanduser("~/FrameForge"))
  MAKER = Engine(root, log, a.demo)

  if a.tunnel:
    import tunnel
    CFG["token"] = secrets.token_urlsafe(18)

    def got_url(url):
      CFG["tunnel_url"] = url
      full = f"{url}/?token={CFG['token']}"
      print(f"PUBLIC URL: {full}", flush=True)
      if a.url_file:
        with open(a.url_file, "w") as f:
          f.write(full)

    tunnel.start(a.port, os.path.join(root, ".tools"), got_url, lambda m: print(f"[tunnel] {m}", flush=True))

  server = ThreadingHTTPServer((a.host, a.port), Handler)
  url = f"http://127.0.0.1:{a.port}"
  print(f"FrameForge running at {url}  (files: {root})", flush=True)
  if not a.no_browser and not CFG["colab"]:
    import webbrowser
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
