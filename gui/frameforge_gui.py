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


FRAMINGS = ("person", "halfbody", "head")  # largest first


def find_boxes(frame, modes, one_each):
  """Return [(label, box)] for the chosen framings. With one_each, a smaller
  framing is added only where a larger chosen one doesn't already cover it."""
  from imgutils.detect import detect_halfbody, detect_heads, detect_person
  detectors = {"person": detect_person, "halfbody": detect_halfbody, "head": detect_heads}
  found = []
  for label in FRAMINGS:
    if label not in modes:
      continue
    larger = [o for _, o in found] if one_each else []
    for b, _, _ in detectors[label](frame):
      area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
      if not any(max(0, min(b[2], o[2]) - max(b[0], o[0])) *
                 max(0, min(b[3], o[3]) - max(b[1], o[1])) / area > 0.7 for o in larger):
        found.append((label, b))
  return found


UPSCALERS = {"nomos": "Phips/2xNomosUni_esrgan_multijpg", "gtav": "Phips/4xTextures_GTAV_rgt-s"}
RATIOS = ((1, 1), (3, 4), (4, 3), (2, 3), (3, 2), (9, 16), (16, 9))


def fit_box(box, W, H):
  """Grow a crop to the closest standard ratio, using more of the frame so the
  character is not cut. Returns (box, ratio)."""
  x0, y0, x1, y1 = box
  bw, bh, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
  options = []
  for a, b in RATIOS:
    w = max(bw, bh * a / b)
    h = w * b / a
    scale = min(1, W / w, H / h)  # below 1 only when the frame is too small
    w, h = w * scale, h * scale
    kept = min(1, w / bw) * min(1, h / bh)
    options.append((-round(kept, 3), w * h, w, h, (a, b)))
  _, _, w, h, ratio = min(options)
  left, top = min(max(0, cx - w / 2), W - w), min(max(0, cy - h / 2), H - h)
  return (round(left), round(top), round(left + w), round(top + h)), ratio


def output_size(long_side, ratio, min_side, max_side):
  """Exact-ratio size: short side >= min_side, long side <= max_side."""
  a, b = ratio
  low = -(-min_side // min(a, b))
  k = min(max(round(long_side / max(a, b)), low), max_side // max(a, b))
  return a * k, b * k


class Engine:
  def __init__(self, work, log, demo=False):
    self.work, self.log, self.demo = Path(work), log, demo
    self.dirs = {k: self.work / k for k in ("videos", "refs", "dataset")}
    for d in self.dirs.values():
      d.mkdir(parents=True, exist_ok=True)
    self.stop_flag = threading.Event()
    self.lock = threading.Lock()
    self.status, self.progress, self.saved, self.current = "idle", 0.0, 0, ""
    self.order, self.groups, self.models = [], [], {}
    self.cache, self.sort_id = {}, 0

  def embed(self, names):
    """Unit-length CLIP image features (tiny pixel thumbnails in demo mode)."""
    import numpy as np
    from PIL import Image
    keys = [(n, (self.dirs["dataset"] / n).stat().st_mtime_ns) for n in names]
    todo = [k for k in keys if k not in self.cache]
    if todo and not self.demo:
      import torch
      from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
      device = "cuda" if torch.cuda.is_available() else "cpu"
      if "clip" not in self.models:
        self.log("Loading CLIP for grouping")
        repo = "openai/clip-vit-base-patch32"
        self.models["clip"] = (CLIPImageProcessor.from_pretrained(repo),
                               CLIPVisionModelWithProjection.from_pretrained(repo).to(device).eval())
      processor, model = self.models["clip"]
    for start in range(0, len(todo), 64):
      if self.stop_flag.is_set():
        raise RuntimeError("Grouping stopped")
      batch, images = todo[start:start + 64], []
      for n, _ in batch:
        with Image.open(self.dirs["dataset"] / n) as im:
          images.append(im.convert("RGB"))
      if self.demo:
        feats = np.stack([np.asarray(im.resize((24, 24)), np.float32).ravel() for im in images])
      else:
        with torch.no_grad():
          inputs = processor(images=images, return_tensors="pt").to(device)
          feats = model(**inputs).image_embeds.float().cpu().numpy()
      feats = feats / np.linalg.norm(feats, axis=1, keepdims=True).clip(1e-8)
      self.cache.update(zip(batch, feats))
      self.progress = (start + len(batch)) / len(todo)
    return np.stack([self.cache[k] for k in keys])

  def sharpness(self, name):
    import cv2
    import numpy as np
    from PIL import Image
    with Image.open(self.dirs["dataset"] / name) as im:
      img = im.convert("L")
    img.thumbnail((512, 512))
    return cv2.Laplacian(np.asarray(img), cv2.CV_64F).var()

  def sort_similar(self, limit=0.95):
    """Group look-alikes; the sharpest image of each group comes first."""
    import numpy as np
    names = self.files("dataset")
    groups = []
    if names:
      feats = self.embed(names)
      left = np.ones(len(names), bool)
      for i in range(len(names)):
        if not left[i]:
          continue
        sims = feats @ feats[i]
        members = np.flatnonzero(left & ((sims >= limit) | (np.arange(len(names)) == i)))
        left[members] = False
        group = [names[k] for k in members[np.argsort(-sims[members])]]
        if len(group) > 1:
          best = max(group, key=self.sharpness)
          group.remove(best)
          group.insert(0, best)
        groups.append(group)
    self.groups, self.order = groups, [n for g in groups for n in g]
    self.sort_id += 1
    self.log(f"Grouped {len(names)} images into {len(groups)} groups")

  def start_sort(self, limit):
    with self.lock:
      if self.status == "running":
        raise RuntimeError("Wait for the current job to finish.")
      self.status, self.progress, self.current = "running", 0.0, "Grouping"
      self.stop_flag.clear()

    def job():
      try:
        self.sort_similar(limit)
        self.progress = 1.0
      except Exception as e:  # noqa: BLE001
        self.log(f"Grouping failed: {type(e).__name__}: {e}", "error")
      finally:
        self.status, self.current = "idle", ""

    threading.Thread(target=job, daemon=True).start()

  def save_png(self, img, path):
    part = path.with_name(path.name + ".part")
    img.save(part, "PNG")
    part.replace(path)

  def similar(self):
    have = set(self.files("dataset"))
    return [g for g in ([n for n in group if n in have] for group in self.groups) if g]

  def keep_only(self, keep, shown):
    """Move the shown-but-unselected images to trash/ so a mistake can be undone."""
    with self.lock:
      if self.status == "running":
        raise RuntimeError("Wait for the current job to finish.")
      have = set(self.files("dataset"))
      if not have & set(keep):
        raise RuntimeError("Select at least one image to keep.")
      trash = self.work / "trash"
      trash.mkdir(exist_ok=True)
      drop = (have & set(shown)) - set(keep)
      for n in drop:
        (self.dirs["dataset"] / n).replace(trash / n)
    self.log(f"Kept {len(have) - len(drop)} images, moved {len(drop)} to {trash}", "ok")

  def thumb(self, name):
    """Small cached JPEG, so the gallery doesn't pull full-size files through the tunnel."""
    from PIL import Image
    src = self.dirs["dataset"] / name
    cache = Path(tempfile.gettempdir()) / "frameforge_thumbs"
    cache.mkdir(exist_ok=True)
    out = cache / f"{name}.{src.stat().st_mtime_ns}.jpg"
    if not out.exists():
      with Image.open(src) as im:
        img = im.convert("RGB")
      img.thumbnail((320, 320))
      part = out.with_name(f"{out.name}.{threading.get_ident()}")
      img.save(part, "JPEG", quality=85)
      part.replace(out)
    return out.read_bytes()

  def gallery(self):
    names = self.files("dataset")
    have, known = set(names), set(self.order)
    return [n for n in self.order if n in have] + [n for n in names if n not in known]

  def upscale(self, img, model):
    import torch
    from image_gen_aux import UpscaleWithModel
    if model not in self.models:
      self.log(f"Loading upscaler {UPSCALERS[model]}")
      device = "cuda" if torch.cuda.is_available() else "cpu"
      self.models[model] = UpscaleWithModel.from_pretrained(UPSCALERS[model]).to(device)
    return self.models[model](img, tiling=True, tile_width=512, tile_height=512)

  def files(self, kind):
    ext = VIDEO_EXT if kind == "videos" else IMAGE_EXT
    return sorted(f.name for f in self.dirs[kind].iterdir() if f.suffix.lower() in ext)

  def start(self, opts):
    with self.lock:
      if self.status == "running":
        raise RuntimeError("Extraction is already running.")
      if not opts["crop"]:
        raise RuntimeError("Choose at least one crop framing.")
      if not self.files("videos") or not self.files("refs"):
        raise RuntimeError("Add at least one video and one reference image.")
      self.status, self.progress, self.saved = "running", 0.0, 0
      self.stop_flag.clear()
    threading.Thread(target=self._run, args=(opts,), daemon=True).start()

  def finalize(self, o):
    """Upscale and resize whatever is still in the dataset. Finished files are skipped."""
    with self.lock:
      if self.status == "running":
        raise RuntimeError("Wait for the current job to finish.")
      self.status, self.progress = "running", 0.0
      self.stop_flag.clear()
    threading.Thread(target=self._finalize, args=(o,), daemon=True).start()

  def _finalize(self, o):
    try:
      from PIL import Image, ImageOps
      names, done, began = self.files("dataset"), 0, time.time()
      for i, n in enumerate(names):
        if self.stop_flag.is_set():
          break
        self.current, self.progress = f"Resizing {i + 1}/{len(names)}", i / len(names)
        path = self.dirs["dataset"] / n
        with Image.open(path) as im:
          img = im.convert("RGB")
        ratio = min(RATIOS, key=lambda r: abs(img.width / img.height - r[0] / r[1]))
        if img.size == output_size(max(img.size), ratio, o["min_side"], o["target"]):
          continue
        if o["upscaler"] in UPSCALERS and min(img.size) < o["min_side"]:
          img = self.upscale(img, o["upscaler"])
        size = output_size(max(img.size), ratio, o["min_side"], o["target"])
        self.save_png(ImageOps.fit(img, size, Image.LANCZOS), path)
        done += 1
      self.progress = 1.0
      self.log(f"Resized {done} images in {time.time() - began:.0f} s", "ok")
    except Exception as e:  # noqa: BLE001
      self.log(f"Resize failed: {type(e).__name__}: {e}", "error")
    finally:
      self.status, self.current = "idle", ""

  def check_gpu(self):
    try:
      import torch  # loads the CUDA libraries ONNX Runtime needs
      import onnxruntime as ort
      if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
      ok = torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()
      self.log("GPU is available" if ok else "WARNING: no GPU for the models, extraction will be very slow",
               "ok" if ok else "error")
    except Exception as e:  # noqa: BLE001
      self.log(f"GPU check failed: {e}", "error")

  def _run(self, o):
    try:
      (self._demo if self.demo else self._extract)(o)
      self.log(f"{'Stopped' if self.stop_flag.is_set() else 'Done'}: {self.saved} images saved", "ok")
      self.current = "Sorting"
      self.sort_similar()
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

    self.check_gpu()
    spent = dict.fromkeys(("decode", "detect", "match", "save"), 0.0)
    picks, mark = 0, time.time()

    def lap(stage):
      nonlocal mark
      now = time.time()
      spent[stage] += now - mark
      mark = now

    def report():
      self.log(f"{picks} frames checked. Time: " + ", ".join(f"{k} {v:.0f} s" for k, v in spent.items()))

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
      mark = time.time()
      for i, bgr in best_frames(cap, o["change"], o["max_gap"], self.stop_flag):
        self.progress = (v + min(1, i / total)) / len(videos)
        frame = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        lap("decode")
        boxes = find_boxes(frame, o["crop"], o["one_each"])
        lap("detect")
        picks += 1
        for n, (label, box) in enumerate(boxes):
          if self.stop_flag.is_set():
            break
          x0, y0, x1, y1 = box
          if x1 - x0 < o["min_w"] or y1 - y0 < o["min_h"]:
            continue
          dx, dy = (x1 - x0) * o["pad"], (y1 - y0) * o["pad"]
          area, _ = fit_box((max(0, x0 - dx), max(0, y0 - dy), min(frame.width, x1 + dx),
                                 min(frame.height, y1 + dy)), frame.width, frame.height)
          crop = frame.crop(area)
          if cv2.Laplacian(np.array(crop.convert("L")), cv2.CV_64F).var() < o["blur"]:
            continue
          feat = ccip_extract_feature(crop)
          far = float(np.median([ccip_difference(feat, r) for r in refs])) > limit
          lap("match")
          if far:
            continue
          self.save_png(crop, self.dirs["dataset"] / f"{Path(name).stem}_{i:07d}_{n}_{label}.png")
          lap("save")
          self.saved += 1
        if picks % 100 == 0:
          report()
      cap.release()
      report()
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
    if n > 8_000_000:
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
                              "work": str(MAKER.work), "log": LOG[n:],
                              "videos": MAKER.files("videos"), "refs": MAKER.files("refs"), "dataset": MAKER.gallery(), "groups": MAKER.similar(), "sort_id": MAKER.sort_id})
    if u.path == "/api/image" and q.get("name") in MAKER.files("dataset"):
      return self._send(200, (MAKER.dirs["dataset"] / q["name"]).read_bytes(), "image/png")
    if u.path == "/api/thumb" and q.get("name") in MAKER.files("dataset"):
      return self._send(200, MAKER.thumb(q["name"]), "image/jpeg")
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
          crop=[m for m in body.get("crop", FRAMINGS) if m in FRAMINGS], one_each=bool(body.get("one_each", True)), upscaler=body.get("upscaler", "nomos"),
          change=max(0.5, float(body.get("change") or 6)), max_gap=max(0.1, float(body.get("max_gap") or 2)), threshold=float(body.get("threshold") or 0),
          pad=float(body.get("pad") or 0.08), blur=float(body.get("blur") or 0),
          min_w=int(body.get("min_w") or 0), min_h=int(body.get("min_h") or 0), target=min(4096, max(1600, int(body.get("target") or 2048))),
          min_side=min(900, max(256, int(body.get("min_side") or 800)))))
      elif u.path == "/api/finalize":
        MAKER.finalize(dict(
          upscaler=body.get("upscaler", "nomos"), target=min(4096, max(1600, int(body.get("target") or 2048))),
          min_side=min(900, max(256, int(body.get("min_side") or 800)))))
      elif u.path == "/api/sort":
        MAKER.start_sort(min(0.999, max(0.5, float(body.get("limit") or 0.95))))
      elif u.path == "/api/keep":
        MAKER.keep_only(body.get("keep") or [], body.get("shown") or [])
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
