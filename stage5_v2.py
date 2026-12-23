"""Stage 5, new style (style: v2 in config.yaml): finished, ready-to-upload TikToks.

Reads work/<id>/picks.json (the moments Claude chose with prompt_v2.txt) and for each clip:
  - downloads only the seconds it needs from the original stream, at source_height (1080p)
  - joins its pieces in stream order, crops close (square / full / stack) and follows the face
  - puts one small line of text on screen from frame 1, alternating style A (joke) and B (title)
  - runs checks, saves start/middle/end frames in work/<id>/qc/, and adds a row to clips.csv
Videos and summary.txt go to output/<date>/. The old style is still in stage5_cut.py + stage6_caption.py.

Usage:
  python3 stage5_v2.py <id>              make every pick that isn't made yet
  python3 stage5_v2.py <id> name ...     only these picks
  options: --force (redo), --date 2026-12-22 (which folder), --plan (checks only, no video)

One pick:  {"name": "maybach_stuck", "pieces": [[from, to], ...] in stream seconds, "crop": "square",
  "scores": {"stranger": 8, "moment": 8, "people": 7, "setup": 7}, "text_a": "...", "text_b": "...",
  "caption": "...", "hashtags": ["jasontheween", ...], "people": ["Jason"], "moment_type": "fail",
  "why": "...",  and optional: "zoom": 1.2, "focus": [[stream second, x 0-1], ...] (steer the crop by hand),
  "subtitles": true, "mute": [[from, to]], "text_style": "A"/"B", "text_y": 300,
  "face_box"/"screen_box": [x, y, w, h] 0-1 (stack only),
  "hide_box": [x, y, w, h] 0-1 (or a list of them) to blur other spots, or null for none; add two more
  numbers [x, y, w, h, from, to] to blur a spot only during those stream seconds}
"""
import csv
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
from common import ROOT, banner, hms, load_config, load_json, save_json, work_dir

W, H = 1080, 1920
CSV_FIELDS = ["date", "filename", "people", "moment_type", "length", "crop_type", "text_style", "text",
              "caption", "score", "views", "likes", "avg_watch_time", "pct_watched_full", "new_followers"]
YOURS = CSV_FIELDS[10:]            # columns the user fills in; never overwritten
SCORE_KEYS = ["stranger", "moment", "people", "setup"]
CLICKBAIT = ["you won't believe", "wait for it", "didn't expect", "didnt expect", "never guess",
             "gone wrong", "watch till the end", "watch until the end"]


# ---------------------------------------------------------------- source video

def fetch_section(url, a, b, out, height):
    """Download just the bits of the original stream that cover a-b. Returns where the file starts."""
    side = out.with_suffix(".json")
    if out.exists() and side.exists():
        return load_json(side)["start"]
    import requests
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "compat_opts": {"no-certifi"},
                           "format": f"best[height<={height}]/best"}) as ydl:
        info = ydl.extract_info(url, download=False)
    base = info["url"]
    r = requests.get(base, timeout=30)
    r.raise_for_status()
    t, dur, todo, init, start = 0.0, 0.0, [], None, None
    for line in r.text.splitlines():
        if line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line.startswith("#EXT-X-MAP"):
            init = re.search(r'URI="([^"]+)"', line).group(1)
        elif line and not line.startswith("#"):
            if t + dur > a and t < b:
                start = t if start is None else start
                todo.append(urljoin(base, line))
            t += dur
    if not todo:
        raise SystemExit(f"The stream has no video between {hms(a)} and {hms(b)}")

    def get(u):
        x = requests.get(u, timeout=60)
        x.raise_for_status()
        return x.content
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(get, ([urljoin(base, init)] if init else []) + todo))
    raw = out.with_suffix(".ts")
    raw.write_bytes(b"".join(parts))
    # Raw stream files can't be cut at exact times (sound drifts off the picture); mp4 can.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", str(out)], check=True)
    raw.unlink()
    save_json(side, {"start": start, "height": info.get("height")})
    return start


def probe(path):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True).stdout.strip().splitlines()[0].split(",")
    n, d = o[2].split("/")
    return int(o[0]), int(o[1]), min(60, round(float(n) / float(d)))


# ---------------------------------------------------------------- following the face

def face_model():
    """The small face finder (downloaded once; a fresh container won't have it)."""
    path = ROOT / "models/face/yunet.onnx"
    if not path.exists():
        import requests
        r = requests.get("https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
                         "face_detection_yunet_2023mar.onnx", timeout=60)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return str(path)


def detect_faces(path, ss, length, sw, sh, every=0.2):
    """[(time, [(cx, cy, w, h, confidence), ...])] with positions as 0-1 of the frame."""
    import cv2
    dw, dh = 960, int(round(960 * sh / sw / 2) * 2)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ss:.3f}", "-t", f"{length:.3f}", "-i", str(path),
                          "-vf", f"fps={1 / every},scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, dh, dw, 3)
    det = cv2.FaceDetectorYN.create(face_model(), "", (dw, dh), 0.6)
    out = []
    for i, f in enumerate(frames):
        faces = det.detect(f)[1]
        out.append((i * every, [((x + w / 2) / dw, (y + h / 2) / dh, w / dw, h / dh, float(r[-1]))
                                for r in (faces if faces is not None else []) for x, y, w, h in [r[:4]]]))
    return out


def follow(faces, focus, t0, length, smooth):
    """Smooth path for the crop centre: times, x, y (0-1), plus the face it follows at each time."""
    ts = np.array([t for t, _ in faces]) if faces else np.array([0.0])
    picked, last = [], None
    for _, fs in faces:
        best = max(fs, key=lambda f: f[2] * f[3] * f[4] * (np.exp(-abs(f[0] - last) / 0.2) if last is not None else 1),
                   default=None)
        picked.append(best)
        last = best[0] if best else last
    ok = [i for i, p in enumerate(picked) if p]
    if ok:
        x = np.interp(ts, ts[ok], [picked[i][0] for i in ok])
        y = np.interp(ts, ts[ok], [picked[i][1] for i in ok])
    else:
        x, y = np.full(len(ts), 0.5), np.full(len(ts), 0.45)
    if focus:                          # steered by hand
        k = sorted(focus)
        x = np.interp(ts + t0, [p[0] for p in k], [p[1] for p in k])

    def soften(v):
        v = np.pad(v, 2, mode="edge")
        v = np.median(np.stack([v[i:len(v) - 4 + i] for i in range(5)]), axis=0)   # drop one-off glitches
        s = max(1e-3, smooth / 0.2)
        r = int(3 * s) + 1
        g = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
        return np.convolve(np.pad(v, r, mode="edge"), g / g.sum(), mode="valid")
    return ts, soften(x), soften(y), picked


# ---------------------------------------------------------------- on-screen text

EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]\ufe0f?")


def text_image(text, cfg):
    """The one line of text as a transparent picture (shrinks a little if it's long)."""
    from PIL import Image, ImageDraw, ImageFont
    bits, pos = [], 0
    for m in EMOJI.finditer(text):
        bits += [("t", text[pos:m.start()]), ("e", m.group(0)[0])]
        pos = m.end()
    bits = [(k, t) for k, t in bits + [("t", text[pos:])] if t]
    size, room = cfg["v2_text_size"], cfg["v2_text_max_width"]
    while True:
        font = ImageFont.truetype(cfg["v2_font"], size)
        wid = [font.getlength(t) if k == "t" else size * 1.15 for k, t in bits]
        if sum(wid) <= room or size <= cfg["v2_text_min_size"]:
            break
        size -= 1
    pad = 12
    im = Image.new("RGBA", (int(sum(wid)) + 2 * pad, int(size * 1.4) + 2 * pad), (0, 0, 0, 0))
    d, x = ImageDraw.Draw(im), pad
    for (k, t), w in zip(bits, wid):
        if k == "t":
            d.text((x, pad), t, font=font, fill="white", stroke_width=cfg["v2_text_outline"], stroke_fill="black")
        else:
            e = Image.new("RGBA", (136, 128), (0, 0, 0, 0))
            ImageDraw.Draw(e).text((0, 0), t, font=ImageFont.truetype(cfg["v2_emoji_font"], 109), embedded_color=True)
            e = e.resize((int(size * 1.06), size))
            im.alpha_composite(e, (int(x + size * 0.05), pad + int(size * 0.12)))
        x += w
    return np.array(im), size, sum(wid) <= room


# ---------------------------------------------------------------- making the video

def layout(crop, cfg):
    """Where the picture sits: list of (x, y, w, h) boxes on the 1080x1920 screen, and the text's bottom edge."""
    if crop == "full":
        return [(0, 0, W, H)], cfg["v2_text_y_full"]
    if crop == "stack":
        top, fh, sh = cfg["v2_stack_top"], cfg["v2_stack_face_height"], cfg["v2_stack_screen_height"]
        return [(0, top, W, fh), (0, top + fh, W, sh)], top - 20
    y = (H - W) // 2
    return [(0, y, W, W)], y - 24


def hide(frame, box):
    """Softly blur one area of the stream (its on-screen chat: usernames, insults, half-cut words)."""
    import cv2
    sh, sw = frame.shape[:2]
    x, y, w, h = (int(v * n) for v, n in zip(box, (sw, sh, sw, sh)))
    pad = 40
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(sw, x + w + pad), min(sh, y + h + pad)
    area = frame[y0:y1, x0:x1]
    small = cv2.resize(area, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA)
    soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.5), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    mask = np.zeros((sh, sw), np.float32)[y0:y1, x0:x1].copy()
    mask[y - y0:y - y0 + h, x - x0:x - x0 + w] = 1
    mask = cv2.GaussianBlur(cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_REPLICATE),
                            (0, 0), 10)[pad:-pad, pad:-pad, None]
    frame = frame.copy()
    frame[y0:y1, x0:x1] = (area * (1 - mask) + soft * mask).astype(np.uint8)
    return frame


def cover(box, aspect, sw, sh):
    """Biggest rectangle with this aspect inside a 0-1 box of the source, centred. Pixels: cx, cy, w, h."""
    x, y, w, h = box[0] * sw, box[1] * sh, box[2] * sw, box[3] * sh
    cw = min(w, h * aspect)
    return x + w / 2, y + h / 2, cw, cw / aspect


def render(pick, sources, text, out, cfg, tmp):
    import cv2
    boxes, text_bottom = layout(pick["crop"], cfg)
    img, size, fits = text_image(text, cfg)
    ih, iw = img.shape[:2]
    ty = int(pick.get("text_y", text_bottom - ih))
    tx = (W - iw) // 2
    alpha = img[..., 3:4].astype(np.float32) / 255
    rgb = img[..., 2::-1].astype(np.float32) * alpha
    hidden = pick.get("hide_box", cfg["v2_hide_box"]) or []
    hidden = [hidden] if hidden and not isinstance(hidden[0], list) else hidden      # one box or several
    fps = sources[0][4]
    total = sum(b - a for a, b in pick["pieces"])

    # sound first: short fades hide the joins
    parts, cat, inputs = [], "", []
    for i, ((a, b), (path, start, *_)) in enumerate(zip(pick["pieces"], sources)):
        inputs += ["-ss", f"{a - start:.3f}", "-t", f"{b - a:.3f}", "-i", str(path)]
        mute = "".join(f",volume=0:enable='between(t,{m0 - a:.3f},{m1 - a:.3f})'"
                       for m0, m1 in pick.get("mute", []) if m1 > a and m0 < b)
        parts.append(f"[{i}:a]aresample=48000:async=1:first_pts=0{mute},apad,atrim=0:{b - a:.3f},afade=t=in:d=0.012,"
                     f"afade=t=out:st={b - a - 0.02:.3f}:d=0.02[a{i}]")
        cat += f"[a{i}]"
    wav = tmp / f"{pick['name']}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex",
                    ";".join(parts) + f";{cat}concat=n={len(parts)}:v=0:a=1[o]", "-map", "[o]", "-ac", "2", str(wav)],
                   check=True)
    vf = []
    if pick.get("subtitles", cfg["v2_subtitles"]):
        from stage6_caption import load_audio, transcribe_audio, vocab_prompt, write_ass
        words = transcribe_audio(load_audio(wav), cfg, [], vocab_prompt(cfg, "Jason The Ween", pick["caption"]))
        ass = tmp / f"{pick['name']}.ass"
        write_ass(ass, words, None, total, {**cfg, "caption_size": 64, "caption_bottom_margin": 0.24})
        vf = ["-vf", f"ass={ass}"]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", str(fps), "-i", "-", "-i", str(wav), *vf, "-map", "0:v", "-map", "1:a",
                            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
                           stdin=subprocess.PIPE)
    first_face, cut_off, seen = False, 0, 0
    for i, ((a, b), (path, start, sw, sh, _)) in enumerate(zip(pick["pieces"], sources)):
        faces = detect_faces(path, a - start, b - a, sw, sh)
        ts, fx, fy, picked = follow(faces, pick.get("focus"), a, b - a, cfg["v2_follow_smooth"])
        zoom = float(pick.get("zoom", cfg["v2_zoom"]))
        asp = boxes[0][2] / boxes[0][3]
        ch = min(sh, sw / asp) / zoom
        cw = ch * asp
        if pick["crop"] != "stack":
            lim = lambda v, half, full: np.clip(v, half, full - half)
            px, py = lim(fx * sw, cw / 2, sw), lim(fy * sh + 0.08 * ch, ch / 2, sh)
            for j, p in enumerate(picked):
                if p:
                    seen += 1
                    k = min(j, len(px) - 1)
                    if (p[0] - p[2] / 2) * sw < px[k] - cw / 2 - 5 or (p[0] + p[2] / 2) * sw > px[k] + cw / 2 + 5:
                        cut_off += 1
            if i == 0:
                first_face = bool(picked and picked[0])
        else:
            fixed = [cover(pick["face_box"], boxes[0][2] / boxes[0][3], sw, sh),
                     cover(pick["screen_box"], boxes[1][2] / boxes[1][3], sw, sh)]
            first_face = first_face or (i == 0 and bool(faces and faces[0][1]))
        n = round((b - a) * fps)
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{a - start:.3f}", "-i", str(path), "-vf", f"fps={fps}",
                                "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        frame = None
        for k in range(n):
            buf = dec.stdout.read(sw * sh * 3)
            if len(buf) == sw * sh * 3:
                frame = np.frombuffer(buf, np.uint8).reshape(sh, sw, 3)
                now = a + k / fps
                for box in hidden:          # a box can end with [.., from, to]: only blur during those seconds
                    if len(box) == 4 or box[4] <= now < box[5]:
                        frame = hide(frame, box[:4])
            if frame is None:
                raise SystemExit(f"No picture at {hms(a)}")
            canvas = np.zeros((H, W, 3), np.uint8)
            t = k / fps
            views = fixed if pick["crop"] == "stack" else [(np.interp(t, ts, px), np.interp(t, ts, py), cw, ch)]
            for (bx, by, bw, bh), (cx, cy, vw, vh) in zip(boxes, views):
                s = bw / vw                # sub-pixel crop, so slow moves don't jitter
                m = np.float32([[s, 0, bw / 2 - cx * s], [0, s, bh / 2 - cy * s]])
                canvas[by:by + bh, bx:bx + bw] = cv2.warpAffine(frame, m, (bw, bh), flags=cv2.INTER_CUBIC,
                                                                borderMode=cv2.BORDER_REPLICATE)
            roi = canvas[ty:ty + ih, tx:tx + iw]
            canvas[ty:ty + ih, tx:tx + iw] = (roi * (1 - alpha) + rgb).astype(np.uint8)
            enc.stdin.write(canvas.tobytes())
        dec.stdout.close()
        dec.wait()
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed while saving the video")
    flags = []
    if not fits:
        flags.append("text is too long for one line")
    if not first_face:
        flags.append("no face found in frame 1: check it shows action")
    if seen and cut_off / seen > 0.1:
        flags.append(f"face partly cut off in {100 * cut_off // seen}% of the clip")
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-t", "1", "-ac", "1", "-ar", "16000", "-f",
                                      "s16le", "-"], capture_output=True).stdout, np.int16).astype(float)
    if len(x) and np.sqrt((x[:8000] ** 2).mean()) < 200:
        flags.append("first half-second is almost silent")
    return flags


# ---------------------------------------------------------------- checks, spreadsheet, summary

def score(pick):
    return round(sum(pick["scores"][k] for k in SCORE_KEYS) / len(SCORE_KEYS), 2)


def check(pick, cfg):
    f, length = [], sum(b - a for a, b in pick["pieces"])
    if length > cfg["v2_hard_max"]:
        raise SystemExit(f"{pick['name']} is {length:.1f}s; the limit is {cfg['v2_hard_max']}s. Trim its pieces.")
    if any(q[0] < p[1] for p, q in zip(pick["pieces"], pick["pieces"][1:])):
        raise SystemExit(f"{pick['name']}: pieces must stay in the order they happened")
    lo, hi = cfg["v2_target_seconds"]
    if not lo <= length <= hi:
        f.append(f"{length:.0f}s is outside the {lo}-{hi}s target")
    for k in ("text_a", "text_b"):
        n = len(EMOJI.sub("", pick[k]).split())
        if not 3 <= n <= 10:
            f.append(f"{k} is {n} words (aim for 3-10)")
        if len(EMOJI.findall(pick[k])) > 1:
            f.append(f"{k} has more than one emoji")
        if any(c in pick[k].lower() for c in CLICKBAIT):
            f.append(f"{k} sounds like clickbait")
    tags = [t.lower().lstrip("#") for t in pick["hashtags"]]
    if not 3 <= len(tags) <= 5:
        f.append(f"{len(tags)} hashtags (aim for 3-5)")
    if "jasontheween" not in tags:
        f.append("missing #jasontheween")
    if not pick["caption"].strip():
        raise SystemExit(f"{pick['name']} has no caption")
    return f


def read_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def save_row(path, row):
    """Add or update one clip's row without touching the columns the user filled in."""
    rows = read_rows(path)
    old = next((r for r in rows if r["filename"] == row["filename"] and r["date"] == row["date"]), None)
    if old:
        old.update({k: v for k, v in row.items() if k not in YOURS})
    else:
        rows.append({**{k: "" for k in CSV_FIELDS}, **row})
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def write_summary(folder):
    metas = sorted((load_json(p) for p in folder.glob("*.json")), key=lambda m: -m["score"])
    lines = [f"Clips for {folder.name}, best first", ""]
    for i, m in enumerate(metas, 1):
        other = "B" if m["text_style"] == "A" else "A"
        lines += [f"{i}. {m['file']}   {m['length']:.1f}s   score {m['score']}/10",
                  f"   On screen ({m['text_style']}): {m['text']}",
                  f"   Unused line ({other}): {m['unused_text']}",
                  f"   Caption: {m['post_text']}",
                  f"   Why it should work: {m['why']}",
                  f"   Flags: {'; '.join(m['flags']) or 'none'}", ""]
    (folder / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    return "\n".join(lines)


def main(args=None):
    args = sys.argv[1:] if args is None else args
    cfg = load_config()
    date = args[args.index("--date") + 1] if "--date" in args else \
        dt.datetime.now(ZoneInfo(cfg["timezone"])).strftime("%Y-%m-%d")
    names = [a for a in args if not a.startswith("--") and a != date]
    if not names:
        raise SystemExit(__doc__)
    vod, only = names[0], names[1:]
    work = work_dir(cfg, vod)
    if not (work / "picks.json").exists():
        raise SystemExit(f"No {work / 'picks.json'} yet: choose the moments first (prompt_v2.txt).")
    picks = [p for p in load_json(work / "picks.json") if not only or p["name"] in only]
    folder = ROOT / cfg["output_folder"] / date
    table = ROOT / cfg["output_folder"] / "clips.csv"
    url = load_json(work / "info.json")["webpage_url"]
    for d in ("sections", "qc"):
        (work / d).mkdir(exist_ok=True)
    banner(f"Making new-style clips for {vod}")
    for pick in sorted(picks, key=score, reverse=True):
        pick.setdefault("crop", cfg["v2_crop"])
        s = score(pick)
        if s < cfg["v2_min_score"]:
            print(f"  {pick['name']}: {s}/10, below {cfg['v2_min_score']}. Skipped.")
            continue
        flags = check(pick, cfg)
        length = sum(b - a for a, b in pick["pieces"])
        out = folder / f"{pick['name']}.mp4"
        if "--plan" in args:
            print(f"  {pick['name']}: {length:.1f}s, {s}/10, flags: {'; '.join(flags) or 'none'}")
            continue
        if out.exists() and "--force" not in args:
            print(f"  {pick['name']}: already made (--force redoes it)")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        rows = read_rows(table)
        mine = next((r for r in rows if r["filename"] == out.name and r["date"] == date), None)
        style = pick.get("text_style") or (mine and mine["text_style"]) or \
            ("B" if rows and rows[-1]["text_style"] == "A" else "A")
        text, unused = (pick["text_a"], pick["text_b"]) if style == "A" else (pick["text_b"], pick["text_a"])
        sources = []
        for a, b in pick["pieces"]:
            path = work / "sections" / f"{a:.2f}_{b:.2f}_{cfg['v2_source_height']}.mp4"
            start = fetch_section(url, a, b, path, cfg["v2_source_height"])
            sources.append((path, start, *probe(path)))
        if sources[0][3] < cfg["v2_source_height"]:
            flags.append(f"source is only {sources[0][3]}p")
        part = work / "sections" / f"{pick['name']}_part.mp4"
        flags += render(pick, sources, text, part, cfg, work / "sections")
        shutil.move(part, out)      # only finished videos reach the output folder
        for label, at in (("start", 0), ("middle", length / 2), ("end", length - 0.15)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{at:.2f}", "-i", str(out), "-frames:v", "1",
                            str(work / "qc" / f"{pick['name']}_{label}.jpg")], check=True)
        tags = " ".join("#" + t.lstrip("#") for t in pick["hashtags"])
        meta = {"file": out.name, "score": s, "scores": pick["scores"], "length": round(length, 1),
                "text_style": style, "text": text, "unused_text": unused, "caption": pick["caption"],
                "post_text": f"{pick['caption']} {tags}", "why": pick["why"], "flags": flags,
                "crop": pick["crop"], "stream": url, "pieces": pick["pieces"]}
        save_json(out.with_suffix(".json"), meta)
        save_row(table, {"date": date, "filename": out.name, "people": ", ".join(pick["people"]),
                         "moment_type": pick["moment_type"], "length": round(length, 1), "crop_type": pick["crop"],
                         "text_style": style, "text": text, "caption": meta["post_text"], "score": s})
        print(f"  Made {out.name}: {length:.1f}s, text {style}, flags: {'; '.join(flags) or 'none'}")
    if folder.exists() and "--plan" not in args:
        print("\n" + write_summary(folder))


if __name__ == "__main__":
    main()
