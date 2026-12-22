"""Stage 5: cut the best 3-5 clips of a stream, ready to post in order.

For each clip picked in work/<id>/analysis.json (best peak first) it:
  - starts 1-3 s before the peak moment (peak_lead_seconds), not at the setup
  - jump-cuts dead air: pauses longer than dead_air_seconds with no words and nothing loud
    (yelling, laughing and game noise stay), plus any cut_out stretches (reading chat, AFK)
  - keeps it at 20-40 s, never over clip_hard_max (45 s): the end gets trimmed
  - makes it 9:16 (crop_mode, or a per-clip "crop": "blur" / "center" in analysis.json)
  - writes clip_NN_name.json and clip_NN_name.txt next to the clip with the hook, title,
    caption and hashtags, and output/<id>/review.txt listing every clip with its flags

Clips land in output/<id>/no_text/ (no text burned in); stage6_caption.py adds the hook and
captions into output/<id>/ready/.

Usage:
  python3 stage5_cut.py <id>            cut the clips (skips ones already cut; --force redoes them)
  python3 stage5_cut.py <id> --plan     show what would be cut and the flags, without making video
  python3 stage5_cut.py <id> --classic  use this old style even when config.yaml says style: v2
  python3 stage5_cut.py <id> --review   print the review list of the clips already cut
"""
import re
import subprocess
import sys

import numpy as np

from common import ROOT, banner, hms, load_config, load_json, save_json, work_dir

SR = 16000
CLICKBAIT = ["you won't believe", "you wont believe", "wait for it", "didn't expect", "didnt expect",
             "you'll never guess", "youll never guess", "gone wrong", "must watch", "watch till the end",
             "watch until the end", "insane", "crazy moment", "omg", "lmao", "aura"]


# ---------------------------------------------------------------- picking + ordering

def pick_clips(analysis, cfg):
    """Best clips first: score (how strong the peak is), then loudness of the peak."""
    good = [dict(c) for c in analysis.values()
            if "error" not in c and c.get("clippable") and c.get("score", 0) >= cfg["min_score"]]
    good.sort(key=lambda c: (-c["score"], -c.get("audio_peak_db", 0), c["start_seconds"]))
    return good[:cfg.get("clips_per_stream", 5)]


def posting_order(clips):
    """Rank order, except parts of one storyline go together, oldest first, labelled Pt. 1, Pt. 2..."""
    groups = {}
    for c in clips:
        if c.get("storyline"):
            groups.setdefault(c["storyline"].strip().lower(), []).append(c)
    order, placed = [], set()
    for c in clips:
        key = (c.get("storyline") or "").strip().lower()
        if key and len(groups[key]) > 1:
            if key in placed:
                continue
            placed.add(key)
            parts = sorted(groups[key], key=lambda x: x["start_seconds"])
            for n, p in enumerate(parts, 1):
                p["part"] = n
            order += parts
        else:
            order.append(c)
    return order


def slug(text, n=5):
    words = re.findall(r"[a-z0-9]+", (text or "clip").lower())
    return "_".join(words[:n]) or "clip"


# ---------------------------------------------------------------- titles, captions, hashtags

def full_names(text, cfg):
    """StableRonaldo -> Stable Ronaldo, JasonTheWeen -> Jason The Ween (searchable)."""
    for handle, name in (cfg.get("streamer_names") or {}).items():
        text = re.sub(rf"\b{re.escape(handle)}\b", name, text, flags=re.IGNORECASE)
    return text


def clean_tags(tags, streamer_key, cfg):
    banned = {t.lower() for t in cfg.get("banned_hashtags", [])}
    lo, hi = cfg.get("hashtag_count", [3, 4])
    out = []
    if isinstance(tags, str):
        tags = re.split(r"[\s,]+", tags)
    for t in [streamer_key] + list(tags or []):
        t = re.sub(r"[^a-z0-9_]", "", str(t).lower())
        if t and t not in banned and t not in out:
            out.append(t)
    return out[:hi], len(out[:hi]) >= lo


def build_text(clip, streamer_key, cfg):
    """Fill in hook / title / caption / hashtags and list anything that breaks the rules."""
    flags = []
    hook = full_names((clip.get("hook_text") or "").strip(), cfg)
    title = full_names((clip.get("title") or "").strip(), cfg)
    if not title:
        title = hook
        flags.append("no title written: used the hook")
    if clip.get("part"):
        title = re.sub(r"\s*\(?pt\.?\s*\d+\)?$", "", title, flags=re.IGNORECASE) + f" Pt. {clip['part']}"
    question = (clip.get("question") or "").strip()
    if question and not question.endswith("?"):
        question += "?"
    caption = f"{title} {question}".strip()
    if not question:
        flags.append("no comment question")
    tags, enough = clean_tags(clip.get("hashtags"), streamer_key, cfg)
    if not enough:
        flags.append(f"only {len(tags)} hashtags")
    n_words = len(hook.split())
    if not hook:
        flags.append("no hook")
    elif n_words > cfg.get("hook_max_words", 8):
        flags.append(f"hook is {n_words} words (max {cfg.get('hook_max_words', 8)})")
    names = [n.lower() for n in (cfg.get("streamer_names") or {}).values()]
    if names and not any(n in title.lower() for n in names):
        flags.append("title has no full streamer name")
    for text in (hook, title):
        bait = [b for b in CLICKBAIT if re.search(rf"\b{re.escape(b)}\b", text.lower())]
        if bait:
            flags.append(f"clickbait words: {', '.join(bait)}")
    return {"hook": hook, "title": title, "question": question, "caption": caption,
            "hashtags": ["#" + t for t in tags],
            "post_text": caption + " " + " ".join("#" + t for t in tags)}, flags


# ---------------------------------------------------------------- dead air

def load_stretch(video, start, length):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
                          "-t", f"{length:.3f}", "-vn", "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def loud_spans(audio, loud_db, frame=0.05):
    """Stretches clearly louder than the clip's usual level (yelling, laughing, crashes)."""
    step = int(SR * frame)
    n = len(audio) // step
    if n == 0:
        return [], np.zeros(0)
    db = 20 * np.log10(np.sqrt(np.mean(audio[:n * step].reshape(n, step) ** 2, axis=1)) + 1e-6)
    hot = db > np.median(db) + loud_db
    spans, i = [], 0
    while i < n:
        if hot[i]:
            j = i
            while j + 1 < n and (hot[j + 1] or (j + 2 < n and hot[j + 2])):   # bridge 1-frame dips
                j += 1
            if (j - i + 1) * frame >= 0.15:
                spans.append((i * frame, (j + 1) * frame))
            i = j + 1
        else:
            i += 1
    return spans, db


def merge(spans, gap):
    out = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def subtract(spans, cuts):
    for ca, cb in cuts:
        new = []
        for a, b in spans:
            if cb <= a or ca >= b:
                new.append([a, b])
                continue
            if a < ca:
                new.append([a, ca])
            if cb < b:
                new.append([cb, b])
        spans = new
    return spans


HALLUCINATIONS = {"thank you", "thanks for watching", "thank you for watching", "you", "bye"}


def real_words(words):
    """Drop what Whisper makes up on silence: a lone "Thank you." with nothing said around it."""
    out = []
    for i, w in enumerate(words):
        j = i
        phrase = [w]
        while j + 1 < len(words) and words[j + 1]["start"] - words[j]["end"] < 0.3:
            j += 1
            phrase.append(words[j])
        text = re.sub(r"[^a-z ]", "", " ".join(x["word"] for x in phrase).lower()).strip()
        before = words[i - 1]["end"] if i else -99
        after = words[j + 1]["start"] if j + 1 < len(words) else 1e9
        if text in HALLUCINATIONS and w["start"] - before > 2 and after - phrase[-1]["end"] > 2:
            continue
        out.append(w)
    return out


def plan_cut(words, audio, length, cut_out, cfg, lead_in=0.0, protect=()):
    """Which parts of the stretch to keep (seconds from its start), after jump-cutting dead air.
    protect: stretches that are never jump-cut (silent action: a crash and its aftermath)."""
    pad = cfg.get("dead_air_pad", 0.15)
    words = real_words(words)
    loud, _ = loud_spans(audio, cfg.get("dead_air_loud_db", 8))
    keep = [(w["start"] - pad, w["end"] + pad) for w in words] + [(a - pad, b + pad) for a, b in loud]
    if lead_in > 0:     # the 1-3 s before the peak is the action itself (a hit, a fall): never cut it
        keep.append((0.0, lead_in + 0.5))
    keep += [(a, b) for a, b in protect]
    keep = [[max(0.0, a), min(length, b)] for a, b in keep if b > 0 and a < length]
    keep = merge(keep, cfg.get("dead_air_seconds", 0.7))
    keep = subtract(keep, cut_out)
    # A blip under 0.6 s with no words in it (a bang, a mic bump) on its own is just a flash: drop it.
    has_word = lambda a, b: any(a <= w["start"] < b for w in words)
    keep = [s for s in keep if s[1] - s[0] >= 0.6 or (s[1] - s[0] >= 0.2 and has_word(*s))]
    if not keep:                       # nothing detected at all: keep it whole rather than nothing
        keep = [[0.0, length]]
    # Never longer than the hard max: stop at the last word that fits.
    hard = cfg.get("clip_hard_max", 45)
    out, total, trimmed = [], 0.0, False
    for a, b in keep:
        if total + (b - a) <= hard:
            out.append([a, b])
            total += b - a
            continue
        trimmed = True
        limit = a + (hard - total)
        ends = [w["end"] + pad for w in words if a <= w["start"] and w["end"] + pad <= limit]
        cut_at = max(ends) if ends else limit
        if cut_at - a >= 0.2:
            out.append([a, cut_at])
        break
    return [[round(float(a), 2), round(float(b), 2)] for a, b in out], trimmed


def to_final(t, keep):
    """Time in the stretch -> time in the finished clip (None if it was cut out)."""
    done = 0.0
    for a, b in keep:
        if a <= t < b:
            return done + t - a
        done += b - a
    return None


def opens_strong(words, audio, keep, cfg):
    """Speech or loud action in the first N seconds of the finished clip?"""
    first = cfg.get("first_seconds_check", 2)
    if any((ft := to_final(w["start"], keep)) is not None and ft < first for w in real_words(words)):
        return True
    loud, _ = loud_spans(audio, cfg.get("dead_air_loud_db", 8))
    for a, b in loud:
        for t in np.arange(a, b, 0.05):
            ft = to_final(t, keep)
            if ft is not None and ft < first:
                return True
    return False


# ---------------------------------------------------------------- rendering

def layout_filter(mode, w, h):
    if mode == "blur":
        return (f"split[bga][fga];[bga]scale=-2:{h},crop={w}:{h},boxblur=30:3,eq=brightness=-0.08[bg];"
                f"[fga]scale={w}:-2[fg];[bg][fg]overlay=0:(H-h)/2,setsar=1")
    return f"crop=ih*9/16:ih,scale={w}:{h},setsar=1"


def render(video, start, length, keep, mode, out, cfg):
    n = len(keep)
    parts = [f"[0:v]split={n}" + "".join(f"[v{i}]" for i in range(n)),
             f"[0:a]asplit={n}" + "".join(f"[a{i}]" for i in range(n))] if n > 1 else []
    cat = ""
    for i, (a, b) in enumerate(keep):
        vin, ain = (f"[v{i}]", f"[a{i}]") if n > 1 else ("[0:v]", "[0:a]")
        fade = max(0.0, b - a - 0.012)
        parts.append(f"{vin}trim=start={a}:end={b},setpts=PTS-STARTPTS[vs{i}]")
        parts.append(f"{ain}atrim=start={a}:end={b},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d=0.012,afade=t=out:st={fade:.3f}:d=0.012[as{i}]")
        cat += f"[vs{i}][as{i}]"
    parts.append(f"{cat}concat=n={n}:v=1:a=1[cv][ca]")
    parts.append(f"[cv]{layout_filter(mode, cfg['clip_width'], cfg['clip_height'])}[vout]")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(video),
                    "-t", f"{length:.3f}", "-filter_complex", ";".join(parts),
                    "-map", "[vout]", "-map", "[ca]", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)],
                   check=True)


def grab_frame(clip, at, out):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(clip),
                    "-frames:v", "1", "-vf", "scale=540:-2", str(out)], check=True)


# ---------------------------------------------------------------- review list

def review_text(metas):
    lines = []
    for m in metas:
        lines += [f"#{m['post_order']}  {m['file']}   {m['length']:.1f}s   (stream {m['stream_time']})",
                  f"   Hook:     {m['hook']}",
                  f"   Title:    {m['title']}",
                  f"   Caption:  {m['caption']}",
                  f"   Hashtags: {' '.join(m['hashtags'])}",
                  "   FLAGS:    " + ("; ".join(m["flags"]) if m["flags"] else "none"), ""]
    return "\n".join(lines)


def write_sidecars(clip_path, meta):
    save_json(clip_path.with_suffix(".json"), meta)
    clip_path.with_suffix(".txt").write_text(
        f"POST #{meta['post_order']}  ({meta['length']:.1f}s)\n\n"
        f"Hook (on screen): {meta['hook']}\n"
        f"Title:            {meta['title']}\n\n"
        f"Paste as the TikTok caption:\n{meta['post_text']}\n\n"
        f"Flags: {'; '.join(meta['flags']) or 'none'}\n"
        f"From the stream: {meta['stream_time']}   Score {meta['score']}/10\n"
        f"Why: {meta.get('why', '')}\n", encoding="utf-8")


def show_review(base, raw_dir):
    metas = sorted((load_json(p) for p in raw_dir.glob("clip_*.json")), key=lambda m: m["post_order"])
    if not metas:
        raise SystemExit(f"No clips cut yet in {raw_dir}")
    text = review_text(metas)
    (base / "review.txt").write_text(text, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------- main

def main():
    args = sys.argv[1:]
    if load_config().get("style") == "v2" and "--classic" not in args and "--review" not in args:
        import stage5_v2                 # the new look; add --classic for the old one
        return stage5_v2.main(args)
    args = [a for a in args if a != "--classic"]
    plan_only, force, review = "--plan" in args, "--force" in args, "--review" in args
    args = [a for a in args if not a.startswith("--")]
    if len(args) != 1:
        raise SystemExit(__doc__)
    cfg = load_config()
    vod_id = args[0]
    folder = work_dir(cfg, vod_id)
    base = ROOT / cfg["output_folder"] / vod_id
    raw_dir = base / "no_text"
    if review:
        return show_review(base, raw_dir)

    info = load_json(folder / "info.json")
    streamer_key = (info.get("channel") or info.get("uploader_id") or "").lower().replace(" ", "")
    analysis = load_json(folder / "analysis.json")
    spikes = {str(s["time"]): s for s in load_json(folder / "spikes.json")} \
        if (folder / "spikes.json").exists() else {}
    for key, c in analysis.items():
        s = spikes.get(str(c.get("spike_time", key)))
        if s and "audio_peak_db" in s:
            c.setdefault("audio_peak_db", s["audio_peak_db"])

    clips = pick_clips(analysis, cfg)
    if len(clips) < cfg.get("min_clips_per_stream", 3):
        print(f"  Only {len(clips)} moments scored {cfg['min_score']}+ (wanted at least "
              f"{cfg.get('min_clips_per_stream', 3)}). Look at more spikes or lower min_score.")
    if not clips:
        return
    clips = posting_order(clips)
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = folder / "frames"
    frames.mkdir(exist_ok=True)

    lead = cfg.get("peak_lead_seconds", 2)
    tmin, tmax = cfg.get("clip_target_min", 20), cfg.get("clip_target_max", 40)
    model_box, metas = [], []
    for order, clip in enumerate(clips, 1):
        text, flags = build_text(clip, streamer_key, cfg)
        name = f"clip_{order:02d}_{clip.get('name') or slug(text['hook'])}"
        out = raw_dir / f"{name}.mp4"
        if out.exists() and not force and not plan_only:
            print(f"  {name}: already cut, skipping (--force to redo)")
            if out.with_suffix(".json").exists():
                metas.append(load_json(out.with_suffix(".json")))
            continue

        # Start on the peak, not the setup.
        start, end = float(clip["start_seconds"]), float(clip["end_seconds"])
        peak = clip.get("peak_seconds")
        if peak is not None and not (peak - 3 <= start <= peak - 1):
            start = max(0.0, peak - lead)
        end = min(end, start + cfg.get("clip_hard_max", 45) + 60)    # room for the jump cuts
        if end - start < 3:
            end = start + tmax
        length = end - start

        print(f"  {name}: checking for dead air in {hms(start)}-{hms(end)}...", flush=True)
        audio = load_stretch(folder / "video.mp4", start, length)
        cache = folder / "cut_words" / f"{start:.2f}_{end:.2f}.json"
        if cache.exists():
            words = load_json(cache)
        else:
            from stage6_caption import transcribe_audio
            words = transcribe_audio(audio, cfg, model_box, "")
            cache.parent.mkdir(exist_ok=True)
            save_json(cache, words)
        cut_out = [[a - start, b - start] for a, b in clip.get("cut_out") or []]
        lead_in = (peak - start) if peak is not None and peak > start else 0.0
        protect = [[a - start, b - start] for a, b in clip.get("keep") or []]
        keep, trimmed = plan_cut(words, audio, length, cut_out, cfg, lead_in, protect)
        final = round(sum(b - a for a, b in keep), 1)
        removed = round(length - final, 1)

        if final > tmax:
            flags.insert(0, f"LONG {final:.0f}s (target {tmin}-{tmax}s): only post if the moment needs it")
        if trimmed:
            flags.insert(0, f"trimmed to {cfg.get('clip_hard_max', 45)}s: check the ending")
        if final < tmin:
            flags.append(f"short ({final:.0f}s)")
        if not opens_strong(words, audio, keep, cfg):
            flags.insert(0, f"no speech or action in the first {cfg.get('first_seconds_check', 2)}s")

        meta = {"post_order": order, "file": f"{name}.mp4", "length": final,
                "stream_time": f"{hms(start)}-{hms(keep[-1][1] + start)}",
                "start_seconds": round(start, 2), "peak_seconds": peak, "keep": keep,
                "dead_air_removed": removed, "jump_cuts": len(keep) - 1, "score": clip["score"],
                **text, "storyline": clip.get("storyline", ""), "part": clip.get("part"),
                "flags": flags, "why": clip.get("reason", "")}
        metas.append(meta)
        print(f"     {final:.1f}s after cutting {removed:.1f}s of dead air ({len(keep) - 1} jump cuts)")
        if plan_only:
            continue
        render(folder / "video.mp4", start, length, keep, clip.get("crop") or cfg["crop_mode"], out, cfg)
        write_sidecars(out, meta)
        grab_frame(out, min(1.0, final / 2), frames / f"{name}.jpg")

    titles_file = base / "titles.json"
    if not plan_only:
        titles = load_json(titles_file) if titles_file.exists() else {}
        titles.update({m["file"][:-4]: m["title"] for m in metas})
        save_json(titles_file, titles)
    text = review_text(sorted(metas, key=lambda m: m["post_order"]))
    if not plan_only:
        (base / "review.txt").write_text(text, encoding="utf-8")
    banner("STAGE 5 PLAN (nothing cut)" if plan_only else "STAGE 5 DONE — clips cut, in posting order")
    print(text)
    if not plan_only:
        print(f"  Clips: {raw_dir}\n  Frames to check framing: {frames}\n  Review list: {base / 'review.txt'}")


if __name__ == "__main__":
    main()
