"""Stage 6: add word-by-word captions and a title bar to the cut clips.

Takes the raw clips in output/<id>/no_text/, transcribes each one, burns in captions
(2-3 words at a time, near the bottom of the frame) and a title bar at the top, and saves the result
in output/<id>/ready/. The raw clips are left untouched.

Titles come from output/<id>/titles.json, e.g. {"clip_01_falls_in_pool": "LACY falls in the pool"}.
Title style: name WHO it's about and WHAT happened, plainly: "[STREAMER] [does thing] [where/with who]".

Usage:
  python3 stage6_caption.py <id> --transcripts        print each clip's words (to help write titles)
  python3 stage6_caption.py <id>                      caption every clip that has a title
  python3 stage6_caption.py <id> clip_01_falls_in_pool --title "LACY falls in the pool"
  python3 stage6_caption.py <id> --speakers           check which clips get coloured voices (no render)

Speaker colours (speaker_colors in config.yaml): the main voice stays white, other voices are
green / yellow. Only used when the voices are easy to tell apart; otherwise everything stays white.
"""
import os
import re
import subprocess
import sys

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from common import ROOT, banner, load_config, load_json, save_json
from stage5_render import ass_escape, ass_time


def load_audio(clip):
    """16 kHz mono samples. Decoded with ffmpeg ourselves (faster-whisper's own loader
    clashes with the installed PyAV)."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(clip), "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def vocab_prompt(cfg, streamer, title):
    """A short hint for Whisper: who is streaming and words it tends to mishear
    ("stream" as "string", streamer names). Spelled the way the captions should be."""
    words = ", ".join(cfg.get("caption_vocab") or [])
    parts = [f"Twitch/Kick stream by {streamer}." if streamer else "Twitch/Kick stream.", words + "."]
    if title:
        parts.append(title + ".")
    return " ".join(p for p in parts if p.strip(". "))


def transcribe(clip, cache, cfg, model_box, prompt=""):
    """Word-level transcript of one clip (cached so re-runs are quick; redone if the hint changes)."""
    if cache.exists() and cache.stat().st_mtime >= clip.stat().st_mtime:
        cached = load_json(cache)
        if isinstance(cached, dict) and cached.get("prompt") == prompt:
            return cached["words"]
    if not model_box:
        from faster_whisper import WhisperModel
        print(f"  Loading Whisper '{cfg['whisper_model']}' model...")
        model_box.append(WhisperModel(cfg["whisper_model"], device="cpu", compute_type="int8"))
    # condition_on_previous_text=False stops Whisper skipping whole stretches of noisy IRL audio
    # (it once dropped 28 s of a parking-lot clip); the prompt fixes names and "stream"/"string".
    audio = load_audio(clip)

    def run(hint, vad=False):
        segments, _ = model_box[0].transcribe(audio, language=cfg.get("whisper_language"),
                                              word_timestamps=True, condition_on_previous_text=False,
                                              initial_prompt=hint or None, vad_filter=vad)
        try:
            segments = list(segments)
        except IndexError:
            # faster-whisper's word aligner crashes on an empty segment (seen on a clip that is
            # mostly music); skipping the non-speech parts with its VAD avoids that.
            if vad:
                raise
            return run(hint, vad=True)
        out = []
        for s in segments:
            for w in s.words or []:
                # Whisper splits things like "$2,000" or "y'all" into pieces with no space before them.
                if out and w.word.strip() and not w.word.startswith(" "):
                    out[-1]["word"] += w.word.strip()
                    out[-1]["end"] = round(w.end, 2)
                elif w.word.strip():
                    out.append({"start": round(w.start, 2), "end": round(w.end, 2),
                                "word": w.word.strip()})
        return out

    words = run(prompt)
    # The hint sometimes makes Whisper skip speech (0 words for a 43 s rant; the first 24 s of
    # another clip). So also transcribe without it, and keep the hinted version (better
    # spelling) only when it caught at least 90% as many words.
    if prompt:
        plain = run("")
        if len(words) < 0.9 * len(plain):
            words = plain
    save_json(cache, {"prompt": prompt, "words": words})
    return words


# Curse words get one vowel swapped for "*", like TV does it: F*CK, SH*T, B*TCH.
# Each pattern matches the curse part of a word (so "motherfucker" -> "MOTHERF*CKER");
# the first vowel inside the match is starred. Slurs get every vowel starred.
CURSES = [
    r"fuck", r"shit", r"bitch", r"cunt", r"pussy", r"whore", r"slut", r"bastard",
    r"\bpiss(?:ed|ing)?\b", r"\bdick(?:s|head|heads)?\b", r"\bcock(?:s|sucker)?\b",
    r"\bass(?:es|hole|holes)?\b", r"(?<=dumb)ass\b", r"(?<=jack)ass\b", r"(?<=smart)ass\b", r"(?<=bad)ass\b",
]
SLURS = [r"nigg(?:a|er)s?", r"\bfag(?:s|got|gots)?\b", r"\bretard(?:s|ed)?\b"]
CURSE_RE = re.compile("|".join(CURSES), re.IGNORECASE)
SLUR_RE = re.compile("|".join(SLURS), re.IGNORECASE)


def censor(text):
    def one_vowel(m):
        w = m.group(0)
        if w.lower().startswith("a"):      # "ass" -> "A*S" reads better than "*SS"
            return w[0] + "*" + w[2:]
        return re.sub(r"[aeiouAEIOU]", "*", w, count=1)
    text = SLUR_RE.sub(lambda m: re.sub(r"[aeiouAEIOU]", "*", m.group(0)), text)
    return CURSE_RE.sub(one_vowel, text)


def group_words(words, max_words):
    """Split words into 2-3 word chunks, breaking early at pauses, sentence ends and
    when a different person starts talking."""
    groups, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > 0.5
                    or cur[-1]["word"][-1] in ".?!,"
                    or w.get("speaker") != cur[-1].get("speaker")):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def clip_length(clip):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(clip)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def write_ass(path, words, title, length, cfg):
    w, h = 1080, 1920
    font = cfg.get("caption_font", "Inter")
    if cfg.get("caption_position", "bottom") == "middle":
        cap_align, cap_margin = 5, 0
    else:
        cap_align, cap_margin = 2, int(h * cfg.get("caption_bottom_margin", 0.22))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}",
        "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # Title bar: black text on a white box, top centre, whole clip.
        f"Style: Title,{font},{cfg.get('title_size', 62)},&H00000000,&H00000000,&H00FFFFFF,"
        f"&H00FFFFFF,1,0,0,0,100,100,0,0,3,22,0,8,70,70,{int(h * 0.09)},1",
        # Captions: bold white, thick black outline. Bottom of the frame, raised just above
        # where TikTok/Shorts put their caption text and buttons (caption_position in config.yaml).
        f"Style: Cap,{font},{cfg.get('caption_size', 96)},&H00FFFFFF,&H00FFFFFF,&H00000000,"
        f"&H80000000,1,0,0,0,100,100,2,0,1,8,3,{cap_align},70,70,{cap_margin},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        f"Dialogue: 1,{ass_time(0)},{ass_time(length)},Title,,0,0,0,,"
        f"{ass_escape(censor(title) if cfg.get('censor_curses', True) else title)}",
    ]
    groups = group_words(words, cfg.get("caption_words", 3))
    for i, g in enumerate(groups):
        start = g[0]["start"]
        end = g[-1]["end"] + 0.25
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0]["start"])
        end = min(end, length)
        if end <= start:
            continue
        text = " ".join(x["word"] for x in g).upper()
        if cfg.get("censor_curses", True):
            text = censor(text)
        spk = g[0].get("speaker") or 0
        if spk:
            colors = cfg.get("speaker_color_list", ["00FF00", "FFFF00"])
            rgb = colors[(spk - 1) % len(colors)]
            text = f"{{\\c&H{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}&}}" + ass_escape(text)
        else:
            text = ass_escape(text)
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Cap,,0,0,0,,{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(groups)


def main():
    args = sys.argv[1:]
    title_arg = None
    if "--title" in args:
        i = args.index("--title")
        title_arg = args[i + 1]
        del args[i:i + 2]
    show = "--transcripts" in args
    check_speakers = "--speakers" in args
    args = [a for a in args if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__)
    cfg = load_config()
    vod_id, only = args[0], [a.removesuffix(".mp4") for a in args[1:]]
    if title_arg and len(only) != 1:
        raise SystemExit("--title needs exactly one clip name, e.g. clip_01_falls_in_pool")

    base = ROOT / cfg["output_folder"] / vod_id
    raw_dir, ready = base / "no_text", base / "ready"
    clips = sorted(raw_dir.glob("*.mp4"))
    if only:
        clips = [c for c in clips if c.stem in only]
    if not clips:
        raise SystemExit(f"No clips found in {raw_dir}")
    (ready / ".words").mkdir(parents=True, exist_ok=True)

    titles_file = base / "titles.json"
    titles = load_json(titles_file) if titles_file.exists() else {}
    if title_arg:
        titles[clips[0].stem] = title_arg
        save_json(titles_file, titles)

    info_file = ROOT / cfg["work_folder"] / vod_id / "info.json"
    info = load_json(info_file) if info_file.exists() else {}
    streamer = info.get("channel") or info.get("uploader_id") or info.get("uploader") or ""
    model_box, made, missing = [], [], []
    for clip in clips:
        prompt = vocab_prompt(cfg, streamer, titles.get(clip.stem))
        words = transcribe(clip, ready / ".words" / f"{clip.stem}.json", cfg, model_box, prompt)
        if show:
            print(f"\n== {clip.stem}  (title: {titles.get(clip.stem, 'none yet')})")
            print("   " + " ".join(w["word"] for w in words))
            continue
        if not show and cfg.get("speaker_colors", True):
            from speakers import label_speakers
            labels, why = label_speakers(load_audio(clip), words, cfg)
            for w, lab in zip(words, labels or [None] * len(words)):
                w["speaker"] = lab
            print(f"  {clip.stem}: voice colours {'ON' if labels else 'off'} ({why})")
            if check_speakers:
                if labels:
                    print("     " + " ".join(("" if w["speaker"] == 0 else f"[{w['speaker']}]")
                                             + w["word"] for w in words))
                continue
        elif check_speakers:
            raise SystemExit("speaker_colors is off in config.yaml")
        title = titles.get(clip.stem)
        if not title:
            missing.append(clip.stem)
            continue
        length = clip_length(clip)
        subs = ready / f"{clip.stem}.ass"
        n = write_ass(subs, words, title, length, cfg)
        out = ready / f"{clip.stem}.mp4"
        print(f"  Captioning {clip.stem} ({length:.0f}s, {n} captions)...")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(clip),
                        "-vf", f"ass={subs.name}", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "20", "-c:a", "copy", "-movflags", "+faststart", str(out)],
                       check=True, cwd=ready)
        subs.unlink()
        made.append(out)

    if show or check_speakers:
        return
    banner("STAGE 6 DONE — captioned clips")
    for out in made:
        print(f"  {out.name}  ({out.stat().st_size / 1e6:.1f} MB)  \"{titles[out.stem]}\"")
    if missing:
        print("  No title yet (skipped): " + ", ".join(missing))
        print(f"  Add titles to {titles_file} or use --title, then run again.")
    print(f"  Folder: {ready}")


if __name__ == "__main__":
    main()
