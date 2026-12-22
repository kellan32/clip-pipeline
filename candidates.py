"""Extra candidates for style v2: the loudest moments of the stream, and frame strips to look at.

  python3 candidates.py <id>                 list the top audio spikes (saved to work/<id>/audio_spikes.json)
  python3 candidates.py <id> 13160 14750     save a 20-frame strip around each time in work/<id>/strips/
"""
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import hms, load_config, save_json, work_dir


def audio_spikes(path, top=25, gap=60):
    with wave.open(str(path)) as w:
        half, rms = w.getframerate() // 2, []
        while True:
            x = np.frombuffer(w.readframes(half * 600), np.int16).astype(np.float32)
            n = len(x) // half
            if not n:
                break
            rms.append(np.sqrt((x[:n * half].reshape(n, half) ** 2).mean(1)))
    db = 20 * np.log10(np.concatenate(rms) + 1)
    blocks = [np.median(db[i:i + 600]) for i in range(0, len(db), 600)]      # usual level per 5 minutes
    blocks = np.maximum(blocks, np.median(db))      # muted stretches shouldn't make everything look loud
    over = db - np.repeat(blocks, 600)[:len(db)]
    out = []
    for i in np.argsort(-over):
        if all(abs(i / 2 - o["time"]) >= gap for o in out):
            out.append({"time": round(float(i / 2), 1), "db_over_usual": round(float(over[i]), 1)})
        if len(out) == top:
            break
    return out


def strip(work, t):
    (work / "strips").mkdir(exist_ok=True)
    out, start = work / "strips" / f"{t:.0f}.jpg", max(0, t - 8)
    label = "drawtext=text='%{pts\\:flt\\:" + f"{start}" + "}':fontcolor=yellow:fontsize=20:x=5:y=5"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", "20", "-i", str(work / "video.mp4"),
                    "-vf", f"fps=1,scale=320:-1,{label},tile=5x4", "-frames:v", "1", str(out)], check=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    work = work_dir(load_config(), sys.argv[1])
    if sys.argv[2:]:
        with ThreadPoolExecutor(3) as ex:
            for p in ex.map(lambda t: strip(work, float(t)), sys.argv[2:]):
                print(p)
    else:
        spikes = audio_spikes(work / "audio.wav")
        save_json(work / "audio_spikes.json", spikes)
        for s in spikes:
            print(f"{hms(s['time'])}  ({s['time']:.0f}s)  +{s['db_over_usual']} dB")
