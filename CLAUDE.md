# Clip pipeline: instructions for Claude

The user pastes a Kick (or Twitch) VOD link and wants short vertical clips plus hooks.
Speak plainly to them: they aren't technical.

## Setup (if the environment's setup script hasn't already done it)
```bash
pip install -q -r requirements.txt
```
ffmpeg must be installed. No ANTHROPIC_API_KEY is needed: Claude (you) does the scoring in-session.

## Workflow
1. **Check the VOD length first** and give a time estimate: Kick about 20–25 min per hour of stream, Twitch about 13–15 min per hour
   (Kick chat ≈ 12 min/hour, Twitch chat ≈ 8–9 min/hour; transcription ≈ 10–16 min/hour on 4 CPUs).
2. **Stage 1 + 2 in parallel.** Run `python3 -u stage1_download.py <link>` in the background, logging to a file.
   As soon as its log shows "Downloading chat", start `python3 -u stage2_transcribe.py <folder id>` in the
   background too (it only needs audio.wav). Folder id = `kick_` + first 8 chars of the VOD id.
3. **Stage 3:** `python3 stage3_spikes.py <folder id>` → `work/<id>/spikes.json` (top 15 spikes). Scores chat
   activity, hype words, "clip it"/"viral" messages (`clip_phrases` in config.yaml), and on Twitch the clips viewers
   made of the stream (stage 1 saves them to `viewer_clips.json` with view counts; more views = bigger bonus).
4. **Stage 4: score the moments yourself (no API).** For each spike, read the transcript from 60 s before to
   30 s after, plus a sample of chat, and judge it by the rules in `prompt.txt`. Write
   `work/<id>/analysis.json` in the same format stage4_analyze.py produces (keyed by spike time as a string:
   clippable, score, start_seconds, end_seconds, reason, hook_text, caption, spike_time). Check the cut points
   against transcript word timings so clips start just before the setup and end just after the payoff.
   When a spike has `viewer_clips`, that's where viewers saw the moment: make sure the cut covers the viewer
   clip's range (start → start+duration), and treat high view counts as strong evidence the moment works.
   Score down bits built on ethnic stereotypes or sexual jokes (they get flagged on TikTok).
   If the user wants more clips, look at spikes beyond the top 15.
5. **Stage 5:** the user's preference is **raw 9:16 clips with no captions or hook burned in**, plus 2–3 hook
   ideas per clip written in chat. Hooks are clipper-style: plain, lowercase-ish captions that name who and say what happens
   (e.g. "jasontheween reacts to woes hair transplant", "lacy tells chat to stop glazing him"), not clickbait titles. Cut with:
   `ffmpeg -ss START -i work/<id>/video.mp4 -t LEN -vf "crop=ih*9/16:ih,scale=1080:1920,setsar=1" -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 160k -movflags +faststart output/<id>/no_text/clip_NN_name.mp4`
   (`python3 stage5_render.py <id>` makes the captioned versions if they ask for those.)
   Grab a frame from each clip and look at it to check the people are in frame; if they're cut off, offer
   `crop_mode: blur` or a shifted crop.
6. **Stage 6: captions + title** (`stage6_caption.py`), run after the clips are cut. It transcribes each clip
   in `output/<id>/no_text/` with faster-whisper (word timings), burns in word-by-word captions (bold white,
   black outline, 2–3 words at a time, near the bottom of the frame (`caption_position` in config.yaml); Whisper gets a hint prompt (streamer name, clip title, `caption_vocab` in config.yaml) so names and "stream" are spelled right, and condition_on_previous_text is off so noisy IRL audio isn't skipped; curse words get one vowel starred like TV, e.g. F*CK, SH*T, slurs get every vowel starred; `censor_curses` in config.yaml) and a title bar at the top for the whole clip. Voice colours (`speakers.py`, `speaker_colors` in config.yaml): main voice white, anyone else green, but only when the voices are easy to tell apart; otherwise the clip stays all white. `--speakers` shows which clips get colours and why. Tell the user which clips got colours.
   and saves to `output/<id>/ready/` (raw clips are kept). Titles live in `output/<id>/titles.json`
   (`{"clip_01_name": "title"}`). For each clip, ask the user for a title or suggest one from the transcript
   (`python3 stage6_caption.py <id> --transcripts` prints each clip's words). Title style: name WHO and WHAT
   happened, plainly: "[STREAMER] [does specific thing] [where/with who]", e.g.
   "TBANKS breaks art in Jason The Ween's rental". No clickbait ("he didn't expect this", "you'll never guess").
   Then run `python3 stage6_caption.py <id>` (or one clip: `... <id> clip_01_name --title "..."`).
   Only do this for clips the user wants captioned; don't redo clips already delivered unless asked.
7. Send the clips to the user as files, with a short table: time in stream, what happens, hook ideas.

## Auto-run when a stream ends (`watch.py`)
Streamers to watch are in config.yaml `watch_streamers` (`twitch:name` / `kick:name`); currently StableRonaldo,
Lacy and JasonTheWeen. An hourly scheduled task wakes this session and runs `python3 watch.py`.
The user wants **ask first** and **only one stream out of the watched ones** (`watch_ask_first`, `watch_pick_one`):
- No `PICK` line (only LIVE / NOTHING / ERROR / WAIT): say NOTHING to the user (no "hourly check found nothing"
  message, no push). Only if an ERROR repeats for several hours, tell them once.
- `PICK <link> | <why>`: the stream most likely to make good TikTok clips (most viewer-clip views, then VOD views).
  Run `python3 watch.py --done` with EVERY `READY` link from that run (the pick and the skipped ones), then
  ask the user in one short message: who streamed, how long, why this one beat the others, "want clips?".
  Push it unless quiet hours. Do NOT start until they say yes. On yes, run the full workflow above for that link:
  progress DINGs, 5–10 clips, hooks, suggested titles, and captioned versions (stage 6) alongside the raw clips.
  If they say no or pick a different one of the skipped streams, do that instead.
  If the session's container was replaced, reinstall first (`pip install -q -r requirements.txt`).
To stop: remove streamers from `watch_streamers`, or ask Claude to turn off the scheduled task.

## Progress updates
Track overall progress (video 5%, chat 40%, transcription 35%, finding moments 12%, cutting clips 8%).
Use a background monitor so you wake at each quarter mark. At 25/50/75/100% post a message whose first line is
exactly `DING 25%` (etc.), and send a push notification if you have a tool for it.
**Quiet hours:** before every push notification run `python3 watch.py --quiet`. If it prints QUIET (the user's
sleep hours, `quiet_hours` / `timezone` in config.yaml, currently 10pm–8am Eastern), don't push: still post the
DING messages and send the files in chat, so everything is waiting when they wake up.

## Known issues
- yt-dlp needs `compat_opts: {"no-certifi"}` behind the session's HTTPS proxy (already set in stage1).
- Twitch chat uses the unofficial GraphQL endpoint with the public client ID yt-dlp uses (user approved). Folder id = `twitch_` + VOD number.
- Twitch serves each VOD from one of many `*.cloudfront.net` video servers; a new one may be blocked by the network allowlist and need adding (exact host, user approves). Live/unfinished VODs fail to download: wait until the stream ends.
- Kick rate-limits chat: keep the 1 request/second pacing.
