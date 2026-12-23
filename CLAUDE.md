# Clip pipeline: instructions for Claude

The user pastes a Kick (or Twitch) VOD link and wants short vertical clips plus hooks.
Speak plainly to them: they aren't technical.

## Setup (if the environment's setup script hasn't already done it)
```bash
pip install -q -r requirements.txt
```
ffmpeg must be installed. No ANTHROPIC_API_KEY is needed: Claude (you) does the scoring in-session.

## Two styles (`style` in config.yaml)
**`style: v2` is the approved default** (Dec 2026: close crops, one small line of text, 7-20 s). Use it for every
stream, including the automatic ones. `classic` (steps 3-7 below) is only for when the user asks for the old look:
1. Stage 1-3 as below (720p is fine for finding moments), plus `python3 candidates.py <id>` for loud moments and
   `candidates.py <id> <seconds> ...` for frame strips. Read the transcript too. Always look at frames before choosing.
2. Follow `prompt_v2.txt`; write `work/<id>/picks.json` (format at the top of `stage5_v2.py`). Average score 7+,
   aim for 3 a day (3-5 for a big event), fewer rather than filler, and tell the user when it's fewer.
3. `python3 stage5_v2.py <id>` (`--plan` first). It downloads only the needed seconds in 1080p, follows the face,
   alternates text A (joke) / B (title) and writes `output/<date>/` (videos + `summary.txt`) and `output/clips.csv`.
   No stage 6. `hide_box` blurs Jason's on-screen chat (it can show insults; boxes can be limited to certain seconds); check it fits the stream's layout.
4. LOOK at `work/<id>/qc/` (start/middle/end) and check the words at both ends of each clip; fix and `--force`.
   Mention any time skipped between pieces. Send the videos plus the summary.
5. The user fills in views etc. in clips.csv (never overwritten by reruns); `python3 results.py` compares them.
   The user OK'd deleting old streams (video.mp4, audio.wav) once clips are delivered; keep the newest. Never output/.
   output/ isn't in git: send clips.csv to the user too, so it survives a new container.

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
   30 s after, plus a sample of chat, and judge it by the rules in `prompt.txt` (mostly: how strong is the PEAK).
   Each spike in spikes.json has `audio_peak` (loudest half-second just before the chat spike: yelling, laughing,
   a crash) — usually the real peak, since chat reacts late. Write `work/<id>/analysis.json` keyed by spike time
   as a string, with: clippable, score, peak_seconds, start_seconds (1-3 s BEFORE the peak, not at the setup:
   if it needs context, the hook carries it), end_seconds (just after the payoff), cut_out ([[from,to]] stretches
   of reading chat / AFK to drop, or []), optional keep ([[from,to]] stretches never jump-cut: silent action like a
   crash and its aftermath, otherwise the dead-air cutter removes it), name (short file slug), reason, hook_text (≤8 words, who + what, e.g.
   "Jason rages at his Valorant teammate"), title ("[Full streamer name] [what happened] [where/with whom]",
   e.g. "Stable Ronaldo argues with Best Buy employee over a speaker"; full names: Stable Ronaldo, Jason The Ween,
   Lacy), question (one short comment bait: "Who was wrong here?"), hashtags (3-4: streamer, other people,
   game/event; never fyp/viral/clips/ai), storyline (same label for clips of one story → Pt. 1, Pt. 2), optional
   crop ("blur" when center crop cuts people off — Jason's IRL/facecam streams need blur), spike_time.
   Check cut points against transcript word timings (the transcript can be offset from the video on some VODs:
   check a cut clip's words). When a spike has `viewer_clips`, that's where viewers saw the moment: treat high
   view counts as strong evidence. Score down bits built on ethnic stereotypes or sexual jokes (flagged on TikTok).
   No clickbait ("you won't believe", "wait for it"). If there aren't 3 good moments, look beyond the top 15.
5. **Stage 5: cut** with `python3 stage5_cut.py <id>` (`--plan` to preview, `--force` to redo, `--review` to
   reprint the list). It takes the best 3-5 clips (`clips_per_stream`), ranked by score, in posting order (parts
   of one storyline together, oldest first, "Pt. N" added to the title), starts each 1-3 s before the peak,
   jump-cuts dead air (pauses over `dead_air_seconds` 0.7 s with no words and nothing loud; the lead-in before
   the peak is never cut; lone Whisper "thank you"s are ignored), caps length at 45 s (target 20-40), makes it
   9:16 and saves `output/<id>/no_text/clip_NN_name.mp4` + `.json`/`.txt` (hook, title, caption = title +
   question, hashtags, flags) and `output/<id>/review.txt`. It flags: over 40 s, trimmed to 45 s, no speech or
   action in the first 2 s, hook over 8 words, fewer than 3 hashtags, no full streamer name, clickbait words.
   Look at the frames it saves in `work/<id>/frames/`: if people are cut off, set `"crop": "blur"` on that clip
   and rerun with `--force`. (`stage5_render.py` is the old all-in-one renderer, kept for reference.)
6. **Stage 6: captions + hook** (`python3 stage6_caption.py <id>`). It transcribes each clip in
   `output/<id>/no_text/` with faster-whisper (word timings), burns in word-by-word captions (bold white,
   black outline, 2–3 words at a time, near the bottom (`caption_position` in config.yaml); Whisper gets a hint prompt (streamer name, clip title, `caption_vocab` in config.yaml) so names and "stream" are spelled right, and condition_on_previous_text is off so noisy IRL audio isn't skipped; curse words get one vowel starred like TV, e.g. F*CK, SH*T, slurs get every vowel starred; `censor_curses` in config.yaml) and the **hook at the top from frame 1 for 3 s** (`hook_seconds`), then nothing at the top (user's choice; `title_bar: true` brings back the old whole-clip title bar after the hook). Voice colours (`speakers.py`, `speaker_colors` in config.yaml): main voice white, anyone else green, but only when the voices are easy to tell apart; otherwise the clip stays all white. `--speakers` shows which clips get colours and why. Tell the user which clips got colours.
   Saves to `output/<id>/ready/` with each clip's `.json`/`.txt` copied next to it (raw clips are kept).
   The hook comes from the clip's `.json`; change one with `... <id> clip_01_name --hook "..."`. Old clips
   without a `.json` use `titles.json` as the hook. `--transcripts` prints each clip's words.
   Don't redo clips already delivered unless asked.
7. Send the clips (ready versions) to the user as files, in posting order, with the review list: for each clip
   its length, hook, title, caption and hashtags, plus every flag (over 40 s, weak first 2 s, ...).

## Auto-run when a stream ends (`watch.py`)
Streamers to watch are in config.yaml `watch_streamers` (`twitch:name` / `kick:name`); currently StableRonaldo,
Lacy and JasonTheWeen. An hourly scheduled task wakes this session and runs `python3 watch.py`.
**The user's account is Jason-only now** (`watch_focus: twitch:jasontheween`): only Jason's own streams are
offered. Ron's/Lacy's streams are offered only when Jason wasn't streaming himself at the time AND his name
(`watch_focus_names`) is in that VOD's title or its viewer clips' titles (a `GUEST` line); otherwise watch.py prints
`SKIP` and marks them handled itself. On those guest streams, clip only the moments Jason is in.
The user wants **automatic clipping, no asking** (`watch_ask_first: false`) and **only one stream** (`watch_pick_one`):
- No `PICK` line (only LIVE / NOTHING / SKIP / ERROR / WAIT): say NOTHING to the user (no "hourly check found nothing"
  message, no push). Only if an ERROR repeats for several hours, tell them once.
- `PICK <link> | <why>`: run `python3 watch.py --done` with EVERY `READY` link from that run, then START the full
  workflow above for the picked link right away (don't ask): first a short message (who streamed, how long, guest
  stream or his own, time estimate), progress DINGs, then the v2 clips (see "Two styles") with their summary. Push unless quiet hours.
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
