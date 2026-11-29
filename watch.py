"""Watch streamers and say when a stream has ended and its VOD is ready to clip.

Streamers to watch are listed in config.yaml under watch_streamers, e.g.
  watch_streamers: [twitch:stableronaldo, kick:xqc]

Usage:
  python3 watch.py                 check everyone; prints one line per streamer, then a decision
  python3 watch.py --done <link> [<link> ...]   mark VODs as handled so they aren't picked up again
  python3 watch.py --quiet         prints QUIET during the user's sleep hours (no push notifications
                                   then), otherwise AWAKE. Set by quiet_hours / timezone in config.yaml.

Each line starts with one of:
  READY <vod link>   the stream ended, the VOD is finished, and it hasn't been clipped yet
  LIVE               still streaming (the VOD isn't finished yet)
  NOTHING            nothing new
  ERROR              couldn't check (network, unknown streamer...)
With watch_pick_one: true, only ONE of the finished streams is offered, the one most likely to make
good TikTok clips (scored from the clips viewers made of it in the last day and their views, then
the VOD's view count). The last line is then one of:
  PICK <vod link> | <why>   offer this one (then mark ALL the READY links handled with --done)
  WAIT <why>                another watched streamer is still live; compare once they finish
                            (waits at most watch_wait_hours after the first stream ended)

A stream that ended more than watch_max_age_hours ago is never READY, so an old VOD isn't
picked up by mistake (for example if the list of handled VODs was lost).
"""
import sys
from datetime import datetime, timezone

import requests

from common import ROOT, load_config, load_json, save_json

STATE = ROOT / "work" / "watch_state.json"
TWITCH_GQL = "https://gql.twitch.tv/gql"
TWITCH_CLIENT_ID = "ue6666qo983tsx6so1t0vnawi233wa"   # same public ID stage 1 uses
HEADERS = {"User-Agent": "Mozilla/5.0 (clip-pipeline)"}


def hours_ago(dt):
    return (datetime.now(timezone.utc) - dt).total_seconds() / 3600


def check_twitch(login):
    q = ('query($l:String!){user(login:$l){stream{id createdAt}'
         'videos(first:1,type:ARCHIVE,sort:TIME){edges{node{id createdAt lengthSeconds status viewCount}}}'
         'clips(first:100,criteria:{period:LAST_DAY,sort:VIEWS_DESC}){edges{node{viewCount video{id}}}}}}')
    import time
    for attempt in range(3):
        r = requests.post(TWITCH_GQL, json={"query": q, "variables": {"l": login}}, timeout=20,
                          headers={**HEADERS, "Client-ID": TWITCH_CLIENT_ID})
        r.raise_for_status()
        user = r.json()["data"]["user"]
        # Twitch sometimes leaves out the clips list for a moment; that would score the
        # stream as having zero viewer clips, so ask again.
        if user is None or user.get("clips") is not None:
            break
        time.sleep(3)
    if user is None:
        raise ValueError(f"no Twitch user called {login}")
    edges = (user.get("videos") or {}).get("edges") or []
    if user["stream"]:
        started = datetime.fromisoformat(user["stream"]["createdAt"].replace("Z", "+00:00"))
        return "LIVE", f"live for {hours_ago(started):.1f}h", None
    if not edges:
        return "NOTHING", "no past broadcasts saved", None
    v = edges[0]["node"]
    if v["status"] != "RECORDED":
        return "LIVE", "stream just ended, VOD still finishing", None
    start = datetime.fromisoformat(v["createdAt"].replace("Z", "+00:00"))
    ended = hours_ago(start) - v["lengthSeconds"] / 3600
    # Clips viewers made of this stream: the best early sign of how well it will clip.
    clips = [e["node"]["viewCount"] for e in (user.get("clips") or {}).get("edges") or []
             if (e["node"].get("video") or {}).get("id") == v["id"]]
    stats = {"clips": len(clips), "clip_views": sum(clips), "vod_views": v.get("viewCount") or 0,
             "hours": v["lengthSeconds"] / 3600}
    return "VOD", f"{v['lengthSeconds'] / 3600:.1f}h stream, ended {ended:.1f}h ago", \
        (f"https://www.twitch.tv/videos/{v['id']}", ended, stats)


def check_kick(slug):
    ch = requests.get(f"https://kick.com/api/v2/channels/{slug}", headers=HEADERS, timeout=20)
    ch.raise_for_status()
    if ch.json().get("livestream"):
        return "LIVE", "live now", None
    vids = requests.get(f"https://kick.com/api/v2/channels/{slug}/videos", headers=HEADERS,
                        timeout=20)
    vids.raise_for_status()
    vids = vids.json()
    if not vids:
        return "NOTHING", "no past broadcasts saved", None
    v = vids[0]
    if v.get("is_live"):
        return "LIVE", "stream just ended, VOD still finishing", None
    start = datetime.fromisoformat(v["start_time"]).replace(tzinfo=timezone.utc)
    length = v["duration"] / 1000 / 3600
    ended = hours_ago(start) - length
    stats = {"clips": 0, "clip_views": 0, "vod_views": v.get("views") or 0, "hours": length}
    return "VOD", f"{length:.1f}h stream, ended {ended:.1f}h ago", \
        (f"https://kick.com/{slug}/videos/{v['video']['uuid']}", ended, stats)


def clip_score(st):
    """Rough 'will this clip well' score: viewer clip views count most, then VOD views."""
    import math
    return (3 * math.log10(1 + st["clip_views"]) + math.log10(1 + st["clips"])
            + math.log10(1 + st["vod_views"]))


def is_quiet(cfg):
    """True during the user's sleep hours (quiet_hours: "22:00-08:00" in their timezone)."""
    from zoneinfo import ZoneInfo
    span = cfg.get("quiet_hours")
    if not span:
        return False
    a, b = [datetime.strptime(x.strip(), "%H:%M").time() for x in span.split("-")]
    now = datetime.now(ZoneInfo(cfg.get("timezone", "America/New_York"))).time()
    return (a <= now or now < b) if a > b else (a <= now < b)


def main():
    if "--quiet" in sys.argv:
        print("QUIET" if is_quiet(load_config()) else "AWAKE")
        return
    state = load_json(STATE) if STATE.exists() else {"done": []}
    if "--done" in sys.argv:
        for link in sys.argv[sys.argv.index("--done") + 1:]:
            if link not in state["done"]:
                state["done"].append(link)
            print(f"Marked as handled: {link}")
        STATE.parent.mkdir(exist_ok=True)
        save_json(STATE, state)
        return

    cfg = load_config()
    max_age = cfg.get("watch_max_age_hours", 12)
    ready, live = [], []
    for entry in cfg.get("watch_streamers") or []:
        site, _, name = entry.partition(":")
        try:
            status, note, vod = (check_kick if site == "kick" else check_twitch)(name)
        except Exception as e:   # one broken check shouldn't stop the others
            print(f"ERROR    {entry}: {e}")
            continue
        if status != "VOD":
            print(f"{status:8} {entry}: {note}")
            if status == "LIVE":
                live.append(entry)
        elif vod[0] in state["done"]:
            print(f"NOTHING  {entry}: latest VOD already clipped ({note})")
        elif vod[1] > max_age:
            print(f"NOTHING  {entry}: latest VOD is too old to auto-clip ({note})")
        else:
            st = vod[2]
            print(f"READY    {vod[0]}  {entry}: {note}, {st['clips']} viewer clips with "
                  f"{st['clip_views']:,} views, VOD {st['vod_views']:,} views")
            ready.append((entry, vod))

    if not ready or not cfg.get("watch_pick_one", False):
        return
    first_ended = max(v[1] for _, v in ready)          # hours since the earliest one ended
    wait = cfg.get("watch_wait_hours", 3)
    if live and first_ended < wait:
        print(f"WAIT {', '.join(live)} still live; comparing once they finish "
              f"(at most {wait - first_ended:.1f}h more)")
        return
    entry, vod = max(ready, key=lambda r: clip_score(r[1][2]))
    others = [f"{e} ({v[2]['clip_views']:,} clip views)" for e, v in ready if e != entry]
    why = f"{entry}: {vod[2]['clip_views']:,} viewer clip views, {vod[2]['clips']} clips, " \
          f"VOD {vod[2]['vod_views']:,} views"
    print(f"PICK {vod[0]} | {why}" + (f"; beats {', '.join(others)}" if others else ""))


if __name__ == "__main__":
    main()
