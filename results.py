"""Compare how your clips did, from output/clips.csv. Fill in at least the views column first.

  python3 results.py
"""
import random
from statistics import median

from common import ROOT, load_config
from stage5_v2 import read_rows

NEED = 10


def num(v):
    v = str(v or "").strip().lower().replace(",", "").rstrip("%")
    mult = {"k": 1e3, "m": 1e6}.get(v[-1:], 1)
    try:
        return float(v.rstrip("km")) * mult
    except ValueError:
        return None


def chance(a, b, runs=4000):
    """How often a gap this big shows up if the two groups were really the same."""
    rng, both, real = random.Random(1), a + b, abs(median(a) - median(b))
    hits = 0
    for _ in range(runs):
        rng.shuffle(both)
        hits += abs(median(both[:len(a)]) - median(both[len(a):])) >= real
    return hits / runs


def compare(rows, title, key):
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    print(f"\n{title}")
    order = sorted(groups.items(), key=lambda g: -median(r["v"] for r in g[1]))
    for name, rs in order:
        extra = "".join(f", {label} {median(vals):g}" for col, label in
                        (("likes", "likes"), ("avg_watch_time", "watch time"), ("pct_watched_full", "% watched full"))
                        if (vals := [n for r in rs if (n := num(r[col])) is not None]))
        print(f"  {name or '(blank)':<18} {len(rs):>3} clips   typical views {median(r['v'] for r in rs):,.0f}{extra}")
    if len(order) < 2:
        return print("  Only one group so far, nothing to compare.")
    (n1, a), (n2, b) = order[0], order[1]
    a, b = [r["v"] for r in a], [r["v"] for r in b]
    if min(len(a), len(b)) < 5:
        print("  -> UNPROVEN: needs at least 5 clips in each of the top two groups.")
    elif median(a) < 1.3 * median(b) or chance(a, b) > 0.05:
        print(f"  -> UNPROVEN: {n1} vs {n2} could easily be luck.")
    else:
        print(f"  -> {n1} looks better than {n2}. Worth leaning into, keep checking.")


def main():
    path = ROOT / load_config()["output_folder"] / "clips.csv"
    rows = [{**r, "v": num(r["views"])} for r in read_rows(path)]
    rows = [r for r in rows if r["v"] is not None]
    if len(rows) < NEED:
        return print(f"{len(rows)} clips have views filled in. Fill in at least {NEED} in {path} first.")

    def length(r):
        s = num(r["length"]) or 0
        return "under 12s" if s < 12 else "12-20s" if s <= 20 else "over 20s"
    print(f"{len(rows)} clips with views. 'Typical' is the middle value, so one big hit doesn't skew it.")
    compare(rows, "TEXT STYLE (A = joke, B = title)", lambda r: r["text_style"])
    compare(rows, "LENGTH", length)
    compare(rows, "MOMENT TYPE", lambda r: r["moment_type"])


if __name__ == "__main__":
    main()
