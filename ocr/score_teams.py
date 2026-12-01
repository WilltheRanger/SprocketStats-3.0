"""Score team naming against a hand-made answer key, and tune naming settings against it.

Answer key: ocr/data/answers/<match_key>.csv with columns t,x,y,team
    t      video seconds (the time shown in the labelled video's caption)
    x, y   a dot on the robot, in video pixels (the sheet fills these in)
    team   the robot's team number, or "none" if the dot is not a robot

Make one (needs a saved run from track_teams.py and its video):
    .venv\\Scripts\\python ocr\\score_teams.py --sheet 2026mabil_qm46 20 50 90 120
  writes a still per time with every dot numbered, and appends one row per dot to the CSV
  with the team left blank. Fill the team column in from the stills; leave a row blank
  to skip it.

Score every match that has an answer key, or try settings:
    .venv\\Scripts\\python ocr\\score_teams.py
    .venv\\Scripts\\python ocr\\score_teams.py --sweep MIN_MARGIN=1,1.5,2,3,4

Naming is re-run from the saved tracks and reads (no OCR, no video decoding), so a sweep
is quick. A wrong label is worse than "?": prefer settings with more correct and ~0 wrong.
"""

import argparse
import copy
import csv
import itertools
import json
import math
import sys
from collections import Counter

import cv2

import track_teams as tt
from quick_test import sample_frames

ANSWERS_DIR = tt.DATA_DIR / "answers"


def load_run(match_key):
    d = json.loads((tt.OUT_DIR / f"{match_key}.json").read_text())
    d["key"] = match_key
    return d


def frame_index(d, t):
    """Run frame index for video second t, as sample_frames() steps through the video."""
    cap = cv2.VideoCapture(d["video"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = max(1, round(fps / tt.SPOT_FPS))
    return round(t * fps / step) - d.get("offset", 0)


def name(d):
    """Re-run naming on a saved run: (tracks, labels, noise)."""
    tracks, reads = tt.load_tracks(d), copy.deepcopy(d["reads"])
    w, h = d.get("size") or tt.video_size(d["video"])
    labels, noise, _ = tt.name_tracks(d["key"], d["teams"], tracks, reads, w, h)
    return tracks, labels, noise


def judge(row, tracks, labels, noise, i):
    """One answer row -> "correct" | "wrong" | "unknown" | "false" (a non-robot named) | "ok"."""
    x, y = float(row["x"]), float(row["y"])
    near = [(math.hypot(x - t.points[i][0], y - t.points[i][1]), tid)
            for tid, t in tracks.items() if i in t.points and tid not in noise]
    near = [n for n in near if n[0] <= tt.px(tt.DUP_DIST)]
    got = labels.get(min(near)[1], (None,))[0] if near else None
    truth = row["team"].strip()
    if truth.lower() == "none":
        return ("false" if got else "ok"), got
    if got is None:
        return "unknown", got
    return ("correct" if got == truth else "wrong"), got


def score(runs, answers, verbose=True):
    total = Counter()
    for d in runs:
        tracks, labels, noise = name(d)
        c = Counter()
        for row in answers[d["key"]]:
            verdict, got = judge(row, tracks, labels, noise, frame_index(d, float(row["t"])))
            c[verdict] += 1
            if verbose and verdict in ("wrong", "false"):
                print(f"    {d['key']} t={float(row['t']):.1f}s ({row['x']},{row['y']}): "
                      f"is {row['team']}, labelled {got}")
        if verbose:
            robots = c["correct"] + c["wrong"] + c["unknown"]
            print(f"  {d['key']:<22} {robots:>4} robots: {c['correct']:>4} correct {c['wrong']:>3} wrong "
                  f"{c['unknown']:>3} unknown | {c['false']} non-robots named")
        total += c
    return total


def summary(c):
    robots = max(1, c["correct"] + c["wrong"] + c["unknown"])
    return (f"{c['correct'] / robots:6.1%} correct {c['wrong'] / robots:6.1%} wrong "
            f"{c['unknown'] / robots:6.1%} unknown  {c['false']:>3} non-robots named")


def read_answers(key):
    with open(ANSWERS_DIR / f"{key}.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("team", "").strip()]


def sheet(key, times):
    """Stills with every dot numbered, plus blank answer rows for them."""
    d = load_run(key)
    tracks = tt.load_tracks(d)
    w, h = d.get("size") or tt.video_size(d["video"])
    tt.set_resolution(h)
    ANSWERS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANSWERS_DIR / f"{key}.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["t", "x", "y", "team"])
        for t in times:
            i = frame_index(d, t)
            frame = next(itertools.islice(sample_frames(d["video"], tt.SPOT_FPS), i + d.get("offset", 0), None))[1]
            dots = sorted((tr.points[i][0], tr.points[i][1]) for tr in tracks.values() if i in tr.points)
            for n, (x, y) in enumerate(dots, 1):
                cv2.circle(frame, (int(x), int(y)), 8, (0, 255, 255), -1)
                cv2.putText(frame, str(n), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, str(n), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 255), 2, cv2.LINE_AA)
                out.writerow([t, round(x), round(y), ""])
            still = ANSWERS_DIR / f"{key}_t{t:05.1f}.jpg"
            cv2.imwrite(str(still), frame)
            print(f"{still}: {len(dots)} dots, numbered in the order of the new CSV rows")
    print(f"Fill in the team column of {path} (a team number, or none if a dot is not a robot).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("matches", nargs="*", help="default: every match with an answer key")
    ap.add_argument("--sheet", nargs="+", metavar=("MATCH", "T"),
                    help="make answer-key stills and rows for MATCH at video seconds T ...")
    ap.add_argument("--sweep", metavar="NAME=V1,V2,...",
                    help="re-score with a track_teams setting at each value, e.g. MIN_MARGIN=1,2,3")
    args = ap.parse_args()

    if args.sheet:
        key, *times = args.sheet
        if not times:
            sys.exit("--sheet needs a match key and at least one time in seconds")
        return sheet(key, [float(t) for t in times])

    keys = args.matches or sorted(p.stem for p in ANSWERS_DIR.glob("*.csv"))
    if not keys:
        sys.exit(f"No answer keys in {ANSWERS_DIR}. Make one with --sheet (see --help).")
    runs = [load_run(k) for k in keys]
    answers = {k: read_answers(k) for k in keys}

    if not args.sweep:
        print("  " + summary(score(runs, answers)) + "  (all matches)")
        return
    setting, _, values = args.sweep.partition("=")
    if not hasattr(tt, setting) or not isinstance(getattr(tt, setting), (int, float)):
        sys.exit(f"{setting} is not a numeric setting in track_teams.py")
    original = getattr(tt, setting)
    for v in values.split(","):
        setattr(tt, setting, type(original)(float(v)))
        mark = "  (current)" if float(v) == original else ""
        print(f"  {setting}={v:<6} {summary(score(runs, answers, verbose=False))}{mark}")
    setattr(tt, setting, original)


if __name__ == "__main__":
    main()
