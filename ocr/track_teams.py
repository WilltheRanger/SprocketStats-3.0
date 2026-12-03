"""Label every robot with its team number in every frame (top view of the broadcast).

Three pieces work together:
  1. Robot spotter (spotter.py, the repo's HRNet): one dot per robot + alliance colour, 10 fps.
  2. Tracker (below): links dots frame to frame, so each robot becomes one track. A track
     never jumps: after missed frames it may only pick its robot back up near where it was
     lost, and a run of confident bumper reads for another team splits it.
  3. Bumper reading (scoring.py), 5 fps per robot until it is read confidently, then 2 fps: crop around each dot, find the bumper text (retrying
     on rotated copies when nothing is found), score the six team numbers. Evidence is summed
     along each track (and along pieces of one robot's broken track), and a track takes the team it best matches under two constraints: one
     robot per team at any moment, and the alliance colour the spotter saw. A long-lived track
     with no readable bumper can still be named by elimination: the only team on its alliance
     already seen elsewhere at the same time.

Run from the repo root:
    .venv\\Scripts\\python ocr\\track_teams.py [match_key ...]
    .venv\\Scripts\\python ocr\\track_teams.py --spotter fused [match_key ...]   # hrnet (default), yolo, fused
    .venv\\Scripts\\python ocr\\track_teams.py --relabel <match_key>   # redo naming + video from saved JSON
Writes ocr/data/track_teams/<match_key>.mp4 (labelled top view), <match_key>.json
(evidence), a few stills, and crops/ (bumper text crops + labels for fine-tuning the
reader), then prints a summary.
"""

import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from layouts import layout_for
from quick_test import (DATA_DIR, MATCHES_JSON, download, match_teams,
                        pick_matches, sample_frames, tba_session)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

# The OCR and spotter models are imported where they are used, so --relabel (naming and
# video only, from saved results) runs without loading torch or PaddleOCR.

OUT_DIR = DATA_DIR / "track_teams"
CROPS_DIR = OUT_DIR / "crops"  # <match_key>/<crop>.png + <match_key>.txt labels per match

SPOT_FPS = 10.0           # spotter + tracker rate
OCR_EVERY = 5             # read a robot's bumper on every 5th spotted frame -> 2 fps...
OCR_EVERY_UNSURE = 2      # ...or every 2nd (5 fps) until its track has SURE_READS confident
SURE_READS = 3            # reads of one team. A flat 2 fps gave a robot whose number was
                          # hidden early few chances later: a bumper often faces the camera
                          # for well under a second while the robot turns.
# Where the field and the overlays are on screen differs per event: see layouts.py.

# Every distance in px below is for 1080p video. set_resolution() scales them to the video
# being processed (720p broadcasts are common), so a 720p robot gets a proportionally sized
# crop, enlarged more to keep its bumper digits the same size for the OCR models.
REF_HEIGHT = 1080
_scale = 1.0


def set_resolution(frame_h: int) -> None:
    global _scale
    _scale = frame_h / REF_HEIGHT


def px(v: float) -> float:
    """A 1080p pixel distance at the current video's resolution."""
    return v * _scale


def crop_enlarge() -> float:
    """How much robot crops are enlarged: CROP_SCALE at 1080p, more for smaller video."""
    return CROP_SCALE / _scale


# Bumper reading
CROP_HALF = 110           # px around a robot dot; overhead robots are ~100 px across
CROP_SCALE = 3            # enlarge so 8-12 px bumper digits become 24-36 px
# Crops with no accepted read are re-detected rotated by these. 90 degrees catches sideways
# side-bumper text; +-30 was dropped after it found 3 of 618 reads on qm46 for ~2/3 of run time.
RETRY_ANGLES = (90,)
ATTACH_DIST = 85          # a text box belongs to the nearest robot dot within this many px
MIN_LOGP_PER_CHAR = -1.0  # weaker reads match no team (measured: real >= -0.91, junk <= -1.53)
CONFIDENT_PER_CHAR = -0.2  # reads at least this sure may split a track

# Fine-tuning data: every accepted read's text crop is saved during a run. Once tracks are
# named, crops whose read agrees with a track named decisively by reads are listed with that
# team as their label, in PaddleOCR's recognition format -- free training data that includes
# the blurry crops the reader only half managed, labelled by the rest of the track's reads.
SAVE_CROPS = True
TRUST_MARGIN = 4.0        # the track's read margin needed to trust its label (2 x MIN_MARGIN)

# Naming tracks
READ_FLOOR = -8.0         # cap how far a single read can count against a team
MIN_MARGIN = 2.0          # log-evidence lead a track's team needs over the runner-up (~7x)
ALLIANCE_SHARE = 0.7      # trust the spotter's colour for a track if >= 70% of its dots agree
DUP_DIST = 90             # two dots closer than this (px) may be the same robot
MIN_APART = 5             # tracks are different robots only if seen this many frames far apart
ELIM_MIN_SECONDS = 3.0    # elimination only names tracks seen for at least this long...
ELIM_MIN_DENSITY = 0.6    # ...in at least this share of the frames they span...
ELIM_MAX_DUP_SHARE = 0.5  # ...that don't sit on another track's robot for most of their life
BRIDGE_GAP_S = 4.0        # a piece is bridged if the same team ends/starts within this many s
MAX_SPEED_PX = 600        # px/s; faster implied motion between pieces is not the same robot
STITCH_GAP = 10           # frames: a piece starting this soon after a named piece ended...
STITCH_DIST = 100         # ...this close to where it ended, with no rival nearby, continues it
AMBIG_MIN_MISS = 3        # a track resuming after this many missed frames...
AMBIG_DIST = 150          # ...near another same-alliance robot (px)...
AMBIG_LOOKBACK = 10       # ...seen during the gap or this many frames before it, is cut there
MERGE_MAX_S = 5.0         # a robot vanishing into a track's dot and one emerging from it within
                          # this many s makes the track's identity after that a coin flip: cut

# Tracking
MIN_TRACK_LEN = 5         # shorter tracks are spotter noise
GATE_PX = 70              # max move between consecutive frames (px)
REACQUIRE_DIST = 100      # after missed frames, a dot farther than this from where the track
                          # was lost is a new track, never a jump
OLD_GATE_PER_MISS = 35    # the old gate's growth per missed frame; only used to spot would-be jumps
OTHER_ALLIANCE_PENALTY = 30  # px added to the matching cost when colours disagree
MAX_MISSES = 20           # frames a track can go unseen and still be picked back up (2 s)
MOTION = 1.0              # 1: expect a track where its recent motion carries it; 0: where it
                          # was last seen (the old tracker). Gates are measured from there.
STOP_GUESS = 1            # 1: also accept a robot where it was last seen (it may have stopped)
BEHIND_DIST = 100         # a track lost this close to another dot may be behind that robot
VEL_FRAMES = 5            # frames of recent motion averaged into a track's velocity (0.5 s)
MAX_COAST_PX = 150        # a hidden robot is expected at most this far from where it was lost

# Power: a run keeps the GPU busy for minutes and drains a laptop battery fast (one run
# ended in a Windows critical-battery shutdown). Unplugged below this, don't start or go on.
MIN_BATTERY_PCT = 25
BATTERY_CHECK_EVERY = 50  # frames

# Drawing
ALLIANCE_BGR = {"red": (40, 40, 220), "blue": (220, 120, 30)}
LABEL_RISE = 70           # px between a robot's dot and its label, so the label clears the bumper


# ── Overlay handling ─────────────────────────────────────────────────────────

def mask_overlays(frame, layout):
    """Grey out the layout's overlays (score bar etc.): they print team numbers and digits."""
    out = frame.copy()
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in layout.overlay_px(w, h):
        out[y0:y1, x0:x1] = 127
    return out


# ── Tracking ─────────────────────────────────────────────────────────────────

@dataclass
class Track:
    id: int
    first: int
    last: int = -1
    x: float = 0.0
    y: float = 0.0
    closed: bool = False
    behind: bool = False  # vanished next to another robot's dot: maybe hidden behind it
    votes: Counter = field(default_factory=Counter)
    points: dict = field(default_factory=dict)  # frame index -> (x, y, alliance the spotter saw)

    def add(self, i, x, y, side):
        self.x, self.y, self.last, self.behind = x, y, i, False
        self.votes[side] += 1
        self.points[i] = (x, y, side)

    def alliance(self) -> tuple[str, float]:
        side, n = self.votes.most_common(1)[0]
        return side, n / sum(self.votes.values())

    def seconds(self) -> float:
        return (self.last - self.first + 1) / SPOT_FPS

    def velocity(self) -> tuple[float, float]:
        """px per frame over the last VEL_FRAMES frames; (0, 0) without two recent dots."""
        ref = None
        for i in reversed(self.points):
            if i < self.last - VEL_FRAMES:
                break
            if i < self.last:
                ref = i
        if ref is None:
            return 0.0, 0.0
        x0, y0, _ = self.points[ref]
        return (self.x - x0) / (self.last - ref), (self.y - y0) / (self.last - ref)

    def predict(self, i, still=False) -> tuple[float, float]:
        """Where the robot should be at frame i: carried on by its recent motion, by at
        most MAX_COAST_PX, since a hidden robot can stop or turn. still: where it was last
        seen (see Tracker.update)."""
        if still:
            return self.x, self.y
        vx, vy = self.velocity()
        dx, dy = vx * (i - self.last) * MOTION, vy * (i - self.last) * MOTION
        travel = math.hypot(dx, dy)
        if travel > px(MAX_COAST_PX):
            dx, dy = dx * px(MAX_COAST_PX) / travel, dy * px(MAX_COAST_PX) / travel
        return self.x + dx, self.y + dy


class Tracker:
    """Associates spotter dots across frames into tracks, without jumps.

    Each track has two guesses for where its robot is now: carried on by its recent motion
    (predict), or stopped where it was last seen; a dot is judged by the nearer. Two robots
    crossing each keep heading the way they were going, so neither takes the other's dot;
    two that collide and stop are each found where they stopped; a robot hidden for a
    moment is picked up where it comes out. Pairs are made closest first (greedy): an
    all-at-once optimal (Hungarian) pairing was tried and swapped more, as it forces a
    track onto some dot rather than let it miss a frame.

    Measured on simulated crossings, overtakes, collisions and hidden robots, after
    split_ambiguous (what naming sees), vs. the old "where it was last seen" alone:
    swaps -50%, breaks -24%, hidden-robot breaks 215 -> 3; collisions with a bounce-back
    6 -> 17 swaps (the one case that got worse).
    """

    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self._next = 0
        self.jump_splits = 0

    def new_track(self, i) -> Track:
        t = Track(self._next, i)
        self._next += 1
        self.tracks[t.id] = t
        return t

    def update(self, i, dots):
        active = [t for t in self.tracks.values() if not t.closed and i - t.last <= MAX_MISSES]
        pairs = []
        for t in active:
            # Seen last frame: normal motion gate. After missed frames: the robot has to
            # reappear near where it was expected.
            gate = px(GATE_PX) if i - t.last == 1 else px(REACQUIRE_DIST)
            side = t.alliance()[0]
            # A robot that went behind another (its dot vanished next to the other's) may be
            # crossing it or bouncing off it, and positions can't tell which: it is expected
            # where it went in, and split_ambiguous cuts the track if that guess matters.
            ex, ey = t.predict(i, still=t.behind)
            for k, (x, y, cls, _) in enumerate(dots):
                # Two guesses -- kept moving, or stopped -- and the dot is judged by the
                # nearer. Robots stop dead when they collide: with only the moving guess, two
                # that stop 40 px apart are each expected past the other, and swap.
                d = math.hypot(x - ex, y - ey)
                if STOP_GUESS:
                    d = min(d, math.hypot(x - t.x, y - t.y))
                if d <= gate:
                    pairs.append((d + (px(OTHER_ALLIANCE_PENALTY) if cls != side else 0), t.id, k))
        used_t, used_d, out = set(), set(), []
        for _, tid, k in sorted(pairs):
            if tid in used_t or k in used_d:
                continue
            used_t.add(tid)
            used_d.add(k)
            x, y, cls, _ = dots[k]
            self.tracks[tid].add(i, x, y, cls)
            out.append((tid, dots[k]))

        for t in active:
            if t.id not in used_t and i - t.last == 1:  # just lost: alone, or behind a robot?
                t.behind = any(math.hypot(x - t.x, y - t.y) <= px(BEHIND_DIST) for x, y, _, _ in dots)

        for k, (x, y, cls, _) in enumerate(dots):
            if k in used_d:
                continue
            # A coasting track that the old, ever-growing gate would have let jump onto this
            # dot is ended instead, so its identity can't carry over to another robot.
            jumpers = [(math.hypot(x - t.x, y - t.y), t.id) for t in active
                       if t.id not in used_t and not t.closed and i - t.last > 1
                       and px(REACQUIRE_DIST) < math.hypot(x - t.x, y - t.y)
                       <= px(GATE_PX) + px(OLD_GATE_PER_MISS) * (i - t.last - 1)]
            if jumpers:
                self.tracks[min(jumpers)[1]].closed = True
                self.jump_splits += 1
            t = self.new_track(i)
            t.add(i, x, y, cls)
            out.append((t.id, dots[k]))
        return out

    def cut(self, track: Track, frame: int) -> Track:
        """Move `track`'s points from `frame` on into a new track and return it."""
        tail = self.new_track(frame)
        for i in sorted(k for k in track.points if k >= frame):
            x, y, side = track.points.pop(i)
            tail.add(i, x, y, side)
        track.last = max(track.points)
        track.votes = Counter(p[2] for p in track.points.values())
        tail.closed = track.closed
        track.closed = True
        return tail


def per_bin(reads):
    """Each track's best read (highest per_char) per OCR_EVERY-frame bin.

    Robots not yet read confidently are read at 5 fps, but reads 0.2 s apart share their
    blur and angle: a misread held for 0.4 s would count as three independent reads. One
    read per 0.5 s bin keeps the evidence scale of the original 2 fps runs.
    """
    best = {}
    for r in reads:
        key = (r["track"], r["frame"] // OCR_EVERY)
        if key not in best or r["per_char"] > best[key]["per_char"]:
            best[key] = r
    return list(best.values())


def split_by_reads(tracker: Tracker, reads) -> int:
    """Split tracks where confident reads switch team.

    Confident reads of each track are grouped into runs of the same team, in time order.
    Only runs spanning 2+ read bins (>= 0.5 s apart) count, so one stray read -- or one
    misread seen in back-to-back 5 fps frames -- never splits a track. Wherever a counting
    run names a different team than the previous counting run, the track is cut at the
    run's first read, and each piece keeps only its own reads.
    """
    by_track = defaultdict(list)
    for r in reads:
        by_track[r["track"]].append(r)
    n_cuts = 0
    for tid, rs in by_track.items():
        confident = sorted((r for r in rs if r["per_char"] > CONFIDENT_PER_CHAR),
                           key=lambda r: r["frame"])
        runs = []
        for r in confident:
            if runs and runs[-1][0] == r["team"]:
                runs[-1][1].append(r)
            else:
                runs.append((r["team"], [r]))
        solid = [run for run in runs if len({r["frame"] // OCR_EVERY for r in run[1]}) >= 2]
        cuts = [run[1][0]["frame"] for prev, run in zip(solid, solid[1:]) if run[0] != prev[0]]

        piece = tracker.tracks[tid]
        for frame in cuts:
            tail = tracker.cut(piece, frame)
            for r in rs:
                if r["frame"] >= frame:
                    r["track"] = tail.id
            piece = tail
            n_cuts += 1
    return n_cuts


def cut_track(track: Track, frame: int, new_id: int) -> Track:
    """Move `track`'s points from `frame` on into a new track with id `new_id`."""
    tail = Track(new_id, frame)
    for i in sorted(k for k in track.points if k >= frame):
        x, y, side = track.points.pop(i)
        tail.add(i, x, y, side)
    track.last = max(track.points)
    track.votes = Counter(p[2] for p in track.points.values())
    return tail


def split_ambiguous(tracks, reads, next_id=None) -> int:
    """Cut tracks where they could have swapped onto another robot of their alliance.

    1) Resume: while two same-alliance robots are both hidden (typically under the score
       bar), a track that lost its robot can resume on the other one without any jump.
    2) Merge-split: one robot drives behind another, the spotter sees one dot for both,
       then two again. The track keeps whichever dot is nearer -- a coin flip, never a
       miss (side views, 2026mimar_qm50 at 42 s: 9183's track slid onto 7597).
    Either way its later reads would name the whole track after the wrong robot. Cutting
    makes each piece answer for itself; pieces nobody can name stay unknown.
    """
    others = {tid: t for tid, t in tracks.items()}
    per_frame = frames_index(others)
    side_of = {tid: t.alliance()[0] for tid, t in tracks.items()}
    # Where each track starts and ends, taken before any cut moves points to a new piece.
    starts, ends = defaultdict(list), defaultdict(list)
    for o, ot in others.items():
        starts[ot.first].append((o, ot.points[ot.first]))
        ends[ot.last].append((o, ot.points[ot.last]))
    merge_frames = int(MERGE_MAX_S * SPOT_FPS)
    next_id = next_id if next_id is not None else max(tracks) + 1
    n_cuts = 0

    def near(t, frame, dot):
        """Is `dot` within DUP_DIST of t's dot at `frame`?"""
        x, y, _ = t.points[frame]
        return math.hypot(x - dot[0], y - dot[1]) <= px(DUP_DIST)

    for tid in list(tracks):
        t = tracks[tid]
        frames = sorted(t.points)
        cuts = []
        for a, b in zip(frames, frames[1:]):
            if b - a - 1 < AMBIG_MIN_MISS:
                continue
            xb, yb, _ = t.points[b]
            if any(o != tid and side_of[o] == side_of[tid] and math.hypot(xb - ox, yb - oy) <= px(AMBIG_DIST)
                   for i in range(a - AMBIG_LOOKBACK, b + 1) for o, ox, oy in per_frame.get(i, [])):
                cuts.append(b)
        # Merges: a same-alliance robot's track ends right on this track's dot. The dot is
        # then both robots at once, so it belongs to neither until they separate -- cut at
        # the merge, and again where one emerges. If this track itself ends and a robot
        # restarts at its last dot, the separation is confirmed the same way.
        for e in frames[:-1]:
            if not any(o != tid and side_of[o] == side_of[tid] and near(t, e, dot)
                       for o, dot in ends.get(e, [])):
                continue
            window = [f for f in frames if e < f <= e + merge_frames]
            split = next((s for s in window
                          if any(o != tid and side_of[o] == side_of[tid] and near(t, s, dot)
                                 for o, dot in starts.get(s, []))), None)
            if split is not None:
                cuts += [window[0], split]
            elif t.last <= e + merge_frames and any(
                    o != tid and side_of[o] == side_of[tid] and near(t, t.last, dot)
                    for s in range(t.last - STITCH_GAP, t.last + STITCH_GAP + 1)
                    for o, dot in starts.get(s, [])):
                cuts.append(window[0])
        cuts = sorted(set(cuts))
        piece = t
        for frame in cuts:
            tail = cut_track(piece, frame, next_id)
            tracks[next_id] = tail
            for r in reads:
                if r["track"] == piece.id and r["frame"] >= frame:
                    r["track"] = next_id
            next_id += 1
            n_cuts += 1
            piece = tail
    return n_cuts


def frames_index(tracks):
    """frame index -> [(track id, x, y)]"""
    per_frame = defaultdict(list)
    for t in tracks.values():
        for i, (x, y, _) in t.points.items():
            per_frame[i].append((t.id, x, y))
    return per_frame


# ── Bumper reading ───────────────────────────────────────────────────────────

def _rotate(img, angle):
    """Rotate about the centre without cutting off corners. Returns (image, 2x3 matrix)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(127, 127, 127)), m


def _find_texts(scorer, jobs, dots, angle):
    """Text boxes in these robot crops (rotated by `angle`), kept only on their own robot."""
    from scoring import warp_quad

    imgs, inverses = [], []
    for _, crop, _ in jobs:
        if angle:
            img, m = _rotate(crop, angle)
            imgs.append(img)
            inverses.append(cv2.invertAffineTransform(m))
        else:
            imgs.append(crop)
            inverses.append(None)
    found = []  # (track id, straightened text image, quad in frame px)
    for (tid, _, (x0, y0)), img, inv, quads in zip(jobs, imgs, inverses, scorer.detect(imgs)):
        for q in quads:
            qc = q if inv is None else cv2.transform(q[None].astype(np.float32), inv)[0]
            qf = qc / crop_enlarge() + (x0, y0)
            cx, cy = qf.mean(axis=0)
            dist, nearest = min((math.hypot(cx - dx, cy - dy), dtid) for dtid, dx, dy in dots)
            if nearest != tid or dist > px(ATTACH_DIST):
                continue  # text on a neighbouring robot (or the field), not this one
            text_img = warp_quad(img, q)
            if text_img is not None:
                found.append((tid, text_img, qf))
    return found


def _keep_best(scorer, found, teams, angle, best):
    for (tid, _, qf), (text, _, logp, upright) in zip(found, scorer.score([f[1] for f in found], teams)):
        j = int(np.argmax(logp))
        per_char = float(logp[j]) / len(teams[j])
        if per_char < MIN_LOGP_PER_CHAR:
            continue
        if tid not in best or per_char > best[tid]["per_char"]:
            best[tid] = dict(track=tid, team=teams[j], text=text, per_char=per_char, angle=angle,
                             logp=[float(v) for v in logp], quad=qf.round(1).tolist(), _img=upright)


def read_bumpers(scorer, frame, tracked, teams, layout, only=None):
    """Best accepted bumper read per tracked robot in this frame.

    `only`: track ids to read (default all). Every tracked dot still counts when deciding
    which robot a text box belongs to, so a skipped neighbour's number is never pinned on
    the robot being read.
    """
    h, w = frame.shape[:2]
    _, top_h = layout.view_px(h)  # crops stay inside the view (e.g. not into close-up cameras)
    masked = mask_overlays(frame, layout)
    dots = [(tid, d[0], d[1]) for tid, d in tracked]

    jobs = []  # (track id, enlarged crop, crop origin)
    for tid, (x, y, _, _) in tracked:
        if only is not None and tid not in only:
            continue
        x0, y0 = int(max(0, x - px(CROP_HALF))), int(max(0, y - px(CROP_HALF)))
        x1, y1 = int(min(w, x + px(CROP_HALF))), int(min(top_h, y + px(CROP_HALF)))
        if x1 - x0 < px(40) or y1 - y0 < px(40):
            continue
        crop = cv2.resize(masked[y0:y1, x0:x1], None, fx=crop_enlarge(), fy=crop_enlarge(),
                          interpolation=cv2.INTER_CUBIC)
        jobs.append((tid, crop, (x0, y0)))

    best = {}
    _keep_best(scorer, _find_texts(scorer, jobs, dots, 0), teams, 0, best)
    for angle in RETRY_ANGLES:  # diagonal / sideways bumpers the detector missed upright
        retry = [j for j in jobs if j[0] not in best]
        if not retry:
            break
        _keep_best(scorer, _find_texts(scorer, retry, dots, angle), teams, angle, best)
    return list(best.values())


# ── Naming tracks ────────────────────────────────────────────────────────────

def solid_enough_to_eliminate(t: Track) -> bool:
    """Has this track been seen enough to be named by elimination, with no bumper read?

    Elimination trusts that the track is a robot at all. Measured on 8 runs:
      every elimination checked correct ............ >= 30 dots, density >= 0.63
      2026milak_qm73 T121, a camera operator ........ 14 dots in a 30-frame span (0.47)
    where density = dots / (t.last - t.first + 1). The old rule, t.seconds() >= 3.0,
    measured the span only, so T121's flickering dot passed at exactly 3.0 s.
    """
    span = t.last - t.first + 1
    return (len(t.points) >= ELIM_MIN_SECONDS * SPOT_FPS
            and len(t.points) / span >= ELIM_MIN_DENSITY)


def dup_share(tracks) -> dict[int, float]:
    """Fraction of each track's frames spent within DUP_DIST of another track's dot."""
    per_frame = frames_index(tracks)
    share = {}
    for t in tracks.values():
        close = sum(1 for i, (x, y, _) in t.points.items()
                    if any(o != t.id and math.hypot(x - ox, y - oy) < px(DUP_DIST)
                           for o, ox, oy in per_frame[i]))
        share[t.id] = close / len(t.points)
    return share


def assign_teams(tracks, reads, teams, alliance_of):
    """track id -> (team, "read" | "elim" | "bridge" | "stitch", margin) for every nameable track.

    Naming steps (1-4 below) feed each other -- a stitch can leave one team free for an
    unread track, which elimination can then name -- so they repeat until nothing changes.
    """
    evidence = defaultdict(lambda: np.zeros(len(teams)))
    for r in per_bin(reads):
        if r["track"] not in tracks:
            continue  # e.g. a track dropped as off-field when an old run is relabelled
        lp = np.asarray(r["logp"])
        posterior = lp - np.logaddexp.reduce(lp)  # log P(team | this read), uniform prior
        evidence[r["track"]] += np.maximum(posterior, READ_FLOOR)

    allowed = {}
    for t in tracks.values():
        side, share = t.alliance()
        allowed[t.id] = [j for j, team in enumerate(teams)
                         if share < ALLIANCE_SHARE or alliance_of[team] == side]

    labels = {}
    apart_cache = {}

    def apart(a, b):
        """Frames where both tracks have a dot and the dots are far apart."""
        key = (min(a, b), max(a, b))
        if key not in apart_cache:
            pa, pb = tracks[a].points, tracks[b].points
            apart_cache[key] = sum(1 for i in pa.keys() & pb.keys()
                                   if math.hypot(pa[i][0] - pb[i][0], pa[i][1] - pb[i][1]) > px(DUP_DIST))
        return apart_cache[key]

    def taken(tid, team):
        """Is `team` provably a different robot while this track exists?

        Only frames where both tracks are seen far apart count. A broken track often
        overlaps its own continuation for a few frames, and that must not block the label.
        """
        return any(lab[0] == team and o != tid and apart(tid, o) >= MIN_APART
                   for o, lab in labels.items())

    per_frame = frames_index(tracks)
    side_of = {tid: tr.alliance()[0] for tid, tr in tracks.items()}
    dup = dup_share(tracks)

    def lonely(tid, other, i, x, y):
        """No rival of tid's alliance near (x, y) around frame i.

        A robot still seen on its own track at frame i, clearly apart from (x, y), is no
        rival: it is visibly a different robot. The risky case is a nearby robot that is
        hidden at that moment, which could be the one that just reappeared.
        """
        for f in range(i - STITCH_GAP, i + STITCH_GAP + 1):
            for o, ox, oy in per_frame.get(f, []):
                if o in (tid, other) or side_of[o] != side_of[tid]:
                    continue
                if math.hypot(x - ox, y - oy) > px(AMBIG_DIST):
                    continue
                now = tracks[o].points.get(i)
                if now is not None and math.hypot(x - now[0], y - now[1]) > px(DUP_DIST):
                    continue  # visibly a different robot at the hand-over
                return False
        return True

    # 0) Chains: one robot's track broken into pieces, linked by the same rule stitching
    #    uses (restarts within STITCH_GAP frames and STITCH_DIST px of where it ended, with
    #    no hidden rival near), and only where that link is the only one either way. Reads
    #    are pooled along a chain, so a robot whose number shows now and then is named from
    #    all of its reads. Before this, each piece needed MIN_MARGIN on its own, and a robot
    #    that wasn't read decisively early never got a named piece for stitching to extend.
    def link_ok(p, t):
        if side_of[p.id] != side_of[t.id] or not 0 <= t.first - p.last <= STITCH_GAP:
            return False
        (ax, ay, _), (bx, by, _) = p.points[p.last], t.points[t.first]
        if math.hypot(ax - bx, ay - by) > px(STITCH_DIST) or not lonely(t.id, p.id, t.first, bx, by):
            return False
        # Never pool pieces whose own reads already disagree about the team.
        if p.id in evidence and t.id in evidence:
            return int(np.argmax(evidence[p.id])) == int(np.argmax(evidence[t.id]))
        return True

    chainable = [t for t in tracks.values()
                 if t.alliance()[1] >= ALLIANCE_SHARE and dup[t.id] <= ELIM_MAX_DUP_SHARE]
    by_first = defaultdict(list)
    for t in chainable:
        by_first[t.first].append(t)
    succ, pred = defaultdict(list), defaultdict(list)
    for p in chainable:
        for f in range(p.last, p.last + STITCH_GAP + 1):
            for t in by_first.get(f, []):
                if t.id != p.id and link_ok(p, t):
                    succ[p.id].append(t.id)
                    pred[t.id].append(p.id)
    root = {tid: tid for tid in tracks}

    def find(tid):
        while root[tid] != tid:
            root[tid] = root[root[tid]]
            tid = root[tid]
        return tid

    for p, ts in succ.items():
        if len(ts) == 1 and len(pred[ts[0]]) == 1:
            root[find(ts[0])] = find(p)
    pooled = defaultdict(lambda: np.zeros(len(teams)))
    for tid in list(evidence):
        pooled[find(tid)] += evidence[tid]
    ev = {tid: pooled[find(tid)] for tid in tracks}
    read_chains = {find(tid) for tid in evidence}

    def name_by_reads():
        """1) Named by bumper reads (pooled along chains), most decisive track first."""
        pending = {tid for tid in tracks if tid not in labels and find(tid) in read_chains}
        while pending:
            best = None
            for tid in pending:
                free = sorted((j for j in allowed[tid] if not taken(tid, teams[j])),
                              key=lambda j: -ev[tid][j])
                if not free:
                    continue
                if len(free) == 1:
                    # The only team left. That alone is elimination's call (step 2, with its
                    # checks that the track is a robot at all); a read label also needs the
                    # reads to favour this team decisively over every other on the alliance.
                    # (This used to be an infinite margin, so a dot with one vague read could
                    # win the team ahead of the real, clearly read robot.)
                    rivals = [ev[tid][j] for j in allowed[tid] if j != free[0]]
                    margin = ev[tid][free[0]] - max(rivals, default=-math.inf)
                else:
                    margin = ev[tid][free[0]] - ev[tid][free[1]]
                key = (margin, len(tracks[tid].points), -tid)  # deterministic tie-break
                if best is None or key > best[3]:
                    best = (tid, free[0], margin, key)
            if best is None or best[2] < MIN_MARGIN:
                break
            tid, j, margin, _ = best
            # A piece with no reads of its own is named through its chain: inferred, not read.
            labels[tid] = (teams[j], "read" if tid in evidence else "stitch", min(float(margin), 999.0))
            pending.discard(tid)

    def plausible(t, team):
        """Could team's robot have driven from its previous piece to t, and from t to its next?"""
        gap = int(BRIDGE_GAP_S * SPOT_FPS)
        named = [tracks[o] for o, lab in labels.items() if lab[0] == team]
        before = [o for o in named if 0 <= t.first - o.last <= gap]
        after = [o for o in named if 0 <= o.first - t.last <= gap]
        if before:
            b = max(before, key=lambda o: o.last)
            if _speed(b.points[b.last], b.last, t.points[t.first], t.first) > px(MAX_SPEED_PX):
                return False
        if after:
            a = min(after, key=lambda o: o.first)
            if _speed(t.points[t.last], t.last, a.points[a.first], a.first) > px(MAX_SPEED_PX):
                return False
        return True

    def name_by_elimination():
        """2) The only team on the track's alliance not already elsewhere. Only for tracks
        that last a while, aren't a second dot on another robot, and that team's robot could
        have driven to and from."""
        changed = True
        while changed:
            changed = False
            for t in sorted(tracks.values(), key=lambda t: -len(t.points)):
                side, share = t.alliance()
                if (t.id in labels or share < ALLIANCE_SHARE or not solid_enough_to_eliminate(t)
                        or dup[t.id] > ELIM_MAX_DUP_SHARE):
                    continue
                free = [team for team in teams if alliance_of[team] == side and not taken(t.id, team)]
                if len(free) == 1 and plausible(t, free[0]):
                    labels[t.id] = (free[0], "elim", 0.0)
                    changed = True

    def name_by_bridge():
        """3) A short unnamed piece (typically a robot half hidden under the score bar)
        between a piece of team X that ended just before it and one that starts just after
        it. Like elimination, every other robot of the alliance must be seen elsewhere
        meanwhile: "X fits both sides" says nothing when another robot is hidden too and
        could be this one (2026mimar_qm50 38 s: all three blue robots were out of sight,
        5926 and 818 both "fit", and the piece was 6120)."""
        gap = int(BRIDGE_GAP_S * SPOT_FPS)
        changed = True
        while changed:
            changed = False
            for t in tracks.values():
                side, share = t.alliance()
                if t.id in labels or share < ALLIANCE_SHARE or dup[t.id] > ELIM_MAX_DUP_SHARE:
                    continue
                free = [team for team in teams if alliance_of[team] == side and not taken(t.id, team)]
                if len(free) != 1:
                    continue
                fits = []  # (implied speed px/s, team)
                for team in free:
                    named = [tracks[o] for o, lab in labels.items() if lab[0] == team]
                    before = [o for o in named if 0 <= t.first - o.last <= gap]
                    after = [o for o in named if 0 <= o.first - t.last <= gap]
                    if before and after:
                        b = max(before, key=lambda o: o.last)
                        a = min(after, key=lambda o: o.first)
                        speed = max(_speed(b.points[b.last], b.last, t.points[t.first], t.first),
                                    _speed(t.points[t.last], t.last, a.points[a.first], a.first))
                        if speed <= px(MAX_SPEED_PX):
                            fits.append((speed, team))
                fits.sort()
                # One team fits, or one fits clearly better: its robot was much nearer, both sides.
                if len(fits) == 1 or (len(fits) > 1 and fits[0][0] <= 0.5 * fits[1][0]):
                    labels[t.id] = (fits[0][1], "bridge", 0.0)
                    changed = True

    def name_by_stitch():
        """4) An unnamed piece that starts right where a named piece of team X just ended
        (or ends right where one starts), with no other robot of its alliance near that
        junction -- the same robot's track broke and restarted. One-sided, so it covers the
        start and end of a match that bridging cannot."""
        changed = True
        while changed:
            changed = False
            for t in tracks.values():
                side, share = t.alliance()
                if t.id in labels or share < ALLIANCE_SHARE or dup[t.id] > ELIM_MAX_DUP_SHARE:
                    continue
                fits = set()
                for o, lab in labels.items():
                    p = tracks[o]
                    if alliance_of[lab[0]] != side or taken(t.id, lab[0]):
                        continue
                    if 0 <= t.first - p.last <= STITCH_GAP:   # p ends, t starts
                        (ax, ay, _), (bx, by, _) = p.points[p.last], t.points[t.first]
                        if math.hypot(ax - bx, ay - by) <= px(STITCH_DIST) and lonely(t.id, o, t.first, bx, by):
                            fits.add(lab[0])
                    if 0 <= p.first - t.last <= STITCH_GAP:   # t ends, p starts
                        (ax, ay, _), (bx, by, _) = t.points[t.last], p.points[p.first]
                        if math.hypot(ax - bx, ay - by) <= px(STITCH_DIST) and lonely(t.id, o, t.last, ax, ay):
                            fits.add(lab[0])
                if len(fits) == 1:
                    labels[t.id] = (fits.pop(), "stitch", 0.0)
                    changed = True

    while True:
        n_named = len(labels)
        name_by_reads()
        name_by_elimination()
        name_by_bridge()
        name_by_stitch()
        if len(labels) == n_named:
            return labels


def _speed(p, i, q, j) -> float:
    """Implied speed (px/s) to get from point p at frame i to point q at frame j."""
    return math.hypot(q[0] - p[0], q[1] - p[1]) / max(abs(j - i) / SPOT_FPS, 0.1)


def mark_noise(tracks, reads, labels, alliance_of) -> set[int]:
    """Unnamed tracks that are spotter mistakes rather than robots.

    Only tracks without a single accepted bumper read qualify. A track is noise if, for
    most of its life, it either sits on another robot (a second dot, e.g. a blue dot on a
    red robot) or appears while all three teams of its alliance are named on tracks
    elsewhere -- a fourth robot of an alliance cannot exist.
    """
    has_reads = {r["track"] for r in reads}
    per_frame = frames_index(tracks)
    dup = dup_share(tracks)
    noise = set()
    for t in tracks.values():
        if t.id in labels or t.id in has_reads:
            continue
        side = t.alliance()[0]
        need = {team for team, s in alliance_of.items() if s == side}
        surplus = 0
        for i, (x, y, _) in t.points.items():
            elsewhere = {labels[o][0] for o, ox, oy in per_frame[i]
                         if o in labels and math.hypot(x - ox, y - oy) > px(DUP_DIST)}
            surplus += need <= elsewhere
        if dup[t.id] > 0.5 or surplus / len(t.points) > 0.5:
            noise.add(t.id)
    return noise


# ── Output ───────────────────────────────────────────────────────────────────

def draw_tag(img, x, y, text, color, highlight, no_go, placed=None):
    """Label above the robot (below it if that hits an overlay or another label), joined to
    its dot by a line. `placed` collects the rectangles of labels already drawn this frame."""
    placed = placed if placed is not None else []
    h, w = img.shape[:2]
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.9 * _scale, max(1, round(2 * _scale))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    pad = round(px(6))
    bw, bh = tw + 2 * pad, th + 2 * pad
    bx = int(min(max(x - bw // 2, 0), w - bw))

    def clear(top):
        return 0 <= top and top + bh <= h and not any(
            bx < x1 and x0 < bx + bw and top < y1 and y0 < top + bh
            for x0, y0, x1, y1 in [*no_go, *placed])

    # Above first, then below, stepping further out when a neighbour's label is in the way.
    rise = round(px(LABEL_RISE))
    spots = [s for k in (0, round(px(40)), round(px(80)))
             for s in ((y - rise - bh - k, "above"), (y + rise + k, "below"))]
    for spot, side in spots:
        if clear(spot):
            top, anchor_y = spot, (spot + bh if side == "above" else spot)
            break
    else:  # robot sits under an overlay: hang the label just below that overlay
        under = [y1 for x0, y0, x1, y1 in no_go if bx < x1 and x0 < bx + bw]
        top = min(h - bh, max(under, default=y) + pad)
        anchor_y = top
    anchor_x = int(min(max(x, bx + 4), bx + bw - 4))
    placed.append((bx, top, bx + bw, top + bh))

    cv2.line(img, (x, y), (anchor_x, anchor_y), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (x, y), 7, color, -1)
    cv2.circle(img, (x, y), 7, (255, 255, 255), 2)
    cv2.rectangle(img, (bx, top), (bx + bw, top + bh), color, -1)
    cv2.rectangle(img, (bx, top), (bx + bw, top + bh),
                  (0, 255, 255) if highlight else (255, 255, 255), 2)
    cv2.putText(img, text, (bx + pad, top + th + pad - 1), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def render(video, match_key, per_frame, tracks, labels, reads, alliance_of, layout, offset=0, limit=None):
    """`offset`/`limit`: frame 0 of this run is video frame `offset`; stop after `limit` frames."""
    read_at = {(r["frame"], r["track"]): r for r in reads}
    stills = {int(s * SPOT_FPS) for s in (20, 50, 62, 90, 120)}
    out_mp4 = OUT_DIR / f"{match_key}.mp4"
    writer = None
    stop = offset + limit if limit else None
    for i, (t, frame) in enumerate(itertools.islice(sample_frames(video, SPOT_FPS), offset, stop)):
        h, w = frame.shape[:2]
        v0, v1 = layout.view_px(h)
        img = frame[v0:v1].copy()
        top_h = v1 - v0
        no_go = [(x0, y0 - v0, x1, y1 - v0) for x0, y0, x1, y1 in layout.overlay_px(w, h)]
        drawn = []  # (team, x, y): one tag per robot even if two tracks sit on it
        placed = []  # label rectangles drawn so far in this frame
        entries = sorted((e for e in per_frame.get(i, []) if e[0] in tracks),
                         key=lambda e: -len(tracks[e[0]].points))
        for tid, x, y in entries:
            y -= v0  # frame coordinates -> view coordinates
            team, how, _ = labels.get(tid, (None, None, None))
            if any(math.hypot(x - dx, y - dy) < px(DUP_DIST) and (team is None or dt == team)
                   for dt, dx, dy in drawn):
                continue
            drawn.append((team, x, y))
            r = read_at.get((i, tid))
            if r is not None:
                quad = np.asarray(r["quad"]) - (0, v0)
                cv2.polylines(img, [quad.astype(np.int32)], True, (0, 255, 255), 2)
            color = ALLIANCE_BGR[alliance_of[team]] if team else (150, 150, 150)
            text = (team + ("*" if how != "read" else "")) if team else "?"
            draw_tag(img, int(x), int(y), text, color, r is not None, no_go, placed)
        cv2.putText(img, f"{match_key}   video {t:5.1f}s   yellow = bumper read now   * = inferred, not read",
                    (16, top_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if i in stills:
            cv2.imwrite(str(OUT_DIR / f"{match_key}_t{i / SPOT_FPS:05.1f}.jpg"), img)
        small = cv2.resize(img, (1280, round(1280 * top_h / w)), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), SPOT_FPS,
                                     (small.shape[1], small.shape[0]))
        writer.write(small)
    writer.release()
    return out_mp4, i + 1


def _ranges(frames, gap=int(SPOT_FPS)):
    """Sorted frame indices -> [(start, end)], joining gaps up to `gap` frames."""
    out = []
    for i in frames:
        if out and i - out[-1][1] <= gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def summarize(match_key, stats, tracks, n_noise, noise_frames, reads, labels, per_frame, teams,
              alliance_of, out_mp4):
    n_frames = stats["n_frames"]
    robot_frames = [tid for lst in per_frame.values() for tid, _, _ in lst if tid in tracks]
    how = Counter(labels[tid][1] if tid in labels else "unknown" for tid in robot_frames)
    total = max(1, len(robot_frames))
    disagree = [r for r in reads if r["track"] in labels and r["team"] != labels[r["track"]][0]]
    double = sum(1 for lst in per_frame.values()
                 for a in range(len(lst)) for b in range(a + 1, len(lst))
                 if lst[a][0] in labels and lst[b][0] in labels
                 and labels[lst[a][0]][0] == labels[lst[b][0]][0]
                 and math.hypot(lst[a][1] - lst[b][1], lst[a][2] - lst[b][2]) > px(DUP_DIST))
    angles = Counter(r["angle"] for r in reads)

    print(f"\n{match_key}: {n_frames} frames @ {SPOT_FPS:g} fps, {len(tracks)} tracks "
          f"({stats.get('jump_splits', '?')} jump splits, {stats.get('read_splits', '?')} read splits, "
          f"{stats.get('ambiguity_splits', '?')} ambiguity splits), "
          f"{len(reads)} accepted reads from {stats.get('n_crops', '?')} robot crops "
          f"({stats.get('minutes', '?')} min)")
    print(f"  spotter noise dropped: {n_noise} tracks, {noise_frames} dots (second dots on a robot, "
          f"or a 4th robot of an alliance)")
    print("  reads by crop rotation: " + ", ".join(f"{a}°: {n}" for a, n in sorted(angles.items())))
    print(f"  robot-frames labelled: {(total - how['unknown']) / total:.1%} "
          f"(by bumper reads {how['read'] / total:.1%}, by elimination {how['elim'] / total:.1%}, "
          f"bridged {how['bridge'] / total:.1%}, stitched {how['stitch'] / total:.1%}, "
          f"unknown {how['unknown'] / total:.1%})")
    print(f"  frames where two robots far apart share a label: {double}")
    print(f"  reads that disagree with their track's final label: {len(disagree)} of {len(reads)}")
    for r in sorted(disagree, key=lambda r: r["frame"]):
        print(f"    t={r['frame'] / SPOT_FPS:6.1f}s track {r['track']:>3} labelled "
              f"{labels[r['track']][0]:>5}: read {r['text']!r} -> {r['team']} "
              f"(per_char {r['per_char']:.2f})")

    print("  labelled time ranges (video seconds):")
    for team in teams:
        own = sorted((t for tid, t in tracks.items() if labels.get(tid, (None,))[0] == team),
                     key=lambda t: t.first)
        frames = sorted({i for t in own for i in t.points})  # a set: duplicate dots count once
        spans = ", ".join(f"{a / SPOT_FPS:.1f}-{b / SPOT_FPS:.1f}" for a, b in _ranges(frames))
        n_reads = sum(1 for r in reads if r["track"] in labels and labels[r["track"]][0] == team)
        pieces = " ".join(f"t{t.id}:{labels[t.id][1]}" for t in own)
        print(f"    {team:>5} {alliance_of[team]:>4} {len(frames) / n_frames:4.0%} of frames, "
              f"{n_reads:3} reads | {spans or '-'} | {pieces}")
    print(f"  video: {out_mp4}")


# ── Main ─────────────────────────────────────────────────────────────────────

def battery_problem() -> str | None:
    """A message if this is a laptop running on battery below MIN_BATTERY_PCT, else None."""
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return None  # no battery info: a desktop, or psutil missing
    if b is None or b.power_plugged or b.percent >= MIN_BATTERY_PCT:
        return None
    return (f"running on battery at {b.percent:.0f}% (minimum {MIN_BATTERY_PCT}% unplugged); "
            f"plug in the charger and run again")


def run_match(match_key, video, alliances, spotter, scorer):
    teams = alliances["red"] + alliances["blue"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    layout = layout_for(match_key)
    tracker, reads, raw = Tracker(), [], {}
    sure = defaultdict(Counter)  # tracker track id -> team -> confident reads so far
    start, n_frames, n_crops = time.perf_counter(), 0, 0
    for i, (t, frame) in enumerate(sample_frames(video, SPOT_FPS)):
        n_frames += 1
        if n_frames % BATTERY_CHECK_EVERY == 0 and (problem := battery_problem()):
            sys.exit(f"{match_key}: stopped at {t:.0f}s of video, {problem}")
        h, w = frame.shape[:2]
        if i == 0:
            set_resolution(h)
        dots = [d for d in spotter(frame) if layout.keeps(d[0], d[1], w, h)]
        raw[i] = [[round(x, 1), round(y, 1), side, round(p, 3)] for x, y, side, p in dots]
        tracked = tracker.update(i, dots)
        # Robots already read confidently stay at 2 fps (enough to catch a track swapping
        # robots); the rest are read at 5 fps until they are.
        due = {tid for tid, _ in tracked
               if i % (OCR_EVERY if max(sure[tid].values(), default=0) >= SURE_READS
                       else OCR_EVERY_UNSURE) == 0}
        if due:
            n_crops += len(due)
            for r in read_bumpers(scorer, frame, tracked, teams, layout, only=due):
                upright = r.pop("_img")
                r = {**r, "frame": i}
                if SAVE_CROPS:
                    r["crop"] = f"{match_key}/f{i:05d}_t{r['track']}.png"
                    (CROPS_DIR / r["crop"]).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(CROPS_DIR / r["crop"]), upright)
                reads.append(r)
                if r["per_char"] > CONFIDENT_PER_CHAR:
                    sure[r["track"]][r["team"]] += 1
        if n_frames % 300 == 0:
            print(f"  {match_key}: {n_frames} frames ({t:.0f}s), {len(reads)} reads", flush=True)

    read_splits = split_by_reads(tracker, reads)
    tracks = {tid: t for tid, t in tracker.tracks.items() if len(t.points) >= MIN_TRACK_LEN}
    reads = [r for r in reads if r["track"] in tracks]
    stats = dict(spotter=getattr(spotter, "name", type(spotter).__name__), n_crops=n_crops, jump_splits=tracker.jump_splits, read_splits=read_splits,
                 minutes=round((time.perf_counter() - start) / 60, 1))
    finish(match_key, video, alliances, tracks, reads, stats, dots=raw)


def training_crops(reads, labels) -> list[tuple[str, str]]:
    """(crop path, team) for reads that agree with a track named decisively by reads."""
    out = []
    for r in reads:
        lab = labels.get(r["track"])
        if ("crop" in r and lab is not None and lab[1] == "read" and lab[2] >= TRUST_MARGIN
                and r["team"] == lab[0]):
            out.append((r["crop"], lab[0]))
    return sorted(out)


def write_training_crops(match_key, reads, labels):
    """crops/<match_key>.txt: "<crop path>\t<team>" per line, PaddleOCR recognition format with
    crops/ as the data dir. Concatenate the per-match files to build a training list."""
    pairs = training_crops(reads, labels)
    if pairs and (CROPS_DIR / match_key).is_dir():
        (CROPS_DIR / f"{match_key}.txt").write_text("".join(f"{c}\t{t}\n" for c, t in pairs))


def video_size(video) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def name_tracks(match_key, alliances, tracks, reads, w, h):
    """Everything between tracking and drawing: cut ambiguous tracks, name them, find noise.

    Mutates `tracks` (adds the cut pieces) and the reads' track ids. Returns
    (labels, noise, number of ambiguity cuts). score_teams.py calls this to re-score a
    saved run under different settings without touching the video.
    """
    teams = alliances["red"] + alliances["blue"]
    alliance_of = {t: side for side, ts in alliances.items() for t in ts}
    layout = layout_for(match_key)
    set_resolution(h)
    # Tracks saved before the current field outline: drop those that live off the field.
    outside = {tid for tid, t in tracks.items()
               if sum(not layout.in_field(x, y, w, h) for x, y, _ in t.points.values()) > len(t.points) / 2}
    inside = {tid: t for tid, t in tracks.items() if tid not in outside}
    n_cuts = split_ambiguous(inside, reads, next_id=max(tracks) + 1)
    labels = assign_teams(inside, reads, teams, alliance_of)
    noise = mark_noise(inside, reads, labels, alliance_of) | outside
    tracks.update(inside)  # keep the pieces split_ambiguous created
    return labels, noise, n_cuts


def finish(match_key, video, alliances, tracks, reads, stats, offset=0, limit=None, dots=None):
    """Name the tracks, drop spotter noise, render the video, save evidence, print the summary."""
    teams = alliances["red"] + alliances["blue"]
    alliance_of = {t: side for side, ts in alliances.items() for t in ts}
    layout = layout_for(match_key)
    w, h = video_size(video)
    labels, noise, stats["ambiguity_splits"] = name_tracks(match_key, alliances, tracks, reads, w, h)
    write_training_crops(match_key, reads, labels)
    shown = {tid: t for tid, t in tracks.items() if tid not in noise}
    per_frame = frames_index(shown)
    out_mp4, stats["n_frames"] = render(video, match_key, per_frame, shown, labels, reads,
                                        alliance_of, layout, offset, limit)

    (OUT_DIR / f"{match_key}.json").write_text(json.dumps({
        "teams": alliances,
        "layout": layout.name,
        "video": str(video),
        "size": [w, h],
        "offset": offset,
        "stats": stats,
        "labels": {str(tid): list(lab) for tid, lab in labels.items()},
        "noise": sorted(noise),
        # Every frame's spotter dots, so the tracker can be re-run with other settings
        # (retrack; score_teams.py --sweep MOTION=0,1) without the video or the models.
        "dots": dots,
        "tracks": {str(tid): dict(first=t.first, last=t.last, points=len(t.points),
                                  alliance=t.alliance()[0], share=round(t.alliance()[1], 2),
                                  xy={i: [round(x), round(y), s] for i, (x, y, s) in t.points.items()})
                   for tid, t in tracks.items()},
        "reads": reads,
    }, indent=1))
    noise_frames = sum(len(tracks[tid].points) for tid in noise)
    summarize(match_key, stats, shown, len(noise), noise_frames, reads, labels, per_frame,
              teams, alliance_of, out_mp4)


def load_tracks(d) -> dict[int, Track]:
    """Tracks from a saved run's JSON."""
    tracks = {}
    for tid, td in d["tracks"].items():
        t = Track(int(tid), td["first"])
        for i, (x, y, side) in sorted(td["xy"].items(), key=lambda kv: int(kv[0])):
            t.add(int(i), x, y, side)
        tracks[t.id] = t
    return tracks


def relabel(match_key):
    """Redo naming, noise filtering and the video from a saved run, without any OCR."""
    d = json.loads((OUT_DIR / f"{match_key}.json").read_text())
    tracks = load_tracks(d)
    if "video" in d:
        video = Path(d["video"])
    else:
        videos = {m["match_key"]: m["videos"] for m in json.loads(MATCHES_JSON.read_text(encoding="utf-8"))}
        video = download(videos[match_key][0])
    stats = d.get("stats", {})
    offset = d.get("offset", 0)
    limit = stats.pop("n_frames", None)  # keep the original run's length (partial runs too)
    reads = d["reads"]
    if d.get("dots"):  # re-track too, so tracker settings changed since the run apply
        tracks, reads = retrack(d)
    finish(match_key, video, d["teams"], tracks, reads, stats, offset, limit, dots=d.get("dots"))


def retrack(d):
    """Re-run the tracker on a saved run's spotter dots: (tracks, reads) as run_match hands
    them to finish. Each read moves to the new track holding the dot it was read at."""
    set_resolution((d.get("size") or video_size(d["video"]))[1])
    tracker = Tracker()
    for i, dots in sorted((int(k), v) for k, v in d["dots"].items()):
        tracker.update(i, [tuple(dot) for dot in dots])
    at = defaultdict(list)  # frame -> [(x, y, new track id)]
    for tid, t in tracker.tracks.items():
        for i, (x, y, _) in t.points.items():
            at[i].append((x, y, tid))
    reads = []
    for r in d["reads"]:
        old = d["tracks"].get(str(r["track"]), {}).get("xy", {}).get(str(r["frame"]))
        near = [(math.hypot(x - old[0], y - old[1]), tid) for x, y, tid in at[r["frame"]]] if old else []
        if near and min(near)[0] <= 2:  # saved positions are rounded to the pixel
            reads.append({**r, "track": min(near)[1]})
    split_by_reads(tracker, reads)
    tracks = {tid: t for tid, t in tracker.tracks.items() if len(t.points) >= MIN_TRACK_LEN}
    return tracks, [r for r in reads if r["track"] in tracks]


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--relabel"]:
        for key in args[1:]:
            relabel(key)
        return

    if problem := battery_problem():
        sys.exit(f"Not starting: {problem}")

    kind = "hrnet"
    if args[:1] == ["--spotter"]:
        if len(args) < 2:
            sys.exit("--spotter needs hrnet, yolo or fused")
        kind, args = args[1], args[2:]

    from scoring import TeamScorer
    from yolo_spotter import make_spotter

    keys = args or [m["match_key"] for m in pick_matches()]
    videos = {m["match_key"]: m["videos"] for m in json.loads(MATCHES_JSON.read_text(encoding="utf-8"))}
    session = tba_session()
    spotter, scorer = make_spotter(kind), TeamScorer()
    spotter.name = kind
    for key in keys:
        if not videos.get(key):
            sys.exit(f"{key}: no video listed in {MATCHES_JSON}")
        alliances = match_teams(session, key)
        print(f"{key}: red {alliances['red']}  blue {alliances['blue']}")
        run_match(key, download(videos[key][0]), alliances, spotter, scorer)


if __name__ == "__main__":
    main()
