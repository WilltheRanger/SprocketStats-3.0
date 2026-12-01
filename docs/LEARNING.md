# How SprocketStats 3.0 works

A visual map of the repo for new and current team members: what each folder does, how
the pieces connect, and how to get it running.

> Written from the code and READMEs as of commit `fba4dd2`. If this page and
> [`README.md`](../README.md) disagree, the README wins.

**Two programs share this code.** Program A reads official broadcast video with no
manual work. Program B takes our own hand-filmed video from one or more angles, where
some manual setup per match is fine.

## 1. The big picture

Two halves run today. One works out the camera and the match clock, the other follows
the robots and names them. Everything inside the dotted box is design from the README
that hasn't been built yet.

![Pipeline overview](learning/01-big-picture.png)

## 2. How every module is laid out

Each module folder is split the same way, and imports only flow toward `run/`. That
keeps the per-match code free of training and plotting code, so those can change
without breaking a match run.

![Module layout and import rules](learning/02-module-layout.png)

## 3. Reading the broadcast (`broadcast/`)

A broadcast frame packs two or three camera feeds and a scoreboard into one picture.
`broadcast/` pulls them apart, reads the scoreboard, and listens to the audio for the
field's official sounds.

![Broadcast frame breakdown](learning/03-broadcast.png)

## 4. Finding the camera (`homography/`)

To turn a pixel into a real spot on the field, we need to know exactly where the camera
is and how zoomed in it is. The AprilTags around the field give that away.

![Camera view mapped to the field](learning/04-homography.png)

## 5. Two models, two jobs (`hrnet/` and `yolo/`)

The dot is the only thing that gives an accurate floor position, but it vanishes
whenever the bumper is blocked. A box around the whole robot survives that, which makes
it better for keeping track of who is who.

![Keypoint dot vs bounding box](learning/05-box-vs-dot.png)

## 6. Following and naming each robot (`mtmct/` and `ocr/`)

When the tracker isn't sure two robots stayed on their own tracks, it cuts the tracks
instead of guessing. An extra cut costs little, because naming can give both pieces the
same team. A missed swap would name a whole track after the wrong robot. The team
numbers and scores in the diagram are examples.

![Tracking, cutting and naming](learning/06-tracking-naming.png)

## 7. How the dot model learns (`hrnet/` training loop)

HRNet is trained with an active-learning loop: after the first round, people fix the
model's guesses in Label Studio instead of placing every dot by hand.

![HRNet labeling loop](learning/07-labeling-loop.png)

## 8. Getting started

1. Clone the repo, install [uv](https://docs.astral.sh/uv/), then run `uv sync` from the
   repo root. It builds `.venv` with every module installed.
2. Put your `TBA_API_KEY` in a `.env` file at the repo root.
3. Log in to Hugging Face once with `.venv\Scripts\hf auth login`, then run
   `python hf_sync.py pull` to download the models and templates.
4. Track a match: `python -m mtmct.run.track_robots <match_key>`
5. Watch the result as a labelled video: `python -m mtmct.debug.render_tracks <match_key>`

## 9. House rules

- Add a package with `uv add --group <module> <package>`. A plain `uv pip install` gets
  wiped by the next `uv sync`.
- Split data by season or by match, never by frame. Frames next to each other are near
  copies, so a frame split leaks test answers into training.
- Files on Hugging Face never change silently. Replacing one takes `--override`, because
  other people may already be building on it.
- `README.md` holds the approved design. `IDEAS.md` is unapproved. Ask before building
  toward anything that isn't built yet.

## 10. Words you'll hear

| Term | Meaning |
| :- | :- |
| **TBA** | The Blue Alliance: match schedules, teams and results for every FRC event. |
| **Alliance** | The three robots on one side of a match, red or blue. |
| **Bumper** | The padded frame around a robot, printed with its team number. |
| **AprilTag** | Printed black and white square codes placed around the field. |
| **Keypoint, heatmap** | A keypoint is one point the model predicts. The heatmap is its map of where points might be, with a peak at each one. |
| **Pose, homography** | Pose is where the camera sits and points. The homography is the math that turns a pixel into a field position. |
| **Track** | One robot's chain of positions over time. |
| **Auto, teleop, endgame** | Match phases: robots drive themselves, then drivers take over, then the final stretch. |
| **Statbotics** | A site that rates teams with EPA, an estimate of the points each team adds. |
