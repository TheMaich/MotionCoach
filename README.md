# Motion Coach

A Windows app that watches you train through your webcam. It counts your reps, checks your form and tells you what to fix while you move: dumbbell exercises, yoga, stretching, neck exercises and a posture check. In English or Italian.

**[Presentation page](https://themaich.github.io/MotionCoach/)**

![Goblet squats: the skeleton over the video, the dumbbell in the hands and the reps panel with a movement chart](docs/img/goblet_squat.png)

## What it does

- **Counts reps** only when you go far enough, with a chart of the last 15 seconds.
- **Checks your form** against a target for each check, with a short cue when something drifts.
- **Follows hands, wrists and the dumbbell**: steadier elbows and wrists, also over your head, and an optional precise tracking model.
- **Guides you into position** with a guide figure that fades once you are there.
- **Routines** without equipment, with one dumbbell, and yoga. **Push press** with bar speed and phases.
- **Posture check**: six short tests, up to fourteen results, compared with the time before.
- **Two webcams**: a second one on the side (a phone works too) adds a side view.

## Install

1. Install [Python](https://www.python.org/downloads/) 3.12 or newer, with "Add python.exe to PATH" ticked.
2. Download this repository ([ZIP](https://github.com/TheMaich/MotionCoach/archive/refs/heads/main.zip)) and extract it.
3. Open `Avvia.bat`. The first time it installs the packages in `requirements.txt` and downloads the MediaPipe tracking models into `models/`, then starts the app.
4. Pick a routine, press **Start webcam** and stand 3 or 4 metres away with your whole body in the picture.

Language, tracking precision and what to show on the video are in **Settings**, at the bottom right.

## Privacy

The webcam picture is analysed on your computer and sent nowhere: no account, no analytics. Workouts (`allenamenti_motion_coach.json`) and posture checks (`valutazioni_postura.json`) are saved next to the app, and a video is recorded only when you press **Record video**.

## For developers

- `app.py` window and webcam loop; `poses.py`, `dumbbell.py`, `corpo.py`, `neck.py`, `postura.py` the exercises; `analysis.py` push press; `arti.py` steadier arms, hands and the dumbbell; `duecam.py` the second webcam.
- Texts are written in Italian in the code and pass through `lingua.T()`; English is in `lingua_en.py`. `python test_lingua.py --missing` lists texts without English.
- Tests: `python test_<name>.py` (they use a settings file of their own and run in Italian). `python docs/schermate.py` renders the screenshots in `docs/img` from drawn figures.

Not medical advice: if an exercise hurts, stop.

MIT license. Body tracking by [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
