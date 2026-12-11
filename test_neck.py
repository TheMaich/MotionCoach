"""Neck tracking checked with a synthetic head: angle signs, calibration, sides, routine.

    python test_neck.py          numeric checks
    python test_neck.py --shot   also saves test_collo_*.png
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import sys

import numpy as np

import neck
import poses
from neck import F_CHIN, F_LEFT, F_NOSE, F_RIGHT, F_TOP

W, H = 1280, 720
CENTER = np.array([640.0, 300.0, 0.0])


def rot(yaw, pitch, roll):
    """Rotation for a head seen by the camera: x right, y down, z away from the camera.
    yaw + = nose towards the image right, pitch + = nose down, roll + = top towards the image right."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    Ry = np.array([[math.cos(y), 0, -math.sin(y)], [0, 1, 0], [math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def face(yaw=0.0, pitch=0.0, roll=0.0, cam_pitch=8.0):
    """478 face points; only the five the tracker reads are meaningful.
    cam_pitch: the webcam sits above the screen, so the neutral face is not at zero."""
    F = np.zeros((478, 3))
    model = {F_RIGHT: (-75, 0, 0), F_LEFT: (75, 0, 0), F_TOP: (0, -95, 0), F_CHIN: (0, 95, 0),
             F_NOSE: (0, 12, -70)}
    R = rot(yaw, pitch + cam_pitch, roll)
    for i, v in model.items():
        F[i] = CENTER + R @ np.array(v, dtype=float)
    return F


def body(tilt=0.0):
    """Pose landmarks of someone sitting close: shoulders visible, legs out of the frame."""
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.1)
    dy = 190 * math.tan(math.radians(tilt))
    pts[11], pts[12] = (830, 520 + dy), (450, 520 - dy)     # person's left shoulder on the image right
    pts[7], pts[8] = (715, 300), (565, 300)
    vis[[0, 7, 8, 11, 12]] = 0.95
    return pts, vis


def test_angles():
    for want in [(0, 0, 0), (40, 0, 0), (-40, 0, 0), (0, 35, 0), (0, 0, 30), (0, 0, -30), (38, 35, 0)]:
        m = neck.head_pose(face(*want, cam_pitch=0.0))
        got = (m["yaw"], m["pitch"], m["roll"])
        assert all(abs(g - w) < 1.5 for g, w in zip(got, want)), (want, got)
    print("angoli testa: ok")


def hold(an, t, seconds, f, tilt=0.0, fps=25.0, rng=np.random.default_rng(3), stop=None):
    pts, vis = body(tilt)
    events = []
    st = None
    for _ in range(int(seconds * fps)):
        t += 1 / fps
        ff = None if f is None else f + rng.normal(0, 0.5, f.shape)
        st = an.update(pts + rng.normal(0, 0.5, pts.shape), vis, t, ff)
        if st.get("event"):
            events.append(st["event"])
            if stop and st["event"] == stop:
                break
    return t, st, events


def test_flow():
    ex = poses.BY_KEY["collo_laterale"]
    an = poses.analyzer_for(ex)
    assert isinstance(an, neck.NeckAnalyzer) and an.needs_face
    t, st, _ = hold(an, 0.0, 0.5, face())
    assert st["prompt"]["kind"] == "calib" and st["tracked"], st["prompt"]
    t, st, _ = hold(an, t, 1.5, face())
    assert an.neutral is not None and st["prompt"] is None and st["score"] < 60, st["score"]
    assert abs(an.neutral["pitch"] - 8) < 1.5, an.neutral

    # ear to the person's left shoulder (image right), then the other side
    t, st, ev = hold(an, t, 30, face(roll=33), stop="side_done")
    assert ev == ["side_done"] and st["prompt"]["kind"] == "switch", (ev, st["score"])
    assert "destra" in st["prompt"]["text"], st["prompt"]
    t, st, ev = hold(an, t, 5, face(roll=33))            # staying on the first side does not count
    assert not ev and not st["in_pose"]
    t, st, ev = hold(an, t, 30, face(roll=-33), stop="all_done")
    assert ev == ["all_done"], ev
    G = st["neck"]
    assert G["target"]["center"][0] < G["base"][0], "target head should lean to the image left"

    # wrong: head turned instead of tilted, and a shrugged shoulder
    an = poses.analyzer_for(ex)
    t, st, _ = hold(an, 0.0, 2, face())
    t, st, _ = hold(an, t, 3, face(roll=33, yaw=35))
    assert not st["in_pose"] and "ruotare" in st["tip"], (st["score"], st["tip"])
    t, st, _ = hold(an, t, 3, face(roll=33), tilt=14)
    assert 11 in st["bad"] and not st["in_pose"], (st["score"], st["bad"])

    # face hidden for a moment keeps the hold, hidden for long loses it
    t, st, _ = hold(an, t, 4, face(roll=33))
    assert st["in_pose"]
    t, st, _ = hold(an, t, 0.6, None)
    assert st["tracked"] and st["in_pose"]
    t, st, _ = hold(an, t, 2.5, None)
    assert not st["tracked"] and st["hint"]
    print("collo laterale: calibrazione, cambio lato, errori, viso nascosto: ok")


def test_each():
    aim_face = lambda ex, s: face(yaw=s * ex["aim"].get("yaw", 0), pitch=ex["aim"].get("pitch", 0),
                                  roll=s * ex["aim"].get("roll", 0))
    for ex in neck.NECK_EXERCISES:
        an = poses.analyzer_for(ex)
        t, st, _ = hold(an, 0.0, 2, face())
        assert st["score"] < 70, (ex["key"], st["score"])
        events = []
        for s in ((1, -1) if ex["asym"] else (1,)):
            t, st, ev = hold(an, t, ex["target"] + 6, aim_face(ex, s), stop="side_done" if s == 1 and ex["asym"] else "all_done")
            events += ev
        assert events[-1] == "all_done", (ex["key"], events, st["score"])
        print(f"  {ex['name']:<28} {ex['target']:>2} s  {events}")
    print("esercizi collo: ok")


class Tap:
    """The analyzer, with every state also given to a training diary session, as the app does."""

    def __init__(self, an, session):
        self._an, self._s = an, session

    def update(self, *a, **k):
        st = self._an.update(*a, **k)
        self._s.see(st)
        return st

    def __getattr__(self, name):
        return getattr(self._an, name)


def test_routine():
    import diario
    rt = neck.NECK_ROUTINE
    diary = diario.Session(rt["key"])
    an = Tap(poses.RoutineAnalyzer(rt), diary)
    assert an.needs_face
    t, st, _ = hold(an, 0.0, 2, face())
    seen = []
    for _ in range(200):
        ex = st["ex"]
        s = -1 if st["side"] == "R" else 1
        f = face(yaw=s * ex["aim"].get("yaw", 0), pitch=ex["aim"].get("pitch", 0), roll=s * ex["aim"].get("roll", 0))
        t, st, ev = hold(an, t, 1.0, f)
        seen += ev
        if "routine_done" in ev:
            break
    assert seen.count("step_done") == len(rt["steps"]) - 1 and seen[-1] == "routine_done", seen
    rec = diary.record()
    assert diary.complete and len(rec["esercizi"]) == len(rt["steps"]) and         all("secondi" in e and e["precisione"] > 50 for e in rec["esercizi"]), rec
    print(f"diario collo: {', '.join(e['nome'] for e in rec['esercizi'])}")
    print(f"routine collo: {len(rt['steps'])} esercizi in {t:.0f} s (stimati {poses.routine_minutes(rt)} min): ok")
    return t


def shots():
    import cv2
    from overlay import draw_overlay
    ex = poses.BY_KEY["collo_laterale"]
    for name, f, secs in (("guida", face(roll=8), 1.0), ("in_posa", face(roll=31), 4.0)):
        an = poses.analyzer_for(ex)
        t, st, _ = hold(an, 0.0, 2, face())
        t, st, _ = hold(an, t, secs, f)
        img = np.full((H, W, 3), 60, np.uint8)
        draw_overlay(img, st, True)
        cv2.imwrite(f"test_collo_{name}.png", img)
    ex = poses.BY_KEY["collo_diagonale"]
    an = poses.analyzer_for(ex)
    t, st, _ = hold(an, 0.0, 2, face())
    t, st, _ = hold(an, t, 1, face(yaw=10))
    img = np.full((H, W, 3), 60, np.uint8)
    draw_overlay(img, st, True)
    cv2.imwrite("test_collo_diagonale.png", img)


if __name__ == "__main__":
    test_angles()
    test_flow()
    test_each()
    test_routine()
    if "--shot" in sys.argv:
        shots()
        print("immagini salvate")
