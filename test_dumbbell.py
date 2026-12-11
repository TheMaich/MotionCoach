"""Dumbbell exercises without a camera: a drawn figure moves between the start and the far end
of each repetition, and the counts, the arm changes and the routine flow are checked.

    python test_dumbbell.py          checks only
    python test_dumbbell.py --shot   also saves screenshots (test_db_*.png)
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import sys

import numpy as np

import ghost
import neck  # noqa: F401 - same import order as the app
import dumbbell
import poses
from analysis import LEFT, RIGHT

FPS = 30.0
# where each repetition starts: the same figures as the guide, standing up or with the weight lowered
ghost.SPECS.update({
    "db_squat:start": ghost._both("side", (0, 0), (0, 125)),
    "db_stacco:start": ghost._both("side", (0, 0), (-3, -3), torso=3),
    "db_lento:start": ghost._spec("front", armA=(25, 175)),
    "db_rematore:start": ghost._spec("side", torso=55, legA=(18, -6), legB=(18, -6), armA=(0, 0), armB=(12, 8)),
    "db_curl:start": ghost._spec("side", armA=(0, 5), armB=(0, 0)),
    "db_alzata_lat:start": ghost._spec("front", armA=(5, 3)),
    "db_alzata_front:start": ghost._spec("side", armA=(2, 2), armB=(0, 0)),
})
DIMS = {k: v * 250 for k, v in ghost.DEFAULT_DIMS.items()}


def landmarks(key):
    """The 33 pose landmarks of the guide figure `key`, feet at (640, 650). Arm A is the person's left."""
    front = ghost.SPECS[key]["plane"] == "front"
    C = ghost.build(key, DIMS, *((50.0, 25.0) if front else (8.0, 5.0)))
    P = ghost.place(key, C, np.array([640.0, 650.0]), 1.0)
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.9)
    names = dict(shoulder="sh", elbow="el", wrist="wr", hip="hip", knee="kn", ankle="an")
    for S, n, out in ((LEFT, "A", 14), (RIGHT, "B", -14)):
        for k, g in names.items():
            pts[S[k]] = P[f"{g}_{n}"]
        pts[S["heel"]] = P[f"an_{n}"] + ([0, 18] if front else [-10, 18])
        pts[S["toe"]] = P[f"an_{n}"] + ([out, 22] if front else [40, 22])
    if not front:
        for i in (12, 14, 16, 24, 26, 28, 30, 32):       # the right side is the far one
            vis[i] = 0.6
    for el, wr, pinky, index, thumb in ((13, 15, 17, 19, 21), (14, 16, 18, 20, 22)):    # a fist round the handle
        f = pts[wr] - pts[el]
        f = f / max(np.linalg.norm(f), 1e-6)
        n = np.array([-f[1], f[0]])
        pts[pinky], pts[index], pts[thumb] = pts[wr] + f * 22 - n * 9, pts[wr] + f * 24 + n * 9, \
            pts[wr] + f * 12 + n * 12
    pts[0] = P["head"] + ([0, 0] if front else [20, 0])
    pts[7], pts[8] = P["head"] + ([22, 0] if front else [0, 0]), P["head"] - ([22, 0] if front else [0, 0])
    return pts, vis


def mirror(pts, vis):
    """The same movement with the other arm: turned around (side view) or mirrored (front view)."""
    q, v = pts.copy(), vis.copy()
    q[:, 0] = 1280 - q[:, 0]
    for i in range(7, 32, 2):
        q[[i, i + 1]] = q[[i + 1, i]]
        v[[i, i + 1]] = v[[i + 1, i]]
    return q, v


def mover(key, flip=False):
    start, vis = landmarks(key + ":start")
    peak, _ = landmarks(key)
    if flip:
        (start, vis), (peak, _) = mirror(start, vis), mirror(peak, vis)
    return lambda s: start + s * (peak - start), vis


RNG = np.random.default_rng(4)
GUARD = None        # an arti.LimbGuard: the points pass through it first, as in the app


def run(an, key, plan, t=0.0, flip=False):
    """plan: list of (depth 0..1, seconds); depth 0 = standing still. Returns (t, state, events)."""
    pose, vis = mover(key, flip)
    events, st = [], None
    for depth, secs in plan:
        n = int(secs * FPS)
        for i in range(n):
            s = depth * 0.5 * (1 - math.cos(2 * math.pi * i / n)) if depth else 0.0
            pts, v = pose(s) + RNG.normal(0, 0.6, (33, 2)), vis
            if GUARD is not None:
                pts, v = GUARD(pts, v, t)
            st = an.update(pts, v, t)
            t += 1 / FPS
            if st["event"]:
                events.append(st["event"])
    return t, st, events


REPS = lambda n: [(1.0, 2.4), (0, 0.4)] * n


def test_counts(guarded=False):
    global GUARD
    import arti
    for ex in dumbbell.DUMBBELL_EXERCISES:
        key, n = ex["key"], ex["target"]
        an = poses.analyzer_for(ex)
        GUARD = arti.LimbGuard() if guarded else None
        t, st, ev = run(an, key, [(0, 1.5)] + REPS(n - 1))
        assert st["hold"] == n - 1 and not ev, (key, st["hold"], ev)
        assert st["score"] > 85 and not st["completed"], (key, st["score"], st["checks"])
        if ex["asym"]:
            assert st["side"] == "L", (key, st["side"])
            t, st, ev = run(an, key, [(1.0, 2.4), (0, 1.0)], t)
            assert ev == ["side_done"] and st["hold"] == 0 and st["side"] == "R", (key, ev, st["hold"], st["side"])
            assert st["prompt"]["kind"] == "switch" and "destro" in st["prompt"]["text"], st["prompt"]
            t, st, ev = run(an, key, REPS(2), t)                       # still the first arm: must not count
            assert st["hold"] == 0 and not ev, (key, "wrong arm counted", st["hold"])
            t, st, ev = run(an, key, [(0, 1.5)] + REPS(n - 1), t, flip=True)
            assert st["hold"] == n - 1 and not ev, (key, st["hold"], ev)
            t, st, ev = run(an, key, [(1.0, 2.4), (0, 1.0)], t, flip=True)
            assert st["done"] == {"L": 1, "R": 1, "-": 0} and st["rep_total"] == 2 * n
        else:
            t, st, ev = run(an, key, [(1.0, 2.4), (0, 1.0)], t)
            assert st["hold"] == n and st["rep_total"] == n, (key, st["hold"])
        assert ev == ["all_done"] and st["completed"] and st["rounds"] == 1, (key, ev)
        assert st["prompt"]["title"] == "Serie completata"
        t, st, ev = run(an, key, [(0, 1.0), (1.0, 2.4), (0, 0.5)], t)       # a new set starts from one
        assert st["hold"] == 1 and not st["completed"], (key, st["hold"])
        tr = st["trace"]
        assert len(tr) > 100 and tr[:, 1].max() > 0.9 and tr[-1, 0] - tr[0, 0] <= 15.0, (key, "grafico")
        assert st["marks"][-1][1] == 1 and all(t - m[0] <= 15.0 for m in st["marks"]), (key, st["marks"])
        print(f"  {ex['name']:<22} {n} ripetizioni{' per braccio' if ex['asym'] else ''} contate, "
              f"precisione {st['score']:.0f}{', braccia e mani protette' if guarded else ''}")
    GUARD = None


def test_short_and_early():
    an = poses.analyzer_for(poses.BY_KEY["db_squat"])
    t, st, ev = run(an, "db_squat", [(0, 1.5), (0.55, 2.0), (0, 0.5)])       # half squat
    assert st["hold"] == 0 and st["tip"].startswith("Ripetizione non contata"), st["tip"]
    t, st, ev = run(an, "db_squat", [(0.8, 2.4), (0, 0.5)], t)               # a little high, still counted
    assert st["hold"] == 1 and st["checks"][0]["score"] < 0.9, (st["hold"], st["checks"][0])
    t, st, ev = run(an, "db_squat", [(1.0, 2.4), (0, 0.5)], t)
    assert st["hold"] == 2 and st["checks"][0]["score"] == 1.0
    # bending down to take the dumbbell before standing still must not count
    an = poses.analyzer_for(poses.BY_KEY["db_stacco"])
    pose, vis = mover("db_stacco")
    t = 0.0
    for i in range(45):
        st = an.update(pose(1.0 - i / 45), vis, t)
        t += 1 / FPS
    assert st["hold"] == 0
    t, st, ev = run(an, "db_stacco", [(0, 1.2), (1.0, 2.4), (0, 0.5)], t)
    assert st["hold"] == 1
    print("  mezza ripetizione non contata, presa del manubrio ignorata: ok")


def do_step(an, key, n, t):
    """One step of a routine done well: n repetitions, on both arms when the exercise has two sides."""
    t, st, ev = run(an, key, [(0, 1.5)] + REPS(n), t)
    if poses.BY_KEY[key]["asym"]:
        t, st, more = run(an, key, [(0, 1.5)] + REPS(n), t, flip=True)
        ev += more
    return t, st, ev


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


def test_routines():
    import diario
    for rt in dumbbell.DUMBBELL_ROUTINES:
        diary = diario.Session(rt["key"])
        an = Tap(poses.RoutineAnalyzer(rt), diary)
        steps = poses.routine_steps(rt)
        t, events, last = 0.0, [], None
        for e in steps:
            t, last, ev = do_step(an, e["key"], e["target"], t)
            events += [x for x in ev if x != "side_done"]
        assert events == ["step_done"] * (len(steps) - 1) + ["routine_done"], (rt["name"], events)
        assert last["routine"]["finished"]
        rec = diary.record()       # the diary has every set, with its repetitions
        assert diary.complete and rec["categoria"] == "Forza", rec
        assert [(e["nome"], e["ripetizioni"]) for e in rec["esercizi"]] ==             [(poses.BY_KEY[e["key"]]["name"].split(" (")[0], e["target"]) for e in steps], rec["esercizi"]
        assert all(e["precisione"] > 50 for e in rec["esercizi"]), rec["esercizi"]
        print(f"  routine {rt['name']}: {len(steps)} serie in {t / 60:.1f} min "
              f"(stimati {poses.routine_minutes(rt)} min): ok")


def shots():
    from PySide6.QtCore import QRectF, QSettings, Qt
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QApplication
    import app as A
    from overlay import draw_overlay
    qa = QApplication.instance() or QApplication(sys.argv)
    settings = A.app_settings()
    saved = settings.value("exercise", "")

    import arti

    def shot(key, st, name):
        win = A.MainWindow()
        win.resize(1640, 940)
        win.select(key)
        win.show()
        frame = np.full((720, 1280, 3), 60, np.uint8)
        g = arti.LimbGuard()                              # as the app does: lengths learnt, then the dumbbell
        for i in range(30):
            g(st["all"], st["vis"], i / 30)
        db = arti.dumbbell(g, st["all"], st["vis"], st["ex"], st["side"])
        st = dict(st, dumbbell=db)
        draw_overlay(frame, st)
        img = QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy()
        win.on_frame(img, dict(st, event=None))
        qa.processEvents()
        win.grab().save(name)
        win.video._timer.stop()
        return win

    an = poses.analyzer_for(poses.BY_KEY["db_squat"])
    t, st, _ = run(an, "db_squat", [(0, 1.5)] + REPS(3))
    pose, vis = mover("db_squat")
    for i in range(30):                                   # on the way down in the fourth repetition
        st = an.update(pose(0.75 * i / 30), vis, t)
        t += 1 / FPS
    shot("db_squat", st, "test_db_squat.png").close()

    an = poses.analyzer_for(poses.BY_KEY["db_curl"])
    t, st, _ = run(an, "db_curl", [(0, 1.5)] + REPS(10))  # first arm finished: asks for the other one
    shot("db_curl", st, "test_db_cambio_braccio.png").close()

    ra = poses.RoutineAnalyzer(poses.ROUTINE_BY_KEY["routine:db_corpo"])
    t = 0.0
    for k in ("db_squat", "db_stacco", "db_rematore"):
        t, st, _ = do_step(ra, k, poses.BY_KEY[k]["target"], t)
    t, st, _ = run(ra, "db_lento", [(0, 1.5)] + REPS(2) + [(0.6, 1.2)], t)
    pose, vis = mover("db_lento")
    for i in range(20):
        st = ra.update(pose(0.9 * i / 20), vis, t)
        t += 1 / FPS
    win = shot("routine:db_corpo", st, "test_db_routine.png")

    win.routine_menu.popup(win.btn_routine.mapToGlobal(win.btn_routine.rect().bottomLeft()))
    win.routine_menu.show_current("routine:db_corpo")
    qa.processEvents()
    win.routine_menu.grab().save("test_db_menu.png")
    win.routine_menu.close()
    win.single_menu.popup(win.btn_single.mapToGlobal(win.btn_single.rect().bottomLeft()))
    qa.processEvents()
    win.single_menu.grab().save("test_db_menu_esercizi.png")
    win.single_menu.close()

    exs = dumbbell.DUMBBELL_EXERCISES
    sheet = QImage(len(exs) * 220, 290, QImage.Format.Format_RGB32)
    sheet.fill(QColor("#232733"))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for i, ex in enumerate(exs):
        win.panel._figure(p, QRectF(i * 220 + 10, 10, 200, 240), ex["key"])
        win.panel._text(p, i * 220 + 10, 252, 200, 30, ex["name"], 15, align=Qt.AlignmentFlag.AlignHCenter)
    p.end()
    sheet.save("test_db_figure.png")
    win.close()
    settings.setValue("exercise", saved)


if __name__ == "__main__":
    print("manubrio:")
    test_counts()
    test_counts(guarded=True)
    test_short_and_early()
    test_routines()
    if "--shot" in sys.argv:
        shots()
        print("immagini salvate")
