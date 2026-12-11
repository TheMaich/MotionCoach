"""Football warm-up, shoulders, squats and floor exercises without a camera.

The person is the guide figure itself: its landmarks must match the pose, complete the holds
(on both sides, turned both ways), count the repetitions, and the guide figure drawn over a
person lying on the floor must point its head where the person's head is.

    python test_corpo.py          checks only
    python test_corpo.py --shot   also saves the figures and the menus (test_corpo_*.png)
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import os
import sys

import numpy as np

import ghost
import neck  # noqa: F401 - same import order as the app
import dumbbell  # noqa: F401
import corpo
import poses
from analysis import LEFT, RIGHT
from test_dumbbell import FPS, REPS, landmarks, mirror, run

# where each repetition starts
ghost.SPECS.update({
    "jumping_jack:start": ghost._spec("front"),
    "skip_alto:start": ghost._spec("side", armA=(-35, 20), armB=(40, 115)),
    "calciata:start": ghost._spec("side", armA=(-35, 20), armB=(40, 115)),
    "affondo_alt:start": ghost._spec("side"),
    "piegamenti:start": ghost._both("side", (-66, -66), (0, 0), torso=66),
    "squat:start": ghost._both("side", (0, 0), (90, 90)),
    "squat_sumo:start": ghost._spec("front", legA=(25, 25), legB=(-25, -25), **ghost.PRAYER),
})
RNG = np.random.default_rng(7)
LEG_IDS = {n: [S[k] for k in ("knee", "ankle", "heel", "toe")] for n, S in (("L", LEFT), ("R", RIGHT))}


def holds():
    for ex in corpo.CORPO_EXERCISES:
        if poses.is_reps(ex):
            continue
        key = ex["key"]
        for flip in (False, True):          # turned one way, then the other way
            an = poses.PoseAnalyzer(ex)
            pts, vis = landmarks(key)
            if flip:
                pts, vis = mirror(pts, vis)
            t, events, best, head_off = 0.0, [], 0.0, []
            secs = poses.real_seconds(ex["target"]) + 3
            for side in ((0, 1) if ex["asym"] else (0,)):
                if side:
                    pts, vis = mirror(pts, vis)                 # the other side: turned around
                for _ in range(int(secs * FPS)):
                    st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
                    t += 1 / FPS
                    best = max(best, st["score"])
                    if st["event"]:
                        events.append(st["event"])
                    if st.get("ghost") and st["in_pose"]:
                        head_off.append(float(np.linalg.norm(st["ghost"]["P"]["head"] - pts[0])))
            want = ["side_done", "all_done"] if ex["asym"] else ["all_done"]
            assert events == want, (key, flip, events, best, [(c["label"], c["value"]) for c in st["checks"]])
            off = float(np.median(head_off))
            assert off < 70, (key, flip, "guide figure head far from the person's head", off)
        print(f"  {ex['name'][:34]:<34} {ex['target']:>3} s  {'×2 ' if ex['asym'] else '   '}"
              f"precisione {best:.0f}, testa della sagoma a {off:.0f} px")


def reps():
    for ex in corpo.CORPO_EXERCISES:
        if not poses.is_reps(ex) or ex.get("alt"):
            continue
        key, n = ex["key"], ex["target"]
        for flip in (False, True):
            an = poses.analyzer_for(ex)
            t, st, ev = run(an, key, [(0, 1.5)] + REPS(n - 1), flip=flip)
            assert st["hold"] == n - 1 and not ev, (key, flip, st["hold"], ev)
            t, st, ev = run(an, key, [(1.0, 2.4), (0, 1.0)], t, flip=flip)
            assert ev == ["all_done"] and st["rep_total"] == n and st["completed"], (key, ev, st["hold"])
            assert st["tip"] == "Serie completata, recupera il fiato", st["tip"]
            assert st["score"] > 85, (key, st["score"], [(c["label"], c["value"]) for c in st["checks"]])
            score = st["score"]
        an = poses.analyzer_for(ex)                                     # half way down: not counted
        t, st, ev = run(an, key, [(0, 1.5), (0.4, 2.0), (0, 0.6)])
        assert st["hold"] == 0, (key, "half repetition counted")
        print(f"  {ex['name']:<34} {n} ripetizioni contate, precisione {score:.0f}")


def alternating():
    """Legs taking turns: while one comes down the other goes up, so the larger of the two
    never goes back to the start. Each leg must still be counted."""
    for ex in corpo.CORPO_EXERCISES:
        if not ex.get("alt"):
            continue
        key, n = ex["key"], ex["target"]
        start, vis = landmarks(key + ":start")
        up_l, _ = landmarks(key)
        up_r = up_l.copy()                              # the same pose with the other leg up
        for a, b in zip(LEG_IDS["L"], LEG_IDS["R"]):
            up_r[[a, b]] = up_l[[b, a]]
        d_l, d_r = np.zeros_like(start), np.zeros_like(start)
        d_l[LEG_IDS["L"]] = (up_l - start)[LEG_IDS["L"]]
        d_r[LEG_IDS["R"]] = (up_r - start)[LEG_IDS["R"]]
        for depth, expect in ((0.45, 0), (1.0, n)):
            an = poses.analyzer_for(ex)
            t, period, counted, worst_min = 0.0, 1.2, [], 1.0
            for i in range(int(1.5 * FPS)):
                an.update(start, vis, t)
                t += 1 / FPS
            t0 = t
            for i in range(int((n / 2 + 1.5) * period * FPS)):
                w = 2 * math.pi * (t - t0) / period
                sl = depth * 0.5 * (1 - math.cos(w))
                sr = depth * 0.5 * (1 - math.cos(w - math.pi)) if t - t0 >= period / 2 else 0.0
                if t - t0 > period / 2:
                    worst_min = min(worst_min, max(sl, sr))
                st = an.update(start + sl * d_l + sr * d_r + RNG.normal(0, 0.6, start.shape), vis, t)
                t += 1 / FPS
                if st["event"]:
                    counted.append((st["event"], st["rep_total"]))
            if expect:
                assert worst_min >= 0.45, "the legs must overlap for this test to mean something"
                assert counted and counted[0] == ("all_done", n), (key, counted, st["hold"])
            else:
                assert st["rep_total"] == 0, (key, "low knees counted", st["rep_total"])
        print(f"  {ex['name']:<34} {n} ripetizioni a gambe alternate contate, ginocchia basse non contate")


def leg_swap():
    """Lying on the floor the person does not turn around for the other leg: the legs swap places."""
    for key in ("ginocchio_petto", "femorale_supino"):
        ex = poses.BY_KEY[key]
        an = poses.PoseAnalyzer(ex)
        pts, vis = landmarks(key)
        t, events = 0.0, []
        for side in (0, 1):
            if side:
                pts = pts.copy()
                for a, b in zip(LEG_IDS["L"], LEG_IDS["R"]):
                    pts[[a, b]] = pts[[b, a]]
            for _ in range(int((poses.real_seconds(ex["target"]) + 3) * FPS)):
                st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
                t += 1 / FPS
                if st["event"]:
                    events.append(st["event"])
                    if st["event"] == "side_done":
                        print(f"  {ex['name']:<34} cambio: {st['tip']}")
        assert events == ["side_done", "all_done"], (key, events)
    print("  gamba cambiata senza girarsi: ok")


SHOT = {}
CENTER = np.array([640.0, 650.0])         # where the figure's feet are: the slanted floor turns around here


def slanted(key, deg, flip=False):
    """The person on a floor that looks slanted by `deg` in the picture (the webcam sees the mat at an
    angle), and the floor line the person would mark along the mat."""
    pts, vis = landmarks(key)
    if flip:
        pts, vis = mirror(pts, vis)
    line = poses.rotate(np.array([[250.0, 650.0], [1030.0, 650.0]]), deg, CENTER)
    return poses.rotate(pts, deg, CENTER), vis, (tuple(line[0]), tuple(line[1]))


def floor_tilt():
    """Exercises on the floor with the webcam where it is: the mat slants in the picture. With the floor
    marked the pose is read as if the floor were level and the guide figure lies along it."""
    keys = [e["key"] for e in corpo.CORPO_EXERCISES if e.get("floor") and not poses.is_reps(e)]
    for deg in (15, 25, -20):
        worse, failed = [], []
        for key in keys:
            ex = poses.BY_KEY[key]
            for flip in (False, True):
                bests = {}
                for marked in (True, False):
                    an = poses.PoseAnalyzer(ex)
                    pts, vis, line = slanted(key, deg, flip)
                    an.set_floor(line if marked else None)
                    t, events, best, off = 0.0, [], 0.0, []
                    for side in ((0, 1) if ex["asym"] else (0,)):
                        if side:                        # the other leg: the legs swap places
                            pts = pts.copy()
                            for a, b in zip(LEG_IDS["L"], LEG_IDS["R"]):
                                pts[[a, b]] = pts[[b, a]]
                        for _ in range(int((poses.real_seconds(ex["target"]) + 3) * FPS)):
                            st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
                            t += 1 / FPS
                            best = max(best, st["score"])
                            if st["event"]:
                                events.append(st["event"])
                            if marked and st["in_pose"]:
                                P = st["ghost"]["P"]
                                off.append(float(np.linalg.norm(P["head"] - pts[0])))
                    bests[marked] = best
                    if not marked and events != (["side_done", "all_done"] if ex["asym"] else ["all_done"]):
                        failed.append(key)
                    if marked:
                        want = ["side_done", "all_done"] if ex["asym"] else ["all_done"]
                        assert events == want, (key, deg, flip, events, best,
                                                [(c["label"], c["value"]) for c in st["checks"]])
                        assert st["floor"] == line
                        head = float(np.median(off))
                        assert head < 70, (key, deg, flip, "guide head far from the person's head", head)
                        feet = min(float(np.linalg.norm(st["ghost"]["P"][k] - pts[S["ankle"]]))
                                   for k in ("an_A", "an_B") for S in (LEFT, RIGHT))
                        assert feet < 40, (key, deg, flip, "guide feet away from the person's feet", feet)
                if bests[False] < bests[True] - 5:
                    worse.append(f"{key}{' girato' if flip else ''} {bests[False]:.0f}")
        print(f"  pavimento storto di {deg:+d}°: tutte le tenute a terra completate con il pavimento segnato; "
              f"senza, {len(failed)} su {2 * len(keys)} non completate, precisione più bassa in {len(worse)}"
              + (f" ({', '.join(sorted(set(failed)))})" if failed else ""))
    # a repetition exercise on the slanted floor, and a standing one that must not be touched
    an = poses.analyzer_for(poses.BY_KEY["piegamenti"])
    an.set_floor(slanted("piegamenti", 20)[2])
    start = landmarks("piegamenti:start")[0]
    peak, vis = landmarks("piegamenti")
    t = 0.0
    for depth, secs in [(0, 1.5)] + REPS(8):
        n = int(secs * FPS)
        for i in range(n):
            s = depth * 0.5 * (1 - math.cos(2 * math.pi * i / n)) if depth else 0.0
            pts = poses.rotate(start + s * (peak - start), 20, CENTER)
            st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
            t += 1 / FPS
    assert st["rep_total"] == 8, ("piegamenti on a slanted floor", st["rep_total"])
    an = poses.PoseAnalyzer(poses.BY_KEY["squat_tenuta"])
    an.set_floor(slanted("squat_tenuta", 20)[2])
    assert an._turn() is None and an._state(0, False)["floor"] is None
    print("  piegamenti su pavimento storto contati; esercizi in piedi non toccati dal pavimento")


class Tap:
    """The analyzer, with every state also given to a diary session, as the app does."""

    def __init__(self, an, session):
        self._an, self._s = an, session

    def update(self, *a, **k):
        st = self._an.update(*a, **k)
        self._s.see(st)
        return st

    def __getattr__(self, name):
        return getattr(self._an, name)


SESSIONS = {}


def routines():
    import diario
    for rt in corpo.CORPO_ROUTINES:
        steps = poses.routine_steps(rt)
        assert all(s["key"] in poses.BY_KEY for s in steps)
        SESSIONS[rt["key"]] = diario.Session(rt["key"])
        an = Tap(poses.RoutineAnalyzer(rt), SESSIONS[rt["key"]])
        t, got = 0.0, []
        for i, s in enumerate(steps):
            assert an.i == i, (rt["key"], an.i, i)
            key = s["key"]
            if poses.is_reps(s):
                plan = [(0, 1.5)] + REPS(s["target"]) + [(0, 1.0)]
                if s.get("alt"):                 # alternating legs: each leg up in turn
                    plan = [(0, 1.5)]
                    for k in range(s["target"]):
                        t, st, ev = run(an, key, [(1.0, 1.2), (0, 0.4)], t, flip=bool(k % 2))
                        got += ev
                    t, st, ev = run(an, key, [(0, 1.0)], t)
                else:
                    t, st, ev = run(an, key, plan[:6], t)
                    if key == "piegamenti":
                        SHOT["mixed"] = st              # half way through the set
                    t, st, ev2 = run(an, key, plan[6:], t)
                    ev += ev2
            else:
                pts, vis = landmarks(key)
                ev = []
                for _ in range(int((poses.real_seconds(s["target"]) + 3) * FPS * (2 if s["asym"] else 1))):
                    st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
                    t += 1 / FPS
                    if st["event"]:
                        ev.append(st["event"])
                    if s["asym"] and ev == ["side_done"]:
                        pts, vis = mirror(pts, vis)
                        ev.append("turned")
            got += [e for e in ev if e != "turned"]
        want = ["step_done"] * (len(steps) - 1) + ["routine_done"]
        done = [e for e in got if e in ("step_done", "routine_done")]
        assert done == want, (rt["key"], got)
        print(f"  routine {rt['name']:<24} {len(steps)} passi completati in {t / 60:.1f} min "
              f"(stimati {poses.routine_minutes(rt)} min)")


def diary():
    """Finished routines and a session stopped half way go to the diary file; a broken file is kept aside."""
    import json
    import tempfile
    import diario
    with tempfile.TemporaryDirectory() as folder:
        for key in ("routine:spalle_forti", "routine:yoga_terra"):
            assert diario.save(SESSIONS[key], folder)
        half = diario.Session("plank")
        assert diario.save(half, folder) is None                 # nothing completed: nothing written
        an = Tap(poses.PoseAnalyzer(poses.BY_KEY["plank"]), half)
        pts, vis = landmarks("plank")
        t = 0.0
        for _ in range(int((poses.real_seconds(45) + 3) * FPS)):
            an.update(pts, vis, t)
            t += 1 / FPS
        path = diario.save(half, folder)
        data = json.load(open(path, encoding="utf-8"))
        assert data["fonte"] == "motion-coach" and len(data["sessioni"]) == 3, data
        s0, s1, s2 = data["sessioni"]
        assert s0["nome"] == "Spalle forti" and s0["completata"] and s0["categoria"] == "Forza", s0
        assert [e["nome"] for e in s0["esercizi"]] == ["Braccia a T", "Braccia a Y", "Braccia a T", "Plank",
                                                         "Piegamenti", "Plank"], s0["esercizi"]
        assert s0["esercizi"][4] == dict(nome="Piegamenti", precisione=s0["esercizi"][4]["precisione"],
                                         ripetizioni=8), s0["esercizi"][4]
        assert s1["categoria"] == "Yoga" and s2["tipo"] == "esercizio" and s2["esercizi"][0]["secondi"] == 45
        assert all(e["precisione"] > 80 for s in data["sessioni"] for e in s["esercizi"]), data
        open(path, "w").write("{rotto")
        diario.save(diario.Session("plank"), folder)            # nothing done: the broken file is untouched
        h = diario.Session("plank")
        h.done = [dict(nome="Plank", secondi=45, precisione=90)]
        diario.save(h, folder)
        kept = [f for f in os.listdir(folder) if f.endswith(".rotto")]
        assert kept and len(json.load(open(path, encoding="utf-8"))["sessioni"]) == 1, os.listdir(folder)
        if os.environ.get("DIARIO_ESEMPIO"):          # a sample diary for trying the dashboard
            with open(os.environ["DIARIO_ESEMPIO"], "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"  diario: 3 sessioni scritte ({s0['nome']} {s0['minuti']} min, {len(s0['esercizi'])} esercizi), "
          "sessione vuota non scritta, file rovinato messo da parte")


def shots():
    from PySide6.QtCore import QRectF, QSettings, Qt
    from PySide6.QtGui import QColor, QImage, QPainter
    from PySide6.QtWidgets import QApplication
    import app as A
    from overlay import draw_overlay
    qa = QApplication.instance() or QApplication(sys.argv)
    settings = A.app_settings()
    saved = settings.value("exercise", "")
    win = A.MainWindow()
    win.resize(1640, 940)
    win.show()

    keys = [e["key"] for e in corpo.CORPO_EXERCISES] + ["db_alzata_lat", "db_alzata_front"]
    cols = 6
    rows = math.ceil(len(keys) / cols)
    sheet = QImage(cols * 230, rows * 300, QImage.Format.Format_RGB32)
    sheet.fill(QColor("#232733"))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for i, key in enumerate(keys):
        x, y = (i % cols) * 230 + 10, (i // cols) * 300 + 10
        win.panel._figure(p, QRectF(x, y, 210, 240), key)
        win.panel._text(p, x, y + 244, 210, 30, poses.BY_KEY[key]["name"].split(" (")[0], 14,
                        align=Qt.AlignmentFlag.AlignHCenter)
    p.end()
    sheet.save("test_corpo_figure.png")

    # a floor pose on the video: the guide figure over the person, turned the other way, on a slanted floor
    an = poses.PoseAnalyzer(poses.BY_KEY["ponte"])
    pts, vis, line = slanted("ponte", 12, flip=True)
    an.set_floor(line)
    t = 0.0
    for _ in range(int(4 * FPS)):
        st = an.update(pts + RNG.normal(0, 0.6, pts.shape), vis, t)
        t += 1 / FPS
    win.select("ponte")
    frame = np.full((720, 1280, 3), 60, np.uint8)
    draw_overlay(frame, st)
    win.on_frame(QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy(), dict(st, event=None))
    qa.processEvents()
    win.grab().save("test_corpo_ponte.png")
    win.video._timer.stop()

    # the webcam choice survives a webcam that does not open
    cam_saved, floor_saved = settings.value("camera"), settings.value("floor/0")
    name_saved = settings.value("camera_name")
    settings.remove("camera_name")                # numbers only here: names are tested in test_duecam_app
    win.camera, win.camera_name = 0, None
    settings.setValue("camera", 0)
    win.on_ended("Impossibile aprire la webcam")
    assert win.camera == 0 and str(settings.value("camera")) == "0", "webcam choice forgotten"
    print("  webcam scelta ricordata anche se non si apre:", win.status.text()[:60] + "…")
    # ...and at the next start of the app: webcam 0 is a choice, not "nothing chosen"
    for saved in (0, "0", 2):
        settings.setValue("camera", saved)
        settings.sync()
        again = A.MainWindow()
        again.camera_name = None
        again._find_cameras = lambda: None
        started = []

        def no_dialog(**k):
            raise AssertionError(f"chooser opened with webcam {saved!r} saved")
        again.choose_camera = no_dialog
        again.start = started.append
        again.start_webcam()
        assert started == [int(saved)], (saved, started)
        again.close()
    print("  webcam salvata usata al riavvio senza chiedere: 0, '0' e 2")
    settings.setValue("floor/0", "0.1,0.8,0.9,0.7")
    assert win.floor() == ((0.1, 0.8), (0.9, 0.7))
    for k, v in (("camera", cam_saved), ("floor/0", floor_saved), ("camera_name", name_saved)):
        if v is None:
            settings.remove(k)
        else:
            settings.setValue(k, v)

    # the floor dialog, with a picture of a room and two clicks
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    room = np.full((720, 1280, 3), 0, np.uint8)
    room[:430] = (70, 74, 82)                                    # wall
    room[430:] = (52, 84, 112)                                   # wooden floor
    pts_poly = np.array([[180, 610], [1040, 520], [1080, 580], [210, 680]], np.int32)
    import cv2
    cv2.fillPoly(room, [pts_poly], (120, 90, 60))                # the mat, slanted
    dlg = A.FloorDialog(win, 0, None, None, image=A.bgr_image(room))
    dlg.show()
    qa.processEvents()
    pic = dlg.pic
    for fx, fy in ((0.17, 0.89), (0.83, 0.76)):
        b = pic._box()
        QTest.mouseClick(pic, Qt.MouseButton.LeftButton, pos=QPoint(int(b.x() + fx * b.width()), int(b.y() + fy * b.height())))
    qa.processEvents()
    assert dlg.btn_save.isEnabled() and len(pic.pts) == 2, pic.pts
    dlg.grab().save("test_corpo_pavimento.png")
    print("  finestra pavimento:", dlg.note.text())
    dlg.save()
    assert dlg.line and abs(dlg.line[0][0] - 0.17) < 0.01, dlg.line
    dlg.close()

    st = SHOT["mixed"]                       # a repetition step right after hold steps, in a routine
    win.select("routine:spalle_forti")
    frame = np.full((720, 1280, 3), 60, np.uint8)
    draw_overlay(frame, st)
    win.on_frame(QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy(), dict(st, event=None))
    qa.processEvents()
    win.grab().save("test_corpo_routine_mista.png")
    win.video._timer.stop()

    for n in range(3):
        win.routine_menu.popup(win.btn_routine.mapToGlobal(win.btn_routine.rect().bottomLeft()))
        win.routine_menu.tabs.setCurrentIndex(n)
        qa.processEvents()
        win.routine_menu.grab().save(f"test_corpo_menu{n}.png")
        win.routine_menu.close()
    win.single_menu.popup(win.btn_single.mapToGlobal(win.btn_single.rect().bottomLeft()))
    qa.processEvents()
    win.single_menu.grab().save("test_corpo_menu_esercizi.png")
    print("  menu esercizi singoli largo", win.single_menu.sizeHint().width(), "px")
    win.single_menu.close()
    win.close()
    settings.setValue("exercise", saved)


if __name__ == "__main__":
    print("tenute:")
    holds()
    print("ripetizioni:")
    reps()
    alternating()
    leg_swap()
    print("pavimento:")
    floor_tilt()
    print("routine:")
    routines()
    diary()
    if "--shot" in sys.argv:
        shots()
        print("immagini salvate")
