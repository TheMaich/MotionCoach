"""Self-test without a camera: a simulated lifter does 3 push presses.

Feeds synthetic landmarks to the analyzer, prints the reps and saves a
screenshot of overlay + panel to test_out.png.
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import sys

import cv2
import numpy as np

from analysis import LEFT, RIGHT, PushPressAnalyzer
from overlay import draw_overlay

PPC, FLOOR = 3.0, 690.0
SHIN, THIGH, TORSO, UPPER, FORE = 42, 43, 51, 30, 27


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def figure(phi, tau, s, d1, d2):
    """phi: knee bend half-angle, tau: torso forward lean, s: press progress 0..1."""
    r = math.radians
    ankle = np.array([600.0, FLOOR - 20])
    knee = ankle + SHIN * PPC * np.array([math.sin(r(phi)), -math.cos(r(phi))])
    hip = knee + THIGH * PPC * np.array([-math.sin(r(phi)), -math.cos(r(phi))])
    sh = hip + TORSO * PPC * np.array([math.sin(r(tau)), -math.cos(r(tau))])
    a = 20 + s * (160 - d1)
    el = sh + UPPER * PPC * np.array([math.sin(r(a)), math.cos(r(a))])
    b = 180 + s * d2
    wr = el + FORE * PPC * np.array([math.sin(r(b)), math.cos(r(b))])
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.3)
    vals = dict(shoulder=sh, elbow=el, wrist=wr, hip=hip, knee=knee, ankle=ankle,
                heel=np.array([585.0, FLOOR]), toe=np.array([655.0, FLOOR]))
    for k, v in vals.items():
        pts[LEFT[k]] = v
        pts[RIGHT[k]] = v + 4
        vis[LEFT[k]] = 0.95
    return pts, vis


def rep_pose(u, lean_dip, d1, d2):
    """u: seconds inside one rep cycle (4.2 s)."""
    phi = tau = s = 0.0
    if 1.0 <= u < 1.25:
        phi = 25 * smooth((u - 1.0) / 0.25)
    elif 1.25 <= u < 1.45:
        phi = 25 * (1 - smooth((u - 1.25) / 0.2))
    if 1.0 <= u < 1.45:
        tau = lean_dip * math.sin(math.pi * (u - 1.0) / 0.45)
    if u >= 1.38:
        s = smooth((u - 1.38) / 0.6)
    if u >= 3.2:
        s = 1 - smooth((u - 3.2) / 0.8)
    return figure(phi, tau, s, d1, d2)


def run(fps=30.0, guard=None):
    """guard: an arti.LimbGuard the points pass through first, as in the app."""
    an = PushPressAnalyzer(175)
    params = [(3, 2, 2), (4, 8, 8), (13, 2, 1)]
    st, t, i = None, 0.0, 0
    states = []
    rng = np.random.default_rng(1)
    while t < 4.2 * 3 + 1.0:
        n = min(int(t // 4.2), 2)
        pts, vis = rep_pose(t - 4.2 * n if t < 12.6 else 0.0, *params[n])
        p, v = pts + rng.normal(0, 0.6, pts.shape), vis
        if guard is not None:
            p, v = guard(p, v, t)
        st = an.update(p, v, t)
        states.append(st)
        i += 1
        t = i / fps
    return an, states


if __name__ == "__main__":
    an, states = run()
    for r in an.reps:
        print(f"rep {r['n']}: score {r['score']}  dip {r['dip_knee']:.0f}°  press {r['press_time']:.2f}s  "
              f"peak {r['peak']:.2f}  avg {r['avg']:.2f}  hold {r['hold']:.2f}s  lower {r['lower_time']:.2f}s")
        print("   ", ", ".join(f"{c['key']}={c['value']}({c['score']:.2f})" for c in r["checks"]))
        print("    tip:", r["tip"])
    assert len(an.reps) == 3, f"expected 3 reps, got {len(an.reps)}"
    import arti
    g_an, _ = run(guard=arti.LimbGuard())                 # the same, with arms and hands guarded as in the app
    assert [r["score"] for r in g_an.reps] == [r["score"] for r in an.reps], \
        ([r["score"] for r in g_an.reps], [r["score"] for r in an.reps])
    print("con braccia e mani protette: stesse 3 ripetizioni, stessi punteggi")

    if "--shot" in sys.argv:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        import app as A
        qa = QApplication([])
        from PySide6.QtCore import QSettings
        _saved = A.app_settings().value("exercise", "push_press")
        win = A.MainWindow()
        win.resize(1640, 940)
        win.select("push_press")
        win.show()
        # a frame in the middle of rep 3 lockout
        st = next(s for s in states if s["t"] > 4.2 * 2 + 2.6)
        st = dict(st, reps=an.reps[:2], cur=dict(an.reps[2], final=False))
        frame = np.full((720, 1280, 3), 60, np.uint8)
        draw_overlay(frame, st)
        img = QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy()
        win.on_frame(img, st)
        qa.processEvents()
        win.grab().save("test_out.png")
        print("saved test_out.png")


# ----------------------------------------------------------------------
def front_figure(kind):
    """Lifter facing the camera. Person's left side is on the image right."""
    P = {}
    def both(name, dx, y):
        P["L_" + name], P["R_" + name] = [640 + dx, y], [640 - dx, y]
    both("hip", 25, 400); both("knee", 25, 528); both("ankle", 25, 655)
    both("shoulder", 50, 250); both("elbow", 60, 340); both("wrist", 62, 420)
    nose = [640, 195]
    if kind == "guerriero2":
        both("hip", 25, 510); both("shoulder", 50, 360)
        both("elbow", 140, 360); both("wrist", 220, 360)
        nose = [640, 305]
        P["L_knee"], P["L_ankle"] = [790, 525], [790, 655]
        P["R_ankle"] = [375, 655]
        P["R_knee"] = [(615 + 375) / 2, (510 + 655) / 2]
    elif kind == "albero":
        P["L_knee"], P["L_ankle"] = [765, 460], [625, 530]
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.9)
    for side, S in (("L", LEFT), ("R", RIGHT)):
        for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            pts[S[k]] = P[f"{side}_{k}"]
        a = np.array(P[f"{side}_ankle"], float)
        pts[S["heel"]] = a + [0, 18]
        pts[S["toe"]] = a + [14 if side == "L" else -14, 22]
    pts[19], pts[20] = pts[15] + [0, 25], pts[16] + [0, 25]
    pts[0] = nose
    pts[7], pts[8] = np.array(nose) + [22, 0], np.array(nose) - [22, 0]
    return pts, vis


def mirror(pts):
    """Same pose on the other side of the body."""
    q = pts.copy()
    q[:, 0] = 1280 - q[:, 0]
    for i in range(7, 32, 2):
        q[[i, i + 1]] = q[[i + 1, i]]
    return q


def run_pose(key, kind, seconds=None, fps=30.0, switch=True):
    """Hold the figure; when the app asks to change side, mirror it (if switch)."""
    from poses import BY_KEY, PoseAnalyzer
    ex = BY_KEY[key]
    an = PoseAnalyzer(ex)
    seconds = seconds or ex["target"] * 2 + 8
    rng = np.random.default_rng(2)
    pts, vis = front_figure(kind)
    events, states = [], []
    for i in range(int(seconds * fps)):
        st = an.update(pts + rng.normal(0, 0.6, pts.shape), vis, i / fps)
        if st["event"]:
            events.append((st["event"], round(i / fps)))
            if st["event"] == "side_done" and switch:
                pts = mirror(pts)
        states.append(st)
    return st, events, states


def test_poses():
    from poses import BY_KEY, real_seconds
    T = lambda k: real_seconds(BY_KEY[k]["target"]) + 0.5      # the timer speeds up; half a second to get in
    cases = [("montagna", "montagna", True, ["all_done"]),
             ("guerriero2", "guerriero2", True, ["side_done", "all_done"]),
             ("albero", "albero", True, ["side_done", "all_done"]),
             ("guerriero2", "guerriero2", False, ["side_done"]),
             ("guerriero2", "montagna", True, []),
             ("albero", "montagna", True, []),
             ("dea", "montagna", True, [])]
    for key, kind, switch, expect in cases:
        st, events, _ = run_pose(key, kind, switch=switch)
        pr = st["prompt"]["kind"] if st["prompt"] else "-"
        print(f"{key:<11} figura {kind:<11} cambio lato {switch!s:<5}: eventi {events}  lato {st['side']}  "
              f"avviso {pr}  tip: {st['tip']}")
        assert [e for e, _ in events] == expect, (key, kind, events)
        if expect:
            assert abs(events[0][1] - T(key)) <= 2, "first hold must end at the target time"
        if expect == ["side_done"]:
            assert st["side"] == "R" and pr == "switch" and not st["in_pose"]
        if expect == ["side_done", "all_done"]:
            assert st["done"] == {"L": 1, "R": 1, "-": 0} and st["rounds"] == 1


def test_timer_speed():
    """The hold timer runs at normal speed at first, then faster; a wobble brings it back to normal."""
    import poses
    from poses import BY_KEY, PoseAnalyzer
    fps, an = 30.0, PoseAnalyzer(dict(BY_KEY["guerriero2"], target=60))
    good, vis = front_figure("guerriero2")
    bad = front_figure("montagna")[0]
    t, st, log = 0.0, None, []

    def feed(pts, secs):
        nonlocal t, st
        for _ in range(int(secs * fps)):
            st = an.update(pts, vis, t)
            t += 1 / fps
            log.append((t, st["hold"], st["speed"], st["in_pose"]))

    feed(good, 3.0)
    assert st["in_pose"] and st["speed"] == 1.0 and abs(st["hold"] - 2.7) < 0.5, (st["speed"], st["hold"])
    feed(good, 5.0)
    mid = st["speed"]
    assert 1.5 < mid < poses.SPEED_MAX and st["hold"] > 8.5, (mid, st["hold"])
    feed(good, 8.0)
    assert st["speed"] == poses.SPEED_MAX, st["speed"]
    before = st["hold"]
    feed(good, 2.0)
    assert abs((st["hold"] - before) - 2.0 * poses.SPEED_MAX) < 0.2, "at full speed the timer gains 2.5 s a second"
    held = st["hold"]
    feed(bad, 0.35)                                    # a wobble shorter than the grace time
    feed(good, 0.5)
    assert st["in_pose"] and st["hold"] > held and st["speed"] == 1.0, (st["in_pose"], st["hold"], st["speed"])
    feed(good, 4.0)
    assert st["speed"] > 1.0
    feed(bad, 2.0)                                     # position lost: the timer starts again
    assert not st["in_pose"] and st["hold"] == 0.0 and st["speed"] == 1.0
    print(f"timer: x1.0 nei primi 3 s, x{mid:.1f} dopo 8 s, x{poses.SPEED_MAX} dal secondo 13; "
          f"oscillazione riporta a x1.0; 30 s di timer in {poses.real_seconds(30):.0f} s veri")


def test_routine():
    """Routine with a figure that always matches: every step must complete, in order, by itself."""
    from poses import PoseAnalyzer, RoutineAnalyzer, evaluate, features
    import poses
    rt = dict(key="routine:test", name="Prova", about="", steps=[("montagna", 5), ("albero", 4), ("guerriero2", 4)])
    an = RoutineAnalyzer(rt)
    figs = {"montagna": front_figure("montagna")[0], "albero": front_figure("albero")[0],
            "guerriero2": front_figure("guerriero2")[0]}
    vis = np.full(33, 0.9)
    events, states, fps = [], [], 30.0
    side = {}
    for i in range(int(60 * fps)):
        key = an.an.ex["key"]
        pts = figs[key]
        if an.an.side_lock == "R":
            pts = mirror(pts)
        st = an.update(pts, vis, i / fps)
        if st["event"]:
            events.append((st["event"], round(i / fps)))
        states.append(st)
        if st["event"] == "routine_done":
            break
    print("routine:", events, f"finita {an.finished}, tempo {an.elapsed:.0f} s")
    assert [e for e, _ in events] == ["step_done", "side_done", "step_done", "side_done", "routine_done"], events
    assert an.finished and states[-1]["prompt"]["kind"] == "routine_done"
    return states


def test_body_size():
    """The guide figure must follow the person quickly when they move away from the camera."""
    from poses import BY_KEY, PoseAnalyzer
    an = PoseAnalyzer(BY_KEY["montagna"])
    pts, vis = front_figure("montagna")
    near = (pts - [640, 655]) * 2.0 + [640, 700]        # close to the camera: twice as big
    fps = 24.0
    for i in range(int(4 * fps)):
        st = an.update(near, vis, i / fps)
    big = st["ghost"]["leg"]
    t_ok = None
    for i in range(int(4 * fps), int(10 * fps)):
        st = an.update(pts, vis, i / fps)
        if t_ok is None and abs(st["ghost"]["leg"] / 255.0 - 1) < 0.05:
            t_ok = i / fps - 4
    g = st["ghost"]["P"]
    print(f"sagoma: gamba {big:.0f}px da vicino -> {st['ghost']['leg']:.0f}px da lontano, adattata in {t_ok:.1f} s")
    assert t_ok is not None and t_ok < 2.0
    assert abs(st["ghost"]["leg"] - 255) < 6                     # same leg length as the person
    assert abs(np.linalg.norm(g["neck"] - (g["hip_A"] + g["hip_B"]) / 2) - 150) < 6   # same torso


def side_figure(tau, phi=0.0):
    """Lifter seen from the side, arms hanging, torso folded forward by tau degrees."""
    r = math.radians
    ankle = np.array([600.0, FLOOR - 20])
    knee = ankle + SHIN * PPC * np.array([math.sin(r(phi)), -math.cos(r(phi))])
    hip = knee + THIGH * PPC * np.array([-math.sin(r(phi)), -math.cos(r(phi))])
    sh = hip + TORSO * PPC * np.array([math.sin(r(tau)), -math.cos(r(tau))])
    el = sh + [0, UPPER * PPC]
    wr = el + [0, FORE * PPC]
    head = sh + 0.3 * (sh - hip)
    pts = np.zeros((33, 2))
    vals = dict(shoulder=sh, elbow=el, wrist=wr, hip=hip, knee=knee, ankle=ankle,
                heel=np.array([585.0, FLOOR]), toe=np.array([655.0, FLOOR]))
    for k, v in vals.items():
        pts[LEFT[k]], pts[RIGHT[k]] = v, v + 4
    pts[19], pts[20] = wr + [0, 20], wr + [4, 24]
    pts[0], pts[7], pts[8] = head + [20, 0], head, head + [3, 0]
    return pts, np.full(33, 0.9)


def test_forward_fold():
    """A stiff person (torso just past horizontal) must be counted; standing half bent must not."""
    from poses import BY_KEY, PoseAnalyzer
    ex = BY_KEY["piega_avanti"]
    for tau, expect in ((62, False), (108, True), (150, True)):
        an = PoseAnalyzer(ex)
        pts, vis = side_figure(tau)
        events = []
        for i in range(int((ex["target"] + 4) * 30)):
            st = an.update(pts, vis, i / 30)
            if st["event"]:
                events.append(st["event"])
        g = st["ghost"]["P"]
        v = g["neck"] - (g["hip_A"] + g["hip_B"]) / 2
        ghost_tau = math.degrees(math.atan2(abs(v[0]), -v[1]))
        print(f"piega avanti: busto {tau}° -> score {st['score']:.0f}, eventi {events}, sagoma a {ghost_tau:.0f}°")
        assert (events == ["all_done"]) == expect, (tau, events)
        assert abs(ghost_tau - min(max(tau, 105), 165)) < 3, "guide must follow the person inside its range"


if __name__ == "__main__":
    test_poses()
    test_timer_speed()
    test_forward_fold()
    test_body_size()
    routine_states = test_routine()
    if "--shot" in sys.argv:
        from PySide6.QtCore import QCoreApplication, QRectF, Qt
        from PySide6.QtGui import QColor, QPainter
        from poses import BY_KEY, EXERCISES
        qa = QCoreApplication.instance()

        def shot(key, st, name, confetti=None):
            win = A.MainWindow()
            win.resize(1640, 940)
            win.select(key)
            win.show()
            frame = np.full((720, 1280, 3), 60, np.uint8)
            draw_overlay(frame, st)
            img = QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy()
            win.on_frame(img, dict(st, event=None))
            if confetti is not None:
                win.video.celebrate(confetti)
                win.video._conf["t0"] -= 1.3
            qa.processEvents()
            win.grab().save(name)
            win.video._timer.stop()
            return win

        idle = A.MainWindow()                           # nothing started yet: the empty state
        idle.resize(1640, 940)
        idle.select("routine:collo")
        idle.show()
        qa.processEvents()
        idle.grab().save("test_vuoto.png")
        assert idle.btn_routine.text() == "Collo e cervicale" and idle.btn_single.text() == "Esercizi singoli"
        for n, name in enumerate(("test_menu_senza_attrezzi.png", "test_menu_con_attrezzi.png",
                                  "test_menu_yoga.png")):
            idle.routine_menu.popup(idle.btn_routine.mapToGlobal(idle.btn_routine.rect().bottomLeft()))
            idle.routine_menu.tabs.setCurrentIndex(n)
            qa.processEvents()
            idle.routine_menu.grab().save(name)
            idle.routine_menu.close()
        idle.routine_menu.picked.emit("push_press")                 # the row of the equipment tab
        assert idle.current_key == "push_press" and idle.btn_routine.text() == "Push press"
        idle.single_menu.picked.emit("albero")
        assert idle.current_key == "albero" and idle.btn_routine.text() == "Nessuna in uso"
        assert idle.btn_single.text().startswith("Esercizio: ")
        idle.single_menu.popup(idle.btn_single.mapToGlobal(idle.btn_single.rect().bottomLeft()))
        idle.single_menu.show_current("albero")
        qa.processEvents()
        idle.single_menu.grab().save("test_menu_esercizi.png")
        idle.single_menu.close()
        qa.processEvents()
        idle.grab().save("test_vuoto_esercizio.png")
        dlg = A.CameraDialog(idle, current=1, probe=False)          # two made-up webcams
        for n, grey in enumerate((70, 120)):
            pic = QImage(640, 360, QImage.Format.Format_RGB888)
            pic.fill(QColor(grey, grey + 20, grey + 40))
            dlg.add_camera(n, pic)
        dlg.searched()
        dlg.show()
        qa.processEvents()
        dlg.grab().save("test_webcam.png")
        dlg.tiles[1][1].click()
        assert dlg.choice == 1 and dlg.result() == 1
        assert [title for title, _ in A.routine_entries()] == ["Senza attrezzi", "Con attrezzi", "Yoga"]
        assert all(entries for _, entries in A.routine_entries())
        idle.close()

        _, _, states = run_pose("albero", "albero")
        half = next(s for s in states if s["in_pose"] and s["hold"] > 12)
        shot("albero", half, "test_out_albero.png")
        _, _, still = run_pose("albero", "albero", switch=False)      # person has not changed side yet
        i = next(n for n, s in enumerate(still) if s["event"] == "side_done")
        shot("albero", still[i + 20], "test_cambia_lato.png")
        i = next(n for n, s in enumerate(states) if s["event"] == "all_done")
        shot("albero", states[i + 20], "test_completato.png", confetti=1)
        import poses as PZ
        PZ.ROUTINES.append(dict(key="routine:test", name="Risveglio veloce", about="",
                                steps=[("montagna", 5), ("albero", 4), ("guerriero2", 4)]))
        PZ.ROUTINE_BY_KEY["routine:test"] = PZ.ROUTINES[-1]
        i = next(n for n, s in enumerate(routine_states) if s["event"] == "step_done")
        ra = PZ.RoutineAnalyzer(PZ.ROUTINES[-1])        # person stays in Montagna after step 1 ends
        fig, vis1 = front_figure("montagna")
        for n in range(int(7 * 30)):
            st1 = ra.update(fig, vis1, n / 30)
        shot("routine:test", st1, "test_routine_prossimo.png", confetti=0)
        shot("routine:test", routine_states[-1], "test_routine_fine.png", confetti=2)
        _, _, states = run_pose("guerriero2", "montagna", seconds=3.0)
        win = shot("guerriero2", states[-1], "test_guida_guerriero2.png")

        import test_neck as TN
        na = PZ.analyzer_for(BY_KEY["collo_laterale"])
        tt, st_n, _ = TN.hold(na, 0.0, 0.6, TN.face())
        shot("collo_laterale", st_n, "test_collo_calibrazione.png")
        tt, st_n, _ = TN.hold(na, tt, 2.0, TN.face())
        tt, st_n, _ = TN.hold(na, tt, 9.0, TN.face(roll=30))
        shot("collo_laterale", st_n, "test_collo_app.png")
        na = PZ.RoutineAnalyzer(PZ.ROUTINE_BY_KEY["routine:collo"])
        tt, st_n, _ = TN.hold(na, 0.0, 2.0, TN.face())
        tt, st_n, _ = TN.hold(na, tt, 6.0, TN.face(pitch=15))
        shot("routine:collo", st_n, "test_collo_routine.png")

        sheet = QImage(5 * 220, -(-len(EXERCISES) // 5) * 290, QImage.Format.Format_RGB32)
        sheet.fill(QColor("#232733"))
        p = QPainter(sheet)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, ex in enumerate(EXERCISES):
            x, y = (i % 5) * 220, (i // 5) * 290
            win.panel._figure(p, QRectF(x + 10, y + 10, 200, 240), ex["key"])
            win.panel._text(p, x + 10, y + 252, 200, 30, ex["name"].split(" (")[0], 15,
                            align=Qt.AlignmentFlag.AlignHCenter)
        p.end()
        sheet.save("test_figure.png")
        print("saved pose shots")
        A.app_settings().setValue("exercise", _saved)
