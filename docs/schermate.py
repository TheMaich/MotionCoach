"""Screenshots for the presentation page, in English, from drawn figures (no webcam, nobody filmed).

    python docs/schermate.py          writes docs/img/*.png
"""
import os
import sys
import tempfile

os.environ["MOTION_COACH_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "impostazioni.ini")
os.environ["MOTION_COACH_LANG"] = "en"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "img")
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

qa = QApplication.instance() or QApplication(sys.argv)
import app as A  # noqa: E402
import arti  # noqa: E402
import poses  # noqa: E402
import test_dumbbell as D  # noqa: E402
import test_postura as P  # noqa: E402
import test_sim as S  # noqa: E402
from overlay import draw_overlay  # noqa: E402


def shot(key, st, name, guard=True):
    win = A.MainWindow()
    win.resize(1640, 940)
    win.select(key)
    win.show()
    frame = np.full((720, 1280, 3), 60, np.uint8)
    if guard and st.get("all") is not None and st.get("ex"):
        g = arti.LimbGuard()
        for i in range(30):
            g(st["all"], st["vis"], i / 30)
        st = dict(st, dumbbell=arti.dumbbell(g, st["all"], st["vis"], st["ex"], st.get("side")))
    draw_overlay(frame, st)
    img = QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy()
    win.on_frame(img, dict(st, event=None))
    qa.processEvents()
    win.grab().save(os.path.join(OUT, name))
    win.video._timer.stop()
    return win


def main():
    os.makedirs(OUT, exist_ok=True)
    # goblet squat, going down in the fourth rep
    an = poses.analyzer_for(poses.BY_KEY["db_squat"])
    t, st, _ = D.run(an, "db_squat", [(0, 1.5)] + D.REPS(3))
    pose, vis = D.mover("db_squat")
    for i in range(30):
        st = an.update(pose(0.75 * i / 30), vis, t)
        t += 1 / D.FPS
    shot("db_squat", st, "goblet_squat.png").close()

    # a routine with the dumbbell overhead
    ra = poses.RoutineAnalyzer(poses.ROUTINE_BY_KEY["routine:db_corpo"])
    t = 0.0
    for k in ("db_squat", "db_stacco", "db_rematore"):
        t, st, _ = D.do_step(ra, k, poses.BY_KEY[k]["target"], t)
    t, st, _ = D.run(ra, "db_lento", [(0, 1.5)] + D.REPS(2) + [(0.6, 1.2)], t)
    pose, vis = D.mover("db_lento")
    for i in range(20):
        st = ra.update(pose(0.9 * i / 20), vis, t)
        t += 1 / D.FPS
    win = shot("routine:db_corpo", st, "routine.png")
    win.routine_menu.popup(win.btn_routine.mapToGlobal(win.btn_routine.rect().bottomLeft()))
    win.routine_menu.tabs.setCurrentIndex(1)
    qa.processEvents()
    win.routine_menu.grab().save(os.path.join(OUT, "routines.png"))
    win.routine_menu.close()
    d = A.SettingsDialog(win)
    d.show()
    qa.processEvents()
    d.grab().save(os.path.join(OUT, "settings.png"))
    d.close()
    win.close()

    # push press, rep 3 at lockout
    an, states = S.run()
    st = next(s for s in states if s["t"] > 4.2 * 2 + 2.6)
    st = dict(st, reps=an.reps[:2], cur=dict(an.reps[2], final=False))
    shot("push_press", st, "push_press.png", guard=False).close()

    # posture check report
    an = P.P.PostureAnalyzer()
    an.frame_w = 1280
    _, states = P.full_run(an, sh=9)
    shot(P.P.KEY, states[-1], "posture.png", guard=False).close()
    print("saved in", OUT)


main()
