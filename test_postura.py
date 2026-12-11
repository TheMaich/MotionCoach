"""Self-test of the posture check without a camera: made-up bodies with known faults.

Each check can fail: a tilted webcam, the person standing off-centre or with their back to the
camera must not change the answers; a fault that is there must be found on the right side;
shaky or hidden landmarks must give "not measured" instead of a verdict.
"""
import json
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import os
import sys
import tempfile

import numpy as np

import postura as P
from analysis import LEFT, RIGHT
from poses import rotate

FPS = 30.0


def front(sh=0.0, hip=0.0, head=0.0, shift=0.0, heel=0.0, x0=640.0, knee_in=0.0, depth=0.0, hip_shift=0.0,
          lift=None):
    """Standing facing the camera, the person's left side on the image right.
    sh, hip, head: how many pixels lower the left one is. shift: upper body moved towards the left foot.
    heel: left foot that many pixels lower (a step ahead). depth 0..1: squat. lift: "L"/"R" foot raised."""
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.95)

    def put(S, k, dx, y):
        sgn = 1 if S is LEFT else -1
        pts[S[k]] = [x0 + sgn * dx, y]

    for S in (LEFT, RIGHT):
        left = S is LEFT
        put(S, "shoulder", 50, 250 + (sh / 2 if left else -sh / 2) + 120 * depth)
        put(S, "elbow", 60, 340 + 120 * depth)
        put(S, "wrist", 62, 420 + 120 * depth)
        put(S, "hip", 25, 400 + (hip / 2 if left else -hip / 2) + 120 * depth)
        put(S, "knee", 25 - knee_in * depth, 528 + 30 * depth)
        put(S, "ankle", 25, 655 + (heel if left else 0))
        put(S, "heel", 25, 673 + (heel if left else 0))
        put(S, "toe", 38, 677 + (heel if left else 0))
    for k in (11, 12, 13, 14, 15, 16, 23, 24):
        pts[k][0] += shift + hip_shift * depth
    pts[25][0] += (shift + hip_shift * depth) / 2
    pts[26][0] += (shift + hip_shift * depth) / 2
    for k, w in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):      # hands at the wrists
        pts[k] = pts[w] + [0, 20]
    pts[0] = [x0 + shift, 195 + 120 * depth]
    pts[7] = [x0 + shift + 22, 195 + head / 2 + 120 * depth]
    pts[8] = [x0 + shift - 22, 195 - head / 2 + 120 * depth]
    if lift:
        S = LEFT if lift == "L" else RIGHT
        pts[S["ankle"]][1] -= 70
        pts[S["heel"]][1] -= 70
        pts[S["toe"]][1] -= 70
        pts[S["knee"]][1] -= 45
    return pts, vis


def side(head=8.0, trunk=0.0, pelvis=0.0, knee=0.0, ahead=14.0, x=640.0, facing=1):
    """Standing side on, the left half towards the camera, facing image right (facing=1) or left.
    head, trunk: degrees forward of vertical. pelvis: hips pushed forward, px. knee: px forward (< 0 back).
    ahead: px the body leans ahead of the ankle (weight towards the middle of the foot)."""
    r = math.radians
    an = np.array([x, 670.0])
    knee_p = an + [knee + ahead * 0.5, -126]
    hip_p = an + [pelvis + ahead, -255]
    sh = hip_p + 153 * np.array([math.sin(r(trunk)), -math.cos(r(trunk))]) + [ahead * 0.3, 0]
    ear = sh + 60 * np.array([math.sin(r(head)), -math.cos(r(head))])
    vals = dict(shoulder=sh, elbow=sh + [4, 90], wrist=sh + [6, 170], hip=hip_p, knee=knee_p, ankle=an,
                heel=an + [-15, 20], toe=an + [55, 20])
    pts = np.zeros((33, 2))
    vis = np.full(33, 0.95)
    for k, v in vals.items():
        pts[LEFT[k]], pts[RIGHT[k]] = v, v + [3, 0]
        vis[RIGHT[k]] = 0.3
    pts[7], pts[8], pts[0] = ear, ear + [3, 0], ear + [18, 4]
    for k, w in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):      # hands at the wrists
        pts[k] = pts[w] + [0, 15]
    if facing < 0:
        pts[:, 0] = 2 * x - pts[:, 0]
    return pts, vis


def roll(pts, deg):
    """The same picture from a webcam turned by deg degrees."""
    return rotate(pts, deg, np.array([640.0, 400.0]))


def bent_feet(pts, deg):
    """The feet line tilted by deg degrees and nothing else, as a wide lens does near the bottom edge."""
    q = pts.copy()
    feet = [27, 28, 29, 30, 31, 32]
    q[feet] = rotate(q[feet], deg, q[feet].mean(axis=0))
    return q


def mirror(pts):
    """Back to the camera: the person's left side is now on the image left."""
    q = pts.copy()
    q[:, 0] = 1280 - q[:, 0]
    return q


SCALE = 0.67          # 3-4 m from a wide webcam at 720p: a person about 320 px tall, not 480


def swap_sides(pts):
    """The left and right labels of the landmarks swapped, as the model may do seen from behind."""
    q = pts.copy()
    for k in LEFT:
        q[LEFT[k]], q[RIGHT[k]] = pts[RIGHT[k]], pts[LEFT[k]]
    q[7], q[8] = pts[8], pts[7]
    return q


def small(pts):
    return (pts - [640.0, 673.0]) * SCALE + [640.0, 673.0]


def feed(an, frames, t0=0.0, noise=2.0, seed=1, drift=0.0):
    """frames: list of (seconds, pts, vis), drawn smaller like a person far from the webcam.
    noise: jitter of the landmarks in pixels, half as much again on heels and toes (the least steady).
    drift: degrees per second the shoulders keep turning (someone who never settles)."""
    rng = np.random.default_rng(seed)
    sigma = np.full((33, 1), noise)
    sigma[27:33] = noise * 1.5
    t, states = t0, []
    for secs, pts, vis in frames:
        base = small(pts)
        for _ in range(int(secs * FPS)):
            q = base + rng.normal(0, 1, base.shape) * sigma
            if drift:
                q[[11, 12]] = rotate(q[[11, 12]], drift * (t - t0), q[[11, 12]].mean(axis=0))
            states.append(an.update(q, vis, t))
            t += 1 / FPS
    return t, states


def only(step_key, frames, **kw):
    """Run just one test of the check and return its rows of the report."""
    an = P.PostureAnalyzer()
    an.frame_w = 1280
    an.i = [s["key"] for s in P.STEPS].index(step_key)
    t, states = feed(an, frames, **kw)
    if an.i == [s["key"] for s in P.STEPS].index(step_key):     # not finished: skip it to read what there is
        an.skip(1, t)
    return {r["key"]: r for r in an.rows[step_key]}, states


def test_front():
    rows, _ = only("fronte", [(22, *front())])
    assert all(r["level"] == "ok" for r in rows.values()), rows
    base = only("fronte", [(22, *front(sh=9))])[0]["spalle"]
    assert base["level"] == "marcato" and "sinistra" in base["text"], base
    four = only("fronte", [(22, *front(sh=7))])[0]["spalle"]               # 4 degrees, far and shaky
    assert four["level"] != "ok" and "sinistra" in four["text"] and abs(four["value"] - 4.0) < 1.0, four
    print("spalle:", base["text"])
    for name, (pts, vis) in (("piedi piegati dalla lente", (bent_feet(front(sh=9)[0], -3), front()[1])),
                             ("a destra nell'immagine", front(sh=9, x0=850)),
                             ("di spalle", (mirror(front(sh=9)[0]), front()[1]))):
        r = only("fronte", [(22, pts, vis)])[0]["spalle"]
        assert r["level"] == base["level"] and "sinistra" in r["text"] and abs(r["value"] - base["value"]) < 0.6, \
            (name, r, base)
    r = only("fronte", [(22, *front(sh=-9))])[0]["spalle"]
    assert "destra" in r["text"], r
    rows = only("fronte", [(22, *front(head=6, hip=-7, shift=-30))])[0]
    assert "spalla sinistra" in rows["testa_lato"]["text"] and rows["testa_lato"]["level"] != "ok", rows["testa_lato"]
    assert "Anca destra" in rows["bacino_fronte"]["text"], rows["bacino_fronte"]
    assert rows["peso"]["level"] != "ok" and "destra" in rows["peso"]["text"], rows["peso"]
    print("testa:", rows["testa_lato"]["text"], "| bacino:", rows["bacino_fronte"]["text"], "| peso:",
          rows["peso"]["text"])


def test_front_feet_not_aligned():
    """Found on the real webcam: the wide lens bends the feet line by 2-3 degrees near the bottom edge while
    the body is level. And one foot a little ahead. Neither may turn into a shoulder or hip verdict."""
    for name, pts in (("lente", bent_feet(front()[0], -3)), ("piede avanti", front(heel=6)[0])):
        rows = only("fronte", [(22, pts, front()[1])])[0]
        assert rows["spalle"]["level"] == "ok" and rows["bacino_fronte"]["level"] == "ok", (name, rows)
    print("piedi piegati dalla lente o un piede avanti: spalle e bacino restano dritti")


def front_back(fr_pts, bk_pts, vis, side_pts=None, secs=(22, 16)):
    """Stand facing the webcam, then with the back to it, (then side on): rows of the report."""
    an = P.PostureAnalyzer()
    an.frame_w = 1280
    t, _ = feed(an, [(secs[0], fr_pts, vis)])
    t, _ = feed(an, [(secs[1], bk_pts, vis)], t)
    assert an.i == 2 and an.roll is not None, (an.i, an.roll)
    rows = {r["key"]: r for r in an.rows["fronte"]}
    if side_pts is not None:
        while an.step["key"] != "lato":
            an.skip(1, t)
            t, _ = feed(an, [(0.1, *front())], t)
        t, _ = feed(an, [(22, *side_pts)], t)
        rows.update({r["key"]: r for r in an.rows["lato"]})
    return rows, an.roll


def test_tilted_webcam():
    """The webcam does not stand level: turning round once takes its tilt out, also from the side test."""
    vis = front()[1]
    for deg in (3.0, -4.0):
        for name, back in (("etichette giuste", lambda q: q), ("etichette scambiate da dietro", swap_sides)):
            rows, r = front_back(roll(front()[0], deg), back(roll(mirror(front()[0]), deg)), vis)
            assert all(rows[k]["level"] == "ok" for k in ("spalle", "bacino_fronte", "testa_lato")), (deg, name, rows)
            assert abs(abs(r) - abs(deg)) < 0.8, (deg, name, r)
            rows, _ = front_back(roll(front(sh=7)[0], deg), back(roll(mirror(front(sh=7)[0]), deg)), vis)
            sp = rows["spalle"]
            assert "sinistra" in sp["text"] and abs(sp["value"] - 4.0) < 1.0 and "webcam" not in sp["text"], \
                (deg, name, sp)
    rows, _ = only("fronte", [(22, roll(front()[0], 3.0), vis)])          # no turning round: tilt is not removed
    assert rows["spalle"]["level"] != "ok" and P.CAVEAT in rows["spalle"]["text"], rows["spalle"]
    hidden = vis.copy()
    hidden[[7, 8]] = 0.2                                                  # ears not seen from behind
    an = P.PostureAnalyzer()
    an.frame_w = 1280
    tt, _ = feed(an, [(22, roll(front(head=8)[0], 3.0), vis)])
    feed(an, [(16, roll(mirror(front(head=8)[0]), 3.0), hidden)], tt)
    hd = {r["key"]: r for r in an.rows["fronte"]}["testa_lato"]
    assert abs(hd["value"] - math.degrees(math.atan(8 / 44))) < 1.2 and P.CAVEAT not in hd["text"], hd
    rows, _ = only("lato", [(22, *side())])
    assert P.CAVEAT in rows["busto"]["text"] and P.CAVEAT in rows["testa"]["text"], rows
    sp, sv = side(head=8, trunk=0)
    rows, r = front_back(roll(front()[0], 3.0), roll(mirror(front()[0]), 3.0), vis, (roll(sp, 3.0), sv))
    level = only("lato", [(22, sp, sv)])[0]["busto"]["value"]                # the same body, webcam level
    assert rows["busto"]["level"] == "ok" and abs(rows["busto"]["value"] - level) < 0.8, (rows["busto"], level)
    assert abs(rows["testa"]["value"] - 8) < 2, rows["testa"]
    plain = only("lato", [(22, roll(sp, 3.0), sv)])[0]["busto"]["value"]
    assert abs(plain - level) > 2, "without turning round the tilt must show, or this test checks nothing"
    print(f"webcam storta: tolta girandosi (stimata {r:+.1f}°), anche di lato: busto {rows['busto']['value']:+.1f}° "
          f"invece di {plain:+.1f}°")


def test_not_measured():
    pts, vis = front(sh=9)
    vis = vis.copy()
    vis[[29, 30]] = 0.2                                          # heels hidden
    rows, states = only("fronte", [(20, pts, vis)])
    assert rows["spalle"]["level"] == "nd", rows["spalle"]
    assert any("piedi" in s["tip"] for s in states)
    rows, _ = only("fronte", [(20, *front(sh=9))], drift=0.6)   # never settles: the halves disagree
    assert rows["spalle"]["level"] == "nd", rows["spalle"]
    rows, _ = only("fronte", [(20, *front())], noise=4.0)       # very shaky points, but a long steady median
    assert rows["spalle"]["level"] == "ok", rows["spalle"]
    print("piedi nascosti o spalle che girano: non misurato; punti molto instabili ma fermo: misurato")


def test_one_leg():
    rows, states = only("gamba_sx", [(5, *front()), (12, *front(lift="R")), (4, *front())])
    r = rows["gamba_sx"]
    assert abs(r["value"] - 12) < 0.7, r
    assert any(s["event"] == "step_done" for s in states)
    rows, _ = only("gamba_dx", [(5, *front()), (40, *front(lift="L"))])
    assert rows["gamba_dx"]["value"] == P.HOLD_MAX and rows["gamba_dx"]["level"] == "ok", rows["gamba_dx"]
    rows, states = only("gamba_sx", [(5, *front()), (3, *front(lift="L")), (2, *front())])
    assert any("altro piede" in s["tip"] for s in states), "wrong foot raised must be said"
    print("su una gamba:", r["text"], "|", rows.get("gamba_sx", {}).get("text"))


def test_squat():
    def squats(knee_in=0.0, hip_shift=0.0):
        fr = [(6, *front())]
        for _ in range(5):
            for u in list(np.linspace(0, 1, 12)) + list(np.linspace(1, 0, 12)):
                fr.append((1 / FPS * 3, *front(depth=u, knee_in=knee_in, hip_shift=hip_shift)))
            fr.append((0.5, *front()))
        return fr
    rows, _ = only("squat", squats())
    assert rows["squat_ginocchia"]["level"] == "ok" and rows["squat_bacino"]["level"] == "ok", rows
    rows, _ = only("squat", squats(knee_in=12, hip_shift=-12))
    assert rows["squat_ginocchia"]["level"] == "marcato", rows["squat_ginocchia"]
    assert "destra" in rows["squat_bacino"]["text"], rows["squat_bacino"]
    print("squat:", rows["squat_ginocchia"]["text"], "|", rows["squat_bacino"]["text"])


def test_side():
    rows, _ = only("lato", [(22, *side())])
    assert all(r["level"] == "ok" for r in rows.values()), rows
    for facing in (1, -1):
        rows, _ = only("lato", [(22, *side(head=32, trunk=-8, pelvis=25, knee=-12, facing=facing))])
        assert rows["testa"]["level"] == "marcato", (facing, rows["testa"])
        assert "indietro" in rows["busto"]["text"], (facing, rows["busto"])
        assert "in avanti" in rows["bacino"]["text"], (facing, rows["bacino"])
        assert "iperestensione" in rows["ginocchia"]["text"], (facing, rows["ginocchia"])
    r = only("lato", [(22, *side(head=32))])[0]["testa"]
    assert r["level"] == "marcato" and abs(r["value"] - 32) < 2, r
    rows, _ = only("lato", [(8, *side(head=40, trunk=10)), (22, *side())])     # settling in the first seconds
    assert rows["testa"]["level"] == "ok" and rows["busto"]["level"] == "ok", rows
    an = P.PostureAnalyzer()                                                   # feet on the bottom edge
    an.set_frame(1280, 690)
    an.i = len(P.STEPS) - 1
    t, _ = feed(an, [(22, *side())])
    an.skip(1, t) if not an.finished else None
    assert "bordo" in {r["key"]: r for r in an.rows["lato"]}["appoggio"]["text"]
    rows, _ = only("lato", [(22, *side(ahead=-12))])
    assert "talloni" in rows["appoggio"]["text"], rows["appoggio"]
    rows, _ = only("lato", [(22, *side(ahead=40))])
    assert "avampiedi" in rows["appoggio"]["text"], rows["appoggio"]
    _, states = only("lato", [(10, *side(x=150))])
    assert any("centro" in s["tip"] for s in states), "off-centre must be said"
    print("di lato: testa, busto, bacino, ginocchia e appoggio trovati da tutti e due i lati")


def full_run(an, t0=0.0, sh=0.0):
    """All the tests in a row, as a person would do them."""
    fr = [(24, *front(sh=sh)), (18, mirror(front(sh=sh)[0]), front()[1])]
    for _ in range(5):
        for u in list(np.linspace(0, 1, 12)) + list(np.linspace(1, 0, 12)):
            fr.append((1 / FPS * 3, *front(depth=u)))
        fr.append((0.5, *front()))
    fr += [(6, *front()), (20, *front(lift="R")), (2, *front()), (6, *front()), (31, *front(lift="L")),
           (2, *front()), (26, *side())]
    return feed(an, fr, t0)


def test_full(folder):
    an = P.PostureAnalyzer()
    an.frame_w = 1280
    t, states = full_run(an, sh=9)
    events = [s["event"] for s in states if s["event"]]
    assert events == ["step_done"] * 5 + ["routine_done"], events
    rep = states[-1]["report"]
    assert rep and rep["measured"] >= 10, rep
    keys = [r["key"] for r in rep["rows"]]
    assert keys[:2] == ["spalle", "bacino_fronte"] and "gambe" in keys and keys[-1] == "appoggio", keys
    assert "Spalle forti" in rep["advice"], rep["advice"]
    path = P.save(rep, folder)
    assert path and P.last(folder)["risultati"][0]["chiave"] == "spalle"
    an2 = P.PostureAnalyzer(previous=P.last(folder))           # a second check, now with level shoulders
    an2.frame_w = 1280
    _, states2 = full_run(an2)
    rep2 = states2[-1]["report"]
    sp = next(r for r in rep2["rows"] if r["key"] == "spalle")
    assert sp["level"] == "ok" and abs(sp["before"] - 5.1) < 0.6, sp
    assert sp["before_level"] == "marcato", sp
    P.save(rep2, folder)
    with open(path, encoding="utf-8") as f:
        assert len(json.load(f)["valutazioni"]) == 2
    with open(path, "w", encoding="utf-8") as f:
        f.write("{rotto")
    P.save(rep2, folder)
    assert any(n.endswith(".rotto") for n in os.listdir(folder)), "a broken file must be kept aside"
    assert P.save(dict(rows=[], advice=[], height_cm=175, measured=0), folder) is None
    an3 = P.PostureAnalyzer()                                  # the side test skipped with the button
    an3.frame_w = 1280
    fr = [(24, *front())]
    t, _ = feed(an3, fr)
    for _ in range(len(P.STEPS) - 1):
        an3.skip(1, t)
        t, st3 = feed(an3, [(0.2, *front())], t)
    assert an3.finished and any(s["event"] == "routine_done" for s in st3), [s["event"] for s in st3]
    print(f"valutazione completa: {rep['measured']} misure, consigli {rep['advice']}, confronto con la volta prima ok")
    return states


if __name__ == "__main__":
    test_front()
    test_front_feet_not_aligned()
    test_tilted_webcam()
    test_not_measured()
    test_one_leg()
    test_squat()
    test_side()
    with tempfile.TemporaryDirectory() as d:
        states = test_full(d)
    print("tutto ok")


def shots(states):
    """Pictures of the app during the check and at the end, to look at."""
    import cv2
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    import app as A
    from overlay import draw_overlay
    qa = QApplication.instance() or QApplication(sys.argv)
    win = A.MainWindow()
    win.resize(1640, 940)
    win.select(P.KEY)
    assert win.btn_routine.text() == "Valutazione della postura" and win.btn_next.text() == "Salta la prova"
    win.show()
    qa.processEvents()
    win.grab().save("test_postura_vuoto.png")
    picks = [next(s for s in states if s["tracked"] and s["frac"] > 0.5 and s["step"]["key"] == "fronte"),
             next(s for s in states if s["tracked"] and s["step"]["key"] == "dietro" and s["frac"] > 0.5),
             next(s for s in states if s["tracked"] and s["step"]["key"] == "gamba_sx" and s["frac"] > 0.3),
             next(s for s in states if s["tracked"] and s["step"]["key"] == "lato" and s["frac"] > 0.4),
             states[-1]]
    for n, st in enumerate(picks):
        frame = np.full((720, 1280, 3), 60, np.uint8)
        draw_overlay(frame, st)
        img = QImage(frame.data, 1280, 720, 3 * 1280, QImage.Format.Format_BGR888).copy()
        win._live = False                              # pictures only: nothing is saved
        win.on_frame(img, dict(st, event=None))
        qa.processEvents()
        win.grab().save(f"test_postura_{n}.png")
    win.close()
    print("salvate le immagini test_postura_*.png")


if __name__ == "__main__" and "--shot" in sys.argv:
    shots(states)
