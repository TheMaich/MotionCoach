"""Two-webcam calibration on a simulated person seen by two simulated webcams placed like the real room:
main webcam in front and higher, phone on the side at about 90 degrees, both aimed at the person.
The side webcam arrives 120 ms late, swaps left and right on some frames and has noisier points.

    python test_duecam.py
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import os
import sys
import tempfile
import warnings

import numpy as np

import duecam as D

warnings.filterwarnings("ignore", category=RuntimeWarning)
H = 1.75


def body(t, x=0.0, z=0.0, squat=0.0, arms=0.0, yaw=0.0, fwd=0.0):
    """33 landmarks in metres, world y up, the person facing -z (towards the main webcam)."""
    P = np.zeros((33, 3))
    ts, tt = math.radians(35) * squat, math.radians(80) * squat
    for side, (ank, kn, hp, heel, toe) in ((-1, (27, 25, 23, 29, 31)), (1, (28, 26, 24, 30, 32))):
        a = np.array([0.12 * side, 0.08, 0.0])
        k = a + 0.42 * np.array([0, math.cos(ts), -math.sin(ts)])
        h = k + 0.43 * np.array([0, math.cos(tt), math.sin(tt)])
        h[0] = 0.10 * side
        P[ank], P[kn], P[hp] = a, k, h
        P[heel] = a + [0, -0.05, 0.06]
        P[toe] = a + [0, -0.06, -0.16]
    hip = (P[23] + P[24]) / 2
    lean = math.radians(30) * squat
    up = np.array([0, math.cos(lean), -math.sin(lean)])
    sh = hip + 0.52 * up
    for side, (s, e, w, hands) in ((-1, (11, 13, 15, (17, 19, 21))), (1, (12, 14, 16, (18, 20, 22)))):
        P[s] = sh + [0.19 * side, 0, 0]
        phi = math.pi * 0.95 * arms
        d = np.array([side * math.sin(phi), -math.cos(phi), 0.0])
        if fwd:
            phi = math.pi * 0.5 * fwd
            d = np.array([0.0, -math.cos(phi), -math.sin(phi)])
        P[e] = P[s] + 0.30 * d
        P[w] = P[e] + 0.27 * d
        for n, j in enumerate(hands):
            P[j] = P[w] + 0.07 * d + [0.02 * (n - 1) * side, 0, -0.02]
    ear = sh + 0.165 * up
    P[7], P[8] = ear + [-0.075, 0, 0], ear + [0.075, 0, 0]
    face = ear + [0, 0.02, -0.10]
    P[0] = face
    for n, j in enumerate((1, 2, 3)):
        P[j] = face + [-0.015 - 0.015 * n, 0.04, 0.01]
    for n, j in enumerate((4, 5, 6)):
        P[j] = face + [0.015 + 0.015 * n, 0.04, 0.01]
    P[9], P[10] = face + [-0.025, -0.05, 0.01], face + [0.025, -0.05, 0.01]
    c, s = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return P @ Ry.T + [x, 0, z]


ORDER = ["lato", "avanti", "braccia_lato", "braccia_avanti", "ruota", "squat"]


def moves(key, lt):
    """The pose parameters while doing one of the calibration moves, lt seconds after starting it."""
    if lt % 6 > 5:                            # a pause now and then
        lt = math.floor(lt)
    wave = lambda T: max(0.0, math.sin(2 * math.pi * lt / T))
    out = dict(yaw=0.08 * math.sin(lt))
    if key == "lato":
        out["x"] = 0.35 * math.sin(2 * math.pi * lt / 9.0)
    elif key == "avanti":
        out["z"] = 0.35 * math.sin(2 * math.pi * lt / 8.0)
    elif key == "braccia_lato":
        out["arms"] = wave(5.0)
    elif key == "braccia_avanti":
        out["fwd"] = wave(5.0)
    elif key == "ruota":
        out["yaw"] = 0.7 * math.sin(2 * math.pi * lt / 7.0)
    elif key == "squat":
        out["squat"] = 0.8 * wave(4.0) ** 2
    return out


def program(t, each=10.0):
    """All the moves one after the other, `each` seconds each."""
    i = int(t // each)
    return moves(ORDER[i % len(ORDER)], t - i * each)


def look_at(C, T):
    z = np.asarray(T, float) - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])


class Cam:
    def __init__(self, C, T, f, size):
        self.C, self.R, self.f = np.array(C, float), look_at(np.array(C, float), T), f
        self.size = size
        self.c = np.array(size, float) / 2

    def project(self, P):
        X = (P - self.C) @ self.R.T
        return self.f * X[:, :2] / X[:, 2:3] + self.c, X


def simulate(seconds=62.0, delay=0.12, swap_rate=0.15, noise=(2.0, 3.0), seed=1, f=(900.0, 930.0),
             side_C=(2.3, 1.0, 0.1), prog=None):
    prog = prog or program
    rng = np.random.default_rng(seed)
    main = Cam((0.1, 1.45, -2.9), (0, 0.95, 0), f[0], (1280, 720))
    side = Cam(side_C, (0, 0.95, 0), f[1], (720, 1280))
    M, S = [], []
    t = 0.0
    while t < seconds:
        P = body(t, **prog(t))
        p, _ = main.project(P)
        M.append((t + rng.normal(0, 0.003), p + rng.normal(0, noise[0], p.shape), np.full(33, 0.9)))
        t += 1 / 28 + rng.normal(0, 0.002)
    t = 0.013
    while t < seconds:
        P = body(t, **prog(t))
        p, X = side.project(P)
        far = X[:, 2] > np.median(X[:, 2])            # the side away from the phone is less precise
        p = p + rng.normal(0, noise[1], p.shape) + far[:, None] * rng.normal(0, 3.0, p.shape)
        if rng.random() < swap_rate:
            p = p[D.SWAP]
        S.append((t + delay + rng.normal(0, 0.004), p, np.full(33, 0.9)))
        t += 1 / 30 + rng.normal(0, 0.002)
    R = side.R @ main.R.T
    tt = side.R @ (main.C - side.C)
    return M, S, main, side, R, tt


def angle(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def check(name, ok, detail=""):
    print(f"{'ok ' if ok else 'NO '} {name} {detail}")
    if not ok:
        check.failed += 1


check.failed = 0


def test_sample_at():
    s = [(0.0, np.zeros((33, 2)), np.ones(33)), (0.04, np.ones((33, 2)), np.ones(33) * 0.5)]
    times = [0.0, 0.04]
    p, v = D.sample_at(s, times, 0.01)
    check("interpolazione", abs(p[0, 0] - 0.25) < 1e-9 and v[0] == 0.5)
    check("fuori dai campioni", D.sample_at(s, times, 0.2) is None and D.sample_at(s, times, -0.1) is None)
    gap = [(0.0, np.zeros((33, 2)), np.ones(33)), (0.5, np.ones((33, 2)), np.ones(33))]
    check("buco troppo lungo", D.sample_at(gap, [0.0, 0.5], 0.25) is None)


def test_offset():
    M, S, *_ = simulate(seconds=40, delay=0.12)
    off, clear = D.estimate_offset(M, S)
    check("ritardo trovato", abs(off - 0.12) < 0.02, f"{off * 1000:.0f} ms, chiarezza {clear:.2f}")
    M, S, *_ = simulate(seconds=40, delay=-0.05, seed=3)
    off, _ = D.estimate_offset(M, S)
    check("ritardo negativo", abs(off + 0.05) < 0.02, f"{off * 1000:.0f} ms")


def run_solve(label, **kw):
    M, S, main, side, R, t = simulate(**kw)
    cal = D.solve(M, S, main.size, side.size, H * 100, log=lambda s: print("     ", s))
    Re = np.array(cal["R"])
    te = np.array(cal["t"])
    r_err = angle(Re @ R.T)
    d_err = math.degrees(math.acos(np.clip(te @ t / np.linalg.norm(te) / np.linalg.norm(t), -1, 1)))
    f1, f2 = cal["main"]["f"], cal["side"]["f"]
    fe = (kw.get("f") or (900.0, 930.0))
    dist = np.linalg.norm(t)
    print(f"   {label}: rotazione {r_err:.2f}°, direzione {d_err:.2f}°, f {f1:.0f}/{f2:.0f} (vere {fe[0]:.0f}/{fe[1]:.0f}),"
          f" distanza {cal['distanza_m']:.2f} m (vera {dist:.2f}), ritardo {cal['ritardo_s'] * 1000:.0f} ms,"
          f" errore {cal['errore_px']}, ossa ±{cal['variazione_ossa_cm']} cm, scambiati {cal['scambiati']:.0%}")
    check(f"{label}: rotazione", r_err < 2.0)
    check(f"{label}: direzione", d_err < 3.0)
    check(f"{label}: focali", abs(f1 / fe[0] - 1) < 0.06 and abs(f2 / fe[1] - 1) < 0.06)
    check(f"{label}: distanza", abs(cal["distanza_m"] / dist - 1) < 0.08)
    check(f"{label}: buona", cal["buona"])
    bones = cal["ossa"]
    check(f"{label}: coscia", abs(bones["coscia"]["cm"] - 43) < 4, f"{bones['coscia']['cm']} cm")
    check(f"{label}: avambraccio", abs(bones["avambraccio"]["cm"] - 27) < 3, f"{bones['avambraccio']['cm']} cm")
    return cal, M, S, main, side


def test_solve():
    cal, M, S, main, side = run_solve("stanza")
    # 3D from the calibration: a standing pose comes back with the right height
    P = body(0.0)
    p1, _ = main.project(P)
    p2, _ = side.project(P)
    X = D.triangulate(cal, p1, p2)
    tall = np.linalg.norm((X[7] + X[8]) / 2 - (X[29] + X[30]) / 2)
    true = np.linalg.norm((P[7] + P[8]) / 2 - (P[29] + P[30]) / 2)
    check("altezza ricostruita", abs(tall / true - 1) < 0.05, f"{tall:.3f} m, vera {true:.3f}")
    run_solve("focali diverse", f=(1100.0, 780.0), seed=4)
    run_solve("telefono più vicino", side_C=(1.7, 0.8, -0.3), seed=5)
    run_solve("niente scambi, ritardo 0", swap_rate=0.0, delay=0.0, seed=6)


def test_too_little():
    M, S, main, side, *_ = simulate(seconds=4)
    try:
        D.solve(M, S, main.size, side.size, 175)
        check("pochi dati rifiutati", False)
    except D.CalibError as e:
        check("pochi dati rifiutati", "pochi" in str(e).lower())


def test_collector():
    """A simulated person who does what the tips say, until the collection is done; then the
    calibration from what was collected."""
    rng = np.random.default_rng(7)
    main = Cam((0.1, 1.45, -2.9), (0, 0.95, 0), 900.0, (1280, 720))
    side = Cam((2.3, 1.0, 0.1), (0, 0.95, 0), 930.0, (720, 1280))
    col = D.Collector(main.size)
    timeline = [(0.0, "lato")]

    def prog(t):
        start, key = [x for x in timeline if x[0] <= t][-1]
        return moves(key, t - start)

    t_main, t_side, pending, tips, st = 0.0, 0.013, [], [], None
    while t_main < 300:
        while t_side <= t_main:
            P = body(t_side, **prog(t_side))
            p, _ = side.project(P)
            pending.append((t_side + 0.12, p + rng.normal(0, 3.0, p.shape), np.full(33, 0.9)))
            t_side += 1 / 30
        for x in [x for x in pending if x[0] <= t_main]:
            col.add_side(*x)
        pending = [x for x in pending if x[0] > t_main]
        P = body(t_main, **prog(t_main))
        p, _ = main.project(P)
        col.add_main(t_main, p + rng.normal(0, 2.0, p.shape), np.full(33, 0.9))
        t_main += 1 / 28
        if round(t_main * 28) % 7 == 0:
            st = col.status(t_main)
            tips.append(st["tip"])
            if st["key"] != timeline[-1][1]:
                timeline.append((t_main, st["key"]))
            if st["done"]:
                break
    keys = [k for _, k in timeline]
    check("raccolta finisce", st["done"] and keys[-1] == "fine", f"in {t_main:.0f} s, {st['good']} momenti")
    check("tutte le mosse riconosciute", keys == ORDER + ["fine"], str([round(a) for a, _ in timeline]))
    check("nessuna mossa per tempo scaduto",
          all(b - a < D.Collector.PHASE_LIMIT - 1 for (a, _), (b, _) in zip(timeline, timeline[1:])))
    check("chiede le braccia in avanti", any("davanti" in x for x in tips))
    cal = D.solve(col.main, col.side, main.size, side.size, H * 100, log=lambda s: print("     ", s))
    R = side.R @ main.R.T
    check("calibrazione dalla raccolta", angle(np.array(cal["R"]) @ R.T) < 2.5 and cal["buona"],
          f"rotazione {angle(np.array(cal['R']) @ R.T):.2f}°, f {cal['main']['f']:.0f}/{cal['side']['f']:.0f}")
    # the side webcam loses the person: the tip says so
    col2 = D.Collector(main.size)
    for k in range(80):
        col2.add_main(k / 28, p, np.full(33, 0.9))
    st = col2.status(79 / 28)
    check("dice che la vista di lato non vede", "lato" in st["tip"] and st["good"] == 0)


def test_save_load():
    M, S, main, side, *_ = simulate(seconds=30, seed=8)
    cal = D.solve(M, S, main.size, side.size, 175)
    with tempfile.TemporaryDirectory() as d:
        D.save(cal, d, 0, 1)
        back = D.load(d, 0, 1)
        check("salvata e riletta", back is not None and back["R"] == cal["R"])
        check("altre webcam: niente", D.load(d, 1, 0) is None)
        check("misure giuste", D.fits(back, (1280, 720), (720, 1280)))
        check("misure cambiate", not D.fits(back, (720, 1280), (1280, 720)))
        check("descrizione", D.describe(back).startswith("Calibrate il"), D.describe(back))
        with open(os.path.join(d, D.FILE_NAME), "w") as f:
            f.write("{rotto")
        check("file rotto", D.load(d, 0, 1) is None)
    check("niente calibrazione", D.describe(None) == "Non ancora calibrate")


if __name__ == "__main__":
    test_sample_at()
    test_offset()
    test_too_little()
    test_collector()
    test_save_load()
    test_solve()
    print("FALLITI:", check.failed if check.failed else "nessuno")
    sys.exit(1 if check.failed else 0)
