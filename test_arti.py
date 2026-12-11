"""Arms and hands kept steady (arti.LimbGuard) and the dumbbell found in the hand, without a camera.

A drawn person curls one arm and lifts the other to the side. The landmarks get the faults the pose
model makes with fast arms, raised arms and a weight in the hand: jumps, a wrist it cannot see,
the two arms swapped, a forearm longer than the arm. The guard must remove most of the error and
leave clean, fast movement alone.

    python test_arti.py
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import sys

import numpy as np

import arti

FPS = 30.0
FAILS = []


def check(name, ok, info=""):
    print(("ok  " if ok else "NO  ") + name, info)
    if not ok:
        FAILS.append(name)


def body(t, speed=1.0, side=False):
    """33 landmarks: left arm curls, right arm lifts to the side; upper arm 120 px, forearm 110 px.
    side=True: seen from the side, the two shoulders almost one on the other and the right arm hanging."""
    p = np.zeros((33, 2))
    p[11], p[12] = ((642, 300), (638, 302)) if side else ((700, 300), (580, 300))
    p[23], p[24] = (690, 520), (590, 520)
    p[25], p[26], p[27], p[28] = (690, 650), (590, 650), (690, 780), (590, 780)
    p[0] = (640, 220)
    p[7], p[8] = (662, 215), (618, 215)
    c = 0.5 * (1 - math.cos(2 * math.pi * t * 0.5 * speed))           # 0..1, one repetition every 2 s
    # left: upper arm down, forearm from down (0) to up (about 130 degrees)
    p[13] = p[11] + (0, 120)
    a = math.radians(-90 - 130 * c)                                      # image y grows downwards
    p[15] = p[13] + 110 * np.array([math.cos(a + math.pi), -math.sin(a + math.pi)])
    # right: straight arm from down to the side
    b = math.radians(0 if side else 85 * c)
    d = np.array([-math.sin(b), math.cos(b)])
    p[14] = p[12] + 120 * d
    p[16] = p[14] + 110 * d
    for el, wr, pinky, index, thumb in ((13, 15, 17, 19, 21), (14, 16, 18, 20, 22)):
        f = (p[wr] - p[el]) / np.linalg.norm(p[wr] - p[el])
        n = np.array([-f[1], f[0]])
        p[pinky] = p[wr] + f * 34 - n * 14
        p[index] = p[wr] + f * 36 + n * 14
        p[thumb] = p[wr] + f * 20 + n * 18
    vis = np.full(33, 0.95)
    return p, vis


ARM = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]


def closer(t):
    """From the sixth second the person walks towards the webcam: half as big again in two seconds."""
    return 1.0 + 0.5 * float(np.clip((t - 6.0) / 2.0, 0.0, 1.0))


def run(faults, seconds=12.0, speed=1.0, seed=3, side=False, scale=None, noise=1.0):
    """Returns the mean and the worst error of the arm points, raw and after the guard, from the
    third second on (the guard first learns the arm lengths)."""
    rng = np.random.default_rng(seed)
    g = arti.LimbGuard()
    raw_err, out_err = [], []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        truth, vis = body(t, speed, side)
        if scale:
            truth = (truth - (640, 780)) * scale(t) + (640, 780)
        p = truth + rng.normal(0, noise, truth.shape)
        v = vis.copy()
        p, v = faults(p, v, t, rng, truth)
        q, _ = g(p, v, t)
        if t >= 3.0:
            raw_err.append(np.linalg.norm(p[ARM] - truth[ARM], axis=1))
            out_err.append(np.linalg.norm(q[ARM] - truth[ARM], axis=1))
    raw_err, out_err = np.array(raw_err), np.array(out_err)
    return raw_err.mean(), out_err.mean(), raw_err.max(), np.percentile(out_err, 99), g


def clean(p, v, t, rng, truth):
    return p, v


def jumps(p, v, t, rng, truth):
    """Now and then a wrist or an elbow lands somewhere else for a frame, and the model is unsure."""
    if rng.random() < 0.12:
        j = rng.choice([13, 14, 15, 16])
        p[j] = p[j] + rng.normal(0, 160, 2)
        v[j] = 0.35
    return p, v


def dropouts(p, v, t, rng, truth):
    """The raised wrist disappears for a few frames at a time (behind the head, in the dumbbell)."""
    if (t % 2.0) > 1.0 and (t % 2.0) < 1.25:
        p[16] = p[16] + (0, 200)
        p[[18, 20, 22]] += (0, 200)
        v[[16, 18, 20, 22]] = 0.1
    return p, v


def swaps(p, v, t, rng, truth):
    """The two arms swapped for single frames."""
    if rng.random() < 0.08:
        p = p[arti.SWAP]
    return p, v


def flips(p, v, t, rng, truth):
    """The whole body swapped left for right, shoulders and hips too, for single frames."""
    if rng.random() < 0.08:
        p, v = p[arti.FLIP], v[arti.FLIP]
    return p, v


def unsure_long(p, v, t, rng, truth):
    """The model is unsure of the raised wrist for two seconds, but puts it in the right place."""
    if 5.0 < t < 7.0:
        v[[16, 18, 20, 22]] = 0.2
    return p, v


def long_arm(p, v, t, rng, truth):
    """The forearm comes out much longer than the arm, while the model says it is sure."""
    if rng.random() < 0.15:
        for el, wr, hand in ((13, 15, (17, 19, 21)), (14, 16, (18, 20, 22))):
            d = p[wr] - p[el]
            p[wr] += 0.7 * d
            p[list(hand)] += 0.7 * d
    return p, v


def test_faults():
    m0, m1, _, w1, g = run(clean)
    check("movimento pulito lasciato com'è", m1 < m0 * 1.15 + 0.3 and w1 < 8,
          f"errore medio {m0:.1f} -> {m1:.1f} px, peggiore {w1:.1f} px")
    lengths = (g.length("L", 11), g.length("L", 13))
    check("lunghezze imparate", abs(lengths[0] - 120) < 6 and abs(lengths[1] - 110) < 6,
          f"braccio {lengths[0]:.0f} px, avambraccio {lengths[1]:.0f} px")
    m0, m1, _, _, _ = run(clean, speed=2.5)
    check("movimento veloce non frenato", m1 < m0 * 1.15 + 0.3, f"errore medio {m0:.1f} -> {m1:.1f} px")
    for name, f, gain in (("salti di gomiti e polsi", jumps, 0.5), ("polso che sparisce", dropouts, 0.4),
                          ("braccia scambiate", swaps, 0.15), ("corpo intero scambiato", flips, 0.15),
                          ("avambraccio troppo lungo", long_arm, 0.5)):
        m0, m1, w0, w1, _ = run(f)
        check(f"{name}: errore ridotto", m1 < m0 * gain, f"errore medio {m0:.1f} -> {m1:.1f} px, "
              f"peggiore {w0:.0f} -> {w1:.0f} px (99%)")
    m0, m1, w0, w1, _ = run(long_arm, scale=closer)
    check("si avvicina alla webcam: braccia non accorciate", m1 < m0 * 0.5,
          f"errore medio {m0:.1f} -> {m1:.1f} px, peggiore {w1:.0f} px (99%)")
    m0, m1, w0, w1, _ = run(clean, scale=closer)
    check("si avvicina, movimento pulito lasciato com'è", m1 < m0 * 1.15 + 0.3 and w1 < 8,
          f"errore medio {m0:.1f} -> {m1:.1f} px, peggiore {w1:.1f} px")
    m0, m1, w0, w1, _ = run(clean, side=True, noise=3.0)
    check("di lato, braccia sovrapposte: nessuno scambio inventato", m1 < m0 * 1.15 + 0.3 and w1 < 15,
          f"errore medio {m0:.1f} -> {m1:.1f} px, peggiore {w1:.1f} px")
    m0, m1, w0, w1, _ = run(unsure_long)
    check("polso incerto a lungo: dopo mezzo secondo si crede al modello", m1 < m0 + 1.0 and w1 < 30,
          f"errore medio {m0:.1f} -> {m1:.1f} px, peggiore {w1:.0f} px (99%)")


def test_dumbbell():
    g = arti.LimbGuard()
    for i in range(90):
        p, v = body(i / FPS)
        g(p, v, i / FPS)
    p, v = body(1.0)                                  # curl at the top
    c, axis, half = g.grip(p, v, "L")
    knuckles = p[19] - p[17]
    cos = abs(float(np.dot(axis, knuckles / np.linalg.norm(knuckles))))
    check("manubrio lungo le nocche", cos > 0.95, f"cos {cos:.3f}")
    inside = np.linalg.norm(c - (p[15] + p[17] + p[19]) / 3) < 25
    check("manubrio nel pugno", inside, f"{np.round(c)} vs polso {np.round(p[15])}")
    check("lunghezza dal braccio", 50 < half < 90, f"{half:.0f} px")
    v2 = v.copy()
    v2[[17, 19]] = 0.1                                # knuckles not seen: across the forearm
    _, axis2, _ = g.grip(p, v2, "L")
    fore = (p[15] - p[13]) / np.linalg.norm(p[15] - p[13])
    check("senza nocche: di traverso all'avambraccio", abs(float(np.dot(axis2, fore))) < 0.6,
          f"cos {abs(float(np.dot(axis2, fore))):.2f}")
    one = dict(gear="un manubrio", kind="reps", asym="braccio")
    two = dict(gear="un manubrio", kind="reps", asym=None)
    none = dict(gear="", kind="reps", asym="braccio")
    check("un braccio: nella mano che lavora", arti.dumbbell(g, p, v, one, "L") is not None)
    check("senza attrezzo: niente manubrio", arti.dumbbell(g, p, v, none, "L") is None)
    check("mani lontane: non è un manubrio solo", arti.dumbbell(g, p, v, two, "-") is None)
    q = p.copy()                                      # goblet: both hands at the chest
    q[15], q[16] = (650, 380), (630, 380)
    for side, wr in (("L", 15), ("R", 16)):
        el = 13 if side == "L" else 14
        q[el] = q[wr] + (0 if side == "L" else 0, 100)
        hand = (17, 19, 21) if side == "L" else (18, 20, 22)
        q[list(hand)] = q[wr] + (0, -20)
    gob = arti.dumbbell(g, q, v, two, "-")
    check("goblet: in verticale tra le mani", gob is not None and abs(gob[1][1]) > 0.99,
          "" if gob is None else f"asse {np.round(gob[1], 2)}")


def test_ghost():
    import overlay
    a, seen = overlay.GHOST_SEEN, []
    for i in range(30):                     # one second in position, then one second out of it
        a = overlay.ghost_fade(a, i < 15, 1 / 30)
        seen.append(a)
    check("sagoma quasi invisibile in posizione", seen[14] < 0.12, f"{seen[14]:.2f}")
    check("sagoma di nuovo visibile fuori posizione", seen[-1] > 0.45, f"{seen[-1]:.2f}")
    check("passaggio graduale", 0.12 < seen[1] < 0.5, f"dopo un fotogramma {seen[1]:.2f}")


if __name__ == "__main__":
    print("braccia e mani:")
    test_faults()
    print("manubrio:")
    test_dumbbell()
    print("sagoma guida:")
    test_ghost()
    print("FALLITI:", ", ".join(FAILS) if FAILS else "nessuno")
    sys.exit(1 if FAILS else 0)
