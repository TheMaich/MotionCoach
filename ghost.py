"""Target figure ("ghost") for each pose, built from segment directions.

Canonical frame: hip centre at the origin, y pointing down.
  plane "front": the A side of the body is at +x.
  plane "side":  the person faces +x.
Limb angles are measured from straight down, positive towards +x
(0 = hanging down, 90 = horizontal towards +x, 180 = straight up).
The torso angle is measured from straight up, positive towards +x.
"""
import math

import numpy as np

import theme

PRAYER = dict(armA=(15, -140), armB=(-15, 140))
DOWN = dict(armA=(4, 2), armB=(-4, -2))


def _spec(plane, torso=0, legA=(0, 0), legB=(0, 0), armA=(4, 2), armB=(-4, -2), anchor="mid", adapt=None,
          weight=None):
    """adapt=(lo, hi): the torso angle follows the person's own, clipped to that range.
    weight: a dumbbell in the hand of arm A, lying ("h") or upright ("v")."""
    return dict(plane=plane, torso=torso, legA=legA, legB=legB, armA=armA, armB=armB, anchor=anchor,
                adapt=adapt, weight=weight)


def _both(plane, leg, arm, **kw):
    return _spec(plane, legA=leg, legB=leg, armA=arm, armB=arm, **kw)


SPECS = {
    "montagna": _spec("front"),
    "braccia_alto": _spec("front", armA=(176, 178), armB=(-176, -178)),
    "albero": _spec("front", legA=(55, -72), anchor="B", **PRAYER),
    "sedia": _spec("side", torso=30, legA=(45, -25), legB=(45, -25), armA=(145, 145), armB=(145, 145)),
    "guerriero2": _spec("front", legA=(70, 0), legB="level", armA=(90, 90), armB=(-90, -90)),
    "guerriero1": _spec("side", legA=(70, 0), legB="level", armA=(178, 178), armB=(178, 178)),
    "triangolo": _spec("front", torso=65, legA=(30, 30), legB=(-30, -30), armA=(0, 0), armB=(180, 180),
                       adapt=(45, 80)),
    "dea": _spec("front", legA=(65, 0), legB=(-65, 0), **PRAYER),
    "mezza_piega": _spec("side", torso=90, armA=(0, 0), armB=(0, 0)),
    "piega_avanti": _spec("side", torso=135, armA=(0, 0), armB=(0, 0), adapt=(105, 165)),
    "laterale": _spec("front", torso=-22, armA=(205, 215), armB=(-6, -4)),
    "quadricipite": _spec("side", legA=(-5, -150), armA=(-25, -35), armB=(0, 0), anchor="B"),
    "affondo_laterale": _spec("front", torso=8, legA=(65, -5), legB="level", **PRAYER),
    "spalla": _spec("front", armA=(-90, -90), armB=(-10, 160)),
    "tricipite": _spec("front", armA=(175, -20), armB=(165, 110)),
    # dumbbell: the figure shows the far end of each repetition
    "db_squat": _both("side", (72, -22), (0, 125), torso=38, weight="v"),
    "db_stacco": _both("side", (22, -4), (-25, -25), torso=65, weight="h"),
    "db_lento": _spec("front", armA=(176, 178), weight="h"),
    "db_rematore": _spec("side", torso=55, legA=(18, -6), legB=(18, -6), armA=(-75, 15), armB=(12, 8),
                         weight="h"),
    "db_curl": _spec("side", armA=(0, 145), armB=(0, 0), weight="h"),
    "db_alzata_lat": _spec("front", armA=(90, 92), weight="v"),
    "db_alzata_front": _spec("side", armA=(90, 90), armB=(0, 0), weight="v"),

    # football warm-up: repetitions show their far end
    "jumping_jack": _spec("front", legA=(18, 18), legB=(-18, -18), armA=(160, 165), armB=(-160, -165)),
    "skip_alto": _spec("side", legA=(85, 5), armA=(-35, 20), armB=(40, 115), anchor="B"),
    "calciata": _spec("side", legA=(-5, -140), armA=(-35, 20), armB=(40, 115), anchor="B"),
    "affondo_alt": _spec("side", legA=(80, 0), legB=(-15, -85)),
    "polpaccio": _spec("side", torso=15, legA=(35, -10), legB="level", armA=(80, 85), armB=(80, 85)),
    "flessori": _spec("side", legA=(88, 0), legB=(-12, -88), armA=(10, 40), armB=(10, 40)),

    # shoulders and squats
    "tenuta_t": _spec("front", armA=(90, 90), armB=(-90, -90)),
    "tenuta_y": _spec("front", armA=(145, 145), armB=(-145, -145)),
    "plank": _both("side", (-66, -66), (0, 0), torso=66),
    "piegamenti": _both("side", (-75.5, -75.5), (-75, 0), torso=75.5),
    "squat": _both("side", (72, -22), (90, 90), torso=38),
    "squat_sumo": _spec("front", legA=(72, 0), legB=(-72, 0), **PRAYER),
    "squat_tenuta": _both("side", (72, -22), (90, 90), torso=38),

    # on the floor, seen from the side. Lying on the back: head towards -x (torso -90).
    # Lying face down: head towards +x (torso +90).
    "ginocchio_petto": _spec("side", torso=-90, legA=(-150, 90), legB=(90, 90), armA=(160, 110),
                             armB=(160, 110), anchor="B"),
    "femorale_supino": _spec("side", torso=-90, legA=(175, 175), legB=(90, 90), armA=(138, 138),
                             armB=(138, 138), anchor="B"),
    "seduto_avanti": _both("side", (90, 90), (56, 56), torso=55, adapt=(35, 85)),
    "bambino": _both("side", (35, -90), (71, 71), torso=110),
    "cane": _both("side", (-35, -35), (50, 50), torso=135),
    "cobra": _both("side", (-90, -90), (-40, 40), torso=35),
    "ponte": _both("side", (105, 10), (80, 85), torso=-105),
}

# proportions as a fraction of leg length, used when no person has been measured yet
DEFAULT_DIMS = dict(thigh=0.5, shin=0.5, torso=0.60, upper=0.34, fore=0.31)
DEFAULT_WIDTH = {"front": (0.21, 0.11), "side": (0.03, 0.02)}   # half shoulder, half hip

BONES = [("sh_A", "el_A"), ("el_A", "wr_A"), ("sh_B", "el_B"), ("el_B", "wr_B"),
         ("sh_A", "sh_B"), ("hip_A", "hip_B"), ("sh_A", "hip_A"), ("sh_B", "hip_B"),
         ("hip_A", "kn_A"), ("kn_A", "an_A"), ("hip_B", "kn_B"), ("kn_B", "an_B"),
         ("neck", "head")]


def _down(deg):
    r = math.radians(deg)
    return np.array([math.sin(r), math.cos(r)])


def build(key, dims, hsw, hhw, torso=None):
    """Canonical figure: dict of 2D points plus 'head_r', in the units of `dims`.
    `torso` overrides the torso angle of the spec (see adapt)."""
    sp = SPECS[key]
    T, S = dims["thigh"], dims["shin"]
    P = {"hip_A": np.array([hhw, 0.0]), "hip_B": np.array([-hhw, 0.0])}
    a, b = sp["legA"]
    P["kn_A"] = P["hip_A"] + T * _down(a)
    P["an_A"] = P["kn_A"] + S * _down(b)
    if sp["legB"] == "level":          # straight leg, as wide as needed to keep both feet on the floor
        ang = -math.degrees(math.acos(float(np.clip(P["an_A"][1] / (T + S), -1, 1))))
        a, b = ang, ang
    else:
        a, b = sp["legB"]
    P["kn_B"] = P["hip_B"] + T * _down(a)
    P["an_B"] = P["kn_B"] + S * _down(b)

    tr = math.radians(sp["torso"] if torso is None else torso)
    up = np.array([math.sin(tr), -math.cos(tr)])
    across = np.array([math.cos(tr), math.sin(tr)])
    neck = dims["torso"] * up
    P["neck"] = neck
    P["sh_A"], P["sh_B"] = neck + hsw * across, neck - hsw * across
    for n in "AB":
        a, b = sp["arm" + n]
        P["el_" + n] = P["sh_" + n] + dims["upper"] * _down(a)
        P["wr_" + n] = P["el_" + n] + dims["fore"] * _down(b)
    leg = T + S
    off = dims.get("head", 0.19 * leg)      # neck to the middle of the head
    P["head"] = neck + off * up
    P["head_r"] = 0.55 * off
    return P


def anchor_point(key, P):
    if SPECS[key]["anchor"] == "B":
        return P["an_B"].copy()
    return np.array([(P["an_A"][0] + P["an_B"][0]) / 2, max(P["an_A"][1], P["an_B"][1])])


def place(key, P, target, mirror):
    """Move the canonical figure so its anchor lands on `target` (pixels); mirror = +1 / -1."""
    g = anchor_point(key, P)
    out = {}
    for k, v in P.items():
        if k == "head_r":
            out[k] = v
        else:
            out[k] = np.array([target[0] + mirror * (v[0] - g[0]), target[1] + (v[1] - g[1])])
    return out


def reference(key):
    """Figure with standard proportions, for the panel thumbnail."""
    hsw, hhw = DEFAULT_WIDTH[SPECS[key]["plane"]]
    return build(key, DEFAULT_DIMS, hsw, hhw)


# ----------------------------------------------------------------------
# Illustrated figure: the same joints, dressed as a person made of filled shapes.
# Every shape is a polygon, so the video overlay (OpenCV) and the panel (Qt) draw them the same way.

PALETTE = dict(skin="#efc7a4", shirt=theme.ACCENT, shorts="#5d6b92", hair="#4b3425", shoe=theme.TEXT,
               ink="#2a2f3a", plate="#8b93a6", hub="#d3d8e3")
OUTLINE = theme.INK
FAR_SHADE = 0.80          # limbs on the far side of the body are a little darker (side view)

# Half-widths of the trunk along the spine (0 = hips, 1 = shoulders), in leg lengths.
# front view: (height, extra beyond the hip joints, extra beyond the shoulder joints, fixed part)
_TRUNK_FRONT = [(-0.10, 0.50, 0, 0.0), (-0.02, 1, 0, 0.096), (0.14, 1, 0, 0.086), (0.42, 0.55, 0.42, 0.050),
                (0.74, 0, 1, 0.018), (0.90, 0, 1, 0.052), (1.00, 0, 1, 0.044), (1.06, 0, 0.72, 0.0),
                (1.10, 0, 0, 0.058)]
# side view: (height, back, front)
_TRUNK_SIDE = [(-0.10, 0.040, 0.034), (-0.02, 0.110, 0.082), (0.14, 0.115, 0.092), (0.42, 0.080, 0.098),
               (0.74, 0.102, 0.114), (0.95, 0.092, 0.078), (1.08, 0.050, 0.044)]


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 1.0])


def _capsule(a, b, ra, rb, n=7):
    """Rounded limb from a to b, ra wide at a and rb wide at b."""
    d = _unit(np.asarray(b, float) - a)
    th = math.atan2(d[1], d[0])
    pts = [a + ra * np.array([math.cos(th + math.pi / 2 + math.pi * i / n),
                              math.sin(th + math.pi / 2 + math.pi * i / n)]) for i in range(n + 1)]
    pts += [b + rb * np.array([math.cos(th - math.pi / 2 + math.pi * i / n),
                               math.sin(th - math.pi / 2 + math.pi * i / n)]) for i in range(n + 1)]
    return np.array(pts)


def _oval(c, ex, ey, rx, ry, a0=0.0, a1=360.0, n=28):
    """Points of an ellipse (or an arc of it): angles from ex towards ey, in degrees."""
    th = np.radians(np.linspace(a0, a1, n, endpoint=(a1 - a0) < 359.9))
    return c + np.outer(np.cos(th) * rx, ex) + np.outer(np.sin(th) * ry, ey)


def _curve(p0, ctrl, p2, n=8):
    t = np.linspace(0, 1, n + 2)[1:-1, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t ** 2 * p2


def _smooth(pts, times=2):
    """Rounds the corners of a closed outline."""
    pts = np.asarray(pts, float)
    for _ in range(times):
        nxt = np.roll(pts, -1, axis=0)
        out = np.empty((2 * len(pts), 2))
        out[0::2], out[1::2] = 0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt
        pts = out
    return pts


def _trunk(P, plane, L, t0, t1):
    """Outline of the trunk between two heights along the spine."""
    hips, neck = (P["hip_A"] + P["hip_B"]) / 2, P["neck"]
    T = float(np.linalg.norm(neck - hips))
    u = _unit(neck - hips)
    across = np.array([-u[1], u[0]])                  # towards the A side (front view) or the chest (side view)
    hsw = float(np.linalg.norm(P["sh_A"] - P["sh_B"])) / 2
    hhw = float(np.linalg.norm(P["hip_A"] - P["hip_B"])) / 2
    table = _TRUNK_FRONT if plane == "front" else _TRUNK_SIDE
    ts = [t0] + [r[0] for r in table if t0 < r[0] < t1] + [t1]
    cols = np.array(table, float)
    side_a, side_b = [], []
    for t in ts:
        row = [float(np.interp(t, cols[:, 0], cols[:, i])) for i in range(1, cols.shape[1])]
        if plane == "front":
            wa = wb = row[0] * hhw + row[1] * hsw + row[2] * L
            k = float(np.clip((t - 0.05) / 0.5, 0, 1))     # hips stay level, shoulders follow the spine
            dirn = _unit((1 - k) * np.array([1.0, 0.0]) + k * across)
            c = hips + (t * T * u if t >= 0 else -t * T * np.array([0.0, 1.0]))
        else:
            wb, wa = row[0] * L, row[1] * L
            dirn, c = across, hips + t * T * u
        side_a.append(c + wa * dirn)
        side_b.append(c - wb * dirn)
    return _smooth(np.array(side_a + side_b[::-1]))


def _shoe(P, n, plane, L, floor):
    kn, an = P["kn_" + n], P["an_" + n]
    d = _unit(an - kn)
    on_floor = an[1] > floor - 0.07 * L
    if plane == "side":
        if on_floor and d[1] > 0.5:                    # standing on the foot
            return _capsule(an + L * np.array([-0.03, 0.035]), an + L * np.array([0.14, 0.045]), 0.04 * L, 0.03 * L)
        f = np.array([d[1], -d[0]])                    # the front of the shin
        if abs(d[1]) < 0.3 and f[1] > 0:               # lying face down: the foot lies along the floor, toes pointed
            return _capsule(an + 0.02 * L * d, an + 0.14 * L * d + 0.02 * L * f, 0.036 * L, 0.026 * L)
        return _capsule(an - 0.03 * L * f + 0.03 * L * d, an + 0.13 * L * f + 0.035 * L * d, 0.038 * L, 0.028 * L)
    out = 1.0 if n == "A" else -1.0
    if not on_floor:                                   # lifted foot: toes hang down
        f = np.array([-d[1], d[0]])
        f = f if f[1] > 0 else -f
        return _capsule(an, an + 0.11 * L * f, 0.036 * L, 0.03 * L)
    if abs(kn[0] - P["hip_" + n][0]) > 0.3 * L:        # leg turned out: the foot points sideways
        s = 1.0 if kn[0] > P["hip_" + n][0] else -1.0
        return _capsule(an + L * np.array([-0.02 * s, 0.035]), an + L * np.array([0.13 * s, 0.045]), 0.04 * L, 0.03 * L)
    return _capsule(an + L * np.array([0.0, 0.034]), an + L * np.array([0.05 * out, 0.058]), 0.05 * L, 0.046 * L)


def illustrate(key, P):
    """The figure as a person: list of (role, far, polygon, mode), in drawing order.
    role is a key of PALETTE; far marks the limbs behind the body in a side view;
    mode is "line" (outline only), "fill" (colour only) or "both". Parts of one limb are
    outlined first and filled afterwards, so no line crosses the knees and elbows."""
    plane = SPECS[key]["plane"]
    L = float(np.linalg.norm(P["kn_A"] - P["hip_A"]) + np.linalg.norm(P["an_A"] - P["kn_A"]))
    floor = max(P["an_A"][1], P["an_B"][1])
    side = plane == "side"
    out = []

    def add(role, far, pts, mode="both"):
        out.append((role, far, pts, mode))

    def merged(role, far, shapes):
        for mode in ("line", "fill"):
            for pts in shapes:
                add(role, far, pts, mode)

    def leg(n, far):
        hip, kn, an = P["hip_" + n], P["kn_" + n], P["an_" + n]
        add("shoe", far, _shoe(P, n, plane, L, floor))
        merged("skin", far, [_capsule(kn, an, 0.064 * L, 0.041 * L), _capsule(hip, kn, 0.099 * L, 0.066 * L)])
        add("shorts", far, _capsule(hip, hip + 0.45 * (kn - hip), 0.106 * L, 0.092 * L))

    def arm(n, far):
        sh, el, wr = P["sh_" + n], P["el_" + n], P["wr_" + n]
        fd = _unit(wr - el)
        upper, fore = _capsule(sh, el, 0.057 * L, 0.046 * L), _capsule(el, wr, 0.046 * L, 0.034 * L)
        hand = _oval(wr + 0.05 * L * fd, fd, np.array([-fd[1], fd[0]]), 0.062 * L, 0.04 * L, n=16)
        for pts in (upper, fore, hand):
            add("skin", far, pts, "line")
        add("skin", far, upper, "fill")
        add("shirt", far, _capsule(sh, sh + 0.45 * (el - sh), 0.066 * L, 0.057 * L))
        add("skin", far, fore, "fill")
        add("skin", far, hand, "fill")

    if side:
        arm("B", True)
    leg("B", side)
    leg("A", False)
    add("shorts", False, _trunk(P, plane, L, -0.10, 0.18))

    # neck and head
    neck, c, r = P["neck"], P["head"], P["head_r"]
    hu = _unit(c - neck)
    ex = np.array([-hu[1], hu[0]])                     # towards the face in a side view
    r *= 1.30                                          # joints give a small head: draw it life-size
    rx, ry = 0.84 * r, 1.08 * r
    add("skin", False, _capsule(neck, c, 0.046 * L, 0.042 * L))
    add("shirt", False, _trunk(P, plane, L, 0.12, 1.10 if not side else 1.08))
    if side:
        extra = [np.array([c + 0.78 * r * ex + 0.12 * r * hu, c + 1.06 * r * ex - 0.14 * r * hu,
                           c + 0.76 * r * ex - 0.26 * r * hu])]          # nose
    else:
        extra = [_oval(c + s * 0.86 * r * ex - 0.04 * r * hu, ex, hu, 0.11 * r, 0.2 * r, n=12) for s in (-1, 1)]
    merged("skin", False, extra + [_oval(c, ex, hu, rx, ry)])
    if side:
        a0, a1, ctrl = 48.0, 228.0, c - 0.05 * r * ex + 0.30 * r * hu
    else:
        a0, a1, ctrl = -6.0, 186.0, c + 0.78 * r * hu
    rim = _oval(c, ex, hu, rx * 1.07, ry * 1.07, a0, a1, n=22)
    add("hair", False, np.vstack([rim, _curve(rim[-1], ctrl, rim[0])]))
    if side:
        add("skin", False, _oval(c - 0.12 * r * ex - 0.06 * r * hu, ex, hu, 0.12 * r, 0.2 * r, n=12))   # ear
        add("ink", False, _oval(c + 0.47 * r * ex + 0.12 * r * hu, ex, hu, 0.07 * r, 0.09 * r, n=10), "fill")
        add("ink", False, _capsule(c + 0.48 * r * ex - 0.46 * r * hu, c + 0.74 * r * ex - 0.44 * r * hu,
                                   0.03 * r, 0.03 * r, n=3), "fill")
    else:
        for s in (-1, 1):
            add("ink", False, _oval(c + s * 0.34 * r * ex + 0.04 * r * hu, ex, hu, 0.07 * r, 0.09 * r, n=10), "fill")
        add("ink", False, _capsule(c - 0.2 * r * ex - 0.44 * r * hu, c + 0.2 * r * ex - 0.44 * r * hu,
                                   0.03 * r, 0.03 * r, n=3), "fill")
    if not side:
        arm("B", False)
    weight = SPECS[key].get("weight")
    if weight:                                         # the dumbbell, drawn before the hand that holds it
        c0 = P["wr_A"] + 0.05 * L * _unit(P["wr_A"] - P["el_A"])
        ax = np.array([1.0, 0.0]) if weight == "h" else np.array([0.0, 1.0])
        add("hub", False, _capsule(c0 - 0.08 * L * ax, c0 + 0.08 * L * ax, 0.018 * L, 0.018 * L, n=3))
        for s in (-1.0, 1.0):
            add("plate", False, _capsule(c0 + s * 0.085 * L * ax, c0 + s * 0.135 * L * ax, 0.058 * L, 0.058 * L, n=3))
    arm("A", False)
    return out


def place_shapes(key, P, shapes, target, mirror):
    """Moves the shapes of the canonical figure P the same way place() moves its joints."""
    g = anchor_point(key, P)
    k = np.array([mirror, 1.0])
    off = np.asarray(target, float) - g * k
    return [(role, far, pts * k + off, mode) for role, far, pts, mode in shapes]


def shade(role, far):
    """(r, g, b) of a shape."""
    h = PALETTE[role]
    rgb = [int(h[i:i + 2], 16) for i in (1, 3, 5)]
    return tuple(int(v * FAR_SHADE) for v in rgb) if far else tuple(rgb)
