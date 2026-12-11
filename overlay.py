"""Draws the full-body skeleton, bar marker and guides on a BGR frame."""
import cv2
import numpy as np

import theme
from lingua import T

GREEN = theme.bgr(theme.OK)
ORANGE = theme.bgr(theme.WARN)
VIOLET = theme.bgr(theme.INFO)
CYAN = theme.bgr(theme.ACCENT)
WHITE = theme.bgr(theme.TEXT)
GREY = theme.bgr(theme.SOFT)
DARK = theme.bgr(theme.INK)

# full body: arms, hands, shoulders, trunk, hips, legs, feet
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (16, 20), (11, 12), (23, 24),
         (11, 23), (12, 24), (23, 25), (25, 27), (24, 26), (26, 28),
         (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32)]
JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def _pt(p):
    return int(round(p[0])), int(round(p[1]))


def _badge(img, anchor, side, number, color, s):
    r = int(15 * s)
    c = (int(anchor[0] + side * 75 * s), int(anchor[1]))
    cv2.line(img, _pt(anchor), c, color, max(1, int(2 * s)), cv2.LINE_AA)
    cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
    cv2.circle(img, c, r, DARK, max(1, int(2 * s)), cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, 2)
    cv2.putText(img, str(number), (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.6 * s, DARK, max(1, int(2 * s)), cv2.LINE_AA)


def _message(img, msg, s):
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, 2)
    x, y = (w - tw) // 2, int(50 * s)
    cv2.rectangle(img, (x - 14, y - th - 12), (x + tw + 14, y + 14), DARK, -1)
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, WHITE, 2, cv2.LINE_AA)


def draw_body(img, p, s, color, thick, bad=(), joints=True):
    """Whole skeleton. Landmarks listed in `bad` and the bones between them are orange."""
    for a, b in BONES:
        col = ORANGE if (a in bad and b in bad) else color
        cv2.line(img, _pt(p[a]), _pt(p[b]), DARK, thick + 3, cv2.LINE_AA)
        cv2.line(img, _pt(p[a]), _pt(p[b]), col, thick, cv2.LINE_AA)
    # neck and head
    neck = (p[11] + p[12]) / 2
    head = (p[7] + p[8]) / 2
    r = int(max(np.linalg.norm(p[7] - p[8]) * 0.75, np.linalg.norm(neck - head) * 0.45, 8 * s))
    cv2.line(img, _pt(neck), _pt(head), DARK, thick + 3, cv2.LINE_AA)
    cv2.line(img, _pt(neck), _pt(head), color, thick, cv2.LINE_AA)
    cv2.circle(img, _pt(head), r, DARK, thick + 3, cv2.LINE_AA)
    cv2.circle(img, _pt(head), r, color, thick, cv2.LINE_AA)
    if joints:
        for j in JOINTS:
            if j in bad:
                cv2.circle(img, _pt(p[j]), int(13 * s), ORANGE, max(2, int(4 * s)), cv2.LINE_AA)
            cv2.circle(img, _pt(p[j]), int(6 * s), WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, _pt(p[j]), int(6 * s), DARK, max(1, int(2 * s)), cv2.LINE_AA)


GHOST = theme.bgr(theme.ACCENT)


GHOST_SEEN, GHOST_FIT = 0.55, 0.07     # the guide figure: plain to follow, almost gone once in position


def ghost_fade(alpha, fit, dt):
    """How visible the guide figure is after dt seconds: it fades in about half a second."""
    goal = GHOST_FIT if fit else GHOST_SEEN
    return alpha + (1 - np.exp(-max(dt, 0.0) / 0.2)) * (goal - alpha)


def draw_ghost(img, G, alpha):
    """Translucent illustrated person in the target position, for the user to fit into."""
    from ghost import shade
    t = max(2, int(round(G["leg"] * 0.012)))       # outlines are drawn first, so half of this stays visible
    layer = img.copy()
    for role, far, pts, mode in G["shapes"]:
        poly = np.round(pts).astype(np.int32)
        if mode != "fill":
            cv2.polylines(layer, [poly], True, DARK, t, cv2.LINE_AA)
        if mode != "line":
            r, g, b = shade(role, far)
            cv2.fillPoly(layer, [poly], (b, g, r), cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


DUMBBELL = theme.bgr(theme.INFO)


def draw_dumbbell(img, db, s):
    """The dumbbell in the hand: a handle along the knuckles and a plate at each end."""
    c, a, half = (np.asarray(v, float) if i < 2 else float(v) for i, v in enumerate(db))
    n = np.array([-a[1], a[0]])
    t = max(3, int(half * 0.16))
    p0, p1 = c - a * half * 0.55, c + a * half * 0.55
    cv2.line(img, _pt(p0), _pt(p1), DARK, t + max(2, int(3 * s)), cv2.LINE_AA)
    cv2.line(img, _pt(p0), _pt(p1), DUMBBELL, t, cv2.LINE_AA)
    for end in (-1, 1):
        m = c + a * half * 0.78 * end
        w, h = half * 0.22, half * 0.42
        box = np.array([m - a * w - n * h, m + a * w - n * h, m + a * w + n * h, m - a * w + n * h])
        poly = np.round(box).astype(np.int32)
        cv2.fillPoly(img, [poly], DUMBBELL, cv2.LINE_AA)
        cv2.polylines(img, [poly], True, DARK, max(2, int(2 * s)), cv2.LINE_AA)


def draw_neck(img, st, guide=True):
    """Head and shoulders, with the target head position and a target for the nose."""
    G = st["neck"]
    ok = st["in_pose"]
    col = GREEN if ok else GREY
    axes = lambda g: (int(g["rx"] * 1.15), int(g["ry"] * 1.25))
    t = max(2, int(G["rx"] * 0.07))
    sh_col = ORANGE if 11 in st.get("bad", ()) else col
    for a, b, c in ((G["sL"], G["sR"], sh_col), (G["base"], G["center"], col)):
        cv2.line(img, _pt(a), _pt(b), DARK, t + 3, cv2.LINE_AA)
        cv2.line(img, _pt(a), _pt(b), c, t, cv2.LINE_AA)
    T = G["target"]
    if guide and T:
        layer = img.copy()
        cv2.line(layer, _pt(G["base"]), _pt(T["center"]), GHOST, t * 2, cv2.LINE_AA)
        cv2.ellipse(layer, _pt(T["center"]), axes(T), T["roll"], 0, 360, GHOST, t * 2, cv2.LINE_AA)
        cv2.circle(layer, _pt(T["nose"]), int(G["rx"] * 0.22), GHOST, -1, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.3 if ok else 0.65, img, 0.7 if ok else 0.35, 0, img)
        cv2.circle(img, _pt(T["nose"]), int(G["rx"] * 0.30), GHOST, max(2, t // 2), cv2.LINE_AA)
        cv2.line(img, _pt(G["nose"]), _pt(T["nose"]), WHITE, max(1, t // 3), cv2.LINE_AA)
    cv2.ellipse(img, _pt(G["center"]), axes(G), G["roll"], 0, 360, DARK, t + 3, cv2.LINE_AA)
    cv2.ellipse(img, _pt(G["center"]), axes(G), G["roll"], 0, 360, col, t, cv2.LINE_AA)
    for q in (G["sL"], G["sR"]):
        cv2.circle(img, _pt(q), t * 2, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, _pt(q), t * 2, DARK, max(1, t // 2), cv2.LINE_AA)
    cv2.circle(img, _pt(G["nose"]), int(G["rx"] * 0.14), DARK, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(G["nose"]), int(G["rx"] * 0.10), WHITE, -1, cv2.LINE_AA)
    return img


def draw_floor(img, line, s):
    """The floor marked by the person, dashed across the picture: where to lie down."""
    (x1, y1), (x2, y2) = line
    d = np.array([x2 - x1, y2 - y1], float)
    n = float(np.linalg.norm(d))
    if n < 1:
        return
    d /= n
    a = np.array([x1, y1], float) - d * 0.15 * n
    step, dash = 26 * s, 15 * s
    layer = img.copy()
    k = 0.0
    while k < n * 1.3:
        cv2.line(layer, _pt(a + d * k), _pt(a + d * min(k + dash, n * 1.3)), CYAN, max(2, int(3 * s)), cv2.LINE_AA)
        k += step
    cv2.addWeighted(layer, 0.55, img, 0.45, 0, img)


def draw_overlay(img, st, guide=True):
    s = img.shape[0] / 720.0
    if st.get("floor") and guide:
        draw_floor(img, st["floor"], s)
    if not st.get("tracked"):
        _message(img, st.get("hint") or T("Corpo intero nel quadro, dalla testa ai piedi"), s)
        return img
    if st.get("neck"):
        return draw_neck(img, st, guide)
    if st.get("mode") == "posture":
        return _draw_posture(img, st, s)
    if st.get("mode") == "pose":
        color = GREEN if st["in_pose"] else GREY
        if guide and st.get("ghost"):
            draw_ghost(img, st["ghost"], st.get("ghost_alpha", GHOST_FIT if st["in_pose"] else GHOST_SEEN))
        draw_body(img, st["all"], s, color, max(2, int(5 * s)), st["bad"])
        if st.get("dumbbell") is not None:
            draw_dumbbell(img, st["dumbbell"], s)
        return img
    return _draw_pushpress(img, st, s)


def _dashed(img, a, b, color, s):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = float(np.linalg.norm(b - a))
    if n < 1:
        return
    d = (b - a) / n
    k, step, dash = 0.0, 22 * s, 12 * s
    while k < n:
        cv2.line(img, _pt(a + d * k), _pt(a + d * min(k + dash, n)), color, max(2, int(3 * s)), cv2.LINE_AA)
        k += step


def _draw_posture(img, st, s):
    """The body, a vertical line from the feet up and where the centre of mass falls."""
    from postura import good_tip
    draw_body(img, st["all"], s, GREEN if good_tip(st.get("tip", "")) else GREY, max(2, int(4 * s)))
    g = st.get("guide")
    if not g:
        return img
    _dashed(img, g["base"], g["top"] - [0, 40 * s], CYAN, s)
    c = (g["base"][0] + (g["com"][0] - g["base"][0]), g["com"][1])
    cv2.circle(img, _pt(c), int(11 * s), DARK, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(c), int(8 * s), CYAN, -1, cv2.LINE_AA)
    cv2.line(img, _pt((c[0], g["base"][1])), _pt(c), CYAN, max(1, int(2 * s)), cv2.LINE_AA)
    for q in g.get("marks", []):
        cv2.circle(img, _pt(q), int(9 * s), VIOLET, max(2, int(3 * s)), cv2.LINE_AA)
    return img


def _draw_pushpress(img, st, s):
    h, w = img.shape[:2]
    P, live, phase = st["pts"], st["live"], st["phase"]
    thick = max(2, int(5 * s))

    # whole body underneath, then the camera-side chain highlighted on top
    draw_body(img, st["all"], s, GREY, max(1, int(3 * s)), joints=False)

    # vertical guide through the middle of the foot
    mx, floor = int(P["mid"][0]), int(max(P["heel"][1], P["toe"][1]))
    for y in range(floor, 0, -int(14 * s)):
        cv2.circle(img, (mx, y), max(1, int(2 * s)), WHITE, -1, cv2.LINE_AA)
    cv2.putText(img, T("centro piede"), (mx + int(10 * s), min(h - 8, floor + int(22 * s))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, WHITE, max(1, int(2 * s)), cv2.LINE_AA)

    # bar path
    if len(st["trail"]) > 2:
        cv2.polylines(img, [np.array(st["trail"], dtype=np.int32)], False, WHITE,
                      max(1, int(2 * s)), cv2.LINE_AA)

    arm_col = ORANGE if (phase == "lockout" and live["elbow"] < 165) else GREEN
    torso_col = ORANGE if abs(live["torso"]) > 10 else GREEN
    segs = [("wrist", "elbow", arm_col), ("elbow", "shoulder", arm_col),
            ("shoulder", "hip", torso_col), ("hip", "knee", GREEN), ("knee", "ankle", GREEN)]
    for a, b, col in segs:
        cv2.line(img, _pt(P[a]), _pt(P[b]), DARK, thick + 4, cv2.LINE_AA)
        cv2.line(img, _pt(P[a]), _pt(P[b]), col, thick, cv2.LINE_AA)
    for k in ("elbow", "shoulder", "hip", "knee", "ankle"):
        cv2.circle(img, _pt(P[k]), int(7 * s), WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, _pt(P[k]), int(7 * s), DARK, max(1, int(2 * s)), cv2.LINE_AA)
    cv2.circle(img, _pt(P["wrist"]), int(15 * s), CYAN, max(2, int(4 * s)), cv2.LINE_AA)
    cv2.circle(img, _pt(P["wrist"]), int(5 * s), WHITE, -1, cv2.LINE_AA)

    side = -st["facing"]  # badges go behind the lifter
    _badge(img, P["elbow"], side, 1, VIOLET, s)
    _badge(img, (P["shoulder"] + P["hip"]) / 2, side, 2, torso_col, s)
    _badge(img, P["knee"], side, 3, GREEN, s)
    return img
