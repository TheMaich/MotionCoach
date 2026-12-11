"""Push press analysis from 2D pose landmarks (side view).

The analyzer receives the 33 MediaPipe pose landmarks in pixel coordinates,
one frame at a time, and produces live joint angles, bar kinematics, rep
segmentation (dip / press / lockout / lower) and a score per rep.

The "bar" is approximated by the wrist of the arm facing the camera.
Centimetres and m/s are derived from the lifter's height.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from lingua import T

LEFT = dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27, heel=29, toe=31)
RIGHT = dict(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28, heel=30, toe=32)
MAIN = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

# ankle joint -> shoulder joint is about 78% of standing height
ANKLE_TO_SHOULDER = 0.78

PHASES = ("dip", "press", "lockout", "discesa")


class OneEuro:
    """One Euro filter on a numpy array: smooth when still, responsive when fast."""

    def __init__(self, min_cutoff=2.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


def angle3(a, b, c):
    """Angle at b, in degrees."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return 180.0
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / n, -1, 1))))


def from_vertical(a, b):
    """Signed angle of a->b from the upward vertical (image y points down)."""
    return math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1])))


def _lin(val, good, bad):
    return float(np.clip((val - bad) / (good - bad), 0.0, 1.0))


def compute_checks(cur):
    """Return the list of checks for a rep; score None means still waiting."""
    out = []

    def add(key, label, val, fmt, score, weight, tip):
        out.append(dict(key=key, label=label, score=None if val is None else score,
                        value=T("in attesa") if val is None else fmt.format(val),
                        weight=weight, tip=None if val is None else tip.format(val)))

    v = cur.get("dip_lean")
    add("dip_lean", T("Busto verticale nel dip"), v, "{:.0f}°",
        None if v is None else _lin(v, 6, 16), 1.5,
        T("Tieni il busto verticale nel dip, {:.0f}° di inclinazione"))

    v = cur.get("dip_knee")
    if v is None:
        s, tip = None, ""
    elif v > 140:
        s, tip = _lin(v, 140, 160), T("Dip troppo corto, piega di più le ginocchia ({:.0f}°)")
    elif v < 115:
        s, tip = _lin(v, 115, 95), T("Dip troppo profondo ({:.0f}°), più corto e veloce")
    else:
        s, tip = 1.0, ""
    add("dip_knee", T("Profondità dip"), v, "{:.0f}°", s, 1.0, tip)

    v = cur.get("elbow_top")
    add("elbow_top", T("Gomito bloccato"), v, "{:.0f}°",
        None if v is None else _lin(v, 172, 155), 2.0,
        T("Blocca i gomiti fino in fondo, {:.0f}° in alto"))

    v = cur.get("arm_top")
    add("arm_top", T("Braccio verticale in alto"), v, "{:.0f}°",
        None if v is None else _lin(v, 4, 12), 1.0,
        T("Porta il braccio in verticale sopra la spalla ({:.0f}°)"))

    v = cur.get("bar_top")
    add("bar_top", T("Barra su centro piede"), v, T("{:+.0f} cm"),
        None if v is None else _lin(abs(v), 4, 12), 1.5,
        T("Barra a {:+.0f} cm dal centro piede in alto (+ avanti, - dietro)"))

    v = cur.get("leanback_top")
    add("leanback_top", T("Busto dritto in alto"), v, "{:.0f}°",
        None if v is None else _lin(v, 5, 15), 1.5,
        T("Non inclinarti indietro in alto ({:.0f}°)"))

    v = cur.get("forearm_rack")
    add("forearm_rack", T("Avambraccio verticale"), v, "{:.0f}°",
        None if v is None else _lin(v, 10, 30), 0.5,
        T("Avambraccio più verticale in partenza ({:.0f}°)"))

    v = cur.get("lower_time")
    add("lower_time", T("Discesa controllata"), v, "{:.1f} s",
        None if v is None else _lin(v, 0.5, 0.2), 0.5,
        T("Controlla la discesa, {:.1f} s è troppo veloce"))
    return out


def score_checks(checks):
    done = [c for c in checks if c["score"] is not None]
    if not done:
        return None, ""
    w = sum(c["weight"] for c in done)
    score = round(100 * sum(c["score"] * c["weight"] for c in done) / w)
    worst = max(done, key=lambda c: (1 - c["score"]) * c["weight"])
    tip = worst["tip"] if worst["score"] < 0.9 else T("Rep pulita, continua così")
    return score, tip


class PushPressAnalyzer:
    def __init__(self, height_cm=175.0):
        self.height_cm = float(height_cm)
        self.reset()

    def reset(self):
        self.filt = OneEuro()
        self.side_score = 0.0
        self.face_score = 0.0
        self.seg = deque(maxlen=150)
        self.hbuf = deque()
        self.v = 0.0
        self.hist = deque()        # (t, h_cm, v_ms)
        self.trail = deque()       # (t, x, y) of the bar in pixels
        self.knee_hist = deque()   # (t, knee)
        self.rack_win = deque()    # (t, knee, |lean|, forearm, h)
        self.phase = "attesa"
        self.reps = []
        self.cur = None
        self.rep_marks = []
        self._top = None
        self.last = None

    # ------------------------------------------------------------------
    def lost(self, t):
        return dict(mode="pushpress", tracked=False, t=t, phase=self.phase, reps=self.reps,
                    cur=self.cur, hist=np.array(self.hist) if self.hist else np.zeros((0, 3)),
                    rep_marks=list(self.rep_marks))

    needs_face = False

    def update(self, pts, vis, t, face=None):
        lv = float(np.mean([vis[LEFT[k]] for k in MAIN]))
        rv = float(np.mean([vis[RIGHT[k]] for k in MAIN]))
        self.side_score = float(np.clip(self.side_score + (lv - rv), -20, 20))
        S = LEFT if self.side_score >= 0 else RIGHT
        if max(lv, rv) < 0.5:
            return self.lost(t)

        p = self.filt(np.asarray(pts, dtype=float), t)
        sh, el, wr, hip, kn, an, heel, toe = (p[S[k]] for k in
                                              ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "toe"))
        self.face_score = float(np.clip(self.face_score + np.sign(toe[0] - heel[0]), -20, 20))
        facing = 1.0 if self.face_score >= 0 else -1.0

        d = lambda a, b: float(np.linalg.norm(a - b))
        self.seg.append(d(an, kn) + d(kn, hip) + d(hip, sh))
        ppc = float(np.median(self.seg)) / (ANKLE_TO_SHOULDER * self.height_cm)  # pixels per cm
        arm_cm = (d(sh, el) + d(el, wr)) / ppc
        arm_cm = float(np.clip(arm_cm, 40, 80))

        mid = (heel + toe) / 2
        h = (sh[1] - wr[1]) / ppc
        bar_mid = (wr[0] - mid[0]) * facing / ppc
        elbow = angle3(sh, el, wr)
        knee = angle3(hip, kn, an)
        lean = from_vertical(hip, sh) * facing      # + forward, - backward
        forearm = abs(from_vertical(el, wr))
        arm = abs(from_vertical(sh, wr))

        # vertical bar speed over ~0.12 s
        self.hbuf.append((t, h))
        while len(self.hbuf) > 2 and t - self.hbuf[0][0] > 0.12:
            self.hbuf.popleft()
        if len(self.hbuf) >= 2 and t - self.hbuf[0][0] > 1e-3:
            raw = (h - self.hbuf[0][1]) / (t - self.hbuf[0][0]) / 100.0
            self.v = 0.6 * raw + 0.4 * self.v
        v = self.v

        self.hist.append((t, h, v))
        while self.hist and t - self.hist[0][0] > 15:
            self.hist.popleft()
        self.trail.append((t, float(wr[0]), float(wr[1])))
        while self.trail and t - self.trail[0][0] > 2.5:
            self.trail.popleft()
        self.knee_hist.append((t, knee))
        while self.knee_hist and t - self.knee_hist[0][0] > 3:
            self.knee_hist.popleft()
        knee_base = max(160.0, max(k for _, k in self.knee_hist))

        self._step(t, h, v, arm_cm, knee, knee_base, lean, forearm, elbow, arm, bar_mid)

        live = dict(elbow=elbow, torso=lean, knee=knee, forearm=forearm,
                    bar_mid=bar_mid, bar_sh=h, v=v)
        self.last = dict(
            mode="pushpress", tracked=True, t=t, phase=self.phase, reps=self.reps, cur=self.cur,
            live=live, all=p, vis=vis,
            hist=np.array(self.hist), rep_marks=list(self.rep_marks),
            pts=dict(shoulder=sh, elbow=el, wrist=wr, hip=hip, knee=kn, ankle=an,
                     heel=heel, toe=toe, mid=mid),
            trail=[(x, y) for _, x, y in self.trail], facing=facing, ppc=ppc)
        return self.last

    # ------------------------------------------------------------------
    def _step(self, t, h, v, arm_cm, knee, knee_base, lean, forearm, elbow, arm, bar_mid):
        rack_h, top_h = 0.30 * arm_cm, 0.80 * arm_cm
        ph = self.phase

        if ph in ("attesa", "rack", "dip"):
            self.rack_win.append((t, knee, abs(lean), forearm, h))
            while self.rack_win and t - self.rack_win[0][0] > 1.5:
                self.rack_win.popleft()
            in_rack = -0.15 * arm_cm < h < rack_h
            if not in_rack and h <= rack_h:
                self.phase = "attesa"
            else:
                self.phase = "dip" if knee < knee_base - 8 else "rack"
            if h >= rack_h and v > 0.10:
                self._start_press(t, h, knee_base)

        elif ph == "press":
            c = self.cur
            c["peak"] = max(c["peak"], v)
            if h < 0.25 * arm_cm:                       # bar came back down: no rep
                self.cur = self.reps[-1] if self.reps else None
                self.phase = "rack"
            elif abs(v) < 0.10 and (h > top_h or (h > 0.55 * arm_cm and t - c["t_leave"] > 1.0)):
                c["press_time"] = max(t - c["t0"], 1e-3)
                c["avg"] = max(h - c["h0"], 0) / 100.0 / c["press_time"]
                if self.reps:
                    c["peak_vs1"] = 100.0 * (c["peak"] / max(self.reps[0]["peak"], 1e-3) - 1)
                self._top = dict(t=t, h=h, elbow=[], arm=[], bar=[], lean=[])
                self.rep_marks.append(t)
                self.phase = "lockout"

        elif ph == "lockout":
            c, T = self.cur, self._top
            T["h"] = max(T["h"], h)
            T["elbow"].append(elbow); T["arm"].append(arm)
            T["bar"].append(bar_mid); T["lean"].append(max(0.0, -lean))
            c["elbow_top"] = float(np.percentile(T["elbow"], 90))
            c["arm_top"] = float(np.median(T["arm"]))
            c["bar_top"] = float(np.median(T["bar"]))
            c["leanback_top"] = float(np.median(T["lean"]))
            c["hold"] = t - T["t"]
            if v < -0.15 and h < T["h"] - 2:
                c["t_lower"] = t
                self.phase = "discesa"

        elif ph == "discesa":
            c = self.cur
            if h < 0.12 * arm_cm:
                c["lower_time"] = t - c["t_lower"]
                c["done"] = True
                self.reps.append(c)
                self.rack_win.clear()
                self.phase = "rack"

        if self.cur is not None and not self.cur.get("final"):
            c = self.cur
            c["checks"] = compute_checks(c)
            c["score"], c["tip"] = score_checks(c["checks"])
            if c.get("done"):
                c["final"] = True

    def _start_press(self, t, h, knee_base):
        win = list(self.rack_win)
        c = dict(n=len(self.reps) + 1, t0=t, t_leave=t, h0=h, peak=0.0,
                 dip_knee=None, dip_lean=None, forearm_rack=None, press_time=None,
                 avg=None, hold=None, lower_time=None, peak_vs1=None,
                 elbow_top=None, arm_top=None, bar_top=None, leanback_top=None)
        dip = [w for w in win if w[1] < knee_base - 4]
        if dip:
            bottom = min(dip, key=lambda w: w[1])
            c["dip_knee"] = bottom[1]
            c["dip_lean"] = max(w[2] for w in dip)
            c["forearm_rack"] = dip[0][3]
            c["t0"] = bottom[0]
            c["h0"] = bottom[4]
        elif win:
            c["forearm_rack"] = win[0][3]
            c["dip_knee"] = min(w[1] for w in win)   # no real dip: scored as too shallow
            c["h0"] = float(np.median([w[4] for w in win]))
        self.cur = c
        self.phase = "press"
