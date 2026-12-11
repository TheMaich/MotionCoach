"""Second webcam, for example an iPhone with Camo set to the side: its own body tracking running beside
the main webcam, paired with it on the same clock, and the calibration of the two worked out from the
body itself, without a printed pattern.

Calibration in short. Both webcams see the same landmarks of the same body while the person moves.
- The delay of one webcam against the other comes from how hips, shoulders, head and hands go up and
  down in both pictures (the frames are stamped when they arrive, and an iPhone arrives later).
- The rotation and the direction from one webcam to the other, and the focal length of each, are the
  ones under which the landmarks seen by the two meet in space: least squares on the distance in pixels,
  with the points triangulated again at every step. Only numpy and OpenCV.
- Seen from the side, the tracker can swap left and right: each frame is tried both ways.
- The scale comes from the person's height; how steady the bones come out tells how good it is.
"""
import bisect
import json
import math
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from lingua import T

FILE_NAME = "calibrazione_webcam.json"
FORMAT = dict(fonte="motion-coach-calibrazione", v=1)
MAX_GAP = 0.07          # s: side samples further than this from the moment wanted are not used
EAR_HEIGHT = 0.91       # ear above the heel, as a fraction of standing height

# left/right pairs of the 33 landmarks, to swap the labels of a side view
LR = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
      (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
SWAP = np.arange(33)
for _a, _b in LR:
    SWAP[_a], SWAP[_b] = _b, _a
USE = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]   # well defined body points
MIDS = [(0, 0), (7, 8), (11, 12), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30)]  # the same when swapped
BONES = dict(braccio=((11, 13), (12, 14)), avambraccio=((13, 15), (14, 16)), coscia=((23, 25), (24, 26)),
             gamba=((25, 27), (26, 28)), spalle=((11, 12),), bacino=((23, 24),))


class CalibError(Exception):
    """The calibration could not be worked out; the message says why, for the person."""


# ----------------------------------------------------------------------
def sample_at(samples, times, t, max_gap=MAX_GAP):
    """Landmarks at time t from samples [(t, pts, vis)] sorted by time (times: their times), interpolated
    between the two around t. None when there is no sample close enough on both sides."""
    i = bisect.bisect_left(times, t)
    if i < len(times) and abs(times[i] - t) < 1e-4:
        return samples[i][1], samples[i][2]
    if i == 0 or i >= len(times):
        return None
    t0, t1 = times[i - 1], times[i]
    if t1 - t0 > 2 * max_gap or t - t0 > max_gap and t1 - t > max_gap:
        return None
    k = (t - t0) / max(t1 - t0, 1e-6)
    a, b = samples[i - 1], samples[i]
    return a[1] + k * (b[1] - a[1]), np.minimum(a[2], b[2])


# ----------------------------------------------------------------------
class SideCam(threading.Thread):
    """Reads the second webcam and tracks the body on it, on the clock of the main loop (t_start).
    Keeps the last few seconds of landmarks and a small picture with the skeleton for the screen."""

    KEEP = 3.0          # seconds of samples kept for pairing
    PREVIEW_H = 360

    def __init__(self, index, model_path, t_start):
        super().__init__(daemon=True)
        self.index, self.model_path, self.t_start = index, model_path, t_start
        self.error = ""
        self.warning = ""                # a problem that may go away by itself (black pictures)
        self.last_frame = 0.0            # perf_counter of the last picture, to tell when it stopped
        self.size = None
        self.tracked = False
        self.fps = 0.0
        self.collector = None            # a calibration in progress gets every sample
        self._lock = threading.Lock()
        self._samples, self._times = [], []
        self._preview = None
        self._stop = False

    def stop(self):
        self._stop = True

    def preview(self):
        with self._lock:
            return self._preview

    def at(self, t):
        with self._lock:
            return sample_at(self._samples, self._times, t)

    def _open(self):
        for n in range(5):
            if self._stop:
                return None
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, f = cap.read()
                if ok and f is not None and f.shape[0] < f.shape[1]:
                    # landscape by default: Camo set to portrait answers 720x1280, a usual webcam does not
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1280)
                    ok, g = cap.read()
                    if not (ok and g is not None and g.shape[0] > g.shape[1]):
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                return cap
            cap.release()
            time.sleep(0.7)
        return None

    def run(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        from overlay import draw_body, GREEN, GREY
        try:
            with open(self.model_path, "rb") as f:
                lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=f.read()), running_mode=vision.RunningMode.VIDEO,
                    num_poses=1))
        except Exception as e:  # noqa: BLE001
            self.error = T('tracking non caricato ({0})').format(e)
            return
        cap = self._open()
        if cap is None:
            lm.close()
            if not self._stop:
                self.error = T("non si apre")
            return
        last, fails, n, t_fps, dark_since = -1, 0, 0, time.perf_counter(), None
        try:
            while not self._stop:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        self.error = T("non manda immagini")
                        break
                    time.sleep(0.02)
                    continue
                fails = 0
                t = time.perf_counter() - self.t_start
                # Camo sends black pictures while Camo Studio is minimised: say so, and go on
                if float(frame[::16, ::16].mean()) < 4:
                    dark_since = t if dark_since is None else dark_since
                    if t - dark_since > 2:
                        self.warning = T("immagine nera")
                else:
                    dark_since, self.warning = None, ""
                h, w = frame.shape[:2]
                self.size = (w, h)
                ts = max(int(t * 1000), last + 1)
                last = ts
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                k = self.PREVIEW_H / h
                small = cv2.resize(frame, (max(1, int(w * k)), self.PREVIEW_H), interpolation=cv2.INTER_AREA)
                self.tracked = bool(res.pose_landmarks)
                if res.pose_landmarks:
                    p = res.pose_landmarks[0]
                    pts = np.array([[q.x * w, q.y * h] for q in p])
                    vis = np.array([q.visibility or 0.0 for q in p])
                    draw_body(small, pts * k, 0.5, GREEN if vis[USE].mean() > 0.6 else GREY, 2, joints=False)
                    with self._lock:
                        self._samples.append((t, pts, vis))
                        self._times.append(t)
                        while self._times and self._times[0] < t - self.KEEP:
                            self._samples.pop(0)
                            self._times.pop(0)
                    col = self.collector
                    if col is not None:
                        col.add_side(t, pts, vis)
                with self._lock:
                    self._preview = small
                    self.last_frame = time.perf_counter()
                n += 1
                if n % 30 == 0:
                    now = time.perf_counter()
                    self.fps = 30 / max(now - t_fps, 1e-3)
                    t_fps = now
        except Exception as e:  # noqa: BLE001 - the main webcam must go on
            self.error = T('errore ({0})').format(e)
        finally:
            cap.release()
            lm.close()


# ----------------------------------------------------------------------
class Collector:
    """Gathers the landmarks of both webcams while the person follows a short sequence of moves, and
    says what to do next. The moves put the body in different places and turn its bones in different
    directions: the calibration needs both (the bones keep their length only with the right lenses)."""

    PHASES = [
        ("lato", T("Fai qualche passo a destra e a sinistra, piano")),
        ("avanti", T("Fai qualche passo avanti e indietro, piano")),
        ("braccia_lato", T("Alza le braccia di lato sopra la testa, poi abbassale")),
        ("braccia_avanti", T("Alza le braccia davanti a te all'altezza delle spalle, poi abbassale")),
        ("ruota", T("Ruota il busto a destra e a sinistra, piano")),
        ("squat", T("Fai qualche squat lento")),
    ]
    MIN_GOOD = 120         # moments seen by both webcams in each move (4-5 s)
    PHASE_LIMIT = 30.0     # s: a move that is not recognised does not stop the calibration
    LIMIT = 240.0          # s in all

    def __init__(self, size_main):
        self.size_main = size_main
        self.main, self.side = [], []
        self._side_t = []
        self.t0 = None
        self.good = 0
        self.phase = 0
        self.phase_t0 = None
        self._checked = 0
        self._ref = []                 # shoulder width per torso length, standing
        self._reset_phase()
        self.done = False

    def _reset_phase(self):
        self.p_good, self.p_hits, self.p_x, self.p_torso, self.p_leg = 0, 0, [], [], []

    @property
    def key(self):
        return self.PHASES[self.phase][0] if self.phase < len(self.PHASES) else "fine"

    def add_side(self, t, pts, vis):
        self.side.append((t, np.array(pts, float), np.array(vis, float)))
        self._side_t.append(t)

    @staticmethod
    def _seen(pts, vis):
        return min(vis[i] for i in (11, 12, 23, 24)) > 0.6

    def add_main(self, t, pts, vis):
        if self.t0 is None:
            self.t0 = self.phase_t0 = t
        if pts is not None:
            self.main.append((t, np.array(pts, float), np.array(vis, float)))

    def _hit(self, p):
        """Whether this main picture shows the move of the phase in progress."""
        sh, hip = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
        torso = float(np.linalg.norm(sh - hip)) or 1.0
        sw = abs(p[11][0] - p[12][0]) / torso
        leg = abs((p[27][1] + p[28][1]) / 2 - hip[1])          # hips above the ankles, in pixels
        self.p_x.append(hip[0])
        self.p_torso.append(torso)
        self.p_leg.append(leg)
        if self.phase < 2:
            self._ref.append(sw)
        ref_sw = float(np.median(self._ref)) if self._ref else sw
        key = self.key
        if key == "braccia_lato":
            return min(p[15][1], p[16][1]) < min(p[11][1], p[12][1])
        if key == "braccia_avanti":
            return all(abs(p[w][1] - p[s][1]) < 0.35 * torso and abs(p[w][0] - p[s][0]) < 0.25 * torso
                       for s, w in ((11, 15), (12, 16)))
        if key == "ruota":
            return sw < 0.75 * ref_sw
        if key == "squat":                  # standing in place: against the longest legs of this move
            return leg < 0.8 * max(self.p_leg)
        return False

    def _phase_done(self):
        key = self.key
        if self.p_good < self.MIN_GOOD:
            return False
        if key == "lato":
            w = self.size_main[0] if self.size_main else 1280
            return (max(self.p_x) - min(self.p_x)) / w >= 0.10
        if key == "avanti":
            return np.percentile(self.p_torso, 90) / max(np.percentile(self.p_torso, 10), 1e-6) >= 1.06
        if key in ("braccia_lato", "braccia_avanti"):
            return self.p_hits >= 20
        return self.p_hits >= 15

    def status(self, t):
        """dict(frac, tip, done, good, key) after checking the new main samples against the side ones."""
        while self._checked < len(self.main):
            tm, p, v = self.main[self._checked]
            if (not self._side_t or tm > self._side_t[-1]) and t - tm < 0.5:
                break                   # the side picture of this moment has not arrived yet
            self._checked += 1
            s = sample_at(self.side, self._side_t, tm, 0.08)
            if s is None or not self._seen(p, v) or not self._seen(*s) or self.phase >= len(self.PHASES):
                continue
            self.good += 1
            self.p_good += 1
            self.p_hits += bool(self._hit(p))
        if self.phase < len(self.PHASES) and self.phase_t0 is not None and \
                (self._phase_done() or t - self.phase_t0 > self.PHASE_LIMIT):
            self.phase += 1
            self.phase_t0 = t
            self._reset_phase()
        n = len(self.PHASES)
        part = min(self.p_good / self.MIN_GOOD, 1.0) * 0.9 if self.phase < n else 0.0
        frac = min((self.phase + part) / n, 1.0)
        now_main = bool(self.main) and t - self.main[-1][0] < 0.5
        now_side = bool(self.side) and t - self.side[-1][0] < 0.5
        if not now_main:
            tip = T("La webcam principale non ti vede: torna nel quadro")
        elif not now_side:
            tip = T("La vista di lato non ti vede: resta dove ti vedono tutte e due")
        elif self.phase < n:
            tip = self.PHASES[self.phase][1]
        else:
            tip = T("Fatto: sto calcolando la calibrazione")
        self.done = self.phase >= n or (self.t0 is not None and t - self.t0 > self.LIMIT)
        return dict(frac=frac, tip=tip, lost=not (now_main and now_side), done=self.done, good=self.good, key=self.key,
                    step=min(self.phase + 1, n), steps=n)


# ----------------------------------------------------------------------
def _signal(samples):
    """Vertical positions of hips, shoulders, head and hands, in torso lengths: the same motion is seen
    by both webcams, whatever their angle."""
    t = np.array([s[0] for s in samples])
    P = np.array([s[1] for s in samples])
    torso = np.median(np.linalg.norm(P[:, [11, 12]].mean(1) - P[:, [23, 24]].mean(1), axis=1)) or 1.0
    comps = [P[:, [23, 24], 1].mean(1), P[:, [11, 12], 1].mean(1), P[:, 0, 1], P[:, [15, 16], 1].mean(1)]
    return t, [c / torso for c in comps]


def estimate_offset(main, side, max_lag=0.6, step=0.01):
    """Seconds to add to a main timestamp to find the same moment in the side samples, and how clear
    the answer is (peak of the correlation of the vertical speeds, 0..1)."""
    if len(main) < 30 or len(side) < 30:
        return 0.0, 0.0
    tm, cm = _signal(main)
    ts, cs = _signal(side)
    g = np.arange(max(tm[0], ts[0]) + max_lag, min(tm[-1], ts[-1]) - max_lag, step)
    if len(g) < 100:
        return 0.0, 0.0

    def valid(times, grid):
        i = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
        return np.minimum(grid - times[i - 1], times[i] - grid) < 0.15

    def speed(times, comp, grid):
        v = np.gradient(np.interp(grid, times, comp), step)
        return np.convolve(v, np.ones(5) / 5, mode="same")

    vm = [speed(tm, c, g) for c in cm]
    okm = valid(tm, g)
    best, peak = 0.0, -1.0
    for lag in np.arange(-max_lag, max_lag + 1e-9, step):
        gs = g + lag
        ok = okm & valid(ts, gs)
        if ok.sum() < 100:
            continue
        num = den_a = den_b = 0.0
        for a, c in zip(vm, cs):
            b = speed(ts, c, gs)
            a_, b_ = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
            num += float(a_ @ b_)
            den_a += float(a_ @ a_)
            den_b += float(b_ @ b_)
        r = num / math.sqrt(max(den_a * den_b, 1e-12))
        if r > peak:
            best, peak = float(lag), r
    return best, max(peak, 0.0)


def pair(main, side, offset):
    """Main samples with the side landmarks of the same moment: list of (p1, v1, p2, v2, speed), speed of
    the hips in torso lengths per second (slow moments are trusted more: the delay matters less)."""
    side_t = [s[0] for s in side]
    out = []
    for i, (t, p, v) in enumerate(main):
        s = sample_at(side, side_t, t + offset)
        if s is None:
            continue
        j0, j1 = max(i - 1, 0), min(i + 1, len(main) - 1)
        dt = main[j1][0] - main[j0][0]
        torso = np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2) or 1.0
        hip = lambda q: (q[23] + q[24]) / 2
        sp = float(np.linalg.norm(hip(main[j1][1]) - hip(main[j0][1]))) / torso / dt if dt > 0 else 0.0
        out.append((p, v, s[0], s[1], sp))
    return out


# ----------------------------------------------------------------------
def _rot(rvec):
    return cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]


def _tdir(a, e):
    return np.array([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)])


def _angles(t):
    t = t / np.linalg.norm(t)
    return math.atan2(t[2], t[0]), math.asin(np.clip(t[1], -1, 1))


def midpoint(n1, n2, R, t):
    """Points in the space of the main webcam from normalised image points of both (x/z, y/z)."""
    d1 = np.column_stack([n1, np.ones(len(n1))])
    d2 = np.column_stack([n2, np.ones(len(n2))]) @ R          # rows: R^T d
    o2 = -R.T @ t
    w0 = -o2
    a = (d1 * d1).sum(1)
    b = (d1 * d2).sum(1)
    c = (d2 * d2).sum(1)
    d = d1 @ w0
    e = d2 @ w0
    den = np.maximum(a * c - b * b, 1e-12)
    s = (b * e - c * d) / den
    u = (a * e - b * d) / den
    return (s[:, None] * d1 + o2 + u[:, None] * d2) / 2


# limbs: they keep their length whatever the pose (shoulders and trunk bend, limbs do not)
LIMBS = [(11, 13), (12, 14), (13, 15), (14, 16), (23, 25), (24, 26), (25, 27), (26, 28), (23, 24)]
BONE_WEIGHT = 50.0      # 1% of a bone length weighs like half a pixel


class _Problem:
    """Correspondences frame by frame, (F, J, 2) for each webcam with weights (F, J), and how far they
    land from where the camera parameters say. With `bones` (pairs of indices into J) also how much the
    length of each limb changes from frame to frame: only the right focal lengths keep them steady."""

    def __init__(self, x1, x2, w, c1, c2, bones=()):
        self.x1, self.x2, self.w, self.c1, self.c2 = x1, x2, w, c1, c2
        self.sw = np.sqrt(w)[..., None]
        self.bones = list(bones)
        if self.bones:
            self.bv = np.stack([(w[:, a] > 0) & (w[:, b] > 0) for a, b in self.bones], 1)
            self.bn = np.maximum(self.bv.sum(0), 1)

    def unpack(self, th):
        return _rot(th[:3]), _tdir(th[3], th[4]), math.exp(th[5]), math.exp(th[6])

    def tri(self, th, x2=None):
        x2 = self.x2 if x2 is None else x2
        R, t, f1, f2 = self.unpack(th)
        F, J = self.x1.shape[:2]
        X = midpoint(((self.x1 - self.c1) / f1).reshape(-1, 2), ((x2 - self.c2) / f2).reshape(-1, 2), R, t)
        return X.reshape(F, J, 3)

    def errors(self, th, x2=None):
        """Pixel errors (F, J, 4) of every correspondence after triangulating it."""
        x2 = self.x2 if x2 is None else x2
        R, t, f1, f2 = self.unpack(th)
        X = self.tri(th, x2)
        self._X = X
        z1 = np.maximum(X[..., 2:3], 1e-3)
        Y = X @ R.T + t
        z2 = np.maximum(Y[..., 2:3], 1e-3)
        e1 = f1 * X[..., :2] / z1 + self.c1 - self.x1
        e2 = f2 * Y[..., :2] / z2 + self.c2 - x2
        return np.concatenate([e1, e2], axis=-1)

    def bone_dev(self):
        """Log length of each limb in each frame minus its mean (F, B), after errors()."""
        X = self._X
        L = np.stack([np.linalg.norm(X[:, a] - X[:, b], axis=1) for a, b in self.bones], 1)
        lg = np.log(np.maximum(L, 1e-6))
        mean = (lg * self.bv).sum(0) / self.bn
        return (lg - mean) * self.bv

    def residuals(self, th):
        r = (self.errors(th) * self.sw).ravel()
        if not self.bones:
            return r
        d = self.bone_dev()
        return np.concatenate([r, (BONE_WEIGHT * 0.15 * np.tanh(d / 0.15))[self.bv]])


def _lm(prob, th, iters=40, free=(0, 1, 2, 3, 4, 5, 6)):
    """Levenberg-Marquardt with a numeric Jacobian on the parameters in `free` (rotation 0-2,
    direction 3-4, log focal lengths 5-6)."""
    th = np.array(th, float)
    free = list(free)
    r = prob.residuals(th)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(free)))
        for k, j in enumerate(free):
            d = np.zeros(7)
            d[j] = 1e-6
            J[:, k] = (prob.residuals(th + d) - r) / 1e-6
        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(10):
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            new = th.copy()
            new[free] += step
            new[5:] = np.clip(new[5:], math.log(150), math.log(6000))
            rn = prob.residuals(new)
            cn = float(rn @ rn)
            if cn < cost:
                rel = (cost - cn) / max(cost, 1e-12)
                th, r, cost = new, rn, cn
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        if not improved or rel < 1e-7:
            break
    return th, cost


def _focal(size, fov_deg):
    """Focal length in pixels for a field of view measured on the long side of the picture."""
    return 0.5 * max(size) / math.tan(math.radians(fov_deg) / 2)


def _fov(size, f):
    return math.degrees(2 * math.atan(0.5 * max(size) / f))


def _start(m1, m2, c1, c2, f1, f2):
    """Rotation and direction from the essential matrix of points that do not depend on left and right."""
    n1 = ((m1 - c1) / f1).reshape(-1, 2).astype(np.float64)
    n2 = ((m2 - c2) / f2).reshape(-1, 2).astype(np.float64)
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999,
                                   threshold=3.0 / math.sqrt(f1 * f2))
    if E is None or E.shape != (3, 3):
        return None
    _, R, t, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask)
    a, e = _angles(t.ravel())
    return np.r_[cv2.Rodrigues(R)[0].ravel(), a, e, math.log(f1), math.log(f2)]


def solve(main, side, size_main, size_side, height_cm, log=None):
    """Works out the calibration from the samples of both webcams. Returns the dict that is saved."""
    say = log or (lambda *_: None)
    offset, clear = estimate_offset(main, side)
    say(T('ritardo {0:+.0f} ms (chiarezza {1:.2f})').format(offset * 1000, clear))
    pairs = pair(main, side, offset)
    pairs = [q for q in pairs if Collector._seen(q[0], q[1]) and Collector._seen(q[2], q[3])]
    if len(pairs) < 150:
        raise CalibError(T("Troppo pochi momenti in cui ti vedevano tutte e due le webcam. "
                         "Resta dove ti vedono entrambe e muoviti più a lungo."))
    if len(pairs) > 1500:                              # evenly spread, enough for 7 parameters
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, 1500).astype(int)]
    c1 = np.array(size_main, float) / 2
    c2 = np.array(size_side, float) / 2
    still = np.array([1.0 / (1.0 + (q[4] / 0.4) ** 2) for q in pairs])   # slow moments count more
    F = len(pairs)
    sub = np.arange(F) % max(1, F // 300) == 0

    # 1. start: points that are the same with left and right swapped, several guesses of the lenses
    mid = lambda p: np.array([(p[a] + p[b]) / 2 for a, b in MIDS])
    m1 = np.array([mid(q[0]) for q in pairs])
    m2 = np.array([mid(q[2]) for q in pairs])
    wm = np.repeat(still[:, None], len(MIDS), 1)
    pm = _Problem(m1[sub], m2[sub], wm[sub], c1, c2)
    best = None
    for fov1 in (55, 70, 85, 100):
        for fov2 in (55, 70, 85, 100):
            th = _start(m1, m2, c1, c2, _focal(size_main, fov1), _focal(size_side, fov2))
            if th is None:
                continue
            th, cost = _lm(pm, th, iters=15)
            if best is None or cost < best[1]:
                best = (th, cost)
    if best is None:
        raise CalibError(T("Non riesco a mettere insieme le due viste: prova a muoverti di più, piano."))
    th = best[0]

    # 2. all the body points, each frame with the left and right of the side view as it fits best,
    #    and the lenses that keep the limbs the same length
    P1 = np.array([q[0] for q in pairs])[:, USE]
    V1 = np.array([q[1] for q in pairs])[:, USE]
    P2s = [np.array([q[2] for q in pairs])[:, USE], np.array([q[2][SWAP] for q in pairs])[:, USE]]
    V2s = [np.array([q[3] for q in pairs])[:, USE], np.array([q[3][SWAP] for q in pairs])[:, USE]]
    idx = {j: k for k, j in enumerate(USE)}
    bones = [(idx[a], idx[b]) for a, b in LIMBS]
    huber = 4.0

    def build(th, frames):
        probe = _Problem(P1, P2s[0], np.ones(P1.shape[:2]), c1, c2)
        errs = []
        for k in (0, 1):
            m = (V1 > 0.5) & (V2s[k] > 0.5)
            e = np.minimum(np.linalg.norm(probe.errors(th, P2s[k]), axis=2), 50.0)
            errs.append((np.where(m, e, 0).sum(1) / np.maximum(m.sum(1), 1), e))
        swapped = errs[1][0] < errs[0][0]
        P2 = np.where(swapped[:, None, None], P2s[1], P2s[0])
        V2 = np.where(swapped[:, None], V2s[1], V2s[0])
        err = np.where(swapped[:, None], errs[1][1], errs[0][1])
        m = (V1 > 0.5) & (V2 > 0.5)
        w_rob = np.where(err <= huber, 1.0, huber / np.maximum(err, 1e-9))
        w = still[:, None] * np.minimum(V1, V2) * w_rob * m
        return _Problem(P1[frames], P2[frames], w[frames], c1, c2, bones), swapped, P2, m

    prob, swapped, _, _ = build(th, sub)
    th, _ = _lm(prob, th, iters=20)
    f1_0 = math.exp(th[5])
    cands = []
    for k in (0.5, 0.65, 0.8, 0.9, 1.0, 1.12, 1.25, 1.45, 1.7, 2.0, 2.4):
        t0 = th.copy()
        t0[5] = math.log(f1_0 * k)
        t0[6] = th[6] + math.log(k)
        t0, cost = _lm(prob, t0, iters=25, free=(0, 1, 2, 3, 4, 6))
        cands.append((cost, k, t0))
    cost, k, th = min(cands, key=lambda c: c[0])
    say(T("focale principale x{0:.2f} rispetto all'inizio").format(k))
    for rnd in range(3):
        prob, swapped, P2, m = build(th, np.ones(F, bool))
        th, cost = _lm(prob, th, iters=40)
        e = prob.errors(th)
        say(T('giro {0}: errore mediano {1:.2f} px, scambiati {2:.0%}, campo {3:.0f}°/{4:.0f}°').format(rnd + 1, np.median(np.linalg.norm(e[m][:, :2], axis=1)), swapped.mean(), _fov(size_main, math.exp(th[5])), _fov(size_side, math.exp(th[6]))))

    R, t, f1, f2 = prob.unpack(th)
    e = prob.errors(th)[m]
    err1 = float(np.median(np.linalg.norm(e[:, :2], axis=1)))
    err2 = float(np.median(np.linalg.norm(e[:, 2:], axis=1)))

    # 3. scale from the height, and how steady the bones come out
    X = prob.tri(th)
    ok = m
    pt = lambda j: X[:, idx[j]]
    vis = lambda j: ok[:, idx[j]]
    ear = (pt(7) + pt(8)) / 2
    heel = (pt(29) + pt(30)) / 2
    tall = np.linalg.norm(ear - heel, axis=1)
    tall_ok = vis(7) & vis(8) & vis(29) & vis(30)
    if tall_ok.sum() < 20:
        raise CalibError(T("Non ho visto abbastanza spesso testa e piedi insieme: servono per la scala."))
    unit = float(np.percentile(tall[tall_ok], 75))     # mostly standing: squats make it shorter
    scale = EAR_HEIGHT * height_cm / 100.0 / unit      # metres per unit
    bones_cm = {}
    for name, segs in BONES.items():
        vals = []
        for a, b in segs:
            okab = vis(a) & vis(b)
            if okab.sum() >= 20:
                L = np.linalg.norm(pt(a) - pt(b), axis=1)[okab] * scale * 100
                vals.append((float(np.median(L)), float(1.4826 * np.median(np.abs(L - np.median(L))))))
        if vals:
            bones_cm[name] = dict(cm=round(float(np.mean([v[0] for v in vals])), 1),
                                  spread_cm=round(float(np.mean([v[1] for v in vals])), 1))
    limbs = [bones_cm[k]["spread_cm"] for k in ("braccio", "avambraccio", "coscia", "gamba") if k in bones_cm]
    spread = float(np.median(limbs)) if limbs else 99.0
    t_m = t * scale
    return dict(FORMAT, data=datetime.now().strftime("%Y-%m-%d %H:%M"), altezza_cm=height_cm,
                main=dict(size=list(map(int, size_main)), f=f1, c=c1.tolist()),
                side=dict(size=list(map(int, size_side)), f=f2, c=c2.tolist()),
                campo_gradi=[round(_fov(size_main, f1), 1), round(_fov(size_side, f2), 1)],
                R=R.tolist(), t=t_m.tolist(), distanza_m=round(float(np.linalg.norm(t_m)), 3),
                angolo_gradi=round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 1),
                ritardo_s=round(offset, 3), chiarezza_ritardo=round(clear, 2),
                errore_px=[round(err1, 2), round(err2, 2)], ossa=bones_cm, variazione_ossa_cm=round(spread, 1),
                momenti=int(F), scambiati=round(float(swapped.mean()), 2),
                buona=bool(max(err1, err2) <= 8.0 and spread <= 3.0 and
                           all(45 <= _fov(sz, f) <= 120 for sz, f in ((size_main, f1), (size_side, f2)))))


def triangulate(cal, p1, p2):
    """3D points in metres, in the space of the main webcam, from pixel landmarks of both webcams."""
    R, t = np.array(cal["R"]), np.array(cal["t"])
    m, s = cal["main"], cal["side"]
    n1 = (np.asarray(p1, float) - m["c"]) / m["f"]
    n2 = (np.asarray(p2, float) - s["c"]) / s["f"]
    return midpoint(n1, n2, R, t)


# ----------------------------------------------------------------------
DATA_NAME = "calibrazione_raccolta.npz"
RESULT_NAME = "calibrazione_ultima_prova.json"


def keep(col, size_main, size_side, height_cm, folder):
    """The landmarks gathered for the last calibration (numbers only, no pictures), to work it out
    again or look at it when it went wrong. Overwritten each time."""
    def arrays(samples):
        if not samples:
            return np.zeros(0), np.zeros((0, 33, 2)), np.zeros((0, 33))
        return (np.array([s[0] for s in samples]), np.array([s[1] for s in samples]),
                np.array([s[2] for s in samples]))
    mt, mp_, mv = arrays(col.main)
    st, sp, sv = arrays(list(col.side))
    np.savez_compressed(os.path.join(folder, DATA_NAME), main_t=mt, main_pts=mp_, main_vis=mv, side_t=st,
                        side_pts=sp, side_vis=sv, size_main=np.array(size_main), size_side=np.array(size_side),
                        height_cm=float(height_cm))


def keep_result(out, folder):
    """How the last calibration went, even when it failed."""
    out = dict(out or {}, quando=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(folder, RESULT_NAME), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def save(cal, folder, main_id, side_id):
    """Writes the calibration next to the app (atomically), for the two webcams named (or numbered)
    main_id and side_id. Returns the path."""
    cal = dict(cal, webcam_principale=main_id, webcam_laterale=side_id)
    path = os.path.join(folder, FILE_NAME)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cal, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path


def load(folder, main_id, side_id):
    """The saved calibration of these two webcams, or None (missing, broken or for other webcams)."""
    try:
        with open(os.path.join(folder, FILE_NAME), encoding="utf-8") as f:
            cal = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(cal, dict) or cal.get("fonte") != FORMAT["fonte"]:
        return None
    if cal.get("webcam_principale") != main_id or cal.get("webcam_laterale") != side_id:
        return None
    return cal


def fits(cal, size_main, size_side):
    """True when the webcams answer with the picture sizes the calibration was made with: if the
    numbering of the webcams changed, the sizes usually tell."""
    return bool(cal) and tuple(cal["main"]["size"]) == tuple(size_main) and \
        tuple(cal["side"]["size"]) == tuple(size_side)


def describe(cal):
    """One line for the person about a saved calibration."""
    if not cal:
        return T("Non ancora calibrate")
    quality = T("buona") if cal.get("buona") else T("da rifare")
    return (T('Calibrate il {0}/{1}: precisione {2}, ossa stabili entro {3:.1f} cm, webcam a '
              '{4:.1f} m e {5:.0f}° tra loro').format(cal['data'][8:10], cal['data'][5:7], quality, cal['variazione_ossa_cm'], cal['distanza_m'], cal['angolo_gradi']))
