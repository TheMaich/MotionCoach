"""Neck stretches, tracked with the face mesh (478 points) instead of the body pose.

The head orientation is measured as three angles, relative to the person's own
neutral position (captured when they look straight at the camera):
  yaw   - turning the head; positive towards the person's left
  pitch - nodding; positive when the chin goes down
  roll  - ear towards shoulder; positive towards the person's left
Shoulders come from the body pose, to check that only the head moves.
The person can sit close to the camera: only face and shoulders are needed.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

import poses
from analysis import OneEuro
from poses import C, PoseAnalyzer, _ex
from lingua import T

# face-mesh landmarks: sides of the face, forehead, chin, nose tip
F_RIGHT, F_LEFT, F_TOP, F_CHIN, F_NOSE = 234, 454, 10, 152, 1
VIEW = T("di fronte, viso e spalle nel quadro")

SHOULDERS_STILL = C(T("Spalle ferme e basse"), "sh_tilt", None, 6, 8,
                    high_tip=T("Spalle basse e ferme: muovi solo la testa"), hl=("shoulders",))


def _neck(key, name, how, checks, aim, asym=None, target=20):
    ex = _ex(key, T("Collo"), name, VIEW, how, checks, asym=asym, target=target)
    ex.update(kind="neck", aim=aim)
    return ex


# aim = where the guide points the head (degrees, towards the working side)
NECK_EXERCISES = [
    _neck("collo_mento", T("Mento al petto"),
          T("Seduto o in piedi, schiena dritta. Lascia scendere piano il mento verso il petto, "
          "senza curvare le spalle. Senti allungare la parte dietro del collo."),
          [C(T("Mento verso il petto"), "pitch", 25, 65, 15, T("Porta il mento più verso il petto"),
             T("Non forzare, risali un po'"), w=3, hl=("head",)),
           C(T("Testa non ruotata"), "yaw_abs", None, 12, 15, high_tip=T("Guarda dritto, non ruotare la testa"),
             hl=("head",)),
           C(T("Testa non inclinata"), "roll_abs", None, 10, 12, high_tip=T("Tieni la testa dritta, non piegarla di lato"),
             hl=("head",)),
           SHOULDERS_STILL],
          aim=dict(pitch=40)),
    _neck("collo_laterale", T("Orecchio verso la spalla"),
          T("Guarda avanti e lascia cadere piano l'orecchio verso la spalla, senza alzare la spalla. "
          "Senti allungare il lato opposto del collo, muovendoti sempre piano."),
          [C(T("Orecchio verso la spalla"), "roll_A", 22, 50, 15, T("Inclina di più la testa verso la spalla"),
             T("Non forzare, risali un po'"), w=3, hl=("head",)),
           C(T("Sguardo avanti"), "yaw_abs", None, 15, 15, high_tip=T("Guarda avanti, non ruotare la testa"),
             hl=("head",)),
           C(T("Mento orizzontale"), "pitch_abs", None, 15, 15, high_tip=T("Tieni il mento parallelo al pavimento"),
             hl=("head",)),
           SHOULDERS_STILL],
          aim=dict(roll=33), asym=T("testa verso")),
    _neck("collo_rotazione", T("Rotazione del collo"),
          T("Testa dritta, ruota piano il mento verso una spalla come per guardare dietro di te. "
          "Fermati dove senti tirare, senza dolore e con le spalle ferme."),
          [C(T("Testa ruotata"), "yaw_A", 35, 80, 20, T("Ruota di più la testa verso la spalla"),
             T("Non forzare, torna un po' indietro"), w=3, hl=("head",)),
           C(T("Testa non inclinata"), "roll_abs", None, 12, 12, high_tip=T("Tieni la testa dritta mentre ruoti"),
             hl=("head",)),
           C(T("Mento orizzontale"), "pitch_abs", None, 15, 15, high_tip=T("Tieni il mento parallelo al pavimento"),
             hl=("head",)),
           SHOULDERS_STILL],
          aim=dict(yaw=50), asym=T("sguardo verso"), target=15),
    _neck("collo_diagonale", T("Naso verso l'ascella"),
          T("Ruota la testa di circa 45° e porta il naso verso l'ascella dello stesso lato. "
          "Allunga il muscolo tra collo e scapola del lato opposto, spesso teso da computer."),
          [C(T("Testa ruotata a metà"), "yaw_A", 20, 60, 15, T("Ruota la testa di circa 45°"),
             T("Ruota un po' meno, circa 45°"), w=2, hl=("head",)),
           C(T("Naso verso l'ascella"), "pitch", 20, 60, 15, T("Abbassa il naso verso l'ascella"),
             T("Non forzare, risali un po'"), w=3, hl=("head",)),
           SHOULDERS_STILL],
          aim=dict(yaw=38, pitch=35), asym=T("naso verso")),
]

NECK_ROUTINE = poses._routine(
    "collo", T("Collo e cervicale"),
    T("Seduto davanti alla camera. Per collo rigido da computer."),
    [("collo_mento", None), ("collo_laterale", None), ("collo_rotazione", None), ("collo_diagonale", None)],
    icon="neck")


# ----------------------------------------------------------------------
def head_pose(F):
    """Head angles in degrees and face geometry in pixels, from the face mesh.

    F: (478, 3) array in pixels; x right, y down, z smaller when closer to the camera.
    """
    right = F[F_LEFT] - F[F_RIGHT]          # across the face, towards the image right
    up = F[F_TOP] - F[F_CHIN]               # chin to forehead
    width, height = float(np.linalg.norm(right)), float(np.linalg.norm(up))
    if width < 1e-3 or height < 1e-3:
        return None
    right = right / width
    up = up - right * float(np.dot(up, right))
    up = up / max(float(np.linalg.norm(up)), 1e-6)
    n = np.cross(right, up)                 # direction the nose points to
    if n[2] > 0:                            # must point towards the camera (negative z)
        n = -n
    yaw = math.degrees(math.atan2(n[0], -n[2]))                    # + nose towards image right
    pitch = math.degrees(math.asin(float(np.clip(n[1], -1, 1))))   # + nose down
    # roll = rotation around the nose axis, so that turning and nodding together is not read as a tilt
    level = np.cross(n, np.array([0.0, 1.0, 0.0]))                 # "ear to ear" direction with no tilt
    ln = float(np.linalg.norm(level))
    tilt = math.degrees(math.atan2(up[0], -up[1]))                 # tilt as it looks in the image
    if ln < 0.2:                                                   # looking straight up or down
        roll = tilt
    else:
        level /= ln
        roll = math.degrees(math.atan2(float(np.dot(right, np.cross(level, n))), float(np.dot(right, level))))
    center = F[[F_RIGHT, F_LEFT, F_TOP, F_CHIN], :2].mean(axis=0)
    return dict(yaw=yaw, pitch=pitch, roll=roll, tilt=tilt, center=center, nose=F[F_NOSE, :2].copy(),
                rx=width / 2, ry=height / 2)


def _rot(deg):
    r = math.radians(deg)
    return np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])


class NeckAnalyzer(PoseAnalyzer):
    needs_face = True
    CAL_TIME, FACE_GRACE = 1.2, 1.0

    def reset(self):
        super().reset()
        self.neutral = None
        self.cal = deque()
        self.ang = OneEuro(min_cutoff=1.0, beta=0.05)
        self.last_face = None

    def adopt(self, other):
        self.lr_acc, self.face_acc = other.lr_acc, other.face_acc
        if isinstance(other, NeckAnalyzer):
            self.neutral, self.ang, self.last_face = other.neutral, other.ang, other.last_face

    def lost(self, t):
        st = super().lost(t)
        st["hint"] = T("Viso e spalle nel quadro, guarda la camera")
        return st

    # ------------------------------------------------------------------
    def _calibrate(self, t, m, sh_tilt, sh_mid, sh_w):
        """Neutral position: about a second of looking straight ahead, holding still."""
        self.cal.append((t, m["yaw"], m["pitch"], m["roll"], sh_tilt))
        while self.cal and t - self.cal[0][0] > self.CAL_TIME:
            self.cal.popleft()
        a = np.array(self.cal)
        steady = len(a) >= 8 and t - a[0, 0] > self.CAL_TIME * 0.8 and a[:, 1:].std(axis=0).max() < 3.0
        straight = abs(a[:, 1].mean()) < 25 and abs(a[:, 3].mean()) < 12
        if steady and straight:
            self.neutral = dict(yaw=float(a[:, 1].mean()), pitch=float(a[:, 2].mean()),
                                roll=float(a[:, 3].mean()), sh_tilt=float(a[:, 4].mean()),
                                center=(m["center"] - sh_mid) / sh_w, nose=(m["nose"] - m["center"]) / sh_w,
                                rx=m["rx"] / sh_w, ry=m["ry"] / sh_w)
            self.cal.clear()
        return self.neutral is not None

    def update(self, pts, vis, t, face=None):
        if min(vis[11], vis[12]) < 0.5:
            return self.lost(t)
        m = head_pose(face) if face is not None else None
        if m is None:
            if self.last_face is None or t - self.last_face[0] > self.FACE_GRACE:
                return self.lost(t)
            m = self.last_face[1]              # face briefly hidden (deep turn or nod): keep the last reading
        else:
            sm = self.ang(np.array([m["yaw"], m["pitch"], m["roll"]]), t)
            m.update(yaw=float(sm[0]), pitch=float(sm[1]), roll=float(sm[2]))
            self.last_face = (t, m)

        p = self.filt(np.asarray(pts, dtype=float), t)
        sL, sR = p[11], p[12]                  # the person's left shoulder is on the image right
        sh_mid, sh_w = (sL + sR) / 2, max(float(np.linalg.norm(sL - sR)), 1.0)
        sh_tilt = math.degrees(math.atan2(sL[1] - sR[1], abs(sL[0] - sR[0]) + 1e-6))
        guide = dict(sL=sL, sR=sR, base=sh_mid, center=m["center"], nose=m["nose"], rx=m["rx"], ry=m["ry"],
                     roll=m["tilt"], target=None)

        if self.neutral is None and not self._calibrate(t, m, sh_tilt, sh_mid, sh_w):
            st = self._state(t, True, tip=T("Guarda dritto verso la camera e resta fermo un attimo"),
                             event=None, bad=set(), neck=guide)
            st["prompt"] = dict(kind="calib", age=0.0, name="", text=T("testa dritta, spalle rilassate"))
            return st

        N = self.neutral
        yaw, pitch, roll = m["yaw"] - N["yaw"], m["pitch"] - N["pitch"], m["roll"] - N["roll"]
        tilt = abs(sh_tilt - N["sh_tilt"])

        def ev(sd):
            s = -1.0 if sd == "R" else 1.0
            f = dict(yaw_A=s * yaw, roll_A=s * roll, pitch=pitch, yaw_abs=abs(yaw), roll_abs=abs(roll),
                     pitch_abs=abs(pitch), sh_tilt=tilt)
            score, checks = poses.evaluate(self.ex, f)
            # one thing clearly wrong (head turned, shoulder raised) is enough to not count the hold
            score = min(score, 50.0 + 50.0 * min(c["score"] for c in checks))
            return score, checks, poses.LEFT if s > 0 else poses.RIGHT, poses.RIGHT if s > 0 else poses.LEFT, sd

        def extra(A, B):
            s = 1.0 if A is poses.LEFT else -1.0
            aim = self.ex["aim"]
            r_t = s * aim.get("roll", 0.0) + N["roll"]
            R = _rot(r_t)
            pivot = sh_mid + 0.3 * N["center"] * sh_w      # the neck bends along its length, not at the shoulders
            c_t = pivot + R @ (0.7 * N["center"] * sh_w)
            shift = np.array([math.sin(math.radians(s * aim.get("yaw", 0.0))) * N["rx"],
                              math.sin(math.radians(aim.get("pitch", 0.0))) * N["ry"]]) * sh_w
            guide["target"] = dict(center=c_t, roll=r_t, rx=N["rx"] * sh_w, ry=N["ry"] * sh_w,
                                   nose=c_t + R @ (N["nose"] * sh_w + shift))
            return dict(neck=guide)

        return self._advance(t, ev, extra)


# make the neck exercises and routine available to the rest of the app
for _e in NECK_EXERCISES:
    poses.EXERCISES.append(_e)
    poses.BY_KEY[_e["key"]] = _e
    poses.TARGETS[_e["key"]] = _e["target"]
poses.ANALYZERS["neck"] = NeckAnalyzer
poses.ROUTINES.insert(0, NECK_ROUTINE)
poses.ROUTINE_BY_KEY[NECK_ROUTINE["key"]] = NECK_ROUTINE
