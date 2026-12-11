"""Posture check: five short tests in front of the webcam, then a report.

1. standing still, facing the camera: shoulders, hips and head level, weight on both legs
2. five squats, facing the camera: knees caving in, hips drifting to one side
3. and 4. standing on one leg, left then right: how long, how steady
5. standing still, side on: head, trunk, hips and knees against a plumb line, weight on heels or toes

Only what 2D landmarks can show with some confidence is reported. They cannot see the arch of the
foot, the pressure under it or the curves of the spine, and the report says so.

The webcam does not have to stand level. The heels or the feet are not used as the level: tried on a
real webcam, the feet line came out 2-3 degrees off while the body was level, as much as what is being
measured. Instead the person stands once facing the webcam and once with their back to it. A shoulder
that is really lower changes side in the picture when they turn round, a tilted webcam does not: half
the difference of the two is the body, half the sum is the webcam, which also corrects the side test.
Only picture left and right are used for this, never the left/right labels of the landmarks, which
can get swapped seen from behind. Values are medians over seconds
of standing still; when the first and the second half disagree, the person was still settling and
only the later part is used; a value that never settles is reported as not measured.
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime

import numpy as np

from analysis import LEFT, RIGHT, angle3
from poses import floor_angle, rotate
from lingua import T

KEY = "postura"
FILE_NAME = "valutazioni_postura.json"
FORMAT = dict(fonte="motion-coach-postura", v=1)

STILL_SPEED = 0.25     # leg lengths per second: slower than this is standing still
STILL_AFTER = 1.0      # seconds of standing still before measuring starts
STEP_TIMEOUT = 45.0    # seconds to get into position before a test is skipped as not detected
NEXT_PAUSE = 4.0       # seconds to read the card of the next test before it starts
HOLD_MAX = 30.0        # single leg: seconds that count as a full result
SQUATS = 5
FRONT, SIDE, BACK = T("di fronte"), "di lato", T("di spalle")
HEEL_LIMIT = 6.0       # degrees: heels further off level than this are not side by side (lens bend is ~2-3)
EDGE = 0.95            # feet lower than this fraction of the picture height are at its edge: not reliable
EAR_HEIGHT = 0.91      # ear above the heel, as a fraction of standing height (for centimetres)

STEPS = [
    dict(key="fronte", name=T("In piedi di fronte"), view=FRONT, secs=15,
         how=T("Di fronte alla webcam, piedi alla larghezza delle anche con i talloni sulla stessa linea, "
             "braccia lungo i fianchi. Stai fermo come stai di solito, senza correggerti.")),
    dict(key="dietro", name=T("In piedi di spalle"), view=BACK, secs=10,
         how=T("Girati di spalle alla webcam, nello stesso punto e nella stessa posizione. Serve a togliere "
             "dalle misure l'inclinazione della webcam, così non devi spostarla.")),
    dict(key="squat", name=T("Squat di fronte"), view=FRONT, reps=SQUATS,
         how=T('Sempre di fronte: {0} squat lenti, braccia tese in avanti. Scendi fin dove ti '
               'viene comodo e torna su in piedi.').format(SQUATS)),
    dict(key="gamba_sx", name=T("Su una gamba: sinistra"), view=FRONT, leg="L", secs=HOLD_MAX,
         how=T('Mani sui fianchi, alza il piede destro e resta sulla gamba sinistra finché '
               'riesci, fino a {0:.0f} s. Meglio vicino a un muro, per appoggiarti se serve.').format(HOLD_MAX)),
    dict(key="gamba_dx", name=T("Su una gamba: destra"), view=FRONT, leg="R", secs=HOLD_MAX,
         how=T('Ora alza il piede sinistro e resta sulla gamba destra finché riesci, fino a {0:.0f} s.').format(HOLD_MAX)),
    dict(key="lato", name=T("In piedi di lato"), view=SIDE, secs=15,
         how=T("Girati di lato, al centro dell'immagine. Braccia lungo i fianchi, sguardo avanti, "
             "posizione naturale: non correggerti.")),
]

LIMITS = (T("Indicazioni da una webcam, con qualche grado di margine. Non vede l'arco del piede, la pressione "
          "sotto i piedi né le curve della schiena. Non sostituisce un fisioterapista: se senti dolore, "
          "fatti vedere."))

# which routine of the app helps, for each thing that came out not in line
ADVICE = dict(testa=T("Collo e cervicale"), testa_lato=T("Collo e cervicale"), spalle=T("Spalle forti"),
              busto=T("Spalle e braccia"), bacino=T("Gambe e anche"), ginocchia=T("Gambe e anche"),
              squat_ginocchia=T("Squat"), squat_bacino=T("Squat"), gamba_sx=T("Equilibrio"), gamba_dx=T("Equilibrio"),
              gambe=T("Equilibrio"), peso=T("Equilibrio"), appoggio=T("Equilibrio"))

# body segments: (share of body mass, landmark or pair of landmarks, fraction from the first to the second)
_SEGMENTS = [(0.081, (7, 8), None)] + [
    seg for S in (LEFT, RIGHT) for seg in (
        (0.028, (S["shoulder"], S["elbow"]), 0.5), (0.022, (S["elbow"], S["wrist"]), 0.5),
        (0.100, (S["hip"], S["knee"]), 0.433), (0.061, (S["knee"], S["ankle"]), 0.6))]


# ----------------------------------------------------------------------
def tilt(pl, pr):
    """Slope of the line between a point of the person's left side and the same point on the right, in
    degrees: > 0 when the left one is lower (y grows downwards). Same answer whichever way they face."""
    return math.degrees(math.atan2(pl[1] - pr[1], abs(pl[0] - pr[0]) + 1e-6))


def img_tilt(a, b):
    """Slope of the line between two points, in degrees: > 0 when the one on the image right is lower.
    Does not care which point is which: picture left and right only."""
    r, l = (a, b) if a[0] > b[0] else (b, a)
    return math.degrees(math.atan2(r[1] - l[1], abs(r[0] - l[0]) + 1e-6))


def centre_of_mass(p):
    """Rough centre of mass from the landmarks, with the usual share of body mass of each segment."""
    mid = lambda a, b: (p[a] + p[b]) / 2
    parts = [(0.497, (mid(11, 12) + mid(23, 24)) / 2), (0.081, mid(7, 8))]
    for m, (a, b), k in _SEGMENTS[1:]:
        parts.append((m, p[a] + k * (p[b] - p[a])))
    return sum(m * q for m, q in parts) / sum(m for m, _ in parts)


def leg_length(p, S):
    return float(np.linalg.norm(p[S["hip"]] - p[S["knee"]]) + np.linalg.norm(p[S["knee"]] - p[S["ankle"]]))


def view_of(p):
    """FRONT, SIDE or None: from how wide the shoulders look against the length of the trunk."""
    torso = float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2))
    if torso < 1:
        return None
    r = abs(p[11][0] - p[12][0]) / torso
    return FRONT if r > 0.45 else SIDE if r < 0.3 else None


def front_values(p, vis):
    """Raw measures of one frame seen from the front, or None when the feet are not seen well.
    Tilts are against the picture: the heel line is subtracted later, median from median, because
    a single frame of the heels is too shaky to be a reference."""
    if min(vis[i] for i in (27, 28, 29, 30)) < 0.5:
        return None
    leg = (leg_length(p, LEFT) + leg_length(p, RIGHT)) / 2
    c = centre_of_mass(p)
    xl, xr = p[27][0], p[28][0]
    gap = abs(xl - xr) / max(leg, 1e-6)
    # the floor under the feet: heels and ankles together, steadier than the heels alone
    return dict(heel=(tilt(p[29], p[30]) + tilt(p[27], p[28])) / 2, sh=tilt(p[11], p[12]), hip=tilt(p[23], p[24]), head=tilt(p[7], p[8]),
                sh_i=img_tilt(p[11], p[12]), hip_i=img_tilt(p[23], p[24]), head_i=img_tilt(p[7], p[8]),
                load=(c[0] - xr) / (xl - xr) if gap > 0.12 else float("nan"),
                sh_w=abs(p[11][0] - p[12][0]), hip_w=abs(p[23][0] - p[24][0]),
                tall=(p[29][1] + p[30][1]) / 2 - (p[7][1] + p[8][1]) / 2)


def back_values(p, vis):
    """Picture tilts of one frame with the back to the webcam, or None when shoulders or hips are not seen."""
    if min(vis[i] for i in (11, 12, 23, 24)) < 0.5:
        return None
    head = img_tilt(p[7], p[8]) if min(vis[7], vis[8]) >= 0.5 else float("nan")     # ears: often hidden
    return dict(sh_i=img_tilt(p[11], p[12]), hip_i=img_tilt(p[23], p[24]), head_i=head,
                nose=float(vis[0]), eyes=float(min(vis[2], vis[5])), tall=0.0)


def side_frame(p, vis):
    """What is kept of one frame seen from the side: the points, the half facing the camera and the slope
    of the foot. None when the foot or the ear are not seen well."""
    S = LEFT if sum(vis[LEFT[k]] for k in ("shoulder", "hip", "knee", "ankle")) >= \
        sum(vis[RIGHT[k]] for k in ("shoulder", "hip", "knee", "ankle")) else RIGHT
    ear = 7 if S is LEFT else 8
    if min(vis[S[k]] for k in ("ankle", "heel", "toe")) < 0.5 or vis[ear] < 0.3:
        return None
    return dict(p=np.array(p, float), S=S, ear=ear, roll=floor_angle((p[S["heel"]], p[S["toe"]])),
                tall=p[S["heel"]][1] - p[ear][1], low=max(p[S["heel"]][1], p[S["toe"]][1]))


def side_values(fr, roll):
    """Measures of one side frame, with the picture turned by the slope of the foot (median of all frames)."""
    S, ear = fr["S"], fr["ear"]
    q = rotate(fr["p"], -roll, fr["p"][S["ankle"]])
    fwd = 1.0 if q[S["toe"]][0] > q[S["heel"]][0] else -1.0
    f = lambda pt: (pt[0] - q[S["ankle"]][0]) * fwd           # how far in front of the ankle
    sh, hip, knee, an = q[S["shoulder"]], q[S["hip"]], q[S["knee"]], q[S["ankle"]]
    e = q[ear]

    def bend(a, b, c):
        """How far b sits off the straight line a-c, in degrees: > 0 when it is in front of it."""
        k = (b[1] - a[1]) / (c[1] - a[1]) if abs(c[1] - a[1]) > 1e-6 else 0.5
        ahead = (b[0] - (a[0] + k * (c[0] - a[0]))) * fwd
        return (180.0 - angle3(a, b, c)) * (1.0 if ahead >= 0 else -1.0)

    c = centre_of_mass(q)
    foot = f(q[S["toe"]]) - f(q[S["heel"]])
    return dict(head=math.degrees(math.atan2(f(e) - f(sh), sh[1] - e[1])),
                trunk=math.degrees(math.atan2(f(sh) - f(hip), hip[1] - sh[1])),
                pelvis=bend(an, hip, sh), knee=bend(hip, knee, an),
                load=(f(c) - f(q[S["heel"]])) / foot if foot > 1 else float("nan"))


def _med(frames, k):
    v = np.array([f[k] for f in frames], float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) >= max(5, len(frames) // 3) else None


def _minus(a, b):
    return None if a is None or b is None else a - b


def _steady(frames, fn, tol):
    """fn(frames) over all the frames, when the first and the second half of them give the same answer
    within tol: a median of hundreds of shaky frames is precise, one that drifts is not. Else None."""
    for part in (frames, frames[len(frames) // 3:], frames[len(frames) // 2:]):   # settling at the start
        if len(part) < 20:
            return None
        h = len(part) // 2
        a, b, whole = fn(part[:h]), fn(part[h:]), fn(part)
        if a is not None and b is not None and whole is not None and abs(a - b) <= tol:
            return whole
    return None


def _grade(v, ok, mild):
    a = abs(v)
    return "ok" if a < ok else "lieve" if a < mild else "marcato"


def _side(v):
    return T("sinistra") if v > 0 else T("destra")


A_BIT = T("un po' ")
CAVEAT = T("se la webcam non è inclinata")


def _caveat(rows, keys):
    """The note that these values are right only with a level webcam (its tilt could not be measured)."""
    for r in rows:
        if r["key"] in keys and r["level"] != "nd" and r["area"] != "Spalle rispetto al bacino":
            r["text"] = r["text"][:-1] + f", {CAVEAT})" if r["text"].endswith(")") else r["text"] + f" ({CAVEAT})"


def _row(key, area, level, text, value=None, unit=""):
    return dict(key=key, area=area, level=level, text=text, value=value, unit=unit)


def _nd(key, area, why):
    return _row(key, area, "nd", why)


# ----------------------------------------------------------------------
def front_measures(frames, back=None):
    """Medians of the frames facing the camera, None where not steady. With the frames of the back to the
    camera, shoulders, hips and head are the body alone ('level' True) and 'roll' is the webcam's tilt;
    without, they are against the picture and right only with a level webcam."""
    m = dict(heel=_steady(frames, lambda fr: _med(fr, "heel"), 2.5),
             sh=_steady(frames, lambda fr: _med(fr, "sh"), 1.5),
             hip=_steady(frames, lambda fr: _med(fr, "hip"), 2.0),
             head=_steady(frames, lambda fr: _med(fr, "head"), 2.0),
             sh_hip=_steady(frames, lambda fr: _minus(_med(fr, "sh"), _med(fr, "hip")), 2.0),
             load=_steady(frames, lambda fr: _med(fr, "load"), 0.08))
    m["sh_w"], m["hip_w"] = _med(frames, "sh_w"), _med(frames, "hip_w")
    m["level"], m["roll"] = False, None
    if back:
        pair = {k: (_steady(frames, lambda fr, k=k: _med(fr, k + "_i"), tol),
                    _steady(back, lambda fr, k=k: _med(fr, k + "_i"), tol))
                for k, tol in (("sh", 1.5), ("hip", 2.0), ("head", 2.0))}
        rolls = [(f + b) / 2 for k, (f, b) in pair.items() if k != "head" and f is not None and b is not None]
        if rolls:
            m["level"], m["roll"] = True, float(np.mean(rolls))
            for k, (f, b) in pair.items():            # one not seen well from behind: the webcam's tilt taken off
                if f is not None:
                    m[k] = (f - b) / 2 if b is not None else f - m["roll"]
    return m


def report_front(frames, cm_per_px, back=None):
    """Rows of the report from the frames of standing still facing the camera (and with the back to it)."""
    if not frames:
        return [_nd("spalle", T("Spalle"), T("Non misurato: non ti ho visto fermo con i piedi nel quadro"))]
    m = front_measures(frames, back)
    cm = lambda deg, width: abs(math.tan(math.radians(deg)) * width * cm_per_px)
    rows = []
    if m["sh"] is not None:
        g = _grade(m["sh"], 1.5, 3.0)
        rows.append(_row("spalle", T("Spalle"), g, T("Alla stessa altezza") if g == "ok" else
                         T('Spalla {0} più bassa di circa {1:.0f} cm').format(_side(m['sh']), max(cm(m['sh'], m['sh_w']), 1)),
                         round(m["sh"], 1), "°"))
    elif m["sh_hip"] is not None:
        g = _grade(m["sh_hip"], 2.0, 4.0)
        rows.append(_row("spalle", "Spalle rispetto al bacino", g,
                         T("Parallele al bacino") if g == "ok" else
                         T('Spalla {0} più bassa rispetto al bacino, {1:.0f}°').format(_side(m['sh_hip']), abs(m['sh_hip'])),
                         round(m["sh_hip"], 1), "°"))
    else:
        rows.append(_nd("spalle", T("Spalle"), T("Non misurato: troppo movimento")))
    if m["hip"] is not None:
        g = _grade(m["hip"], 2.5, 5.0)
        rows.append(_row("bacino_fronte", T("Bacino"), g, T("Alla stessa altezza") if g == "ok" else
                         T('Anca {0} più bassa di circa {1:.0f} cm (indicativo)').format(_side(m['hip']), max(cm(m['hip'], m['hip_w']), 1)), round(m["hip"], 1), "°"))
    else:
        rows.append(_nd("bacino_fronte", T("Bacino"), T("Non misurato: troppo movimento")))
    if m["head"] is not None:
        g = _grade(m["head"], 2.5, 5.0)
        rows.append(_row("testa_lato", T("Testa"), g, T("Dritta") if g == "ok" else
                         T('Inclinata verso la spalla {0}, {1:.0f}°').format(_side(m['head']), abs(m['head'])),
                         round(m["head"], 1), "°"))
    if not m["level"]:                     # no stand with the back to the webcam: its tilt is in these
        _caveat(rows, ("spalle", "bacino_fronte", "testa_lato"))
    if m["load"] is not None:
        d = m["load"] - 0.5
        g = _grade(d, 0.15, 0.25)
        rows.append(_row("peso", T("Peso tra le gambe"), g, T("Distribuito su tutte e due") if g == "ok" else
                         T('{0} sulla gamba {1}').format(T('Più') if g == 'lieve' else T('Quasi tutto'), _side(d)), round(d, 2)))
    else:
        rows.append(_nd("peso", T("Peso tra le gambe"), T("Non misurato: piedi troppo vicini o in movimento")))
    return rows


def report_squat(bottoms):
    """Rows from the lowest point of each squat."""
    if len(bottoms) < 2:
        return [_nd("squat_ginocchia", T("Ginocchia nello squat"), T("Non misurato: servono almeno 2 squat"))]
    knee = float(np.median([b["knees"] for b in bottoms]))
    shift = float(np.median([b["shift"] for b in bottoms]))
    g = "ok" if knee >= 0.9 else "lieve" if knee >= 0.75 else "marcato"
    rows = [_row("squat_ginocchia", T("Ginocchia nello squat"), g,
                 T("Restano in linea con i piedi") if g == "ok" else
                 T("Vanno un po' verso l'interno") if g == "lieve" else T("Vanno verso l'interno"),
                 round(knee, 2))]
    g = _grade(shift, 0.08, 0.15)
    rows.append(_row("squat_bacino", T("Bacino nello squat"), g, T("Scende al centro") if g == "ok" else
                     T('Si sposta {0}verso {1}').format(A_BIT if g == 'lieve' else '', _side(shift)),
                     round(shift, 2)))
    return rows


def report_leg(key, leg, held, sway_cm):
    word = T("sinistra") if leg == "L" else T("destra")
    area = T('Su una gamba, {0}').format(word)
    if held is None:
        return _nd(key, area, T("Non misurato: non ti ho visto alzare il piede"))
    g = "ok" if held >= 25 else "lieve" if held >= 10 else "marcato"
    text = (T('Fino in fondo, {0:.0f} s').format(HOLD_MAX) if held >= HOLD_MAX - 0.05 else
            T('{0:.0f} s, poi hai appoggiato il piede').format(held))
    if sway_cm is not None:
        text += T(', oscillazione {0:.1f} cm').format(sway_cm)
    return _row(key, area, g, text, round(held, 1), "s")


def report_legs(l, r):
    """Difference between the two legs, only when both were measured."""
    if l is None or r is None:
        return []
    d = l - r
    if abs(d) < max(5.0, 0.3 * max(l, r)):
        return [_row("gambe", T("Differenza tra le gambe"), "ok", T("Simile sulle due gambe"), round(d, 1), "s")]
    return [_row("gambe", T("Differenza tra le gambe"), "lieve",
                 T('Più stabile sulla {0}, {1:.0f} s in più').format(_side(d), abs(d)), round(d, 1), "s")]


def side_measures(frames, roll=None):
    """Medians of the side frames, None where not steady. 'flat': heel and toe were seen well enough to
    say where the weight falls on the foot (steady, not at the bottom edge of the picture)."""
    rolls = np.array([fr["roll"] for fr in frames], float)
    q1, q3 = np.percentile(rolls, [25, 75]) if len(rolls) else (0.0, 99.0)
    flat = len(rolls) > 0 and q3 - q1 < 9.0 and abs(float(np.median(rolls))) < 10.0 and \
        sum(fr.get("edge", False) for fr in frames) < len(frames) / 2
    vals = [side_values(fr, roll or 0.0) for fr in frames]     # roll: the webcam's, from front and back
    m = {k: _steady(vals, lambda fr, k=k: _med(fr, k), tol)
         for k, tol in (("head", 4.0), ("trunk", 2.0), ("pelvis", 2.5), ("knee", 2.5), ("load", 0.08))}
    m["flat"] = flat
    return m


def report_side(frames, roll=None):
    if not frames:
        return [_nd("testa", T("Testa di lato"), T("Non misurato: non ti ho visto fermo di lato"))]
    m = side_measures(frames, roll)
    rows = []
    if m["head"] is not None:
        g = _grade(max(m["head"], 0.0), 15.0, 25.0)
        rows.append(_row("testa", T("Testa di lato"), g, T("Sopra le spalle") if g == "ok" else
                         (T("Un po' in avanti rispetto alle spalle, {0:.0f}°") if g == 'lieve' else
                          T("In avanti rispetto alle spalle, {0:.0f}°")).format(m['head']), round(m["head"], 1), "°"))
    else:
        rows.append(_nd("testa", T("Testa di lato"), T("Non misurato: troppo movimento")))
    if m["trunk"] is not None:
        g = _grade(m["trunk"], 5.0, 10.0)
        rows.append(_row("busto", T("Busto"), g, T("Verticale") if g == "ok" else
                         T('Inclinato {0} di {1:.0f}°').format(T('in avanti') if m['trunk'] > 0 else T('indietro'), abs(m['trunk'])),
                         round(m["trunk"], 1), "°"))
    else:
        rows.append(_nd("busto", T("Busto"), T("Non misurato: troppo movimento")))
    if m["pelvis"] is not None:
        g = _grade(m["pelvis"], 4.0, 8.0)
        rows.append(_row("bacino", T("Bacino di lato"), g, T("In linea tra spalle e caviglie") if g == "ok" else
                         T('Spinto {0} rispetto a spalle e piedi').format(T('in avanti') if m['pelvis'] > 0 else T('indietro')),
                         round(m["pelvis"], 1), "°"))
    else:
        rows.append(_nd("bacino", T("Bacino di lato"), T("Non misurato: troppo movimento")))
    if m["knee"] is not None:
        k = m["knee"]
        if k < 0:
            g = _grade(k, 4.0, 8.0)
            text = T("Distese") if g == "ok" else T('In iperestensione, spinte indietro di {0:.0f}°').format(abs(k))
        else:
            g = "ok" if k < 10 else "lieve"
            text = T("Distese") if k < 4 else T("Appena piegate") if k < 10 else T('Piegate di {0:.0f}°').format(k)
        rows.append(_row("ginocchia", T("Ginocchia di lato"), g, text, round(k, 1), "°"))
    else:
        rows.append(_nd("ginocchia", T("Ginocchia di lato"), T("Non misurato: troppo movimento")))
    if m["load"] is not None and m["flat"]:
        v = m["load"]
        g = "ok" if 0.3 <= v <= 0.6 else "lieve"
        rows.append(_row("appoggio", T("Appoggio dei piedi"), g,
                         T("Peso al centro del piede") if g == "ok" else
                         T("Peso spostato sugli avampiedi") if v > 0.6 else T("Peso spostato sui talloni"), round(v, 2)))
    elif sum(fr.get("edge", False) for fr in frames) >= len(frames) / 2:
        rows.append(_nd("appoggio", T("Appoggio dei piedi"), T("Non misurato: piedi sul bordo basso dell'immagine")))
    else:
        rows.append(_nd("appoggio", T("Appoggio dei piedi"), T("Non misurato: piede non visto bene")))
    if roll is None:                       # head and trunk are against the vertical of the picture
        _caveat(rows, ("testa", "busto"))
    return rows


GOOD_TIPS = (T("Perfetto, resta così"), T("Resta in equilibrio"), T("Fatto"))
GOOD_END = T('{0} di {1}, continua').split("{1}")[-1]      # the squat count, going well


def good_tip(tip):
    """True when the tip says things are going well (shown in green), not what to fix."""
    return tip in GOOD_TIPS or tip.endswith(GOOD_END)


def advice(rows):
    """Routines of the app that work on what came out not in line, without repeats."""
    out = []
    for r in rows:
        name = ADVICE.get(r["key"])
        if r["level"] in ("lieve", "marcato") and name and name not in out:
            out.append(name)
    return out


# ----------------------------------------------------------------------
class PostureAnalyzer:
    """Runs the tests one after the other, moving on by itself, and builds the report."""

    needs_face = False

    def __init__(self, previous=None):
        self.height_cm = 175.0
        self.previous = previous         # the last saved check, to show what changed
        self.floor = None
        self.frame_w = self.frame_h = None
        self.reset()

    def set_floor(self, line):
        self.floor = line                # not used: the heels and the foot give the level

    def set_frame(self, w, h):
        self.frame_w, self.frame_h = w, h

    def reset(self):
        self.i = 0
        self.pending = None              # event of a test ended by a button, for the next state
        self.rows = {}                   # step key -> rows of the report
        self.summary = [""] * len(STEPS)
        self.finished = False
        self.report = None
        self.cm_per_px = []
        self.legs = {}
        self.front_frames, self.back_frames = [], []
        self.roll = None                 # the webcam's tilt, from standing facing it and with the back to it
        self._start_step(None)

    def _start_step(self, t):
        self.t_step = t                  # when the step started (None: on the next frame)
        self.frames = []
        self.still_since = None
        self.prev = None
        self.speed = 0.0
        self.base = None                 # squat: hip height standing
        self.down = None                 # squat: lowest point of the squat in progress
        self.bottoms = []
        self.lift_since = self.hold_t0 = self.down_since = None
        self.hold_pts = []
        self.held = 0.0

    def skip(self, delta, t):
        if self.finished and delta < 0:
            self.finished, self.report = False, None
            self.i = len(STEPS) - 1
        else:
            if delta > 0 and not self.finished:
                self.pending = self._finish_step(t, skipped=True)     # sent with the next state
                return
            self.i = max(0, self.i + delta)
        self._start_step(t)

    # ------------------------------------------------------------------
    @property
    def step(self):
        return STEPS[min(self.i, len(STEPS) - 1)]

    def _limit(self):
        """Seconds to get into position: longer for the first test, the person is walking away from the PC."""
        return STEP_TIMEOUT if self.i else 3 * STEP_TIMEOUT

    def _ready(self, t):
        return self.t_step is not None and t - self.t_step >= (NEXT_PAUSE if self.i else 1.0)

    def lost(self, t):
        if self.t_step is None:
            self.t_step = t
        self.still_since = None
        self.prev = None
        if self.hold_t0 is not None and not self.finished:      # out of the picture while on one leg
            self.down_since = self.down_since or t
            if t - self.down_since >= 1.0:
                tip, ev = self._end_hold(self.down_since)
                return self._state(t, False, tip, ev)
        if not self.finished and t - self.t_step > self._limit() and not self.frames and not self.bottoms:
            ev = self._finish_step(t, skipped=True)
            return self._state(t, False, "", ev)
        return self._state(t, False, "")

    def update(self, pts, vis, t, face=None):
        p = np.asarray(pts, float)
        if self.t_step is None:
            self.t_step = t
        main = ("shoulder", "hip", "knee", "ankle")
        if max(np.mean([vis[S[k]] for k in main]) for S in (LEFT, RIGHT)) < 0.5:
            return self.lost(t)
        if self.finished:
            return self._state(t, True, T("Valutazione finita: i risultati sono nel pannello"), None, p, vis)
        c = centre_of_mass(p)
        leg = max(leg_length(p, LEFT), leg_length(p, RIGHT))
        if self.prev is not None:
            dt = max(t - self.prev[0], 1e-3)
            cs = self.prev[1] + (1 - math.exp(-dt / 0.25)) * (c - self.prev[1])
            v = float(np.linalg.norm(cs - self.prev[1])) / dt / max(leg, 1e-6)
            self.speed += (1 - math.exp(-dt / 0.3)) * (v - self.speed)
        else:
            cs = c
        self.prev = (t, cs)
        still = self.speed < STILL_SPEED
        self.still_since = (self.still_since or t) if still else None
        view = view_of(p)
        step = self.step
        tip, ev = "", None
        if not self._ready(t):
            tip = T('Prossima prova: {0}, mettiti {1}').format(step['name'], step['view'])
        elif view != (FRONT if step["view"] == BACK else step["view"]):      # from behind it looks like the front
            tip = T('Mettiti {0} rispetto alla webcam').format(step['view'])
            if t - self.t_step > self._limit() and not self.frames and not self.bottoms:
                ev = self._finish_step(t, skipped=True)
        elif step["key"] in ("fronte", "dietro", "lato"):
            tip, ev = self._still_test(p, vis, t)
        elif step["key"] == "squat":
            tip, ev = self._squat(p, vis, t, leg)
        else:
            tip, ev = self._one_leg(p, vis, t, leg, c)
        return self._state(t, True, tip, ev, p, vis)

    # ------------------------------------------------------------------
    def _still_test(self, p, vis, t):
        step = self.step
        if self.frame_w:                      # the lens bends the picture least in the middle
            x = (p[23][0] + p[24][0]) / 2 / self.frame_w
            if not 0.3 <= x <= 0.7:
                return T("Spostati verso il centro dell'immagine"), None
        if t - self.t_step > 2 * self._limit():            # never still long enough: report what there is
            return T("Fatto"), self._finish_step(t, skipped=True)
        if self.still_since is None or t - self.still_since < STILL_AFTER:
            return T("Stai fermo, braccia lungo i fianchi"), None
        f = dict(fronte=front_values, dietro=back_values, lato=side_frame)[step["key"]](p, vis)
        if f is None:
            return (T("Non vedo bene spalle e fianchi") if step["key"] == "dietro" else
                    T("Non vedo bene i piedi: devono essere nel quadro")), None
        if step["view"] == SIDE:
            f["edge"] = bool(self.frame_h and f["low"] > EDGE * self.frame_h)
        self.frames.append((t, f))
        if f["tall"] > 1:
            self.cm_per_px.append(self.height_cm * EAR_HEIGHT / f["tall"])
        heel = _med([g for _, g in self.frames[-45:]], "heel") if step["key"] == "fronte" else None
        if heel is not None and len(self.frames) > 20 and abs(heel) > HEEL_LIMIT * 1.5:
            tip = T("Metti i talloni sulla stessa linea, uno accanto all'altro")
        else:
            tip = T("Perfetto, resta così")
        if self._measured(t) >= step["secs"]:
            return T("Fatto"), self._finish_step(t)
        return tip, None

    def _measured(self, t):
        """Seconds of usable frames collected so far (gaps of more than half a second do not count)."""
        tot = 0.0
        for (a, _), (b, _) in zip(self.frames, self.frames[1:]):
            tot += min(b - a, 0.5)
        return tot

    def _squat(self, p, vis, t, leg):
        hip_y = (p[23][1] + p[24][1]) / 2
        if self.base is None:
            if self.still_since is None or t - self.still_since < STILL_AFTER:
                return T("In piedi fermo un momento, poi inizia gli squat"), None
            self.base = hip_y
        d = (hip_y - self.base) / leg
        if d < 0.03 and self.down is None:
            self.base = 0.9 * self.base + 0.1 * hip_y          # follows small changes while standing
        if self.down is None and d > 0.18:
            self.down = dict(d=d)
        if self.down is not None:
            if d >= self.down["d"]:
                xl, xr = p[27][0], p[28][0]
                ankles = abs(xl - xr)
                if ankles > 1:
                    hips = (p[23][0] + p[24][0]) / 2
                    self.down = dict(d=d, knees=abs(p[25][0] - p[26][0]) / ankles,
                                     shift=(hips - xr) / (xl - xr) - 0.5)
            if d < 0.06:
                if "knees" in self.down:
                    self.bottoms.append(self.down)
                self.down = None
                if len(self.bottoms) >= SQUATS:
                    return T("Fatto"), self._finish_step(t)
                return T('{0} di {1}, continua').format(len(self.bottoms), SQUATS), None
            return T("Torna su in piedi"), None
        if t - self.t_step > 2 * STEP_TIMEOUT:
            return T("Fatto"), self._finish_step(t, skipped=not self.bottoms)
        return (T("Scendi in squat") if not self.bottoms else T('{0} di {1}, continua').format(len(self.bottoms), SQUATS)), None

    def _one_leg(self, p, vis, t, leg, c):
        stand = LEFT if self.step["leg"] == "L" else RIGHT
        up = RIGHT if stand is LEFT else LEFT
        lift = (p[stand["ankle"]][1] - p[up["ankle"]][1]) / leg
        wrong = lift < -0.08
        lifted = lift > 0.08 and vis[up["ankle"]] > 0.3
        if self.hold_t0 is None:
            if wrong:
                self.lift_since = None
                return T("Alza l'altro piede: resta sulla gamba {0}").format(T('sinistra') if stand is LEFT else T('destra')), None
            if lifted:
                self.lift_since = self.lift_since or t
                if t - self.lift_since >= 0.3:
                    self.hold_t0, self.hold_pts, self.down_since = self.lift_since, [], None
            else:
                self.lift_since = None
                if t - self.t_step > STEP_TIMEOUT:
                    return T("Non ti ho visto alzare il piede"), self._finish_step(t, skipped=True)
                return T('Alza il piede {0}').format(T('destro') if stand is LEFT else T('sinistro')), None
        if self.hold_t0 is not None:
            self.held = t - self.hold_t0
            self.hold_pts.append(float(c[0]))
            if lifted:
                self.down_since = None
            else:
                self.down_since = self.down_since or t
                if t - self.down_since >= 0.4:
                    return self._end_hold(self.down_since)
            if self.held >= HOLD_MAX:
                return self._end_hold(t)
            return T("Resta in equilibrio"), None
        return "", None

    def _end_hold(self, t_end):
        held = max(t_end - self.hold_t0, 0.0)
        if held < 2.0:                     # a false start: try again
            self.hold_t0, self.lift_since, self.held = None, None, 0.0
            return T("Riprova: alza il piede e resta in equilibrio"), None
        self.held = min(held, HOLD_MAX)
        return T("Fatto"), self._finish_step(t_end)

    # ------------------------------------------------------------------
    def _scale(self):
        return float(np.median(self.cm_per_px)) if self.cm_per_px else None

    def _finish_step(self, t, skipped=False):
        step = self.step
        k = step["key"]
        cm_px = self._scale()
        if k == "fronte":
            self.front_frames = [f for _, f in self.frames]
            self.rows[k] = report_front(self.front_frames, cm_px or 0.0)
            self.summary[self.i] = "non rilevato" if skipped and not self.frames else T("fatto")
        elif k == "dietro":                # the front rows again, now without the webcam's tilt
            self.back_frames = [f for _, f in self.frames]
            if self.front_frames:
                self.rows["fronte"] = report_front(self.front_frames, cm_px or 0.0, self.back_frames)
                self.roll = front_measures(self.front_frames, self.back_frames)["roll"]
            self.summary[self.i] = "non rilevato" if skipped and not self.frames else T("fatto")
        elif k == "lato":
            self.rows[k] = report_side([f for _, f in self.frames], self.roll)
            self.summary[self.i] = "non rilevato" if skipped and not self.frames else T("fatto")
        elif k == "squat":
            self.rows[k] = report_squat(self.bottoms)
            self.summary[self.i] = T('{0} squat').format(len(self.bottoms)) if self.bottoms else "non rilevato"
        else:
            held = self.held if (self.hold_t0 is not None and not skipped) else None
            sway = None
            if held is not None and cm_px and len(self.hold_pts) > 10:
                sway = float(np.std(self.hold_pts)) * cm_px
            self.legs[step["leg"]] = held
            self.rows[k] = [report_leg(k, step["leg"], held, sway)]
            self.summary[self.i] = "non rilevato" if held is None else f"{held:.0f} s"
        self.i += 1
        self._start_step(t)
        if self.i < len(STEPS):
            return "step_done"
        self.finished = True
        self.report = self._report()
        return "routine_done"

    def _report(self):
        rows = []
        for s in STEPS:
            rows += self.rows.get(s["key"], [])
            if s["key"] == "gamba_dx":
                rows += report_legs(self.legs.get("L"), self.legs.get("R"))
        before = {r.get("chiave"): r for r in (self.previous or {}).get("risultati", [])}
        for r in rows:
            b = before.get(r["key"])
            if b and b.get("livello") in ("ok", "lieve", "marcato") and r["level"] != "nd":
                r["before"], r["before_level"] = b.get("valore"), b["livello"]
        return dict(rows=rows, advice=advice(rows), height_cm=self.height_cm,
                    measured=sum(r["level"] != "nd" for r in rows))

    # ------------------------------------------------------------------
    def _progress(self, t):
        """(fraction done, big text, small text) for the step in progress."""
        step = self.step
        if self.finished:
            return 1.0, "✓", T("fatto")
        if "reps" in step:
            n = len(self.bottoms)
            return n / step["reps"], str(n), T('di {0}').format(step['reps'])
        if "leg" in step:
            return (min(self.held / HOLD_MAX, 1.0), f"{self.held:.0f}" if self.hold_t0 is not None else "–",
                    T('di {0:.0f} s').format(HOLD_MAX))
        done = self._measured(t)
        return min(done / step["secs"], 1.0), f"{max(step['secs'] - done, 0):.0f}", T("s da fermo")

    def _live(self):
        """A few values of the last frame, to see that the measuring works."""
        last = [f for _, f in self.frames[-45:]]
        if len(last) < 10:
            return []
        fmt = lambda v, f: "–" if v is None else f.format(v)
        if self.step["key"] == "dietro":
            if not self.front_frames:
                return []
            body = lambda k: _minus(_med(self.front_frames, k + "_i"), _med(last, k + "_i"))
            half = lambda k: None if body(k) is None else body(k) / 2
            return [(T("Spalle"), fmt(half("sh"), "{:+.1f}°")), (T("Bacino"), fmt(half("hip"), "{:+.1f}°")),
                    (T("Testa"), fmt(half("head"), "{:+.1f}°"))]
        if self.step["view"] == FRONT:
            return [(T("Spalle"), fmt(_med(last, "sh"), "{:+.1f}°")), (T("Bacino"), fmt(_med(last, "hip"), "{:+.1f}°")),
                    (T("Testa"), fmt(_med(last, "head"), "{:+.1f}°"))]
        vals = [side_values(f, self.roll or 0.0) for f in last]
        return [(T("Testa avanti"), fmt(_med(vals, "head"), "{:.0f}°")), (T("Busto"), fmt(_med(vals, "trunk"), "{:+.0f}°")),
                (T("Ginocchia"), fmt(_med(vals, "knee"), "{:+.0f}°"))]

    def _state(self, t, tracked, tip, event=None, p=None, vis=None):
        if event is None and self.pending:
            event, self.pending = self.pending, None
        step = self.step
        frac, big, small = self._progress(t)
        prompt = None
        if self.finished:
            prompt = dict(kind="routine_done", age=0.0, name=T("Valutazione della postura"),
                          title=T("Valutazione finita"), text=T('{0} misure, i risultati sono nel pannello').format(self.report['measured']))
        elif self.t_step is not None and not self._ready(t):
            prompt = dict(kind="next", age=t - self.t_step, name=step["name"], title=T('Prova {0}: {1}').format(self.i + 1, step['name']),
                          text=T('mettiti {0}').format(T(step['view'])))
        st = dict(mode="posture", tracked=tracked, t=t, i=min(self.i, len(STEPS) - 1), n=len(STEPS),
                  steps=[dict(name=s["name"], view=s["view"], status=self.summary[k],
                              current=(k == self.i and not self.finished)) for k, s in enumerate(STEPS)],
                  step=step, frac=frac, big=big, small=small, live=self._live() if not self.finished else [],
                  tip=tip, event=event, prompt=prompt, finished=self.finished, report=self.report,
                  height_cm=self.height_cm, bad=set())
        if p is not None:
            st["all"] = p
            st["guide"] = self._guide(p, vis)
        return st

    def _guide(self, p, vis):
        """Lines drawn on the video: the vertical under the feet and where the centre of mass falls."""
        c = centre_of_mass(p)
        if self.step["view"] in (FRONT, BACK) or view_of(p) == FRONT:
            mid = (p[27] + p[28]) / 2
            if "leg" in self.step and not self.finished:          # on one leg: the line rises from that foot
                mid = p[(LEFT if self.step["leg"] == "L" else RIGHT)["ankle"]]
            return dict(kind="front", base=mid, top=np.array([mid[0], min(p[7][1], p[8][1])]), com=c)
        S = LEFT if vis[LEFT["ankle"]] >= vis[RIGHT["ankle"]] else RIGHT
        an = p[S["ankle"]]
        return dict(kind="side", base=an, top=np.array([an[0], min(p[7][1], p[8][1])]), com=c,
                    marks=[p[7 if S is LEFT else 8], p[S["shoulder"]], p[S["hip"]], p[S["knee"]]])


# ----------------------------------------------------------------------
def last(folder):
    """The last saved check, or None."""
    try:
        with open(os.path.join(folder, FILE_NAME), encoding="utf-8") as f:
            data = json.load(f)
        return (data.get("valutazioni") or [None])[-1]
    except (OSError, ValueError, AttributeError):
        return None


def save(report, folder, now=None):
    """Adds the check to valutazioni_postura.json next to the app. Returns the path, or None when
    nothing was measured. A file that cannot be read is kept aside, never overwritten."""
    if not report or not report.get("measured"):
        return None
    path = os.path.join(folder, FILE_NAME)
    data = dict(FORMAT, valutazioni=[])
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
            if old.get("fonte") == FORMAT["fonte"] and isinstance(old.get("valutazioni"), list):
                data = old
            else:
                raise ValueError
        except (OSError, ValueError, AttributeError):
            os.replace(path, path + time.strftime(".%Y%m%d-%H%M%S.rotto"))
    now = now or datetime.now()
    data["valutazioni"].append(dict(
        data=now.strftime("%Y-%m-%d"), ora=now.strftime("%H:%M"), altezza_cm=report["height_cm"],
        risultati=[dict(chiave=r["key"], area=r["area"], livello=r["level"], testo=r["text"],
                        valore=r["value"], unita=r["unit"]) for r in report["rows"]],
        consigli=report["advice"]))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return path
