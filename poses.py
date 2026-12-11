"""Standing yoga and stretching: static poses checked against joint-angle targets.

Each exercise is a list of checks on features measured from the 2D landmarks
(angles in degrees, distances as a fraction of leg length). The analyzer gives
a 0-100 match score, the worst check as a tip, and times how long the pose is held.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

import ghost
from analysis import LEFT, RIGHT, OneEuro, angle3, from_vertical
from lingua import T

NOSE = 0
ENTER, EXIT, GRACE = 80.0, 65.0, 0.6
# The hold timer speeds up while the position is kept, like a scroll wheel that goes faster the longer
# it is turned: normal speed for the first seconds, then faster and faster up to a ceiling.
# A wobble (score under EXIT) brings it back to normal speed.
SPEED_AFTER, SPEED_GAIN, SPEED_MAX = 3.0, 0.15, 2.5


def hold_speed(steady):
    """How fast the hold timer runs after `steady` seconds of keeping the position without a wobble."""
    return float(min(1.0 + SPEED_GAIN * max(steady - SPEED_AFTER, 0.0), SPEED_MAX))


def real_seconds(target):
    """Seconds on the clock that a steady hold takes to fill a timer of `target` seconds."""
    t = held = 0.0
    while held < target:
        held += 0.05 * hold_speed(t)
        t += 0.05
    return t


def C(label, feat, lo, hi, tol, low_tip="", high_tip="", unit="°", w=1.0, hl=()):
    return dict(label=label, feat=feat, lo=lo, hi=hi, tol=tol, low_tip=low_tip,
                high_tip=high_tip, unit=unit, w=w, hl=hl)


KNEES_STRAIGHT = C(T("Ginocchia tese"), "knee_min", 165, None, 20, T("Stendi le ginocchia"), hl=("knees",))
TORSO_UP = C(T("Busto verticale"), "torso", None, 8, 12, high_tip=T("Busto dritto, allunga la schiena"),
             hl=("torso",))
ELBOWS_STRAIGHT = C(T("Gomiti tesi"), "elbow_min", 160, None, 30, T("Stendi i gomiti"), w=0.5, hl=("elbows",))


def _ex(key, group, name, view, how, checks, asym=None, target=30):
    return dict(key=key, group=group, name=name, view=view, how=how, checks=checks,
                asym=asym, target=target)


EXERCISES = [
    # ------------------------------------------------------------- yoga
    _ex("montagna", "Yoga", T("Montagna (Tadasana)"), T("di fronte o di lato"),
        T("Piedi uniti, gambe tese, braccia lungo i fianchi, sguardo avanti. "
        "Peso su tutto il piede, spalle lontane dalle orecchie."),
        [KNEES_STRAIGHT, TORSO_UP,
         C(T("Braccia lungo i fianchi"), "sh_max", None, 25, 25, high_tip=T("Rilassa le braccia lungo i fianchi"),
           hl=("elbows",)),
         C(T("Piedi vicini"), "stance", None, 0.25, 0.3, high_tip=T("Avvicina i piedi"), unit="%", hl=("ankles",))]),
    _ex("braccia_alto", "Yoga", T("Braccia in alto (Urdhva Hastasana)"), T("di fronte o di lato"),
        T("Dalla montagna porta le braccia tese sopra la testa, vicino alle orecchie. "
        "Costole chiuse, non inarcare la schiena."),
        [KNEES_STRAIGHT, TORSO_UP,
         C(T("Braccia sopra la testa"), "sh_min", 160, None, 35, T("Porta le braccia più in alto, vicino alle orecchie"),
           w=1.5, hl=("elbows", "wrists")),
         ELBOWS_STRAIGHT]),
    _ex("albero", "Yoga", T("Albero (Vrksasana)"), T("di fronte"),
        T("Peso su una gamba, pianta dell'altro piede sull'interno coscia o sul polpaccio "
        "(mai sul ginocchio). Ginocchio aperto di lato, busto dritto."),
        [C(T("Gamba d'appoggio tesa"), "knee_B", 165, None, 20, T("Stendi la gamba d'appoggio"), hl=("knee_B",)),
         C(T("Piede sollevato"), "lift_A", 0.25, None, 0.2, T("Porta il piede più in alto sulla gamba"), unit="%",
           w=1.5, hl=("ankle_A",)),
         C(T("Ginocchio piegato"), "knee_A", None, 105, 40, high_tip=T("Piega di più il ginocchio sollevato"),
           hl=("knee_A",)),
         TORSO_UP],
        asym=T("gamba sollevata")),
    _ex("sedia", "Yoga", T("Sedia (Utkatasana)"), "di lato",
        T("Piedi uniti, piega le ginocchia come per sederti indietro, braccia tese in alto. "
        "Peso sui talloni, ginocchia dietro le punte."),
        [C(T("Ginocchia piegate"), "knee_max", 90, 135, 25, T("Non scendere così tanto"),
           T("Piega di più le ginocchia, siediti indietro"), w=1.5, hl=("knees",)),
         C(T("Braccia in alto"), "sh_min", 140, None, 40, T("Porta le braccia più in alto"), hl=("elbows",)),
         C(T("Busto poco inclinato"), "torso", None, 45, 20, high_tip=T("Non piegarti troppo in avanti col busto"),
           hl=("torso",)),
         ELBOWS_STRAIGHT]),
    _ex("guerriero2", "Yoga", T("Guerriero II (Virabhadrasana II)"), T("di fronte"),
        T("Gambe larghe, piede davanti girato in fuori. Piega il ginocchio davanti a 90° sopra la caviglia, "
        "gamba dietro tesa, braccia aperte all'altezza delle spalle."),
        [C(T("Ginocchio davanti a 90°"), "knee_A", 85, 115, 25, T("Ginocchio troppo piegato, tienilo sopra la caviglia"),
           T("Piega di più il ginocchio davanti"), w=1.5, hl=("knee_A",)),
         C(T("Gamba dietro tesa"), "knee_B", 165, None, 20, T("Stendi la gamba dietro"), hl=("knee_B",)),
         C(T("Piedi larghi"), "stance", 1.1, None, 0.4, T("Allarga di più i piedi"), unit="%", hl=("ankles",)),
         C(T("Braccia orizzontali"), "sh_dev", None, 15, 25,
           high_tip=T("Braccia parallele al pavimento, all'altezza delle spalle"), hl=("elbows", "wrists")),
         ELBOWS_STRAIGHT, TORSO_UP],
        asym=T("gamba piegata")),
    _ex("guerriero1", "Yoga", T("Guerriero I (Virabhadrasana I)"), "di lato",
        T("Passo lungo in avanti, ginocchio davanti piegato a 90°, gamba dietro tesa. "
        "Bacino rivolto in avanti, braccia tese sopra la testa."),
        [C(T("Ginocchio davanti a 90°"), "knee_A", 85, 120, 25, T("Ginocchio troppo piegato, tienilo sopra la caviglia"),
           T("Piega di più il ginocchio davanti"), w=1.5, hl=("knee_A",)),
         C(T("Gamba dietro tesa"), "knee_B", 160, None, 20, T("Stendi la gamba dietro"), hl=("knee_B",)),
         C(T("Passo lungo"), "stance", 0.9, None, 0.4, T("Allunga il passo"), unit="%", hl=("ankles",)),
         C(T("Braccia sopra la testa"), "sh_min", 150, None, 40, T("Porta le braccia più in alto"), hl=("elbows",)),
         C(T("Busto verticale"), "torso", None, 12, 15, high_tip=T("Busto dritto sopra il bacino"), hl=("torso",))],
        asym=T("gamba piegata")),
    _ex("triangolo", "Yoga", T("Triangolo (Trikonasana)"), T("di fronte"),
        T("Gambe larghe e tese. Inclina il busto di lato sopra la gamba davanti, una mano verso la caviglia, "
        "l'altra verso il cielo. Braccia in un'unica linea verticale."),
        [KNEES_STRAIGHT,
         C(T("Piedi larghi"), "stance", 1.0, None, 0.4, T("Allarga di più i piedi"), unit="%", hl=("ankles",)),
         C(T("Busto inclinato di lato"), "torso", 40, 100, 25, T("Scendi di più col busto di lato"), w=1.5,
           hl=("torso",)),
         C(T("Mano bassa verso la caviglia"), "low_A", 0.3, None, 0.3,
           T("Porta la mano bassa verso la caviglia"), unit="%", hl=("wrist_A",)),
         C(T("Braccia in linea verticale"), "arm_line", 70, None, 25,
           T("Una mano verso il pavimento, l'altra verso il cielo"), hl=("wrists",)),
         ELBOWS_STRAIGHT],
        asym=T("mano in basso")),
    _ex("dea", "Yoga", T("Dea (Utkata Konasana)"), T("di fronte"),
        T("Gambe larghe, punte in fuori. Piega le ginocchia in linea con le punte dei piedi, "
        "busto dritto, bacino neutro."),
        [C(T("Ginocchia piegate"), "knee_max", 85, 125, 25, T("Non scendere così tanto"),
           T("Piega di più le ginocchia"), w=1.5, hl=("knees",)),
         C(T("Entrambe le ginocchia"), "knee_diff", None, 15, 20, high_tip=T("Piega le due ginocchia allo stesso modo"),
           w=0.5, hl=("knees",)),
         C(T("Piedi larghi"), "stance", 1.0, None, 0.4, T("Allarga di più i piedi"), unit="%", hl=("ankles",)),
         TORSO_UP]),
    _ex("mezza_piega", "Yoga", T("Mezza piega in avanti (Ardha Uttanasana)"), "di lato",
        T("Gambe tese, piegati in avanti dalle anche fino ad avere la schiena piatta e parallela al pavimento. "
        "Mani sugli stinchi, collo lungo."),
        [C(T("Schiena parallela al pavimento"), "torso", 75, 105, 20, T("Scendi fino a schiena parallela al pavimento"),
           T("Risali un po', schiena parallela al pavimento"), w=1.5, hl=("torso",)),
         C(T("Ginocchia tese"), "knee_min", 160, None, 25, T("Stendi le ginocchia"), hl=("knees",))]),
    _ex("piega_avanti", "Yoga", T("Piegamento in avanti (Uttanasana)"), "di lato",
        T("Piegati in avanti dalle anche e lascia scendere busto e testa verso le gambe, "
        "fin dove arrivi senza dolore. Ginocchia morbide se serve, collo rilassato. "
        "Conta appena il busto scende sotto l'orizzontale: la sagoma segue te."),
        [C(T("Busto sotto l'orizzontale"), "torso", 100, None, 30, T("Scendi ancora un po' col busto, fin dove arrivi"),
           w=1.5, hl=("torso",)),
         C(T("Ginocchia quasi tese"), "knee_min", 140, None, 30, T("Stendi un po' di più le ginocchia, senza forzare"),
           hl=("knees",))]),
    # ------------------------------------------------------- stretching
    _ex("laterale", T("Stretching"), T("Allungamento laterale"), T("di fronte"),
        T("Un braccio teso sopra la testa, inclina il busto dal lato opposto. "
        "Bacino fermo, non ruotare le spalle."),
        [C(T("Braccio sopra la testa"), "sh_A", 150, None, 40, T("Porta il braccio sopra la testa"), hl=("elbow_A",)),
         C(T("Busto inclinato di lato"), "torso", 12, 40, 10, T("Inclina di più il busto di lato"),
           T("Non scendere troppo, allunga verso l'alto"), w=1.5, hl=("torso",)),
         KNEES_STRAIGHT],
        asym=T("braccio in alto")),
    _ex("quadricipite", T("Stretching"), T("Quadricipite in piedi"), "di lato",
        T("Su una gamba, afferra la caviglia dell'altra e porta il tallone verso il gluteo. "
        "Ginocchia vicine, bacino in avanti, busto dritto. Appoggiati se serve."),
        [C(T("Tallone al gluteo"), "knee_A", None, 70, 40, high_tip=T("Porta il tallone più vicino al gluteo"), w=1.5,
           hl=("knee_A", "ankle_A")),
         C(T("Coscia verticale"), "thigh_A", None, 25, 25, high_tip=T("Ginocchio piegato verso il basso, vicino all'altro"),
           hl=("knee_A",)),
         C(T("Gamba d'appoggio tesa"), "knee_B", 165, None, 20, T("Stendi la gamba d'appoggio"), hl=("knee_B",)),
         C(T("Busto verticale"), "torso", None, 10, 12, high_tip=T("Busto dritto, non piegarti in avanti"),
           hl=("torso",))],
        asym=T("gamba piegata")),
    _ex("affondo_laterale", T("Stretching"), T("Affondo laterale (adduttori)"), T("di fronte"),
        T("Gambe molto larghe. Piega un ginocchio e sposta il peso da quel lato, "
        "l'altra gamba resta tesa con il piede a terra."),
        [C(T("Ginocchio piegato"), "knee_A", 80, 125, 25, T("Non scendere così tanto"),
           T("Piega di più il ginocchio"), w=1.5, hl=("knee_A",)),
         C(T("Altra gamba tesa"), "knee_B", 165, None, 20, T("Stendi la gamba opposta"), hl=("knee_B",)),
         C(T("Piedi larghi"), "stance", 1.1, None, 0.4, T("Allarga di più i piedi"), unit="%", hl=("ankles",)),
         C(T("Busto abbastanza dritto"), "torso", None, 35, 20, high_tip=T("Tieni il busto più dritto"),
           hl=("torso",))],
        asym=T("gamba piegata")),
    _ex("spalla", T("Stretching"), T("Spalla, braccio al petto"), T("di fronte"),
        T("Porta un braccio teso attraverso il petto all'altezza della spalla "
        "e tiralo verso di te con l'altra mano, tenendo le spalle basse."),
        [C(T("Braccio attraverso il petto"), "cross_A", None, 0.5, 0.4,
           high_tip=T("Porta il braccio teso attraverso il petto"), unit="%", w=1.5, hl=("wrist_A",)),
         C(T("Braccio disteso"), "elbow_A", 140, None, 40, T("Tieni il braccio più disteso"), hl=("elbow_A",)),
         C(T("Altezza spalla"), "sh_A", 55, 115, 30, T("Alza il braccio all'altezza della spalla"),
           T("Abbassa il braccio all'altezza della spalla"), hl=("elbow_A",)),
         TORSO_UP],
        asym=T("braccio allungato")),
    _ex("tricipite", T("Stretching"), T("Tricipite sopra la testa"), T("di fronte"),
        T("Porta un gomito sopra la testa con la mano tra le scapole, "
        "e con l'altra mano spingi piano il gomito verso il basso."),
        [C(T("Gomito sopra la testa"), "elbow_up_A", 0.0, None, 0.25, T("Porta il gomito più in alto, sopra la testa"),
           unit="%", w=1.5, hl=("elbow_A",)),
         C(T("Gomito piegato"), "elbow_A", None, 70, 40, high_tip=T("Piega di più il gomito, mano tra le scapole"),
           hl=("elbow_A", "wrist_A")),
         TORSO_UP],
        asym=T("braccio allungato")),
]
BY_KEY = {e["key"]: e for e in EXERCISES}

# Hold time in seconds (per side when the exercise has two sides).
# Static stretches are usually held 15-30 s; demanding leg poses are kept shorter.
TARGETS = dict(montagna=30, braccia_alto=20, albero=20, sedia=20, guerriero2=25, guerriero1=25,
               triangolo=20, dea=20, mezza_piega=15, piega_avanti=30,
               laterale=15, quadricipite=25, affondo_laterale=20, spalla=20, tricipite=20)
for _e in EXERCISES:
    _e["target"] = TARGETS[_e["key"]]
SWITCH_TIMEOUT, COMPLETE_SHOW = 45.0, 6.0
BODY_WINDOW = 1.2      # seconds of history used to size the guide figure


def side_word(ex, side):
    """'sinistra/destra' agreeing with the body part named in ex['asym']."""
    fem = ex["asym"].split()[0] in ("gamba", "mano", "testa", "sguardo", "naso")
    if side == "L":
        return T("sinistra") if fem else T("sinistro")
    return T("destra") if fem else T("destro")


# ----------------------------------------------------------------------
def features(p, A, B, leg):
    """A and B are the landmark-index dicts of the two body sides."""
    g = lambda S, k: p[S[k]]
    d = lambda a, b: float(np.linalg.norm(a - b))
    f = {}
    for n, S, O in (("A", A, B), ("B", B, A)):
        sh, el, wr, hip, kn, an = (g(S, k) for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        f["knee_" + n] = angle3(hip, kn, an)
        f["elbow_" + n] = angle3(sh, el, wr)
        f["sh_" + n] = angle3(el, sh, hip)
        f["thigh_" + n] = abs(from_vertical(kn, hip))
        f["lift_" + n] = (g(O, "ankle")[1] - an[1]) / leg
        f["elbow_up_" + n] = (p[NOSE][1] - el[1]) / leg
        f["cross_" + n] = d(wr, g(O, "shoulder")) / max(d(sh, el) + d(el, wr), 1e-6)
        f["low_" + n] = (wr[1] - (hip[1] + g(O, "hip")[1]) / 2) / leg
        f["hipang_" + n] = angle3(sh, hip, kn)                 # 180 = thigh in line with the torso
        f["line_" + n] = angle3(sh, hip, an)                   # 180 = shoulder, hip and ankle in a line
        f["upper_vert_" + n] = abs(from_vertical(el, sh))      # 0 = upper arm vertical under the shoulder
    mid_sh = (g(A, "shoulder") + g(B, "shoulder")) / 2
    mid_hip = (g(A, "hip") + g(B, "hip")) / 2
    f["torso"] = abs(from_vertical(mid_hip, mid_sh))
    f["stance"] = abs(g(A, "ankle")[0] - g(B, "ankle")[0]) / leg
    v = g(B, "wrist") - g(A, "wrist")
    f["arm_line"] = math.degrees(math.atan2(abs(v[1]), abs(v[0]) + 1e-6))
    f["knee_min"] = min(f["knee_A"], f["knee_B"])
    f["knee_max"] = max(f["knee_A"], f["knee_B"])
    f["knee_diff"] = abs(f["knee_A"] - f["knee_B"])
    f["elbow_min"] = min(f["elbow_A"], f["elbow_B"])
    f["sh_min"] = min(f["sh_A"], f["sh_B"])
    f["sh_max"] = max(f["sh_A"], f["sh_B"])
    f["sh_dev"] = max(abs(f["sh_A"] - 90), abs(f["sh_B"] - 90))
    # combined measures, for poses seen from the side where one side of the body is hidden:
    # they do not depend on which side faces the camera
    f["elbow_max"] = max(f["elbow_A"], f["elbow_B"])
    f["thigh_min"] = min(f["thigh_A"], f["thigh_B"])
    f["thigh_max"] = max(f["thigh_A"], f["thigh_B"])
    f["hipang_max"] = max(f["hipang_A"], f["hipang_B"])
    f["line_max"] = max(f["line_A"], f["line_B"])
    f["upper_vert_min"] = min(f["upper_vert_A"], f["upper_vert_B"])
    return f


def _fmt(v, unit):
    return f"{v * 100:.0f}%" if unit == "%" else f"{v:.0f}°"


def _target(c):
    lo, hi, u = c["lo"], c["hi"], c["unit"]
    if lo is not None and hi is not None:
        return f"{_fmt(lo, u)[:-1]}–{_fmt(hi, u)}"
    return f"≥ {_fmt(lo, u)}" if lo is not None else f"≤ {_fmt(hi, u)}"


def evaluate(ex, f):
    out, num, den = [], 0.0, 0.0
    for c in ex["checks"]:
        v = f[c["feat"]]
        s, tip = 1.0, ""
        if c["lo"] is not None and v < c["lo"]:
            s, tip = max(0.0, 1 - (c["lo"] - v) / c["tol"]), c["low_tip"]
        elif c["hi"] is not None and v > c["hi"]:
            s, tip = max(0.0, 1 - (v - c["hi"]) / c["tol"]), c["high_tip"]
        out.append(dict(label=c["label"], value=_fmt(v, c["unit"]), target=_target(c), score=s,
                        tip=tip, weight=c["w"], hl=c["hl"]))
        num += s * c["w"]
        den += c["w"]
    return 100.0 * num / den, out


def _resolve(hl, A, B):
    ids = set()
    for role in hl:
        if role == "torso":
            ids |= {A["shoulder"], B["shoulder"], A["hip"], B["hip"]}
        elif role == "head":
            continue
        elif role.endswith("_A") or role.endswith("_B"):
            ids.add((A if role[-1] == "A" else B)[role[:-2]])
        else:
            ids |= {A[role[:-1]], B[role[:-1]]}
    return ids


def floor_angle(line):
    """Slant of the marked floor in the picture, in degrees between -90 and 90 (y grows downwards)."""
    (x1, y1), (x2, y2) = line
    a = math.degrees(math.atan2(y2 - y1, x2 - x1))
    return a - 180 if a > 90 else a + 180 if a < -90 else a


def rotate(p, deg, c):
    """Points p turned by deg degrees around c (picture coordinates)."""
    r = math.radians(deg)
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
    return (np.asarray(p, float) - c) @ R.T + c


class PoseAnalyzer:
    def __init__(self, ex):
        self.ex = ex
        self.height_cm = 175.0
        self.floor = None          # two points on the marked floor, in pixels: only exercises on the floor use it
        self.reset()

    def set_floor(self, line):
        self.floor = line

    def _turn(self):
        """(angle, centre) that makes the marked floor level, or None: exercises lying on the floor are
        measured as if the webcam looked straight across the floor, wherever it stands."""
        if not (self.ex.get("floor") and self.floor):
            return None
        a = floor_angle(self.floor)
        return None if abs(a) < 0.5 else (a, np.mean(np.asarray(self.floor, float), axis=0))

    def _level(self, p):
        tr = self._turn()
        return p if tr is None else rotate(p, -tr[0], tr[1])

    def _unlevel(self, g):
        """The guide figure, built on the levelled points, put back on the picture."""
        tr = self._turn()
        if tr is None or not g:
            return g
        a, c = tr
        P = {k: (v if k == "head_r" else rotate(v, a, c)) for k, v in g["P"].items()}
        return dict(g, P=P, shapes=[(r, f, rotate(pts, a, c), m) for r, f, pts, m in g["shapes"]])

    def reset(self):
        self.filt = OneEuro(min_cutoff=1.5)
        self.body_win = deque()    # (t, measurements) over the last BODY_WINDOW seconds
        self.body = None
        self.score = 0.0
        self.side = "L" if self.ex["asym"] else "-"
        self.in_pose = False
        self.counted = False
        self.hold = 0.0
        self.steady = 0.0          # seconds the position has been kept without a wobble: sets the timer speed
        self.t_last = self.t_bad = None
        self.best = {"L": 0.0, "R": 0.0, "-": 0.0}
        self.done = {"L": 0, "R": 0, "-": 0}
        self.hist = deque()
        self.last_checks = []
        self.side_lock = None      # after one side is done, only the other side counts
        self.round_done = set()
        self.rounds = 0
        self.prompt = None         # ("switch" | "complete", time it started)
        self.lr_acc = 0.0      # > 0: the person's left side is on the image right
        self.face_acc = 0.0    # > 0: facing the image right
        self.head_acc = 0.0    # > 0: the head is on the image right of the feet

    def adopt(self, other):
        """Keep what is already known about the body when the exercise changes."""
        self.filt, self.body_win, self.body = other.filt, other.body_win, other.body
        self.lr_acc, self.face_acc = other.lr_acc, other.face_acc
        self.head_acc = getattr(other, "head_acc", 0.0)
        self.floor = getattr(other, "floor", None)

    def _measure(self, p, vis, t):
        """Segment lengths in pixels: median over a short window, so the figure follows
        the person within about a second when they move closer or further away."""
        d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))

        def seg(a, b):
            seen = [d(S[a], S[b]) for S in (LEFT, RIGHT) if min(vis[S[a]], vis[S[b]]) > 0.5]
            return max(seen) if seen else max(d(S[a], S[b]) for S in (LEFT, RIGHT))

        neck = (p[11] + p[12]) / 2
        cur = dict(thigh=seg("hip", "knee"), shin=seg("knee", "ankle"), upper=seg("shoulder", "elbow"),
                   fore=seg("elbow", "wrist"), torso=float(np.linalg.norm(neck - (p[23] + p[24]) / 2)),
                   head=float(np.linalg.norm(neck - (p[7] + p[8]) / 2)), hsw=d(11, 12) / 2, hhw=d(23, 24) / 2)
        self.body_win.append((t, cur))
        while len(self.body_win) > 3 and t - self.body_win[0][0] > BODY_WINDOW:
            self.body_win.popleft()
        self.body = {k: float(np.median([m[k] for _, m in self.body_win])) for k in cur}
        return self.body

    def _ghost(self, p, A, B):
        """Target figure with the person's own proportions, standing on their feet."""
        dims = self.body
        hsw, hhw = dims["hsw"], dims["hhw"]
        self.lr_acc = float(np.clip(self.lr_acc + np.sign((p[11][0] - p[12][0]) + (p[23][0] - p[24][0])),
                                    -15, 15))
        self.face_acc = float(np.clip(self.face_acc + np.sign((p[31][0] - p[29][0]) + (p[32][0] - p[30][0])),
                                      -15, 15))
        key = self.ex["key"]
        aA, aB = p[A["ankle"]], p[B["ankle"]]
        if ghost.SPECS[key]["anchor"] == "B":
            target = np.array([aB[0], max(aA[1], aB[1])])   # on the floor even while that foot is up
        else:
            target = np.array([(aA[0] + aB[0]) / 2, max(aA[1], aB[1])])
        self.head_acc = float(np.clip(self.head_acc + np.sign(p[NOSE][0] - target[0]), -15, 15))        # poses that depend on flexibility: the figure bends as far as the person does, within limits
        torso = None
        if ghost.SPECS[key].get("adapt"):
            lo, hi = ghost.SPECS[key]["adapt"]
            now = abs(from_vertical((p[23] + p[24]) / 2, (p[11] + p[12]) / 2))
            torso = float(np.clip(now, lo, hi))
        C = ghost.build(key, dims, float(hsw), float(hhw), torso)
        if ghost.SPECS[key]["plane"] == "front":
            m = (1.0 if self.lr_acc >= 0 else -1.0) * (1.0 if A is LEFT else -1.0)
        else:
            reach = C["head"][0] - ghost.anchor_point(key, C)[0]
            if abs(reach) > 0.6 * (dims["thigh"] + dims["shin"]):
                # lying, kneeling or bent far forward: the feet say little (toes up when lying on the back),
                # the side where the head is says which way the figure goes
                m = 1.0 if (self.head_acc >= 0) == (reach > 0) else -1.0
            else:
                m = 1.0 if self.face_acc >= 0 else -1.0
        return dict(P=ghost.place(key, C, target, m), leg=dims["thigh"] + dims["shin"],
                    shapes=ghost.place_shapes(key, C, ghost.illustrate(key, C), target, m))

    def _end_hold(self):
        self.in_pose, self.counted, self.hold, self.t_bad = False, False, 0.0, None
        self.steady = 0.0

    def _state(self, t, tracked, **kw):
        return dict(mode="pose", tracked=tracked, t=t, ex=self.ex, score=self.score,
                    in_pose=self.in_pose, completed=self.counted, hold=self.hold,
                    speed=hold_speed(self.steady) if self.in_pose and not self.counted else 1.0,
                    target=self.ex["target"], best=dict(self.best), done=dict(self.done),
                    side=self.side, checks=self.last_checks, rounds=self.rounds,
                    prompt=self._prompt(t), floor=self.floor if self.ex.get("floor") else None,
                    hist=np.array(self.hist) if self.hist else np.zeros((0, 3)), **kw)

    def _prompt(self, t):
        if not self.prompt:
            return None
        kind, t0 = self.prompt
        text = ""
        if kind == "switch":
            text = T('ora {0} {1}').format(T(self.ex['asym']), side_word(self.ex, self.side_lock))
        elif kind == "next":
            text = T('mettiti {0}, {1} s').format(T(self.ex['view']), self.ex['target']) + (T(" per lato") if self.ex["asym"] else "")
        return dict(kind=kind, age=t - t0, text=text, name=self.ex["name"].split(" (")[0])

    def lost(self, t):
        if self.in_pose and self.t_last is not None and t - self.t_last > 1.0:
            self._end_hold()
        return self._state(t, False, tip="", event=None)

    needs_face = False

    def update(self, pts, vis, t, face=None):
        main = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
        lv = float(np.mean([vis[LEFT[k]] for k in main]))
        rv = float(np.mean([vis[RIGHT[k]] for k in main]))
        if max(lv, rv) < 0.5 or (lv + rv) / 2 < 0.35:
            return self.lost(t)
        raw = self.filt(np.asarray(pts, dtype=float), t)
        p = self._level(raw)
        body = self._measure(p, vis, t)
        leg = body["thigh"] + body["shin"]

        def ev(sd):
            a, b = (RIGHT, LEFT) if sd == "R" else (LEFT, RIGHT)
            return evaluate(self.ex, features(p, a, b, leg)) + (a, b, sd)

        return self._advance(t, ev, lambda A, B: dict(all=raw, vis=vis,
                                                      ghost=self._unlevel(self._ghost(p, A, B))))

    def _advance(self, t, ev, extra):
        """Scoring, hold timer, side switching and tips: shared by every kind of pose.
        ev(side) -> (score, checks, A, B, side); extra(A, B) -> what the overlay needs."""
        if self.prompt:
            kind, t0 = self.prompt
            if kind == "switch" and t - t0 > SWITCH_TIMEOUT:      # gave up on the second side
                self.prompt, self.side_lock = None, None
                self.round_done.clear()
            elif kind == "complete" and t - t0 > COMPLETE_SHOW:
                self.prompt = None
        if not self.ex["asym"]:
            raw, checks, A, B, _ = ev("L")
            side = "-"
        elif self.side_lock:
            raw, checks, A, B, side = ev(self.side_lock)
        else:
            raw, checks, A, B, side = ev("L")
            other = ev("R")
            if other[0] > raw + (10.0 if self.side == "L" else -10.0):
                raw, checks, A, B, side = other
        if side != self.side:
            self._end_hold()
            self.side = side

        dt = 0.0 if self.t_last is None else min(t - self.t_last, 0.2)
        self.t_last = t
        self.score += (1 - math.exp(-dt / 0.25)) * (raw - self.score) if dt else (raw - self.score)

        event = None
        if not self.in_pose:
            if self.score >= ENTER:
                self.in_pose, self.hold, self.counted, self.t_bad = True, 0.0, False, None
                self.steady = 0.0
                if self.prompt:
                    self.prompt = None
        else:
            if self.score < EXIT:
                self.t_bad = self.t_bad if self.t_bad is not None else t
                self.steady = 0.0                      # a wobble: the timer goes back to normal speed
                if t - self.t_bad > GRACE:
                    self._end_hold()
            else:
                self.t_bad = None
                self.steady += dt
            if self.in_pose:
                self.hold += dt * hold_speed(self.steady)
            if self.in_pose and self.hold >= self.ex["target"] and not self.counted:
                self.counted = True
                self.done[side] += 1
                self.best[side] = max(self.best[side], self.hold)
                self.round_done.add(side)
                if self.ex["asym"] and len(self.round_done) < 2:
                    # first side done: stop here and ask for the other one
                    event = "side_done"
                    self.side_lock = self.side = "R" if side == "L" else "L"
                    self.prompt = ("switch", t)
                    self._end_hold()
                    self.score = 0.0
                    side = self.side
                else:
                    event = "all_done"
                    self.prompt = ("complete", t)
                    self.side_lock = None
                    self.round_done.clear()
                    self.rounds += 1
        self.best[side] = max(self.best[side], self.hold)

        self.hist.append((t, self.score, 1.0 if self.in_pose else 0.0))
        while self.hist and t - self.hist[0][0] > 30:
            self.hist.popleft()

        worst = max(checks, key=lambda c: (1 - c["score"]) * c["weight"])
        if event == "side_done" or (self.prompt and self.prompt[0] == "switch" and t - self.prompt[1] < 5):
            tip = T('Lato completato, {0}').format(self._prompt(t)['text'])
        elif self.prompt and self.prompt[0] == "next" and t - self.prompt[1] < 5:
            tip = T('Prossimo: {0}, mettiti {1}').format(self.ex['name'].split(' (')[0], T(self.ex['view']))
        elif self.counted:
            tip = T("Completato su entrambi i lati, puoi rilassarti") if self.ex["asym"] else \
                T("Esercizio completato, puoi rilassarti")
        elif worst["score"] < 0.9:
            tip = worst["tip"]
        else:
            tip = T("Posizione corretta, respira e mantieni") if self.in_pose else T("Ci sei quasi, sistema gli ultimi dettagli")
        bad = set()
        for c in checks:
            if c["score"] < 0.6:
                bad |= _resolve(c["hl"], A, B)
        self.last_checks = checks
        return self._state(t, True, tip=tip, event=event, bad=bad, **extra(A, B))


def idle_state(ex):
    """State shown in the panel before the camera starts."""
    checks = [dict(label=c["label"], value="–", target=_target(c), score=None, tip="", weight=c["w"],
                   hl=c["hl"]) for c in ex["checks"]]
    return dict(mode="pose", tracked=False, t=0.0, ex=ex, score=0.0, in_pose=False, completed=False,
                hold=0.0, speed=1.0, target=ex["target"], best={"L": 0.0, "R": 0.0, "-": 0.0},
                done={"L": 0, "R": 0, "-": 0}, side="L" if ex["asym"] else "-", checks=checks,
                rounds=0, prompt=None,
                hist=np.zeros((0, 3)), tip="", event=None)


# ----------------------------------------------------------------------
# Routines: a list of (exercise key, hold seconds or None for the exercise default).
# Front-facing poses come first and side-facing ones last, to turn only once.
def _routine(key, name, about, steps, icon="body", gear="", tab=""):
    """icon: name of the drawing in icons.py. gear: equipment needed, empty when none.
    tab: which tab of the routine menu lists it, when it is not decided by the equipment."""
    return dict(key="routine:" + key, name=name, about=about, steps=steps, icon=icon, gear=gear, tab=tab)


ROUTINES = [
    _routine("risveglio", T("Risveglio veloce"),
             T("Per sciogliersi al mattino o dopo ore seduto."),
             [("montagna", 15), ("braccia_alto", 15), ("laterale", None), ("spalla", 15),
              ("mezza_piega", None), ("piega_avanti", 20)], icon="sun"),
    _routine("parte_alta", T("Spalle e braccia"),
             T("Dopo il computer o un allenamento di spinta."),
             [("braccia_alto", None), ("laterale", None), ("spalla", None), ("tricipite", None),
              ("triangolo", 15), ("piega_avanti", 20)], icon="arms"),
    _routine("gambe", T("Gambe e anche"),
             T("Dopo corsa, bici o allenamento di gambe."),
             [("dea", 15), ("affondo_laterale", None), ("triangolo", None), ("quadricipite", None),
              ("mezza_piega", None), ("piega_avanti", None)], icon="legs"),
    _routine("corpo_intero", T("Corpo intero"),
             T("Un giro completo di braccia, busto, anche e gambe."),
             [("montagna", 15), ("braccia_alto", 15), ("laterale", None), ("spalla", None),
              ("tricipite", None), ("affondo_laterale", None), ("triangolo", None),
              ("quadricipite", None), ("mezza_piega", None), ("piega_avanti", None)]),
    _routine("yoga_dolce", T("Yoga dolce"),
             T("Posizioni semplici e lente, per cominciare."),
             [("montagna", 20), ("braccia_alto", 15), ("dea", 15), ("mezza_piega", None),
              ("piega_avanti", 20)], icon="lotus", tab="yoga"),
    _routine("yoga_equilibrio", T("Equilibrio"),
             T("Albero e triangolo, per stabilità e concentrazione."),
             [("montagna", 15), ("braccia_alto", 15), ("albero", None), ("triangolo", None),
              ("sedia", 15), ("piega_avanti", 20)], icon="tree", tab="yoga"),
    _routine("yoga_gambe", T("Guerrieri"),
             T("I due guerrieri, dea e sedia: lavoro di gambe e glutei."),
             [("montagna", 15), ("dea", None), ("guerriero2", None), ("sedia", None),
              ("guerriero1", None), ("piega_avanti", 20)], icon="warrior", tab="yoga"),
    _routine("yoga", T("Sequenza completa"),
             T("Tutte le posizioni in piedi, la più impegnativa."),
             [("montagna", 15), ("braccia_alto", 15), ("dea", None), ("guerriero2", None),
              ("triangolo", None), ("albero", None), ("sedia", None), ("guerriero1", None),
              ("piega_avanti", 20)], icon="salute", tab="yoga"),
]
ROUTINE_BY_KEY = {r["key"]: r for r in ROUTINES}


def routine_steps(routine):
    return [dict(BY_KEY[k], target=sec or BY_KEY[k]["target"]) for k, sec in routine["steps"]]


def is_reps(ex):
    """True for exercises counted in repetitions, where target is a number of them and not seconds."""
    return ex.get("kind") == "reps"


def amount(ex):
    """'20 s' or '8 rip.', what one step of the exercise asks for."""
    return (T('{0} rip.') if is_reps(ex) else T('{0} s')).format(ex['target']) + (" ×2" if ex["asym"] else "")


def routine_minutes(routine):
    """Time a steady hold takes (the timer speeds up) plus about 8 s to get into each position;
    a set takes about 3 s a repetition and 20 s to set up."""
    total = sum(((e["target"] * 3 + 20) if is_reps(e) else (real_seconds(e["target"]) + 8))
                * (2 if e["asym"] else 1)
                for e in routine_steps(routine))
    return max(1, round(total / 60))


def routine_info(routine, i=0, finished=False, elapsed=0.0):
    steps = routine_steps(routine)
    return dict(key=routine["key"], name=routine["name"], i=i, n=len(steps), finished=finished,
                elapsed=elapsed, names=[e["name"].split(" (")[0] for e in steps],
                secs=[amount(e) for e in steps])


ANALYZERS = {"pose": PoseAnalyzer}     # other modules register their own kinds here


def analyzer_for(ex):
    return ANALYZERS[ex.get("kind", "pose")](ex)


class RoutineAnalyzer:
    """Runs the exercises of a routine one after the other, moving on by itself."""

    @property
    def needs_face(self):
        return self.an.needs_face

    def __init__(self, routine):
        self.routine = routine
        self.steps = routine_steps(routine)
        self.height_cm = 175.0
        self.floor = None
        self.reset()

    def set_floor(self, line):
        self.floor = line
        self.an.set_floor(line)

    def reset(self):
        self.i = 0
        self.finished = False
        self.t0 = self.t_end = None
        self.elapsed = 0.0
        self.an = analyzer_for(self.steps[0])
        self.an.set_floor(self.floor)

    def _go(self, i, t):
        new = analyzer_for(self.steps[i])
        new.adopt(self.an)
        new.prompt = ("next", t)
        self.an, self.i = new, i

    def skip(self, delta, t):
        i = self.i + delta
        if self.finished and delta < 0:
            i = self.i
        if 0 <= i < len(self.steps):
            self.finished = False
            self._go(i, t)

    def _wrap(self, st, t):
        if self.finished:
            st["event"] = st.get("event") if st.get("event") == "routine_done" else None
            st["prompt"] = dict(kind="routine_done", age=t - self.t_end, name=self.routine["name"],
                                text=T('{0} esercizi in {1:.0f} min {2:02.0f} s').format(len(self.steps), self.elapsed / 60, self.elapsed % 60))
            st["tip"] = T("Routine completata! Ottimo lavoro")
        st["routine"] = routine_info(self.routine, self.i, self.finished, self.elapsed)
        return st

    def lost(self, t):
        return self._wrap(self.an.lost(t), t)

    def update(self, pts, vis, t, face=None):
        if self.t0 is None:
            self.t0 = t
            self.an.prompt = ("next", t)
        st = self.an.update(pts, vis, t, face)
        if not self.finished:
            self.elapsed = t - self.t0
            if st.get("event") == "all_done":
                if self.i == len(self.steps) - 1:
                    self.finished, self.t_end = True, t
                    st["event"] = "routine_done"
                else:
                    self._go(self.i + 1, t)
                    st["event"] = "step_done"
                    st["prompt"] = self.an._prompt(t)
                    st["tip"] = T('Fatto! Prossimo: {0}, mettiti {1}').format(st['prompt']['name'], T(self.an.ex['view']))
        return self._wrap(st, t)
