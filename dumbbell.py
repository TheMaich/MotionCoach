"""Exercises with one dumbbell, counted in repetitions, and the routines built from them.

A repetition is one trip of a "drive" measure (a joint angle) from the start zone to the
peak and back. A range that is a little short still counts, with a lower score, so the
count follows the person and not an ideal movement. The form checks are read while
moving and keep the worst value of the repetition.

One-arm exercises count the arm that moves; when its repetitions are done the other arm
is asked for, like the two sides of a stretch.
"""
import math
from collections import deque

import numpy as np

import poses
from analysis import LEFT, RIGHT
from poses import C, PoseAnalyzer, _ex
from lingua import T

GROUP = T("Pesi")
GEAR = T("un manubrio")
HL = {"knee_A": ("knee_A",), "torso": ("torso",), "sh_A": ("elbow_A", "wrist_A"), "elbow_A": ("elbow_A",),
      "knee_min": ("knees",), "knee_max": ("knees",), "sh_min": ("elbows", "wrists"), "elbow_min": ("elbows",),
      "thigh_A": ("knee_A",)}
SIDE_ARM = T("di lato, braccio che lavora verso la camera")


def _rep(key, name, view, how, setup, drive, form, reps=8, asym=None, group=GROUP, gear=GEAR, alt=False):
    """drive = (feature, value at the start, value at the peak, fraction of the way that counts,
    label, tip when short). form = [(check, "move" | "peak")]: when the check is read.
    gear: what is held, "" for none. alt: the legs take turns (marching, kicks): each leg makes
    its own trips at the same time and they are all counted together; the drive is then a
    feature of side A, read on one leg and then on the other."""
    feat, start, peak, count, label, tip = drive
    up = peak > start
    rng = C(label, feat, peak if up else None, None if up else peak, abs(peak - start) / 2, tip, tip,
            w=1.5, hl=HL[feat])
    ex = _ex(key, group, name, view, how, [rng] + [c for c, _ in form], asym=asym, target=reps)
    ex.update(kind="reps", setup=setup, when=[w for _, w in form], gear=gear, alt=alt,
              drive=dict(feat=feat, start=float(start), peak=float(peak), count=count, tip=tip))
    return ex


DUMBBELL_EXERCISES = [
    _rep("db_squat", T("Goblet squat"), "di lato",
         T("Tieni il manubrio in verticale davanti al petto con due mani, piedi larghi come le spalle. "
         "Scendi portando indietro il bacino finché le cosce sono parallele al pavimento, poi risali "
         "spingendo sui talloni. Petto alto, gomiti vicino al busto."),
         T("Manubrio davanti al petto, in piedi dritto: scendi quando sei pronto"),
         ("knee_A", 165, 95, 0.75, T("Profondità"), T("Scendi un po' di più, cosce parallele al pavimento")),
         [(C(T("Petto alto"), "torso", None, 45, 20, high_tip=T("Tieni il petto alto, non cadere in avanti"),
             hl=("torso",)), "move")], reps=10),
    _rep("db_stacco", T("Stacco rumeno"), "di lato",
         T("In piedi, manubrio tenuto con due mani davanti alle cosce. Porta indietro il bacino e fai "
         "scendere il manubrio lungo le gambe fin sotto le ginocchia, schiena piatta. "
         "Risali stringendo i glutei."),
         T("In piedi dritto con il manubrio davanti alle cosce: scendi quando sei pronto"),
         ("torso", 12, 65, 0.7, T("Inclinazione del busto"), T("Scendi di più col busto, bacino indietro")),
         [(C(T("Ginocchia solo morbide"), "knee_A", 135, None, 25,
             T("Non piegare tanto le ginocchia: porta indietro il bacino"), hl=("knee_A",)), "move"),
          (C(T("Braccia tese"), "elbow_A", 150, None, 30, T("Braccia tese, il manubrio scende lungo le gambe"),
             w=0.5, hl=("elbow_A",)), "move")], reps=10),
    _rep("db_lento", T("Lento sopra la testa"), T("di fronte"),
         T("Manubrio all'altezza della spalla, gomito sotto il polso. Spingi in alto fino a braccio teso "
         "sopra la testa, senza aiutarti con le gambe, poi torna alla spalla. Addome e glutei contratti."),
         T("Manubrio alla spalla, gambe tese: spingi quando sei pronto"),
         ("sh_A", 70, 165, 0.85, T("Braccio sopra la testa"), T("Spingi il manubrio più in alto, sopra la testa")),
         [(C(T("Gomito teso in alto"), "elbow_A", 155, None, 30, T("Stendi del tutto il gomito in alto"),
             hl=("elbow_A",)), "peak"),
          (C(T("Busto dritto"), "torso", None, 10, 12, high_tip=T("Busto dritto, non piegarti di lato"),
             hl=("torso",)), "move"),
          (C(T("Gambe tese"), "knee_min", 160, None, 20, T("Gambe tese: spingi solo con il braccio"),
             w=0.5, hl=("knees",)), "move")], asym="braccio"),
    _rep("db_rematore", T("Rematore a un braccio"), SIDE_ARM,
         T("Ginocchia morbide, busto inclinato in avanti con la schiena piatta, mano libera appoggiata "
         "a una sedia o alla coscia. Tira il manubrio verso il fianco portando il gomito indietro, "
         "poi stendi di nuovo il braccio. Il busto resta fermo."),
         T("Busto inclinato in avanti, braccio teso: tira quando sei pronto"),
         ("elbow_A", 150, 95, 0.75, T("Tirata"), T("Tira il manubrio fino al fianco, gomito indietro")),
         [(C(T("Busto inclinato e fermo"), "torso", 30, 85, 15, T("Inclina di più il busto in avanti"),
             T("Alza un po' il petto, schiena piatta"), hl=("torso",)), "move")], asym="braccio"),
    _rep("db_curl", T("Curl a un braccio"), SIDE_ARM,
         T("In piedi, braccio lungo il fianco con il palmo in avanti. Piega il gomito e porta il manubrio "
         "verso la spalla, poi scendi piano fino a braccio teso. Il gomito resta fermo vicino al fianco."),
         T("In piedi dritto, braccio teso lungo il fianco: piega quando sei pronto"),
         ("elbow_A", 150, 50, 0.8, T("Chiusura del gomito"), T("Porta il manubrio più vicino alla spalla")),
         [(C(T("Gomito fermo al fianco"), "sh_A", None, 30, 25, high_tip=T("Tieni il gomito fermo vicino al fianco"),
             hl=("elbow_A",)), "move"),
          (C(T("Busto fermo"), "torso", None, 10, 12, high_tip=T("Non dondolare con il busto"), hl=("torso",)),
           "move")], reps=10, asym="braccio"),
    _rep("db_alzata_lat", T("Alzata laterale"), T("di fronte"),
         T("In piedi, manubrio lungo il fianco. Alza il braccio di lato, quasi teso, fino all'altezza "
         "della spalla, poi scendi piano. Spalle basse, senza slanci del busto. Meglio un peso leggero."),
         T("In piedi dritto, braccio lungo il fianco: alza quando sei pronto"),
         ("sh_A", 15, 85, 0.8, T("Braccio all'altezza della spalla"), T("Alza il braccio fino all'altezza della spalla")),
         [(C(T("Braccio quasi teso"), "elbow_A", 145, None, 30, T("Tieni il braccio quasi teso, gomito appena morbido"),
             hl=("elbow_A",)), "move"),
          (C(T("Non oltre la spalla"), "sh_A", None, 105, 20, high_tip=T("Fermati all'altezza della spalla"),
             w=0.5, hl=("elbow_A",)), "peak"),
          (C(T("Busto fermo"), "torso", None, 10, 12, high_tip=T("Non piegarti di lato per alzare il peso"),
             hl=("torso",)), "move")], reps=10, asym="braccio"),
    _rep("db_alzata_front", T("Alzata frontale"), SIDE_ARM,
         T("In piedi, manubrio davanti alla coscia. Alza il braccio quasi teso davanti a te fino all'altezza "
         "della spalla, poi scendi piano. Il busto resta fermo, niente slanci."),
         T("In piedi dritto, braccio davanti alla coscia: alza quando sei pronto"),
         ("sh_A", 15, 85, 0.8, T("Braccio all'altezza della spalla"), T("Alza il braccio fino all'altezza della spalla")),
         [(C(T("Braccio quasi teso"), "elbow_A", 145, None, 30, T("Tieni il braccio quasi teso, gomito appena morbido"),
             hl=("elbow_A",)), "move"),
          (C(T("Non oltre la spalla"), "sh_A", None, 105, 20, high_tip=T("Fermati all'altezza della spalla"),
             w=0.5, hl=("elbow_A",)), "peak"),
          (C(T("Busto fermo"), "torso", None, 10, 12, high_tip=T("Non dondolare con il busto"), hl=("torso",)),
           "move")], reps=10, asym="braccio"),
]


class RepAnalyzer(PoseAnalyzer):
    ARM_TIME = 0.8         # seconds still at the start before the first repetition can begin
    GO, BACK = 0.30, 0.15  # fraction of the way to the peak: a repetition starts above GO and ends below BACK
    NOTE_SHOW = 3.0
    TRACE = 15.0           # seconds of movement kept for the chart

    def reset(self):
        super().reset()
        self.reps = self.total = 0
        self.moving = False
        self.arm_t, self.armed = {}, set()   # per side: since when it is at the start / ready to count
        self.work = None                     # the arm this set is being done with, once a repetition counted
        self.q_max, self.ext = 0.0, None
        self.cur, self.prev = {}, {}         # form checks of this repetition and of the one before
        self.note = self.t_rep = None        # time of the last repetition that was too short / that counted
        self.near_acc = 0.0                  # > 0: the left side of the body is the one facing the camera
        self.trips = {}                      # alternating legs: per leg, dict(moving, q_max, ext)
        self.trace = deque()                 # (t, way to the peak 0..1, moving) for the chart
        self.marks = deque()                 # (t, repetition number) when one counted

    def adopt(self, other):
        super().adopt(other)
        self.near_acc = getattr(other, "near_acc", 0.0)

    def _prompt(self, t):
        pr = super()._prompt(t)
        if not pr:
            return pr
        if pr["kind"] == "next":
            pr["text"] = T('mettiti {0}, {1} ripetizioni').format(T(self.ex['view']), self.ex['target']) + \
                         (T(' per {0}').format(T(self.ex['asym'])) if self.ex["asym"] else "")
        elif pr["kind"] == "switch" and self.ex["view"] in ("di lato", SIDE_ARM):
            pr["text"] += T(", girati dall'altra parte")
        elif pr["kind"] == "complete":
            pr["title"] = T("Serie completata")
        return pr

    def _rep_state(self, t, tracked, **kw):
        self.hold = float(self.reps)
        while self.trace and t - self.trace[0][0] > self.TRACE:
            self.trace.popleft()
        while self.marks and t - self.marks[0][0] > self.TRACE:
            self.marks.popleft()
        return self._state(t, tracked, rep_total=self.total, count=self.ex["drive"]["count"],
                           trace=np.array(self.trace) if self.trace else np.zeros((0, 3)),
                           marks=list(self.marks), **kw)

    def _unready(self):
        self.arm_t, self.armed = {}, set()

    def lost(self, t):
        if self.t_last is not None and t - self.t_last > 1.0:
            self.moving = self.in_pose = False
            self._unready()
        return self._rep_state(t, False, tip="", event=None, unscored=True)

    def update(self, pts, vis, t, face=None):
        main = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
        lv = float(np.mean([vis[LEFT[k]] for k in main]))
        rv = float(np.mean([vis[RIGHT[k]] for k in main]))
        if max(lv, rv) < 0.5 or (lv + rv) / 2 < 0.35:
            return self.lost(t)
        raw = self.filt(np.asarray(pts, dtype=float), t)
        p = self._level(raw)                 # exercises on the floor: as if the marked floor were level
        body = self._measure(p, vis, t)
        leg = body["thigh"] + body["shin"]
        self.near_acc = float(np.clip(self.near_acc + np.sign(lv - rv), -15, 15))
        d, asym = self.ex["drive"], bool(self.ex["asym"])

        def look(sd):
            """Measures with `sd` as the working side; "-" = the side the camera sees best."""
            left = self.near_acc >= 0 if sd == "-" else sd == "L"
            A, B = (LEFT, RIGHT) if left else (RIGHT, LEFT)
            f = poses.features(p, A, B, leg)
            return f, (f[d["feat"]] - d["start"]) / (d["peak"] - d["start"]), A, B

        dt = 0.0 if self.t_last is None else min(t - self.t_last, 0.2)
        self.t_last = t
        if self.prompt:
            kind, t0 = self.prompt
            if kind == "complete" and t - t0 > poses.COMPLETE_SHOW:
                self.prompt = None
            elif kind == "switch" and t - t0 > poses.SWITCH_TIMEOUT:      # gave up on the second arm
                self.prompt = self.side_lock = self.work = None
                self.round_done.clear()
                self.reps = 0

        fixed = self.side_lock or self.work
        if self.ex.get("alt"):
            seen = {sd: look(sd) for sd in ("L", "R")}
            event = self._alternate(seen, t, d)
        else:
            seen = {sd: look(sd) for sd in (("-",) if not asym else (fixed,) if fixed else ("L", "R"))}
            event = self._one_trip(seen, t, d, asym, look)
        if self.side not in seen:
            self.side = next(iter(seen))
        f, q, A, B = seen[self.side]
        return self._report(t, dt, d, f, q, A, B, event, p, vis, raw)

    def _one_trip(self, seen, t, d, asym, look):
        """One repetition at a time, on one side: the trip of the drive from the start to the peak and back."""
        event = None
        if not self.moving:
            for sd, (_, q, _, _) in seen.items():
                if q < self.BACK:
                    self.arm_t.setdefault(sd, t)
                    if t - self.arm_t[sd] >= self.ARM_TIME:
                        self.armed.add(sd)
                elif sd not in self.armed:
                    self.arm_t.pop(sd, None)
            go = [sd for sd in seen if seen[sd][1] > self.GO and sd in self.armed]
            if go:
                sd = max(go, key=lambda k: seen[k][1])
                if self.counted:                       # the set before is finished: this starts a new one
                    self.reps, self.counted = 0, False
                if sd != self.side:
                    self.cur, self.prev = {}, {}
                self.side = sd
                self.moving, self.q_max, self.ext = True, seen[sd][1], seen[sd][0][d["feat"]]
                self.prev, self.cur = (self.cur or self.prev), {}
                self.prompt = self.note = None
        if self.side not in seen:
            self.side = next(iter(seen))
        f, q = seen[self.side][:2]
        if self.moving:
            if q > self.q_max:
                self.q_max, self.ext = q, f[d["feat"]]
            if q < self.BACK:
                self.moving = False
                if self.q_max >= d["count"]:
                    event = self._count(t, asym)
                    if event == "side_done":
                        seen.clear()
                        seen[self.side] = look(self.side)
                elif self.q_max >= 0.5:
                    self.note = t
        return event

    def _alternate(self, seen, t, d):
        """Legs taking turns: while one leg comes down the other is already going up, so each leg
        makes its own trips and every trip that reaches far enough is one more repetition."""
        event = None
        if self.side not in seen:
            self.side = "L"
        for sd, (f, q, _, _) in seen.items():
            tr = self.trips.setdefault(sd, dict(moving=False, q_max=0.0, ext=None))
            if not tr["moving"]:
                if q < self.BACK:
                    self.arm_t.setdefault(sd, t)
                    if t - self.arm_t[sd] >= self.ARM_TIME:
                        self.armed.add(sd)
                elif sd not in self.armed:
                    self.arm_t.pop(sd, None)
                if q > self.GO and sd in self.armed:
                    if self.counted:                   # the set before is finished: this starts a new one
                        self.reps, self.counted = 0, False
                    tr.update(moving=True, q_max=q, ext=f[d["feat"]])
                    self.prev, self.cur = (self.cur or self.prev), {}
                    self.prompt = self.note = None
            else:
                if q > tr["q_max"]:
                    tr["q_max"], tr["ext"] = q, f[d["feat"]]
                if q < self.BACK:
                    tr["moving"] = False
                    if tr["q_max"] >= d["count"]:
                        event = self._count(t, False) or event
                    elif tr["q_max"] >= 0.5:
                        self.note = t
        going = [sd for sd in seen if self.trips[sd]["moving"]]
        self.moving = bool(going)
        if going:
            self.side = max(going, key=lambda k: seen[k][1])
        tr = self.trips[self.side]
        self.q_max, self.ext = tr["q_max"], tr["ext"]
        return event

    def _report(self, t, dt, d, f, q, A, B, event, p, vis, pts_raw):
        # checks: the range of the repetition first, then the form
        c0 = self.ex["checks"][0]
        rs = None
        if self.ext is not None and not (self.moving and self.q_max < d["count"]):
            rs = float(np.clip((self.q_max - 0.5) / 0.5, 0.0, 1.0))
        checks = [dict(label=c0["label"], value=poses._fmt(self.ext, c0["unit"]) if self.ext is not None else "–",
                       target=poses._target(c0), score=rs, tip=d["tip"] if rs is not None and rs < 0.9 else "",
                       weight=c0["w"], hl=c0["hl"])]
        bad = set()
        live_tip = ""
        for c, when in zip(self.ex["checks"][1:], self.ex["when"]):
            at_peak = q >= self.q_max and q >= d["count"] * 0.9       # still going further: the far end so far
            if self.moving and (at_peak if when == "peak" else q >= self.GO):
                r = poses.evaluate({"checks": [c]}, f)[1][0]
                if when == "peak" or c["label"] not in self.cur or r["score"] <= self.cur[c["label"]]["score"]:
                    self.cur[c["label"]] = r
                if r["score"] < 0.6:
                    bad |= poses._resolve(c["hl"], A, B)
                if r["score"] < 0.9 and not live_tip:
                    live_tip = r["tip"]
            checks.append(self.cur.get(c["label"]) or self.prev.get(c["label"]) or
                          dict(label=c["label"], value="–", target=poses._target(c), score=None, tip="",
                               weight=c["w"], hl=c["hl"]))
        known = [c for c in checks if c["score"] is not None]
        raw = 100.0 * sum(c["score"] * c["weight"] for c in known) / sum(c["weight"] for c in known) if known else 0.0
        self.score += (1 - math.exp(-dt / 0.25)) * (raw - self.score) if dt else (raw - self.score)
        self.in_pose = self.moving or (self.t_rep is not None and t - self.t_rep < 2.0 and not self.counted
                                       and self.reps > 0)
        self.hist.append((t, self.score, 1.0 if self.in_pose else 0.0))
        self.trace.append((t, float(q), 1.0 if self.moving else 0.0))
        while self.hist and t - self.hist[0][0] > 30:
            self.hist.popleft()

        left = self.ex["target"] - self.reps
        worst = max(known, key=lambda c: (1 - c["score"]) * c["weight"]) if known else None
        if self.prompt and self.prompt[0] == "switch" and t - self.prompt[1] < 5:
            part = self.ex["asym"].split()[0]
            done = T("completata") if part in ("gamba", "mano") else T("completato")
            tip = T('{0} {1}, {2}').format(T(part).capitalize(), done, self._prompt(t)['text'])
        elif self.prompt and self.prompt[0] == "next" and t - self.prompt[1] < 5:
            tip = T('Prossimo: {0}, mettiti {1}').format(self.ex['name'], T(self.ex['view']))
        elif self.counted:
            tip = T("Serie completata, appoggia il manubrio e recupera") if self.ex.get("gear") else \
                T("Serie completata, recupera il fiato")
        elif self.moving:
            before = worst["tip"] if worst and worst["score"] < 0.9 else ""     # what to fix from the last one
            tip = live_tip or before or T("Movimento corretto, continua così")
        elif self.note is not None and t - self.note < self.NOTE_SHOW:
            tip = T("Ripetizione non contata. ") + d["tip"]
        elif self.reps == 0:
            tip = self.ex["setup"]
        elif worst and worst["score"] < 0.9 and worst["tip"]:
            tip = worst["tip"]
        else:
            tip = T('Buona ripetizione, ne {0} {1}').format(T('manca') if left == 1 else T('mancano'), left)
        self.last_checks = checks
        return self._rep_state(t, True, tip=tip, event=event, bad=bad, all=pts_raw, vis=vis,
                               ghost=self._unlevel(self._ghost(p, A, B)), unscored=not known)

    def _count(self, t, asym):
        """One more good repetition. Returns the event when it ends the arm or the whole set."""
        sd = self.side if asym else "-"
        self.reps += 1
        self.total += 1
        self.t_rep = t
        self.marks.append((t, self.reps))
        if asym:
            self.work = sd
        if self.reps < self.ex["target"]:
            return None
        self.done[sd] += 1
        self.round_done.add(sd)
        self._unready()
        self.work = None
        if asym and len(self.round_done) < 2:              # first arm done: ask for the other one
            self.side_lock = self.side = "R" if sd == "L" else "L"
            self.prompt = ("switch", t)
            self.reps, self.q_max, self.ext = 0, 0.0, None
            self.cur, self.prev = {}, {}
            self.score = 0.0
            return "side_done"
        self.counted = True
        self.rounds += 1
        self.prompt = ("complete", t)
        self.side_lock = None
        self.round_done.clear()
        return "all_done"


def _steps(*sets, rounds=1):
    return [s for _ in range(rounds) for s in sets]


DUMBBELL_ROUTINES = [
    poses._routine("db_riscaldamento", T("Riscaldamento con manubrio"),
                   T("Un giro leggero di tutto il corpo, prima di lavorare."),
                   _steps(("db_stacco", 8), ("db_squat", 8), ("db_rematore", 6), ("db_lento", 6)),
                   icon="flame", gear=GEAR),
    poses._routine("db_corpo", T("Corpo intero con manubrio"),
                   T("Due giri di squat, stacco, rematore e lento sopra la testa."),
                   _steps(("db_squat", None), ("db_stacco", None), ("db_rematore", None), ("db_lento", None),
                          rounds=2), icon="lifter", gear=GEAR),
    poses._routine("db_gambe", T("Gambe e glutei"),
                   T("Goblet squat e stacco rumeno alternati, tre serie ciascuno."),
                   _steps(("db_squat", None), ("db_stacco", None), rounds=3), icon="squat", gear=GEAR),
    poses._routine("db_braccia", T("Braccia e spalle"),
                   T("Due giri di rematore, curl e lento sopra la testa."),
                   _steps(("db_rematore", None), ("db_curl", None), ("db_lento", None), rounds=2),
                   icon="curl", gear=GEAR),
    poses._routine("db_spalle", T("Spalle con manubrio"),
                   T("Alzate laterali e frontali con il lento sopra la testa, due giri."),
                   _steps(("db_alzata_lat", None), ("db_alzata_front", None), ("db_lento", None), rounds=2),
                   icon="lateral", gear=GEAR),
]

# make the dumbbell exercises and routines available to the rest of the app
for _e in DUMBBELL_EXERCISES:
    poses.EXERCISES.append(_e)
    poses.BY_KEY[_e["key"]] = _e
    poses.TARGETS[_e["key"]] = _e["target"]
poses.ANALYZERS["reps"] = RepAnalyzer
for _r in DUMBBELL_ROUTINES:
    poses.ROUTINES.append(_r)
    poses.ROUTINE_BY_KEY[_r["key"]] = _r
