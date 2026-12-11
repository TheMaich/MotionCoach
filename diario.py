"""Training diary: every session done with the webcam is added to one JSON file next to the app,
allenamenti_motion_coach.json. The health dashboard (Dashboard Salute) imports that file and shows
the sessions next to the Apple Health workouts.

A session starts when the webcam starts on a routine or an exercise and ends when the routine is
finished, the webcam stops, the app closes or another exercise is chosen. Only sessions with at
least one exercise completed are written.
"""
import json
import os
import time
from datetime import datetime

import poses
from lingua import T

FILE_NAME = "allenamenti_motion_coach.json"
FORMAT = dict(fonte="motion-coach", v=1)
IDLE_AFTER = 120.0      # seconds after the last completed exercise that still count as training

STRENGTH = {T("Pesi"), T("Spalle"), T("Squat")}


def category(groups):
    """What kind of training the session was, from the groups of the exercises done."""
    count = {}
    for g in groups:
        c = ("Yoga" if g == "Yoga" else T("Forza") if g in STRENGTH else
             T("Riscaldamento") if g == "Calcetto" else T("Stretching"))
        count[c] = count.get(c, 0) + 1
    return max(count, key=count.get) if count else T("Stretching")


class Session:
    def __init__(self, key, now=None):
        """key: the routine ("routine:...") or exercise chosen in the app."""
        self.key = key
        self.routine = key.startswith("routine:")
        entry = poses.ROUTINE_BY_KEY.get(key) if self.routine else poses.BY_KEY.get(key)
        self.name = (entry or {}).get("name", key).split(" (")[0]
        self.tab = (entry or {}).get("tab", "") if self.routine else ""
        self.started = datetime.now() if now is None else now
        self.t0 = time.monotonic()
        self.t_last = None
        self.best = {}          # exercise key -> best precision while it was being done
        self.done = []          # completed exercises, in order
        self.groups = []
        self.complete = False   # the whole routine was finished

    def see(self, st):
        """Called with every state the analyzer gives."""
        ex = st.get("ex")
        if not isinstance(ex, dict) or "key" not in ex:
            return
        k = ex["key"]
        if st.get("tracked") and st.get("score") is not None:
            self.best[k] = max(self.best.get(k, 0.0), float(st["score"]))
        ev = st.get("event")
        if ev in ("step_done", "all_done", "routine_done"):
            self.done.append(self._entry(ex, self.best.pop(k, 0.0)))
            self.groups.append(ex.get("group", ""))
            self.t_last = time.monotonic()
            if ev == "routine_done":
                self.complete = True

    @staticmethod
    def _entry(ex, best):
        per = ex.get("asym") or None
        e = dict(nome=ex["name"].split(" (")[0], precisione=round(best))
        if poses.is_reps(ex):
            e["ripetizioni"] = int(ex["target"])
        else:
            e["secondi"] = int(round(ex["target"]))
        if per:
            e["per"] = per.split()[0]           # braccio, gamba, lato...
        return e

    def record(self):
        end = time.monotonic()
        if self.t_last is not None:
            end = min(end, self.t_last + IDLE_AFTER)    # webcam left on afterwards: not training
        return dict(data=self.started.strftime("%Y-%m-%d"), ora=self.started.strftime("%H:%M"),
                    minuti=round(max(end - self.t0, 0.0) / 60.0, 1), nome=self.name,
                    tipo="routine" if self.routine else "esercizio", categoria="Yoga" if self.tab == "yoga" else category(self.groups),
                    completata=self.complete if self.routine else True, esercizi=self.done)


def load(path):
    """The diary so far. A file that cannot be read is kept aside (….rotto), never overwritten."""
    if not os.path.exists(path):
        return dict(FORMAT, sessioni=[])
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("fonte") == FORMAT["fonte"] and isinstance(data.get("sessioni"), list):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    os.replace(path, path + time.strftime(".%Y%m%d-%H%M%S.rotto"))
    return dict(FORMAT, sessioni=[])


def save(session, folder):
    """Adds the session to the diary. Returns the file path, or None when nothing was completed."""
    if session is None or not session.done:
        return None
    path = os.path.join(folder, FILE_NAME)
    data = load(path)
    data.update(FORMAT, aggiornato=datetime.now().isoformat(timespec="seconds"))
    data["sessioni"].append(session.record())
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)            # all or nothing: a crash never leaves half a diary
    session.done = []
    return path
