"""The two webcams inside the app, without webcams: a fake main webcam and body tracker that see the
simulated person of test_duecam, a fake side webcam that sees the same person 120 ms late, and the
person doing what the calibration asks. Runs the real Worker loop, about a minute.

    python test_duecam_app.py          (add --shot for pictures of the screens)
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ.setdefault("MOTION_COACH_LANG", "it")   # the tests check the Italian texts
import math
import os
import sys
import tempfile
import threading
import time
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import duecam as D
import test_duecam as T
from test_duecam import check

MAIN = T.Cam((0.1, 1.45, -2.9), (0, 0.95, 0), 900.0, (1280, 720))
SIDE = T.Cam((2.3, 1.0, 0.1), (0, 0.95, 0), 930.0, (720, 1280))
timeline = [(0.0, "lato")]
current = {"side": None}
rng = np.random.default_rng(11)


def person(t):
    start, key = [x for x in timeline if x[0] <= t][-1]
    return T.body(t, **T.moves(key, t - start))


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeLM:
    """Stands in for the pose tracker of the main webcam: returns the simulated person."""

    def detect_for_video(self, image, ts):
        t = ts / 1000
        side = current["side"]
        col = side.collector if side else None
        key = col.key if col else timeline[-1][1]
        if key != timeline[-1][1] and key != "fine":
            timeline.append((t, key))
        p, _ = MAIN.project(person(t))
        p = p + rng.normal(0, 2.0, p.shape)
        lms = [Obj(x=x / 1280, y=y / 720, visibility=0.9) for x, y in p]
        return Obj(pose_landmarks=[lms])

    def close(self):
        pass


class FakeCap:
    def __init__(self):
        self.next = time.perf_counter()

    def isOpened(self):
        return True

    def read(self):
        self.next += 1 / 28
        wait = self.next - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        return True, np.full((720, 1280, 3), 55, np.uint8)

    def get(self, prop):
        return -1

    def set(self, prop, value):
        return False

    def release(self):
        pass


class FakeSide(threading.Thread):
    """Stands in for duecam.SideCam: the person seen from the side, arriving 120 ms late."""

    def __init__(self, index, model_path, t_start):
        super().__init__(daemon=True)
        self.t_start, self.error, self.size, self.tracked, self.collector = t_start, "", (720, 1280), True, None
        self.warning = ""
        self._stop, self._small = False, None
        current["side"] = self

    def stop(self):
        self._stop = True

    def preview(self):
        return self._small

    def run(self):
        from overlay import draw_body, GREEN
        nxt = time.perf_counter()
        while not self._stop:
            nxt += 1 / 30
            time.sleep(max(0.0, nxt - time.perf_counter()))
            t = time.perf_counter() - self.t_start
            p, _ = SIDE.project(person(max(t - 0.12, 0.0)))
            p = p + rng.normal(0, 3.0, p.shape)
            if rng.random() < 0.15:
                p = p[D.SWAP]
            small = np.full((360, 202, 3), 40, np.uint8)
            draw_body(small, p * (360 / 1280), 0.5, GREEN, 2, joints=False)
            self._small = small
            self.last_frame = time.perf_counter()
            col = self.collector
            if col is not None:
                col.add_side(t, p, np.full(33, 0.9))


def run_worker(A):
    from mediapipe.tasks.python import vision
    orig = (A.open_webcam, D.SideCam, vision.PoseLandmarker.create_from_options)
    A.open_webcam = lambda *a, **k: FakeCap()
    D.SideCam = FakeSide
    vision.PoseLandmarker.create_from_options = staticmethod(lambda opts: FakeLM())
    seen = dict(states=[], result=None, sides=0)
    try:
        w = A.Worker(0, 175, "push_press")
        w.side_index = 1
        w.start_calib()

        def got(img, st):
            c = st.get("calib2")
            if st.get("cam2") and st["cam2"].get("img") is not None:
                seen["sides"] += 1
            if c:
                if not seen["states"] or seen["states"][-1]["calib2"]["phase"] != c["phase"] or \
                        c.get("step") != seen["states"][-1]["calib2"].get("step"):
                    seen["states"].append(dict(st, img=img))
                    print(f"   {time.perf_counter() - t0:5.1f} s  {c['phase']} {c.get('step', '')}")
                if c.get("new"):
                    seen["result"] = c["result"]
                    seen["new_st"] = dict(st, img=img)
                    w.stop()

        t0 = time.perf_counter()
        w.frame_ready.connect(got)
        killer = threading.Timer(240, w.stop)
        killer.start()
        w.run()                              # the real loop, in this thread
        killer.cancel()
        seen["secs"] = time.perf_counter() - t0
    finally:
        A.open_webcam, D.SideCam, vision.PoseLandmarker.create_from_options = orig
    return seen


def main():
    from PySide6.QtWidgets import QApplication
    import app as A
    qa = QApplication.instance() or QApplication(sys.argv)
    assert os.environ.get("MOTION_COACH_SETTINGS"), "the windows here must never touch the real settings"
    here = A.HERE
    with tempfile.TemporaryDirectory() as d:
        A.HERE = d                       # what the worker keeps goes here, not next to the app
        try:
            seen = run_worker(A)
            kept = np.load(os.path.join(d, D.DATA_NAME))
            check("dati raccolti tenuti", len(kept["main_t"]) > 500 and kept["side_pts"].shape[1:] == (33, 2),
                  f"{len(kept['main_t'])} principali, {len(kept['side_t'])} di lato")
            kept.close()
            check("esito tenuto", os.path.exists(os.path.join(d, D.RESULT_NAME)))
        finally:
            A.HERE = here
    phases =[s["calib2"]["phase"] for s in seen["states"]]
    steps = [s["calib2"].get("step") for s in seen["states"] if s["calib2"]["phase"] == "raccolta"]
    check("vista di lato nel video", seen["sides"] > 100, str(seen["sides"]))
    check("misura della webcam principale", seen["states"][0].get("cam1_size") is not None,
          str(seen["states"][0].get("cam1_size")))
    check("raccolta, calcolo, fatta", phases[0] == "raccolta" and "calcolo" in phases and phases[-1] == "fatta",
          str(sorted(set(phases))))
    check("tutte le mosse", set(range(1, 7)) <= set(steps), str(sorted(set(steps))))
    res = seen["result"] or {}
    cal = res.get("cal")
    check("calibrazione calcolata", cal is not None, res.get("error", ""))
    if cal:
        R = SIDE.R @ MAIN.R.T
        err = T.angle(np.array(cal["R"]) @ R.T)
        check("calibrazione buona e giusta", cal["buona"] and err < 2.5,
              f"rotazione {err:.2f}°, campo {cal['campo_gradi']}, ritardo {cal['ritardo_s'] * 1000:.0f} ms, "
              f"ossa ±{cal['variazione_ossa_cm']} cm, in {seen['secs']:.0f} s")

    # the side picture is shown only while the side webcam sends live pictures
    fake = FakeSide(1, "", 0.0)
    fake._small = np.full((360, 202, 3), 90, np.uint8)
    fake.last_frame = time.perf_counter()
    check("vista di lato viva", A.Worker._side_state(fake)["img"] is not None)
    fake.warning = "immagine nera"
    check("immagine nera: niente riquadro", A.Worker._side_state(fake)["img"] is None)
    fake.warning, fake.error = "", "non si apre"
    check("errore: niente riquadro", A.Worker._side_state(fake)["img"] is None)
    fake.error, fake.last_frame = "", time.perf_counter() - 3
    check("ferma da 3 s: niente riquadro", A.Worker._side_state(fake)["img"] is None)

    # the window saves it next to the app and says so
    with tempfile.TemporaryDirectory() as d:
        here = A.HERE
        A.HERE = d
        try:
            win = A.MainWindow()
            win.camera, win.camera2 = 0, 1
            st = seen.get("new_st") or {}
            win._side_status(st)
            back = D.load(d, 0, 1)
            check("salvata dalla finestra", back is not None and back["R"] == cal["R"], win.status.text())
            check("scritta sotto il video", win.status.text() == "Calibrazione salvata", win.status.text())
            win._side_status(dict(cam2=dict(error="non si apre", img=None)))
            check("errore della webcam di lato", "Camo Studio" in win.status.text(), win.status.text())
            win._side_status(dict(cam2=dict(error="", img=None, calib_ok=False)))
            check("calibrazione vecchia", "rifai" in win.status.text())
            win.close()
        finally:
            A.HERE = here

    test_names(A)
    if "--shot" in sys.argv:
        shots(A, qa, seen)
    print("FALLITI:", check.failed if check.failed else "nessuno")
    return check.failed


def test_names(A):
    """Windows numbers the webcams differently from one day to the next: the app follows the names."""
    import webcam_nomi
    orig = webcam_nomi.webcam_names
    order = {"now": ["Logitech BRIO", "Camo", "Logi Capture"]}
    webcam_nomi.webcam_names = lambda: list(order["now"])
    try:
        with tempfile.TemporaryDirectory() as d:
            here, A.HERE = A.HERE, d
            try:
                win = A.MainWindow()
                win._remember("camera", 0)
                win._remember("camera2", 1)
                check("nomi salvati", (win.camera_name, win.camera2_name) == ("Logitech BRIO", "Camo"))
                win.settings.setValue(win._floor_key(), "0.1,0.8,0.9,0.7")
                D.save(dict(fonte=D.FORMAT["fonte"], data="2026-12-11 10:00", buona=True), d,
                       win._cam_id("camera"), win._cam_id("camera2"))
                win.close()
                order["now"] = ["Camo", "Logitech BRIO", "Logi Capture"]        # the next morning
                win = A.MainWindow()
                check("ordine cambiato: webcam ritrovate", (win.camera, win.camera2) == (1, 0),
                      f"{win.camera}, {win.camera2}")
                check("pavimento della BRIO", win.floor() == ((0.1, 0.8), (0.9, 0.7)))
                check("calibrazione ritrovata",
                      D.load(d, win._cam_id("camera"), win._cam_id("camera2")) is not None)
                win._remember("camera2", None)
                check("webcam di lato tolta", win.camera2 is None and win.camera2_name is None
                      and win.settings.value("camera2_name") is None)
                win.close()
                order["now"] = ["Logitech BRIO"]                                  # Camo not installed
                win = A.MainWindow()
                check("webcam che manca: resta il numero", win.camera == 0)
                win.close()
                # a choice saved before names were kept takes the name the webcam has now
                win = A.MainWindow()
                win.settings.remove("camera_name")
                win.settings.setValue("camera", 0)
                win.close()
                win = A.MainWindow()
                check("scelta vecchia: prende il nome", win.camera_name == "Logitech BRIO")
                win.close()
                # the main webcam turned the other way: probably not the one chosen
                order["now"] = ["Camo", "Logitech BRIO", "Logi Capture"]
                win = A.MainWindow()
                win._remember("camera", 1)
                win.settings.remove("orient/Logitech BRIO")
                land, port = {"cam1_size": (1280, 720)}, {"cam1_size": (720, 1280)}

                def look(st):
                    win._main_checked = False
                    win.cam_warn.hide()
                    win._main_check(st)
                    return win.cam_warn.text() if not win.cam_warn.isHidden() else "Webcam attiva"
                check("orizzontale ricordata", look(land) == "Webcam attiva"
                      and win.settings.value("orient/Logitech BRIO") == "orizzontale")
                check("verticale: avviso", look(port).startswith("Immagine verticale: forse non è la Logitech BRIO"),
                      look(port))
                check("una volta sola", (win._main_check(port), True)[1] and win._main_checked)
                check("video aperto: niente controllo", look({}) == "Webcam attiva")
                win.settings.remove("orient/Logitech BRIO")
                check("mai vista: verticale non imparata", look(port).startswith("Immagine verticale")
                      and not win.settings.value("orient/Logitech BRIO"))
                win._learn_orient = True                                   # just picked in Cambia webcam
                check("scelta adesso: verticale imparata", look(port) == "Webcam attiva"
                      and look(port) == "Webcam attiva" and look(land).startswith("Immagine orizzontale"))
                win.close()
                order["now"] = ["Camo", "Logi Capture"]                         # BRIO unplugged
                win = A.MainWindow()
                check("webcam scollegata: avviso", look(land).startswith("La Logitech BRIO non c'è"), look(land))
                win.close()
            finally:
                A.HERE = here
    finally:
        webcam_nomi.webcam_names = orig


def shots(A, qa, seen):
    from PySide6.QtCore import Signal
    win = A.MainWindow()
    win.resize(1640, 940)
    win.show()
    picks = [s for s in seen["states"] if s["calib2"]["phase"] == "raccolta"][2:3] + \
        [s for s in seen["states"] if s["calib2"]["phase"] == "calcolo"][:1] + [seen["new_st"]]
    win._live = False
    for n, st in enumerate(picks):
        img = st["img"]
        st = dict(st, calib2={k: v for k, v in st["calib2"].items() if k != "new"})   # pictures only: no saving
        win.on_frame(img, {k: v for k, v in st.items() if k not in ("img", "event")})
        qa.processEvents()
        win.grab().save(f"test_duecam_{n}.png")
    # a side webcam that does not open
    st = dict(picks[0])
    st.pop("calib2")
    st["cam2"] = dict(error="non si apre", img=None, tracked=False)
    win.on_frame(st["img"], {k: v for k, v in st.items() if k not in ("img", "event")})
    qa.processEvents()
    win.grab().save("test_duecam_3.png")
    win.close()

    class Probe(A.QThread):                       # no webcams opened: two made-up ones
        found = Signal(int, object)

        def run(self):
            for i in (0, 1):
                f = np.full((360, 640, 3), 70 + 50 * i, np.uint8)
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                self.found.emit(i, A.QImage(rgb.data, 640, 360, 3 * 640, A.QImage.Format.Format_RGB888).copy())

    orig = A.CameraProbe
    A.CameraProbe = Probe
    try:
        dlg = A.SideCameraDialog(None, 0, 1, D.describe(seen["result"].get("cal")))
        dlg.show()
        for _ in range(30):
            qa.processEvents()
            time.sleep(0.02)
        check("dialogo senza la principale", [i for i, _ in dlg.tiles] == [1])
        dlg.grab().save("test_duecam_dialogo.png")
        dlg.reject()
    finally:
        A.CameraProbe = orig
    print("salvate le immagini test_duecam_*.png")


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
