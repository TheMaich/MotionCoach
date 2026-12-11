"""Motion Coach - desktop app (push press, standing yoga, stretching).

Video from the webcam or from a file on the left, live analysis panel on the right.
"""
import math
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtGui import QFontMetricsF, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QRadioButton, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QToolButton,
                               QMainWindow, QMenu, QPushButton, QSpinBox, QStyle, QStyleOptionButton,
                               QStylePainter, QTabWidget, QVBoxLayout, QWidget, QWidgetAction, QSizePolicy)

from analysis import PHASES, PushPressAnalyzer
import ghost
import icons
import neck  # noqa: F401 - registers the neck exercises and routine
import dumbbell  # noqa: F401 - registers the dumbbell exercises and routines
import corpo  # noqa: F401 - registers football warm-up, shoulders, squats and floor exercises
import diario
import arti
import duecam
import webcam_nomi
import postura
import theme
from overlay import GHOST_SEEN, draw_overlay, ghost_fade
from poses import (BY_KEY, EXERCISES, ROUTINE_BY_KEY, ROUTINES, RoutineAnalyzer, analyzer_for, floor_angle,
                   idle_state,
                   is_reps, routine_info, routine_minutes, routine_steps)
import lingua
from lingua import T

FROZEN = getattr(sys, "frozen", False)      # the packed version made by impacchetta.bat, given to other people
# HERE: where recordings and the error log are written. RES: where the models and the icon are read from.
HERE = os.path.dirname(sys.executable if FROZEN else os.path.abspath(__file__))
RES = getattr(sys, "_MEIPASS", HERE)
# the heavy model follows hands and wrists better but is slower; the full one is the fallback when it is
# not there, or when the settings ask for speed. The second webcam keeps the full one: two heavy
# trackers at once would slow the computer down.
MODEL_FULL = os.path.join(RES, "models", "pose_landmarker_full.task")
MODEL_HEAVY = os.path.join(RES, "models", "pose_landmarker_heavy.task")


def pose_model(precise=True):
    return MODEL_HEAVY if precise and os.path.exists(MODEL_HEAVY) else MODEL_FULL


MODEL = pose_model()
FACE_MODEL = os.path.join(RES, "models", "face_landmarker.task")
REC_DIR = os.path.join(HERE, "registrazioni")

BG = QColor(theme.BG)
CARD = QColor(theme.RAISED)
SURFACE = QColor(theme.SURFACE)
LINE = QColor(theme.LINE)
FAINT = QColor(theme.FAINT)
TXT = QColor(theme.TEXT)
SOFT = QColor(theme.SOFT)
MUTED = QColor(theme.MUTED)
INK = QColor(theme.INK)
CYAN = QColor(theme.ACCENT)
GREEN = QColor(theme.OK)
ORANGE = QColor(theme.WARN)
RED = QColor(theme.BAD)
VIOLET = QColor(theme.INFO)
FONT = "Bahnschrift"


def on_color(color):
    """Text colour to use on top of `color`: a dark shade of the same hue."""
    return QColor(theme.ink_on(QColor(color).name()))


# no sound when only one side is done: the celebration is for a finished exercise
JINGLES = {"step_done": ((660, 110), (880, 160)),
           "all_done": ((523, 110), (659, 110), (784, 110), (1047, 260)),
           "routine_done": ((523, 110), (659, 110), (784, 110), (1047, 180), (784, 110), (1047, 380))}
CONFETTI = {"step_done": 0, "all_done": 1, "routine_done": 2}


def play_jingle(kind):
    """Short rising notes, played off the GUI thread."""
    def run():
        try:
            import winsound
            for freq, ms in JINGLES[kind]:
                winsound.Beep(freq, ms)
        except Exception:  # noqa: BLE001 - no sound device: stay silent
            pass
    threading.Thread(target=run, daemon=True).start()


def make_analyzer(key, height_cm):
    if key == "push_press":
        return PushPressAnalyzer(height_cm)
    if key == postura.KEY:
        an = postura.PostureAnalyzer(previous=postura.last(HERE))
        an.height_cm = height_cm
        return an
    an = RoutineAnalyzer(ROUTINE_BY_KEY[key]) if key.startswith("routine:") else analyzer_for(BY_KEY[key])
    an.height_cm = height_cm
    return an


def score_color(s):
    if s is None:
        return FAINT
    if s >= 0.9:
        return GREEN
    if s >= 0.5:
        return ORANGE
    return RED


# ----------------------------------------------------------------------
def zoom_out(cap):
    """Widest picture the webcam allows: its zoom all the way out, so the whole body fits.
    Returns the zoom it had, to put back when the app lets go of the webcam (other apps share it),
    or None when the webcam has no zoom. The lowest zoom is found by trying: cameras differ (Logitech: 100)."""
    before = cap.get(cv2.CAP_PROP_ZOOM)
    if before is None or before < 0:
        return None
    for z in (0, 1, 100):
        if z < cap.get(cv2.CAP_PROP_ZOOM) and cap.set(cv2.CAP_PROP_ZOOM, z):
            break
    return before


def zoom_back(cap, before):
    if before is not None and cap.get(cv2.CAP_PROP_ZOOM) != before:
        cap.set(cv2.CAP_PROP_ZOOM, before)


def open_webcam(index, stop=lambda: False, tries=5):
    """Opens the webcam the way the app uses it. A webcam that another program (or the window
    closed a moment ago) is still letting go of refuses to open for a second or two: try again
    a few times before giving up. Returns the capture, or None."""
    for n in range(tries):
        if stop():
            return None
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        if n < tries - 1:
            time.sleep(0.7)
    return None


class Tracker(threading.Thread):
    """Runs the pose tracking on the newest webcam frame, apart from the loop that shows the video.
    With a slow model the video stays as smooth as the webcam and the skeleton follows a frame or two
    behind, instead of the whole picture waiting for the tracking. Frames that come while it is busy
    are skipped: only the newest one is worth tracking."""

    def __init__(self, detect):
        super().__init__(daemon=True)
        self.detect = detect
        self.cond = threading.Condition()
        self.job = self.out = self.error = None
        self.stopped = False

    def swap(self, rgb, t, ts, ww, hh):
        """Hands over the newest frame; returns the newest result not taken yet, or None."""
        with self.cond:
            if self.error is not None:
                raise self.error
            self.job = (rgb, t, ts, ww, hh)
            self.cond.notify()
            out, self.out = self.out, None
        return out

    def stop(self):
        with self.cond:
            self.stopped = True
            self.cond.notify()

    def run(self):
        while True:
            with self.cond:
                while self.job is None and not self.stopped:
                    self.cond.wait()
                if self.stopped:
                    return
                (rgb, t, ts, ww, hh), self.job = self.job, None
            try:
                res, face = self.detect(rgb, ts)
            except Exception as e:  # noqa: BLE001 - raised again in the video loop
                with self.cond:
                    self.error = e
                return
            with self.cond:
                self.out = (t, ww, hh, res, face)


class Worker(QThread):
    frame_ready = Signal(object, object)
    ended = Signal(str)

    def __init__(self, source, height_cm, ex_key="push_press"):
        super().__init__()
        self.source = source
        self.analyzer = make_analyzer(ex_key, height_cm)
        self._new_ex = None
        self._skip = 0
        self.show_guide = True
        self.fade_guide = True      # the guide figure fades once the person is in position
        self.show_dumbbell = True   # the dumbbell drawn in the hand
        self.precise = True         # the heavy pose model, when it is there
        self._stop = False
        self._reset = False
        self._rec = False
        self.rec_path = None
        self.floor = None          # the marked floor, as fractions of the picture: ((x1, y1), (x2, y2))
        self._snap = False
        self.snapshot = None       # a picture without drawings, taken when asked (to mark the floor)
        self.side_index = None     # second webcam, on the side (live only)
        self.side_cal = None       # its saved calibration with the main one, if any
        self._calib_req = self._calib_cancel = False
        self._calib_out = None

    def start_calib(self):
        """Starts collecting the moves for the calibration of the two webcams."""
        self._calib_req = True

    def cancel_calib(self):
        self._calib_cancel = True

    def _solve(self, col, size_main, size_side, height_cm):
        try:
            duecam.keep(col, size_main, size_side, height_cm, HERE)
        except Exception:  # noqa: BLE001 - only for looking at it later
            pass
        try:
            self._calib_out = dict(cal=duecam.solve(col.main, col.side, size_main, size_side, height_cm))
        except duecam.CalibError as e:
            self._calib_out = dict(error=str(e))
        except Exception as e:  # noqa: BLE001 - the workout goes on, the person is told
            self._calib_out = dict(error=T('Calcolo non riuscito: {0}').format(e))
        try:
            duecam.keep_result(self._calib_out, HERE)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _side_state(side):
        out = dict(error=side.error, warning=side.warning, tracked=side.tracked, size=side.size, img=None)
        small = side.preview()
        live = time.perf_counter() - getattr(side, "last_frame", 0.0) < 1.0
        if small is not None and live and not side.error and not side.warning:
            h, w = small.shape[:2]
            out["img"] = QImage(small.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        return out

    def take_snapshot(self):
        self.snapshot, self._snap = None, True

    def stop(self):
        self._stop = True

    def set_exercise(self, key):
        self._new_ex = key

    def skip(self, delta):
        self._skip = delta

    def reset_reps(self):
        self._reset = True

    def set_recording(self, on):
        self._rec = on

    def run(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        try:
            with open(pose_model(self.precise), "rb") as f:
                buf = f.read()
            landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=buf),
                running_mode=vision.RunningMode.VIDEO, num_poses=1))
        except Exception as e:  # noqa: BLE001
            self.ended.emit(T('Modello posa non caricato: {0}').format(e))
            return

        if self._stop:              # stopped while the model was loading: do not take the webcam at all
            landmarker.close()
            return
        live = isinstance(self.source, int)
        cap = open_webcam(self.source, lambda: self._stop) if live else cv2.VideoCapture(self.source)
        if cap is None or not cap.isOpened() or self._stop:
            if cap is not None:
                cap.release()
            landmarker.close()
            if not self._stop:
                self.ended.emit("Impossibile aprire la webcam" if live else T("Impossibile aprire il video"))
            return
        zoom_was = zoom_out(cap) if live else None

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not (1 < fps < 241):
            fps = 30.0
        t_start = time.perf_counter()
        i, last_ts = 0, -1
        side = None                 # the second webcam runs on its own thread, on the same clock
        if live and self.side_index is not None and self.side_index != self.source:
            side = duecam.SideCam(self.side_index, MODEL_FULL, t_start)
            side.start()
        collector, solving, shown = None, None, None
        guard = arti.LimbGuard()    # steadier elbows, wrists and hands, and the dumbbell
        ghost_a, ghost_t = GHOST_SEEN, None   # how visible the guide figure is: it fades once in position
        writer, pending, rec_t0 = None, [], 0.0
        face_lm = None      # face mesh, loaded only when a neck exercise needs it

        def detect(rgb, ts):
            """The pose (and the face, for the neck exercises) in one frame."""
            nonlocal face_lm
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            res = landmarker.detect_for_video(image, ts)
            face = None
            if self.analyzer.needs_face:
                if face_lm is None:
                    with open(FACE_MODEL, "rb") as f:
                        face_lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                            base_options=BaseOptions(model_asset_buffer=f.read()),
                            running_mode=vision.RunningMode.VIDEO, num_faces=1))
                fr = face_lm.detect_for_video(image, ts)
                if fr.face_landmarks:
                    h, w = rgb.shape[:2]
                    face = np.array([[q.x * w, q.y * h, q.z * w] for q in fr.face_landmarks[0]])
            return res, face

        tracker = Tracker(detect) if live else None
        if tracker is not None:
            tracker.start()
        st_last = None
        msg = ""
        try:
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[0] > 1080:
                    k = 1080 / frame.shape[0]
                    frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                t = (time.perf_counter() - t_start) if live else i / fps
                i += 1
                ts = max(int(t * 1000), last_ts + 1)
                last_ts = ts

                # raw recording (webcam only); fps is measured on the first frames
                if live and self._rec:
                    if writer is None:
                        if not pending:
                            rec_t0 = time.perf_counter()
                        pending.append(frame.copy())
                        if len(pending) >= 20:
                            real = (len(pending) - 1) / max(time.perf_counter() - rec_t0, 1e-3)
                            os.makedirs(REC_DIR, exist_ok=True)
                            self.rec_path = os.path.join(
                                REC_DIR, datetime.now().strftime("pushpress_%Y%m%d_%H%M%S.mp4"))
                            hh, ww = frame.shape[:2]
                            writer = cv2.VideoWriter(self.rec_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                     real, (ww, hh))
                            for f in pending:
                                writer.write(f)
                            pending = []
                    else:
                        writer.write(frame)
                elif writer is not None or pending:
                    if writer is not None:
                        writer.release()
                    writer, pending = None, []

                if self._new_ex:
                    self.analyzer = make_analyzer(self._new_ex, self.analyzer.height_cm)
                    self._new_ex = None
                if self._skip:
                    if hasattr(self.analyzer, "skip"):
                        self.analyzer.skip(self._skip, t)
                    self._skip = 0
                if self._reset:
                    self.analyzer.reset()
                    self._reset = False

                if self._snap:
                    self.snapshot, self._snap = frame.copy(), False
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hh, ww = frame.shape[:2]
                if tracker is None:             # a video: every frame tracked, in order
                    got = (t, ww, hh) + detect(rgb, ts)
                else:                           # the webcam: the newest frame goes to the tracker
                    got = tracker.swap(rgb, t, ts, ww, hh)
                if got is not None:
                    # the analysis runs on the time of the frame that was tracked
                    t_frame = t
                    t, ww, hh, res, face = got
                    if hasattr(self.analyzer, "set_frame"):
                        self.analyzer.set_frame(ww, hh)
                    if hasattr(self.analyzer, "set_floor"):
                        fl = self.floor
                        self.analyzer.set_floor(((fl[0][0] * ww, fl[0][1] * hh), (fl[1][0] * ww, fl[1][1] * hh))
                                                if fl else None)
                    if res.pose_landmarks:
                        lm = res.pose_landmarks[0]
                        pts = np.array([[p.x * ww, p.y * hh] for p in lm])
                        vis = np.array([p.visibility or 0.0 for p in lm])
                        sure_pts, sure_vis = guard(pts, vis, t)
                        st = self.analyzer.update(sure_pts, sure_vis, t, face)
                        if self.show_dumbbell and st.get("mode") == "pose" and st.get("tracked") and \
                                st.get("all") is not None:
                            db = arti.dumbbell(guard, st["all"], st.get("vis", sure_vis), st.get("ex") or {},
                                               st.get("side"))
                            if db is not None:
                                st = dict(st, dumbbell=db)
                    else:
                        pts = vis = None
                        st = self.analyzer.lost(t)

                    if live:
                        st = dict(st)
                        st["cam1_size"] = (ww, hh)
                    if side is not None:
                        st = dict(st)
                        st["cam2"] = self._side_state(side)
                        if self.side_cal and side.size:
                            st["cam2"]["calib_ok"] = duecam.fits(self.side_cal, (ww, hh), side.size)
                        if self._calib_cancel:
                            collector = side.collector = None
                            self._calib_cancel = False
                        if self._calib_req:
                            self._calib_req = False
                            if solving is None:
                                collector = duecam.Collector((ww, hh))
                                side.collector = collector
                                shown = None
                        if collector is not None:
                            collector.add_main(t, pts, vis)
                            cs = collector.status(t)
                            st["calib2"] = dict(cs, phase="raccolta")
                            if cs["done"]:
                                side.collector = None
                                self._calib_out = None
                                solving = threading.Thread(target=self._solve, daemon=True, args=(
                                    collector, (ww, hh), side.size, self.analyzer.height_cm))
                                solving.start()
                                collector = None
                        elif solving is not None:
                            if solving.is_alive():
                                st["calib2"] = dict(phase="calcolo", frac=1.0,
                                                    tip=T("Sto calcolando la calibrazione, ci vuole qualche secondo"))
                            else:
                                solving = None
                                shown = (t + 10.0, self._calib_out or dict(error=T("Calcolo non riuscito")))
                                st["calib2"] = dict(phase="fatta", result=shown[1], new=True)
                        elif shown is not None:
                            if t < shown[0]:
                                st["calib2"] = dict(phase="fatta", result=shown[1])
                            else:
                                shown = None

                    t = t_frame
                    st_last = st
                elif st_last is None:
                    st_last = self.analyzer.lost(t)
                    st = st_last
                else:
                    # the same result on a newer frame: what happens once (an event, a new calibration)
                    # was already sent with the first one
                    st = dict(st_last, event=None)
                    if st.get("calib2"):
                        st["calib2"] = {k: v for k, v in st["calib2"].items() if k != "new"}
                    if side is not None:
                        ok_cal = st_last.get("cam2", {}).get("calib_ok")
                        st["cam2"] = self._side_state(side)
                        if ok_cal is not None:
                            st["cam2"]["calib_ok"] = ok_cal

                if st.get("ghost"):
                    fit = self.fade_guide and (st.get("in_pose") or st.get("completed"))
                    ghost_a = ghost_fade(ghost_a, fit, 0.0 if ghost_t is None else min(t - ghost_t, 0.5))
                    ghost_t = t
                    st = dict(st, ghost_alpha=ghost_a)
                draw_overlay(frame, st, self.show_guide)
                hh, ww = frame.shape[:2]
                img = QImage(frame.data, ww, hh, 3 * ww, QImage.Format.Format_BGR888).copy()
                self.frame_ready.emit(img, st)

                if not live:
                    ahead = i / fps - (time.perf_counter() - t_start)
                    if ahead > 0:
                        time.sleep(ahead)
        except Exception as e:  # noqa: BLE001
            msg = T('Errore: {0}').format(e)
        finally:
            if tracker is not None:
                tracker.stop()
                tracker.join(4)
            if side is not None:
                side.stop()
                side.join(4)
            zoom_back(cap, zoom_was)
            cap.release()
            if writer is not None:
                writer.release()
            landmarker.close()
            if face_lm is not None:
                face_lm.close()
        self.ended.emit(msg)


# ----------------------------------------------------------------------
class VideoView(QWidget):
    """Video with a big heads-up display readable from 3-4 metres away."""

    start_webcam = Signal()
    open_video = Signal()

    TITLE = T("Scegli una routine e avvia la webcam")
    HELP = (T("Per gli esercizi in piedi mettiti a 3-4 metri dalla camera, con tutto il corpo nel quadro, "
            "dalla testa ai piedi. Per il collo resta seduto: bastano viso e spalle. "
            "Per gli esercizi a terra mettiti di lato, di traverso rispetto alla webcam: con Segna il pavimento "
            "la webcam può restare dov'è.\n\n"
            "Ogni esercizio dice se metterti di fronte o di lato."))

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self._img = None
        self._st = None
        self._conf = None
        self._waiting = ""             # message shown while the camera or the file is opening
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self.update)
        # nothing on screen yet: say what to do and offer the button to do it
        self.cta = QPushButton(T("Avvia webcam"), self)
        self.cta.setObjectName("cta")
        self.cta.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cta.clicked.connect(self.start_webcam)
        self.cta_file = QPushButton(T("Apri un video registrato"), self)
        self.cta_file.setObjectName("link")
        self.cta_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cta_file.clicked.connect(self.open_video)
        self._empty = None             # where the empty-state text goes

    def _show_empty(self, on):
        self.cta.setVisible(on)
        self.cta_file.setVisible(on)

    def show_frame(self, img, st):
        if self._img is None:
            self._waiting = ""
            self._show_empty(False)
        self._img, self._st = img, st
        self.update()

    def wait_for_video(self, message):
        self._img, self._st, self._waiting = None, None, message
        self._show_empty(False)
        self.update()

    def clear(self):
        self._img, self._st, self._waiting = None, None, ""
        self._show_empty(True)
        self._place_empty()
        self.update()

    def video_ended(self):
        """The camera or the file stopped by itself: keep the last picture if there is one."""
        if self._img is None:
            self.clear()

    def _fonts(self):
        title = QFont(FONT)
        title.setPixelSize(28)
        title.setBold(True)
        body = QFont("Segoe UI")
        body.setPixelSize(16)
        return title, body

    def _place_empty(self):
        """Lays out the empty state as one left-aligned block in the middle of the view."""
        title, body = self._fonts()
        bw = min(600.0, self.width() - 80.0)
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap)
        th = QFontMetricsF(title).boundingRect(QRectF(0, 0, bw, 1000), flags, self.TITLE).height()
        bh = QFontMetricsF(body).boundingRect(QRectF(0, 0, bw, 1000), flags, self.HELP).height()
        self.cta.adjustSize()
        self.cta_file.adjustSize()
        gap = 16                                   # about one line of the body text
        total = th + gap + bh + gap * 2 + self.cta.height()
        x, y = (self.width() - bw) / 2, (self.height() - total) / 2
        self._empty = (QRectF(x, y, bw, th), QRectF(x, y + th + gap, bw, bh))
        by = int(y + th + gap + bh + gap * 2)
        self.cta.move(int(x), by)
        self.cta_file.move(int(x) + self.cta.width() + gap, by + (self.cta.height() - self.cta_file.height()) // 2)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_empty()

    def showEvent(self, e):
        super().showEvent(e)
        self._place_empty()

    def celebrate(self, level):
        """Confetti: 0 = sprinkle (routine step), 1 = shower (exercise done), 2 = long shower (routine done)."""
        rng = np.random.default_rng()
        n = (60, 170, 260)[level]
        cols = [GREEN, CYAN, ORANGE, VIOLET, RED, TXT]
        self._conf = dict(
            t0=time.perf_counter(), dur=(2.2, 3.6, 5.0)[level],
            x=rng.uniform(0.02, 0.98, n), y=rng.uniform(-0.35 - 0.25 * level, 0.0, n),
            vx=rng.uniform(-0.08, 0.08, n), vy=rng.uniform(0.25, 0.65, n),
            size=rng.uniform(0.012, 0.024, n), spin=rng.uniform(-9, 9, n),
            phase=rng.uniform(0, 6.28, n), col=[cols[i] for i in rng.integers(0, len(cols), n)])
        self._timer.start()

    def _confetti(self, p, r):
        c = self._conf
        if not c:
            return
        t = time.perf_counter() - c["t0"]
        if t > c["dur"]:
            self._conf = None
            self._timer.stop()
            return
        p.save()
        p.setClipRect(r.adjusted(0, 0, 0, r.height() * 0.10))
        p.setOpacity(min(1.0, (c["dur"] - t) / 0.6))
        p.setPen(Qt.PenStyle.NoPen)
        H = r.height()
        for i in range(len(c["x"])):
            x = r.x() + (c["x"][i] + c["vx"][i] * t + 0.012 * np.sin(c["phase"][i] + 5 * t)) * r.width()
            y = r.y() + (c["y"][i] + c["vy"][i] * t + 0.18 * t * t) * H
            s = c["size"][i] * H
            p.save()
            p.translate(x, y)
            p.rotate(float(np.degrees(c["phase"][i] + c["spin"][i] * t)))
            p.setBrush(c["col"][i])
            p.drawRect(QRectF(-s / 2, -s / 4, s, s / 2))
            p.restore()
        p.restore()

    def _shadow(self, p, box, radius):
        """Soft shadow built from three layers: a tight dark one and two wider, fainter ones."""
        p.setPen(Qt.PenStyle.NoPen)
        for dy, grow, alpha in ((1.5, 0.0, 70), (5.0, 2.0, 38), (12.0, 6.0, 20)):
            c = QColor(theme.INK)
            c.setAlpha(alpha)
            p.setBrush(c)
            p.drawRoundedRect(box.adjusted(-grow, dy - grow, grow, dy + grow), radius + grow, radius + grow)

    def _card(self, p, r, title, sub, color):
        """Big message at the top centre, between the timer ring and the score."""
        u = r.height() * 0.095
        w = min(r.width() - u * 6.4, u * 9.5)
        box = QRectF(r.center().x() - w / 2, r.y() + u * 0.3, w, u * 1.9)
        self._shadow(p, box, 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(color))
        p.drawRoundedRect(box, 10, 10)
        p.setPen(on_color(color))
        pad = u * 0.5                                   # more room at the sides than above and below
        f = self._font(p, u * 0.72)
        tw = QFontMetricsF(f).horizontalAdvance(title)
        if tw > w - 2 * pad:
            self._font(p, u * 0.72 * (w - 2 * pad) / tw)
        top = box.adjusted(0, u * 0.12, 0, -u * 0.72) if sub else box
        p.drawText(top, int(Qt.AlignmentFlag.AlignCenter), title)
        if sub:
            f = self._font(p, u * 0.4, bold=False)
            tw = QFontMetricsF(f).horizontalAdvance(sub)
            if tw > w - 2 * pad:
                self._font(p, u * 0.4 * (w - 2 * pad) / tw, bold=False)
            p.drawText(box.adjusted(0, u * 1.12, 0, -u * 0.12), int(Qt.AlignmentFlag.AlignCenter), sub)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(theme.BG_DEEP))
        if self._img is None:
            title, body = self._fonts()
            if self._waiting:
                p.setFont(body)
                p.setPen(MUTED)
                p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), self._waiting)
            elif self._empty:
                flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
                p.setFont(title)
                p.setPen(TXT)
                p.drawText(self._empty[0], flags, self.TITLE)
                p.setFont(body)
                p.setPen(MUTED)
                p.drawText(self._empty[1], flags, self.HELP)
            p.end()
            return
        iw, ih = self._img.width(), self._img.height()
        # the tip banner sits under the picture so it never covers the feet
        k = min(self.width() / iw, self.height() / (ih * 1.10))
        top = (self.height() - ih * k * 1.10) / 2
        r = QRectF((self.width() - iw * k) / 2, top, iw * k, ih * k)
        p.drawImage(r, self._img)
        st = self._st or {}
        if st.get("calib2"):
            self._hud_calib(p, r, st["calib2"])
        elif st.get("tracked"):
            if st.get("mode") == "pose":
                self._hud_pose(p, r, st)
            elif st.get("mode") == "posture":
                self._hud_posture(p, r, st)
            else:
                self._hud_press(p, r, st)
        elif st.get("mode") in ("pose", "posture") and st.get("prompt"):
            self._prompt_card(p, r, st)
        if st.get("cam2") and st["cam2"].get("img") is not None:      # only while it sends pictures
            self._inset(p, r, st["cam2"])
        self._confetti(p, r)
        p.end()

    def _inset(self, p, r, side):
        """What the webcam on the side sees, small in the bottom right corner of the picture."""
        h = r.height() * 0.42
        img = side["img"]
        w = h * img.width() / img.height()
        m = r.height() * 0.02
        box = QRectF(r.right() - w - m, r.bottom() - h - m, w, h)
        self._shadow(p, box, 8)
        p.save()
        path = QPainterPath()
        path.addRoundedRect(box, 8, 8)
        p.setClipPath(path)
        p.drawImage(box, img)
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(LINE, 2))
        p.drawRoundedRect(box, 8, 8)
        self._font(p, max(12.0, h * 0.045), bold=False)
        label = T("Di lato") if side.get("tracked") else T("Di lato: non ti vede")
        f = QFontMetricsF(p.font())
        tag = QRectF(box.x() + 8, box.y() + 8, f.horizontalAdvance(label) + 16, f.height() + 8)
        bg = QColor(theme.INK)
        bg.setAlpha(200)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(tag, 4, 4)
        p.setPen(TXT if side.get("tracked") else ORANGE)
        p.drawText(tag, int(Qt.AlignmentFlag.AlignCenter), label)

    def _hud_calib(self, p, r, c):
        """Calibration of the two webcams: which move to do, how far it got, then the result."""
        u = r.height() * 0.095
        if c["phase"] == "fatta":
            res = c["result"]
            cal = res.get("cal")
            if cal and cal.get("buona"):
                self._card(p, r, T("Calibrazione fatta"), duecam.describe(cal), GREEN)
                self._banner(p, r, T("Salvata: da ora le due webcam lavorano insieme"), GREEN)
            elif cal:
                self._card(p, r, T("Calibrazione da rifare"), duecam.describe(cal), ORANGE)
                self._banner(p, r, T("Riprova restando sempre visibile a tutte e due, con movimenti lenti"), ORANGE)
            else:
                self._card(p, r, T("Calibrazione non riuscita"), "", ORANGE)
                self._banner(p, r, res.get("error", ""), ORANGE)
            return
        if c["phase"] == "calcolo":
            sub = T("Puoi restare fermo")
        else:
            sub = T('Mossa {0} di {1}').format(c['step'], c['steps'])
        self._card(p, r, T("Calibrazione delle due webcam"), sub, VIOLET)
        w = min(r.width() - u * 6.4, u * 9.5)
        bar = QRectF(r.center().x() - w / 2, r.y() + u * 2.45, w, u * 0.14)
        p.setPen(Qt.PenStyle.NoPen)
        bg = QColor(theme.INK)
        bg.setAlpha(200)
        p.setBrush(bg)
        p.drawRoundedRect(bar, bar.height() / 2, bar.height() / 2)
        p.setBrush(VIOLET)
        p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * min(c["frac"], 1.0), bar.height()),
                          bar.height() / 2, bar.height() / 2)
        tip = c.get("tip", "")
        lost = c.get("lost", False)
        self._banner(p, r, tip, ORANGE if lost else VIOLET)

    # ------------------------------------------------------------------
    def _font(self, p, px, bold=True):
        f = QFont(FONT)
        f.setPixelSize(max(8, int(px)))
        f.setBold(bold)
        p.setFont(f)
        return f

    def _banner(self, p, r, text, color):
        if not text:
            return
        text = T(text)
        bh = r.height() * 0.10
        box = QRectF(r.x(), r.bottom(), r.width(), bh)
        p.fillRect(box, QColor(color))
        px = bh * 0.46
        pad = bh * 0.6
        f = self._font(p, px)
        tw = QFontMetricsF(f).horizontalAdvance(text)
        if tw > box.width() - 2 * pad:
            self._font(p, px * (box.width() - 2 * pad) / tw)
        p.setPen(on_color(color))
        p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), text)

    def _pill(self, p, box, big, small, color=TXT):
        self._shadow(p, box, 8)
        bg = QColor(theme.INK)
        bg.setAlpha(215)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(box, 8, 8)
        self._font(p, box.height() * 0.62)
        p.setPen(color)
        p.drawText(box.adjusted(0, 0, 0, -box.height() * 0.22), int(Qt.AlignmentFlag.AlignCenter), big)
        self._font(p, box.height() * 0.17, bold=False)
        p.setPen(MUTED)
        p.drawText(box.adjusted(0, box.height() * 0.68, 0, 0), int(Qt.AlignmentFlag.AlignCenter), T(small))

    def _hud_pose(self, p, r, st):
        u = r.height() * 0.095
        c = QPointF(r.x() + u * 1.35, r.y() + u * 1.35)
        bg = QColor(theme.INK)
        bg.setAlpha(215)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawEllipse(c, u * 1.15, u * 1.15)
        ring = QRectF(c.x() - u, c.y() - u, 2 * u, 2 * u)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(LINE, u * 0.16))
        p.drawEllipse(ring)
        frac = min(st["hold"] / st["target"], 1.0)
        col = GREEN if st["completed"] else CYAN
        reps = is_reps(st["ex"])
        if (st["in_pose"] or reps) and frac > 0:
            pen = QPen(col, u * 0.16)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(ring, 90 * 16, int(-frac * 360 * 16))
        self._font(p, u * 0.8)
        p.setPen(TXT if (st["in_pose"] or reps) else MUTED)
        p.drawText(ring.adjusted(0, -u * 0.3, 0, -u * 0.3), int(Qt.AlignmentFlag.AlignCenter),
                   f"{st['hold']:.0f}" if (st["in_pose"] or reps) else "–")
        fast = st.get("speed", 1.0) >= 1.05 and st["in_pose"] and not reps
        if fast:                                    # the timer is running faster than the clock
            self._font(p, u * 0.3)
            p.setPen(CYAN)
            p.drawText(ring.adjusted(0, u * 1.02, 0, 0),
                       int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop), f"×{st['speed']:.1f}")
        self._font(p, u * 0.26, bold=False)
        p.setPen(MUTED)
        p.drawText(ring.adjusted(0, u * (1.48 if fast else 1.38), 0, 0),
                   int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                   T('di {0}').format(st['target']) if reps else T('di {0} s').format(st['target']))
        box = QRectF(r.right() - u * 2.6, r.y() + u * 0.3, u * 2.3, u * 1.9)
        if st.get("unscored"):
            self._pill(p, box, "–", T("precisione"), MUTED)
        else:
            self._pill(p, box, f"{st['score']:.0f}", T("precisione"), GREEN if st["score"] >= 80 else ORANGE)
        good = st["completed"] or (st["in_pose"] and st["score"] >= 90)
        pr = st.get("prompt")
        fresh = pr["kind"] if (pr and (pr["age"] < 5 or pr["kind"] == "routine_done")) else ""
        col = {"switch": CYAN, "next": VIOLET, "calib": VIOLET, "routine_done": GREEN}.get(
            fresh, GREEN if good else ORANGE)
        self._banner(p, r, st.get("tip", ""), col)
        self._prompt_card(p, r, st)
        rt = st.get("routine")
        if rt:
            self._font(p, u * 0.3, bold=False)
            p.setPen(TXT)
            p.drawText(QRectF(c.x() - u * 1.5, c.y() + u * 1.25, u * 3, u * 0.5),
                       int(Qt.AlignmentFlag.AlignCenter), T('Passo {0} di {1}').format(min(rt['i'] + 1, rt['n']), rt['n']))

    def _prompt_card(self, p, r, st):
        pr = st.get("prompt")
        if not pr:
            return
        if pr["kind"] == "switch":
            self._card(p, r, T("Cambia lato"), pr["text"], CYAN)
        elif pr["kind"] == "next":
            self._card(p, r, pr.get("title") or T("Prossimo: ") + pr["name"], pr["text"], VIOLET)
        elif pr["kind"] == "calib":
            self._card(p, r, T("Guarda dritto verso la camera"), pr["text"], VIOLET)
        elif pr["kind"] == "routine_done":
            self._card(p, r, pr.get("title") or T("Routine completata"), pr["text"], GREEN)
        else:
            self._card(p, r, pr.get("title", "Esercizio completato"),
                       T("su entrambi i lati") if st["ex"]["asym"] else "", GREEN)

    def _hud_posture(self, p, r, st):
        """Posture check: a ring with the progress of the test in progress, the tip under the picture."""
        u = r.height() * 0.095
        c = QPointF(r.x() + u * 1.35, r.y() + u * 1.35)
        bg = QColor(theme.INK)
        bg.setAlpha(215)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawEllipse(c, u * 1.15, u * 1.15)
        ring = QRectF(c.x() - u, c.y() - u, 2 * u, 2 * u)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(LINE, u * 0.16))
        p.drawEllipse(ring)
        col = GREEN if st["finished"] else CYAN
        if st["frac"] > 0:
            pen = QPen(col, u * 0.16)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(ring, 90 * 16, int(-min(st["frac"], 1.0) * 360 * 16))
        self._font(p, u * 0.8)
        p.setPen(TXT)
        p.drawText(ring.adjusted(0, -u * 0.3, 0, -u * 0.3), int(Qt.AlignmentFlag.AlignCenter), st["big"])
        self._font(p, u * 0.26, bold=False)
        p.setPen(MUTED)
        p.drawText(ring.adjusted(0, u * 1.38, 0, 0), int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                   st["small"])
        self._font(p, u * 0.3, bold=False)
        p.setPen(TXT)
        p.drawText(QRectF(c.x() - u * 1.5, c.y() + u * 1.25, u * 3, u * 0.5), int(Qt.AlignmentFlag.AlignCenter),
                   T('Prova {0} di {1}').format(st['i'] + 1, st['n']) if not st["finished"] else T("Finita"))
        pr = st.get("prompt")
        tip = st.get("tip", "")
        good = st["finished"] or postura.good_tip(tip)
        col = VIOLET if (pr and pr["kind"] == "next") else GREEN if good else ORANGE
        self._banner(p, r, tip, col)
        self._prompt_card(p, r, st)

    def _hud_press(self, p, r, st):
        u = r.height() * 0.095
        reps, cur = st.get("reps") or [], st.get("cur")
        self._pill(p, QRectF(r.x() + u * 0.3, r.y() + u * 0.3, u * 2.3, u * 1.9), str(len(reps)), "ripetizioni")
        if cur and cur.get("score") is not None:
            self._pill(p, QRectF(r.right() - u * 2.6, r.y() + u * 0.3, u * 2.3, u * 1.9),
                       str(cur["score"]), T('punti, rep {0}').format(cur['n']),
                       GREEN if cur["score"] >= 90 else ORANGE)
            if cur.get("final"):
                self._banner(p, r, cur.get("tip", ""), GREEN if cur["score"] >= 90 else ORANGE)


# ----------------------------------------------------------------------
class Panel(QWidget):
    BASE_W, BASE_H = 430, 1010

    def __init__(self):
        super().__init__()
        self.st = None
        self.ex_key = "push_press"
        self.rep_chart = True       # the movement chart in the repetitions card
        self.setMinimumWidth(300)

    def set_exercise(self, key):
        self.ex_key = key
        self.st = None
        self.update()

    def set_state(self, st):
        self.st = st
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        w = int(self.BASE_W * self.height() / self.BASE_H)
        if abs(w - self.width()) > 1:
            self.setFixedWidth(max(300, w))

    # helpers -----------------------------------------------------------
    def _font(self, p, size, bold=False):
        f = QFont(FONT)
        f.setPixelSize(size)
        f.setBold(bold)
        p.setFont(f)

    def _text(self, p, x, y, w, h, text, size, color=TXT, bold=False,
              align=Qt.AlignmentFlag.AlignLeft):
        self._font(p, size, bold)
        p.setPen(color)
        p.drawText(QRectF(x, y, w, h), int(align | Qt.AlignmentFlag.AlignVCenter), T(text))

    def _value(self, p, x, base, big, size, unit="", usize=15, color=TXT, right=False):
        """A number and its unit sitting on the same baseline.
        x is the left edge, or the right edge of the whole thing when right=True."""
        fb, fu = QFont(FONT), QFont(FONT)
        fb.setPixelSize(size)
        fb.setBold(True)
        fu.setPixelSize(usize)
        wb = QFontMetricsF(fb).horizontalAdvance(big)
        gap = size * 0.14 if unit else 0.0
        if right:
            x -= wb + gap + (QFontMetricsF(fu).horizontalAdvance(unit) if unit else 0.0)
        p.setFont(fb)
        p.setPen(color)
        p.drawText(QPointF(x, base), big)
        if unit:
            p.setFont(fu)
            p.setPen(MUTED)
            p.drawText(QPointF(x + wb + gap, base), unit)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), BG)
        k = self.height() / self.BASE_H
        p.scale(k, k)
        W, M = self.width() / k, 18
        IW = W - 2 * M
        R = Qt.AlignmentFlag.AlignRight
        if self.ex_key == postura.KEY:
            st = self.st if (self.st and self.st.get("mode") == "posture") else None
            self._paint_posture(p, W, M, IW, st)
            p.end()
            return
        if self.ex_key != "push_press":
            st = self.st if (self.st and self.st.get("mode") == "pose") else None
            if self.ex_key.startswith("routine:"):
                rt = ROUTINE_BY_KEY[self.ex_key]
                if not (st and st.get("routine") and st["routine"]["key"] == self.ex_key):
                    st = dict(idle_state(routine_steps(rt)[0]), routine=routine_info(rt))
            else:
                ex = BY_KEY[self.ex_key]
                if not (st and st["ex"] is ex and not st.get("routine")):
                    st = idle_state(ex)
            self._paint_pose(p, W, M, IW, st, st["ex"])
            p.end()
            return
        st = self.st if (self.st and self.st.get("mode") == "pushpress") else {}
        reps = st.get("reps") or []
        cur = st.get("cur")
        live = st.get("live")
        phase = st.get("phase", "attesa")

        # header
        self._text(p, M, 10, 260, 44, "Push press", 32, bold=True)
        score = cur.get("score") if cur else None
        self._value(p, W - M, 50, "–" if score is None else str(score), 50, "/100", 15, right=True)
        sub = T("Vista laterale")
        if cur:
            sub += T(', rep {0}').format(cur['n'])
        elif not st.get("tracked", False):
            sub += T(", in attesa dell'atleta")
        self._text(p, M, 54, IW, 22, sub, 15, MUTED)

        # phase chips
        y, cw = 86, (IW - 9) / 4
        for i, name in enumerate(PHASES):
            r = QRectF(M + i * (cw + 3), y, cw, 30)
            on = phase == name
            p.fillRect(r, CYAN if on else CARD)
            self._text(p, r.x(), r.y(), r.width(), r.height(), name, 15,
                       on_color(CYAN) if on else TXT, bold=on, align=Qt.AlignmentFlag.AlignHCenter)

        # last three reps
        y = 124
        shown = list(reps[-3:])
        if cur and not cur.get("final") and cur not in shown:
            shown = (shown + [cur])[-3:]
        bw = (IW - 24) / 3
        for i in range(3):
            r = QRectF(M + i * (bw + 12), y, bw, 52)
            if i < len(shown):
                rep = shown[i]
                active = rep is cur
                p.setPen(QPen(CYAN if active else FAINT, 2 if active else 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r)
                self._text(p, r.x() + 8, r.y() + 4, 60, 18, T('rep {0}').format(rep['n']), 13, MUTED)
                sc = rep.get("score")
                self._text(p, r.x(), r.y() + 2, r.width() - 8, 40, "–" if sc is None else str(sc),
                           32, bold=True, align=R)
                checks = rep.get("checks") or []
                if checks:
                    sw = (r.width() - 16) / len(checks)
                    for j, c in enumerate(checks):
                        p.fillRect(QRectF(r.x() + 8 + j * sw, r.y() + 44, sw - 1, 4),
                                   score_color(c["score"]))
            else:
                p.setPen(QPen(CARD, 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(r)
                if i == 0 and not shown:
                    self._text(p, r.x() + 8, r.y(), IW, r.height(), T("Le ripetizioni appaiono qui"), 13, MUTED)

        # bar height chart
        y = 188
        self._text(p, M, y, IW, 22, T("Altezza barra dalla spalla, cm"), 16, bold=True)
        self._text(p, M, y, IW, 22, T("ultimi 15 s"), 13, MUTED, align=R)
        self._chart(p, QRectF(M + 34, y + 28, IW - 34, 86), QRectF(M + 34, y + 120, IW - 34, 30), st)
        self._text(p, M, y + 126, 32, 16, "m/s", 12, MUTED)

        # big speed
        y = 346
        v = live["v"] if live else 0.0
        self._value(p, M, y + 62, f"{abs(v):.2f}", 72, "m/s", 17)
        if live and abs(v) > 0.08:
            txt, col = (T("barra sale"), GREEN) if v > 0 else (T("barra scende"), CYAN)
        else:
            txt, col = T("barra ferma"), MUTED
        self._text(p, M + 232, y + 12, 170, 20, T("Velocità della barra"), 14, MUTED)
        self._text(p, M + 232, y + 34, 170, 22, txt, 17, col, bold=True)

        # rep numbers
        y = 428
        self._section(p, M, y, IW, T('Numeri rep {0}').format(cur['n']) if cur else T("Numeri rep"))
        c = cur or {}
        f = lambda key, fmt: "…" if c.get(key) is None else fmt.format(c[key])
        cells = [(T("Profondità dip, ginocchio"), f("dip_knee", "{:.0f}°")),
                 (T("Tempo di spinta"), f("press_time", "{:.1f} s")),
                 (T("Velocità max"), f("peak", "{:.2f} m/s") if cur else "…"),
                 (T("Velocità media in salita"), f("avg", "{:.2f} m/s")),
                 (T("Tenuta in alto"), f("hold", "{:.1f} s")),
                 (T("Tempo di discesa"), f("lower_time", "{:.1f} s")),
                 (T("Velocità max vs rep 1"),
                  "…" if c.get("peak_vs1") is None else f"{round(c['peak_vs1']) + 0:+d}%")]
        for i, (lab, val) in enumerate(cells):
            cx, cy = M + (i % 2) * (IW / 2), y + 30 + (i // 2) * 50
            self._text(p, cx, cy, IW / 2, 16, lab, 13, MUTED)
            self._text(p, cx, cy + 16, IW / 2, 30, val, 26, bold=True)

        # live values
        y = 668
        self._section(p, M, y, IW, T("Valori in tempo reale"))
        rows = [("1", VIOLET, T("Gomito"), "elbow", "{:.0f}°"),
                ("2", ORANGE, T("Busto (+ avanti)"), "torso", "{:+.0f}°"),
                ("3", GREEN, T("Ginocchio"), "knee", "{:.0f}°"),
                ("", VIOLET, T("Avambraccio da verticale"), "forearm", "{:.0f}°"),
                ("", GREEN, T("Barra davanti a centro piede"), "bar_mid", T("{:+.0f} cm")),
                ("", VIOLET, T("Barra vs spalla"), "bar_sh", T("{:+.0f} cm"))]
        for i, (num, col, lab, key, fmt) in enumerate(rows):
            ry = y + 28 + i * 22
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            if num:
                p.drawEllipse(QPointF(M + 9, ry + 11), 9, 9)
                self._text(p, M, ry, 18, 22, num, 12, on_color(col), bold=True,
                           align=Qt.AlignmentFlag.AlignHCenter)
            else:
                p.drawEllipse(QPointF(M + 9, ry + 11), 4, 4)
            self._text(p, M + 28, ry, IW - 120, 22, lab, 15)
            self._text(p, M, ry, IW, 22, fmt.format(live[key]) if live else "–", 19, col,
                       bold=True, align=R)

        # checks
        y = 840
        self._section(p, M, y, IW, T('Controlli rep {0}').format(cur['n']) if cur else T("Controlli rep"), T("valutati"))
        checks = c.get("checks") or []
        for i, ch in enumerate(checks[:4]):
            self._check(p, M, y + 28 + i * 21, IW / 2 - 6, ch)
        for i, ch in enumerate(checks[4:8]):
            self._check(p, M + IW / 2 + 6, y + 28 + i * 21, IW / 2 - 6, ch)

        # tip
        tip = c.get("tip")
        r = QRectF(M, self.BASE_H - 48, IW, 36)
        if tip:
            good = (c.get("score") or 0) >= 90 and c.get("final")
            col = GREEN if good else ORANGE
            p.fillRect(r, col)
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(), tip, 15, on_color(col))
        else:
            p.fillRect(r, SURFACE)
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(),
                       T("Il consiglio arriva dopo la prima ripetizione"), 14, MUTED)
        p.end()

    def _paint_pose(self, p, W, M, IW, st, ex):
        R = Qt.AlignmentFlag.AlignRight
        live = bool(st.get("tracked"))
        reps = is_reps(ex)
        asym = ex["asym"]
        side = st["side"]
        sx = {"L": T("sx"), "R": T("dx")}

        # header
        main, _, sub = ex["name"].partition(" (")
        self._text(p, M, 10, IW - 130, 44, main, 32 if len(main) <= 14 else 24 if len(main) <= 20 else 20,
                   bold=True)
        self._value(p, W - M, 50, f"{st['score']:.0f}" if live and not st.get("unscored") else "–", 50,
                    "/100", 15, right=True)
        line = (sub.rstrip(")") + T(": mettiti ") if sub else T("Mettiti ")) + T(ex["view"])
        self._text(p, M, 54, IW, 22, line, 15, MUTED)

        # status chips
        y, names = 86, (T("preparati"), T("in movimento"), T("completato")) if reps else \
            (T("sistemati"), T("in posizione"), T("completato"))
        pr = st.get("prompt")
        done_now = st["completed"] or (pr and pr["kind"] in ("complete", "routine_done"))
        active = -1 if not live else 2 if done_now else 1 if st["in_pose"] else 0
        cw = (IW - 6) / 3
        for i, name in enumerate(names):
            r = QRectF(M + i * (cw + 3), y, cw, 30)
            on = i == active
            col = GREEN if i == 2 else CYAN
            p.fillRect(r, col if on else CARD)
            self._text(p, r.x(), r.y(), r.width(), r.height(), name, 15,
                       on_color(col) if on else TXT, bold=on, align=Qt.AlignmentFlag.AlignHCenter)

        # hold timer
        y = 134
        label = (T('per {0}').format(T(asym)) if reps else T("per lato")) if asym else ""
        if asym and live:
            label = T('cambia lato, {0}: {1}').format(T(asym), sx[side]) if pr and pr["kind"] == "switch" else \
                T('{0}: {1}').format(T(asym), sx[side])
        self._section(p, M, y, IW, T("Ripetizioni") if reps else T("Tenuta"), label)
        self._value(p, M, y + 96, f"{st['hold']:.0f}" if reps else f"{st['hold']:.1f}", 76, "" if reps else "s", 20)
        self._text(p, M, y + 40, IW, 20, T("obiettivo"), 14, MUTED, align=R)
        self._value(p, M + IW, y + 96, str(st["target"]), 30, "" if reps else "s", 20, right=True)
        if reps:
            fb, fl, ft = QFont(FONT), QFont(FONT), QFont(FONT)
            fb.setPixelSize(76)
            fb.setBold(True)
            fl.setPixelSize(14)
            ft.setPixelSize(30)
            ft.setBold(True)
            x0 = M + QFontMetricsF(fb).horizontalAdvance(f"{st['hold']:.0f}") + 18
            x1 = M + IW - max(QFontMetricsF(fl).horizontalAdvance(T("obiettivo")),
                              QFontMetricsF(ft).horizontalAdvance(str(st["target"]))) - 18
            if self.rep_chart and x1 - x0 > 90:
                self._rep_chart(p, QRectF(x0, y + 32, x1 - x0, 70), st)
        if not reps and st["in_pose"] and st.get("speed", 1.0) >= 1.05:
            sx0 = M + IW - 150
            self._text(p, sx0, y + 40, 80, 20, T("velocità"), 14, MUTED, align=R)
            self._value(p, sx0 + 80, y + 96, f"×{st['speed']:.1f}", 30, color=CYAN, right=True)
        bar = QRectF(M, y + 112, IW, 12)
        p.fillRect(bar, CARD)
        frac = min(st["hold"] / st["target"], 1.0)
        p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * frac, bar.height()),
                   GREEN if st["completed"] else CYAN)

        # records
        y = 272
        if reps:
            cells = [(T("Serie completate"), str(st["rounds"]), "", ""),
                     (T("Ripetizioni totali"), str(st.get("rep_total", 0)), "", "")]
        elif asym:
            cells = [(T("Migliore lato sx"), f"{st['best']['L']:.0f}", "s", T('completate {0}').format(st['done']['L'])),
                     (T("Migliore lato dx"), f"{st['best']['R']:.0f}", "s", T('completate {0}').format(st['done']['R']))]
        else:
            cells = [(T("Tenuta migliore"), f"{st['best']['-']:.0f}", "s", ""),
                     (T("Tenute completate"), str(st["done"]["-"]), "", "")]
        for i, (lab, val, unit, small) in enumerate(cells):
            cx = M + i * (IW / 2)
            self._text(p, cx, y, IW / 2, 16, lab, 13, MUTED)
            self._value(p, cx, y + 42, val, 28, unit, 15)
            if small:
                self._text(p, cx, y + 48, IW / 2, 16, small, 13, MUTED)

        # precision chart, or the list of steps when running a routine
        if st.get("routine"):
            self._steps(p, M, 348, IW, st["routine"])
        else:
            self._precision(p, M, IW, st)

        # checks
        y = 472
        self._section(p, M, y, IW, T("Controlli"), T("ora"))
        self._text(p, M, y, IW - 66, 22, T("obiettivo"), 13, MUTED, align=R)
        for i, ch in enumerate(st["checks"][:7]):
            ry = y + 30 + i * 30
            col = score_color(ch["score"])
            p.fillRect(QRectF(M, ry + 8, 11, 11), col)
            self._text(p, M + 20, ry, IW - 170, 26, ch["label"], 15)
            self._text(p, M, ry, IW - 66, 26, ch["target"], 13, MUTED, align=R)
            self._text(p, M, ry, IW, 26, ch["value"], 18, col if ch["score"] is not None else MUTED,
                       bold=True, align=R)

        # how to
        y = 472 + 30 + min(len(st["checks"]), 7) * 30 + 14
        self._section(p, M, y, IW, T("Fin dove arrivare") if reps else T("Posizione da tenere"))
        fw = 186
        self._figure(p, QRectF(M, y + 34, fw, self.BASE_H - 62 - (y + 34)), ex["key"])
        self._font(p, 15)
        p.setPen(SOFT)
        p.drawText(QRectF(M + fw + 14, y + 32, IW - fw - 14, self.BASE_H - 60 - (y + 32)),
                   int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
                   ex["how"])

        # tip
        tip = st.get("tip") if live else ""
        r = QRectF(M, self.BASE_H - 48, IW, 36)
        if tip:
            good = st["completed"] or (st["in_pose"] and st["score"] >= 90)
            fresh = pr["kind"] if (pr and (pr["age"] < 5 or pr["kind"] == "routine_done")) else ""
            col = {"switch": CYAN, "next": VIOLET, "calib": VIOLET, "routine_done": GREEN}.get(
                fresh, GREEN if good else ORANGE)
            p.fillRect(r, col)
            f = QFont(FONT)
            f.setPixelSize(15)
            size = 15 if QFontMetricsF(f).horizontalAdvance(tip) < r.width() - 28 else 12
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(), tip, size, on_color(col))
        else:
            p.fillRect(r, SURFACE)
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(),
                       T("Fai la prima ripetizione: il conteggio parte da solo") if reps else
                       T("Entra nella posizione: il timer parte da solo"), 14, MUTED)

    def _rep_chart(self, p, r, st):
        """How the last 15 seconds went: the way from the start to the far end of the movement,
        the line past which a repetition counts, and the number of each repetition that counted."""
        p.fillRect(r, SURFACE)
        lo, hi = -0.12, 1.5             # room above the peaks for the numbers
        Y = lambda q: r.bottom() - (float(np.clip(q, lo, hi)) - lo) / (hi - lo) * r.height()
        need = float(st.get("count", 0.8))
        yc = Y(need)
        p.setPen(QPen(GREEN, 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.x(), yc), QPointF(r.right(), yc))
        p.setPen(QPen(FAINT, 1))
        p.drawLine(QPointF(r.x(), Y(0)), QPointF(r.right(), Y(0)))
        tr = st.get("trace")
        if tr is None or len(tr) < 2:
            self._text(p, r.x() + 8, r.y(), r.width() - 16, r.height(), T("Il grafico parte con il movimento"),
                       12, MUTED, align=Qt.AlignmentFlag.AlignHCenter)
            return
        t1 = float(st.get("t", tr[-1, 0]))
        t0 = t1 - 15.0
        X = lambda t: r.x() + (t - t0) / 15.0 * r.width()
        fill = QColor(CYAN)
        fill.setAlpha(90)
        p.save()
        p.setClipRect(r)
        start = 0
        for i in range(1, len(tr) + 1):           # a pause in the tracking breaks the line
            if i < len(tr) and tr[i, 0] - tr[i - 1, 0] < 0.5:
                continue
            seg = tr[start:i]
            start = i
            if len(seg) < 2:
                continue
            line = QPainterPath(QPointF(X(seg[0, 0]), Y(seg[0, 1])))
            for t, q, _ in seg[1:]:
                line.lineTo(X(t), Y(q))
            area = QPainterPath(line)
            area.lineTo(X(seg[-1, 0]), Y(lo))
            area.lineTo(X(seg[0, 0]), Y(lo))
            area.closeSubpath()
            p.fillPath(area, fill)
            p.setPen(QPen(CYAN, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(line)
        p.restore()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(TXT)
        p.drawEllipse(QPointF(X(tr[-1, 0]), Y(tr[-1, 1])), 3, 3)
        before = t0
        for tm, n in st.get("marks") or []:          # each number over the top of its repetition
            part = tr[(tr[:, 0] > max(before, tm - 4.0)) & (tr[:, 0] <= tm)]
            before = tm
            if tm <= t0 or not len(part):
                continue
            top = part[int(np.argmax(part[:, 1]))]
            x = X(top[0])
            if r.x() + 6 < x < r.right() - 6:
                self._text(p, x - 10, max(r.y() + 1, Y(top[1]) - 16), 20, 14, str(n), 12, TXT,
                           bold=True, align=Qt.AlignmentFlag.AlignHCenter)

    def _wrap(self, p, x, y, w, text, size, color, bold=False, max_h=400):
        """Text wrapped inside width w, starting at y. Returns the height it took."""
        text = T(text)
        f = QFont(FONT)
        f.setPixelSize(size)
        f.setBold(bold)
        flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap)
        h = min(QFontMetricsF(f).boundingRect(QRectF(0, 0, w, 2000), flags, text).height(), max_h)
        p.setFont(f)
        p.setPen(color)
        p.drawText(QRectF(x, y, w, h), flags, text)
        return h

    def _paint_posture(self, p, W, M, IW, st):
        R = Qt.AlignmentFlag.AlignRight
        steps = st["steps"] if st else [dict(name=s["name"], view=s["view"], status="", current=False)
                                        for s in postura.STEPS]
        finished = bool(st and st["finished"])
        live = bool(st and st.get("tracked"))

        # header
        self._text(p, M, 10, IW - 120, 44, T("Postura"), 32, bold=True)
        if st and not finished:
            self._value(p, W - M, 50, str(st["i"] + 1), 50, T('di {0}').format(st['n']), 15, right=True)
        self._text(p, M, 54, IW, 22, T('Valutazione in {0} prove, circa 3 minuti').format(len(steps)), 15, MUTED)

        # the five tests
        y = 92
        self._section(p, M, y, IW, T("Prove"))
        for k, s in enumerate(steps):
            ry = y + 32 + k * 24
            nd = s["status"] == "non rilevato"
            done = bool(s["status"]) and not nd
            box = QRectF(M + 0.5, ry + 5.5, 10, 10)
            if done or s["current"]:
                p.fillRect(box, GREEN if done else CYAN)
            else:
                p.setPen(QPen(FAINT, 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(box)
            self._text(p, M + 20, ry, IW - 130, 22, s["name"], 15, TXT if (s["current"] or done) else MUTED,
                       bold=s["current"])
            self._text(p, M, ry, IW, 22, s["status"] or s["view"], 13, ORANGE if nd else MUTED, align=R)

        y = 92 + 32 + len(steps) * 24 + 18
        if finished:
            self._posture_report(p, M, y, IW, st)
            return

        # the test in progress, or what the check is about before starting
        step = st["step"] if st else postura.STEPS[0]
        self._section(p, M, y, IW, T("Prova in corso") if st else T("Come funziona"),
                      step["view"] if st else "")
        y += 34
        if st:
            self._text(p, M, y, IW, 26, step["name"], 20, bold=True)
            y += 32
            self._value(p, M, y + 50, st["big"], 56, st["small"], 16)
            bar = QRectF(M, y + 64, IW, 10)
            p.fillRect(bar, CARD)
            p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * min(st["frac"], 1.0), bar.height()), CYAN)
            y += 90
        y += self._wrap(p, M, y, IW, step["how"] if st else
                        T("Cinque prove una dopo l'altra, senza toccare il computer: in piedi fermo di fronte, "
                        "cinque squat, su una gamba sola da tutte e due le parti, in piedi fermo di lato. "
                        "L'app passa da sola alla prova dopo. Alla fine trovi qui i risultati."), 15, SOFT) + 18
        if st and st["live"]:
            self._section(p, M, y, IW, T("Valori ora"), T("ultimo secondo e mezzo"))
            for k, (lab, val) in enumerate(st["live"]):
                ry = y + 30 + k * 26
                self._text(p, M, ry, IW - 90, 24, lab, 15)
                self._text(p, M, ry, IW, 24, val, 18, TXT, bold=True, align=R)
            y += 30 + len(st["live"]) * 26 + 14
        self._wrap(p, M, max(y, self.BASE_H - 150), IW, postura.LIMITS, 13, MUTED, max_h=90)

        # tip
        r = QRectF(M, self.BASE_H - 48, IW, 36)
        tip = st.get("tip") if live else ""
        if tip:
            col = VIOLET if (st.get("prompt") and st["prompt"]["kind"] == "next") else \
                GREEN if postura.good_tip(tip) else ORANGE
            p.fillRect(r, col)
            f = QFont(FONT)
            f.setPixelSize(15)
            size = 15 if QFontMetricsF(f).horizontalAdvance(tip) < r.width() - 28 else 12
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(), tip, size, on_color(col))
        else:
            p.fillRect(r, SURFACE)
            self._text(p, r.x() + 14, r.y(), r.width() - 28, r.height(),
                       T("Avvia la webcam, poi mettiti di fronte a 3-4 metri"), 14, MUTED)

    def _posture_report(self, p, M, y, IW, st):
        """The results: one row per measure, the colour saying how far from the usual line it is."""
        R = Qt.AlignmentFlag.AlignRight
        rep = st["report"]
        cols = dict(ok=GREEN, lieve=ORANGE, marcato=RED, nd=FAINT)
        before = any("before_level" in r for r in rep["rows"])
        self._section(p, M, y, IW, T("Risultati"), T("la volta prima") if before else "")
        y += 32
        rows = rep["rows"]
        space = self.BASE_H - 60 - y - 120
        step = min(40, space / max(len(rows), 1))
        small = step < 36
        for r in rows:
            p.fillRect(QRectF(M + 0.5, y + 5, 10, 10), cols[r["level"]])
            self._text(p, M + 20, y, IW - 110, 20, r["area"], 13 if small else 14, TXT, bold=True)
            if "before_level" in r:                     # the colour it had last time, and the number when it reads as one
                p.fillRect(QRectF(M + IW - 8, y + 6, 8, 8), cols[r["before_level"]])
                v = r["before"]
                if isinstance(v, (int, float)) and r["unit"] in ("°", "s"):
                    txt = f"{abs(v):.0f} s" if r["unit"] == "s" else f"{abs(v):.0f}°"
                    self._text(p, M, y, IW - 16, 20, txt, 12, MUTED, align=R)
            self._text(p, M + 20, y + (16 if small else 18), IW - 20, 18, r["text"], 12 if small else 13,
                       MUTED if r["level"] == "nd" else SOFT)
            y += step
        y += 6
        if rep["advice"]:
            y += self._wrap(p, M, y, IW, T("Da allenare nell'app: ") + ", ".join(rep["advice"]), 14, TXT, bold=True) + 8
        y += self._wrap(p, M, y, IW, T('I centimetri sono stimati sulla tua altezza, {0:.0f} cm: cambiala in basso se '
                                       'non è giusta.').format(rep['height_cm']), 12, MUTED) + 6
        self._wrap(p, M, y, IW, postura.LIMITS, 12, MUTED, max_h=self.BASE_H - 12 - y)

    def _bust(self, p, box, aim):
        """Head and shoulders of a person: dashed = starting position, drawn = where the head should go."""
        w = min(box.width(), box.height() * 0.8)
        base = QPointF(box.center().x(), box.center().y() + w * 0.36)      # base of the neck
        neck_len, rx, ry = w * 0.47, w * 0.19, w * 0.245
        yaw, pitch, roll = (aim.get(k, 0.0) for k in ("yaw", "pitch", "roll"))
        dx, dy = rx * 0.62 * math.sin(math.radians(yaw)), ry * 0.55 * math.sin(math.radians(pitch))
        squeeze = math.cos(math.radians(yaw))
        skin, hair, ink = (QColor(ghost.PALETTE[k]) for k in ("skin", "hair", "ink"))
        line = QPen(QColor(ghost.OUTLINE), 1.6)
        line.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.save()
        p.setClipRect(box)

        # where the head starts from
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(FAINT, 1.5, Qt.PenStyle.DashLine))
        p.drawEllipse(QPointF(base.x(), base.y() - neck_len), rx, ry)

        def in_head_frame():
            p.translate(base)
            p.rotate(roll)

        # neck
        p.save()
        in_head_frame()
        p.setPen(line)
        p.setBrush(skin.darker(108))
        p.drawRoundedRect(QRectF(-w * 0.085, -neck_len + ry * 0.55, w * 0.17, neck_len - ry * 0.55 + w * 0.08), 6, 6)
        p.restore()

        # shoulders and shirt
        sw, top = w * 0.47, base.y() + w * 0.02
        shirt = QPainterPath(QPointF(base.x() - sw, box.bottom() + 4))
        shirt.lineTo(base.x() - sw, top + w * 0.16)
        shirt.quadTo(base.x() - sw, top + w * 0.04, base.x() - sw * 0.55, top + w * 0.01)
        shirt.lineTo(base.x() - w * 0.11, top - w * 0.05)
        shirt.quadTo(base.x(), top + w * 0.09, base.x() + w * 0.11, top - w * 0.05)
        shirt.lineTo(base.x() + sw * 0.55, top + w * 0.01)
        shirt.quadTo(base.x() + sw, top + w * 0.04, base.x() + sw, top + w * 0.16)
        shirt.lineTo(base.x() + sw, box.bottom() + 4)
        shirt.closeSubpath()
        p.setPen(line)
        p.setBrush(QColor(ghost.PALETTE["shirt"]))
        p.drawPath(shirt)

        # head, turned and tilted as the exercise asks
        p.save()
        in_head_frame()
        c = QPointF(0, -neck_len)
        p.setPen(line)
        p.setBrush(skin)
        for s in (-1, 1):                                  # the ear on the side the face turns to goes out of sight
            if s * yaw < 25:
                p.drawEllipse(QPointF(c.x() + s * rx * 0.98 - dx * 0.35, c.y() + ry * 0.05 + dy * 0.3), rx * 0.13, ry * 0.2)
        head = QPainterPath()
        head.addEllipse(c, rx, ry)
        p.drawPath(head)
        p.setClipPath(head, Qt.ClipOperation.IntersectClip)
        # hair: more of it shows when the chin goes down, and on the side the face turns away from
        cap = QPainterPath(QPointF(c.x() - rx * 1.2, c.y() - ry * 1.2))
        cap.lineTo(c.x() + rx * 1.2, c.y() - ry * 1.2)
        cap.lineTo(c.x() + rx * 1.2, c.y() + ry * 0.10 + dy - max(0.0, dx) * 0.5)
        cap.quadTo(c.x() + dx * 1.1, c.y() - ry * 0.95 + dy * 2.2, c.x() - rx * 1.2, c.y() + ry * 0.10 + dy + min(0.0, dx) * 0.5)
        cap.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(hair)
        p.drawPath(cap)
        # face
        fx, fy = c.x() + dx, c.y() + dy
        p.setBrush(ink)
        for s in (-1, 1):
            p.drawEllipse(QPointF(fx + s * rx * 0.36 * squeeze, fy + ry * 0.02), rx * 0.085 * max(squeeze, 0.5), ry * 0.085)
        feat = QPen(ink, 1.8)
        feat.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(feat)
        p.setBrush(Qt.BrushStyle.NoBrush)
        nose = QPainterPath(QPointF(fx + dx * 0.15, fy + ry * 0.12))
        nose.quadTo(fx + dx * 0.55 + rx * 0.10, fy + ry * 0.34, fx + dx * 0.25, fy + ry * 0.36)
        p.drawPath(nose)
        mw = rx * 0.26 * squeeze
        mouth = QPainterPath(QPointF(fx + dx * 0.1 - mw, fy + ry * 0.58))
        mouth.quadTo(fx + dx * 0.1, fy + ry * 0.68, fx + dx * 0.1 + mw, fy + ry * 0.58)
        p.drawPath(mouth)
        p.restore()
        p.setPen(line)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.save()
        in_head_frame()
        p.drawPath(head)                                   # clean outline over hair and face
        p.restore()
        p.restore()

    def _precision(self, p, M, IW, st):
        R = Qt.AlignmentFlag.AlignRight
        y = 348
        self._text(p, M, y, IW, 22, T("Precisione del movimento") if is_reps(st["ex"]) else T("Precisione della posa"),
                   16, bold=True)
        self._text(p, M, y, IW, 22, T("ultimi 30 s"), 13, MUTED, align=R)
        r = QRectF(M + 34, y + 28, IW - 34, 80)
        p.fillRect(r, SURFACE)
        Y = lambda s: r.bottom() - s / 100.0 * r.height()
        for lev in (0, 80, 100):
            self._text(p, M, Y(lev) - 8, 28, 16, str(lev), 12, MUTED, align=R)
        p.setPen(QPen(GREEN, 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.x(), Y(80)), QPointF(r.right(), Y(80)))
        hist = st["hist"]
        if len(hist) >= 2:
            t1 = hist[-1, 0]
            X = lambda t: r.x() + max(0.0, (t - (t1 - 30.0)) / 30.0) * r.width()
            path = QPainterPath(QPointF(X(hist[0, 0]), r.bottom()))
            for t, s, _ in hist:
                path.lineTo(X(t), Y(float(np.clip(s, 0, 100))))
            line = QPainterPath(path)
            path.lineTo(X(t1), r.bottom())
            path.closeSubpath()
            fill = QColor(CYAN)
            fill.setAlpha(90)
            p.fillPath(path, fill)
            line2 = QPainterPath(QPointF(X(hist[0, 0]), Y(float(np.clip(hist[0, 1], 0, 100)))))
            for t, s, _ in hist[1:]:
                line2.lineTo(X(t), Y(float(np.clip(s, 0, 100))))
            p.setPen(QPen(CYAN, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(line2)


    def _steps(self, p, M, y, IW, rt):
        """Routine progress: one segment per exercise and the steps around the current one."""
        R = Qt.AlignmentFlag.AlignRight
        self._text(p, M, y, IW - 50, 22, T('{0}, passo {1} di {2}').format(rt['name'], min(rt['i'] + 1, rt['n']), rt['n']), 16,
                   bold=True)
        self._text(p, M, y, IW, 22, f"{int(rt['elapsed'] // 60)}:{int(rt['elapsed'] % 60):02d}", 13, MUTED, align=R)
        n, gap = rt["n"], 3
        sw = (IW - gap * (n - 1)) / n
        for k in range(n):
            done = rt["finished"] or k < rt["i"]
            col = GREEN if done else CYAN if k == rt["i"] else CARD
            p.fillRect(QRectF(M + k * (sw + gap), y + 28, sw, 8), col)
        first = max(0, min(rt["i"] - 1, n - 4))
        for row, k in enumerate(range(first, min(first + 4, n))):
            ry = y + 42 + row * 18
            done = rt["finished"] or k < rt["i"]
            cur = k == rt["i"] and not rt["finished"]
            box = QRectF(M + 0.5, ry + 4.5, 9, 9)          # same squares as the checks below
            if done or cur:
                p.fillRect(box, GREEN if done else CYAN)
            else:
                p.setPen(QPen(FAINT, 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(box)
            self._text(p, M + 20, ry, IW - 90, 18, rt["names"][k], 14, TXT if cur else MUTED, bold=cur)
            self._text(p, M, ry, IW, 18, rt["secs"][k], 12, MUTED, align=R)

    def _figure(self, p, box, key):
        """Reference illustration of the pose, fitted inside `box`."""
        p.fillRect(box, SURFACE)
        if BY_KEY[key].get("kind") == "neck":
            self._bust(p, box, BY_KEY[key]["aim"])
            return
        shapes = ghost.illustrate(key, ghost.reference(key))
        pts = np.vstack([s[2] for s in shapes])
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        pad = 12
        k = min((box.width() - 2 * pad) / max(x1 - x0, 1e-6), (box.height() - 2 * pad) / max(y1 - y0, 1e-6))
        k = min(k, (box.height() - 2 * pad) / 2.06)    # same scale as a standing figure
        ox = box.center().x() - k * (x0 + x1) / 2
        oy = box.bottom() - pad - k * y1
        p.setPen(QPen(FAINT, 2))
        p.drawLine(QPointF(box.x() + 6, box.bottom() - pad + 1), QPointF(box.right() - 6, box.bottom() - pad + 1))
        line = QPen(QColor(ghost.OUTLINE), max(1.6, min(3.2, k * 0.024)))   # drawn first: half stays visible
        line.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        for role, far, poly, mode in shapes:
            p.setPen(Qt.PenStyle.NoPen if mode == "fill" else line)
            p.setBrush(Qt.BrushStyle.NoBrush if mode == "line" else QColor(*ghost.shade(role, far)))
            p.drawPolygon(QPolygonF([QPointF(ox + k * x, oy + k * y) for x, y in poly]))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _section(self, p, x, y, w, title, right=""):
        self._text(p, x, y, w, 22, title, 16, bold=True)
        if right:
            self._text(p, x, y, w, 22, right, 13, MUTED, align=Qt.AlignmentFlag.AlignRight)
        p.setPen(QPen(LINE, 1))
        p.drawLine(QPointF(x, y + 24), QPointF(x + w, y + 24))

    def _check(self, p, x, y, w, ch):
        col = score_color(ch["score"])
        p.fillRect(QRectF(x, y + 6, 9, 9), col)
        waiting = ch["score"] is None
        self._text(p, x + 15, y, w - 62, 20, ch["label"], 12, MUTED if waiting else TXT)
        self._text(p, x, y, w, 20, "attesa" if waiting else ch["value"], 12,
                   MUTED if waiting else col, bold=not waiting, align=Qt.AlignmentFlag.AlignRight)

    def _chart(self, p, r, rv, st):
        p.fillRect(r, SURFACE)
        hist = st.get("hist")
        if hist is None or len(hist) < 2:
            return
        t1 = hist[-1, 0]
        t0 = t1 - 15.0
        lo, hi = -10.0, 70.0
        X = lambda t: r.x() + (t - t0) / 15.0 * r.width()
        Y = lambda h: r.bottom() - (np.clip(h, lo, hi) - lo) / (hi - lo) * r.height()
        y0 = Y(0)
        p.setPen(QPen(FAINT, 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.x(), y0), QPointF(r.right(), y0))
        self._text(p, r.x() - 34, y0 - 8, 28, 16, "0", 12, MUTED, align=Qt.AlignmentFlag.AlignRight)
        self._text(p, r.x() - 34, Y(60) - 8, 28, 16, "+60", 12, MUTED,
                   align=Qt.AlignmentFlag.AlignRight)
        path = QPainterPath(QPointF(X(hist[0, 0]), y0))
        for t, h, _ in hist:
            path.lineTo(X(t), Y(h))
        line = QPainterPath(path)
        path.lineTo(X(t1), y0)
        path.closeSubpath()
        fill = QColor(CYAN)
        fill.setAlpha(110)
        p.fillPath(path, fill)
        p.setPen(QPen(CYAN, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(line)
        for n, tm in enumerate(st.get("rep_marks") or [], 1):
            if tm > t0:
                self._text(p, X(tm) - 20, r.y() + 1, 16, 14, str(n), 12, MUTED)
        # speed strip
        vm = 1.5
        base = rv.center().y()
        p.setPen(QPen(FAINT, 1))
        p.drawLine(QPointF(rv.x(), base), QPointF(rv.right(), base))
        up, dn = QPainterPath(QPointF(X(hist[0, 0]), base)), QPainterPath(QPointF(X(hist[0, 0]), base))
        for t, _, v in hist:
            vy = float(np.clip(v, -vm, vm)) / vm * rv.height() / 2
            up.lineTo(X(t), base - max(vy, 0))
            dn.lineTo(X(t), base - min(vy, 0))
        for path2, col in ((up, GREEN), (dn, MUTED)):
            path2.lineTo(X(t1), base)
            path2.closeSubpath()
            p.fillPath(path2, col)
        p.setPen(QPen(TXT, 2))
        p.drawLine(QPointF(X(t1), r.y()), QPointF(X(t1), rv.bottom()))


# ----------------------------------------------------------------------
# What can be chosen from the routine menu. gear = what is needed, "" for nothing.
GEAR_SESSIONS = [dict(key="push_press", name="Push press", icon="barbell", gear=T("un bilanciere"),
                      info=T("Ripetizioni libere"), about=T("Conta le ripetizioni e misura velocità e tecnica."))]


POSTURE_SESSIONS = [dict(key=postura.KEY, name=T("Valutazione della postura"), icon="plumb", gear="",
                         info=T('3 min, {0} prove').format(len(postura.STEPS)),
                         about=T("Spalle, bacino, equilibrio e appoggio dei piedi, poi i risultati."))]


TABS = (("", T("Senza attrezzi")), ("gear", T("Con attrezzi")), ("yoga", "Yoga"))
UNITS = {"": T("esercizi"), "gear": T("serie"), "yoga": T("posizioni")}


def routine_entries():
    """[(tab title, entries)]: what each tab of the routine menu lists."""
    tabs = {k: [] for k, _ in TABS}
    for rt in ROUTINES:
        tab = "gear" if rt.get("gear") else rt.get("tab", "")
        tabs[tab].append(dict(key=rt["key"], name=rt["name"], icon=rt.get("icon") or "body",
                              gear=rt.get("gear", ""), about=rt["about"],
                              info=T('{0} min, {1} {2}').format(routine_minutes(rt), len(rt['steps']), UNITS[tab])))
    tabs["gear"] += GEAR_SESSIONS
    tabs[""] = POSTURE_SESSIONS + tabs[""]
    return [(title, tabs[k]) for k, title in TABS]


class RoutineMenu(QMenu):
    """Drop-down of the routine button: two tabs, one row per routine with its icon."""

    picked = Signal(str)
    ROW = 68
    WIDTH = 480

    def __init__(self, parent=None):
        super().__init__(parent)
        th = theme
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.lists = []
        for title, entries in routine_entries():
            lst = QListWidget()
            lst.setFrameShape(QListWidget.Shape.NoFrame)
            lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setCursor(Qt.CursorShape.PointingHandCursor)
            for e in entries:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, e["key"])
                item.setSizeHint(QSize(self.WIDTH - 16, self.ROW))
                lst.addItem(item)
                lst.setItemWidget(item, self._row(e))
            lst.itemClicked.connect(self._clicked)
            lst.itemActivated.connect(self._clicked)
            self.lists.append(lst)
            self.tabs.addTab(lst, T(title))
        rows = max(lst.count() for lst in self.lists)
        self.tabs.setFixedSize(self.WIDTH, rows * self.ROW + 58)
        self.tabs.setStyleSheet(
            f"QTabWidget, QTabBar, QListWidget {{ background:{th.SURFACE}; }}"
            f"QTabWidget::pane {{ border:0; border-top:1px solid {th.LINE}; }}"
            f"QTabBar::tab {{ background:transparent; color:{th.MUTED}; padding:10px 18px; font-weight:600;"
            f" border-bottom:2px solid transparent; }}"
            f"QTabBar::tab:hover {{ color:{th.TEXT}; }}"
            f"QTabBar::tab:selected {{ color:{th.TEXT}; border-bottom:2px solid {th.ACCENT}; }}"
            f"QListWidget {{ border:0; outline:0; padding:6px 0 0 0; }}"
            f"QListWidget::item {{ border-radius:6px; }}"
            f"QListWidget::item:hover {{ background:{th.RAISED}; }}"
            f"QListWidget::item:selected {{ background:{th.RAISED}; }}"
            f"QLabel {{ background:transparent; }}")
        act = QWidgetAction(self)
        act.setDefaultWidget(self.tabs)
        self.addAction(act)

    def _row(self, e):
        th = theme
        row = QWidget()
        row.setStyleSheet("background:transparent;")
        row.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        pic = QLabel()
        pic.setPixmap(icons.pixmap(e["icon"], 44))
        pic.setFixedSize(44, 44)
        name = QLabel(e["name"])
        name.setStyleSheet(f"font: 600 15px 'Segoe UI'; color:{th.TEXT};")
        info = QLabel(e["info"])
        info.setStyleSheet(f"font: 13px 'Segoe UI'; color:{th.SOFT};")
        about = QLabel(e["about"])
        about.setStyleSheet(f"font: 13px 'Segoe UI'; color:{th.MUTED};")
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(name, 1, Qt.AlignmentFlag.AlignBaseline)
        head.addWidget(info, 0, Qt.AlignmentFlag.AlignBaseline | Qt.AlignmentFlag.AlignRight)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.setContentsMargins(0, 0, 0, 0)
        text.addStretch(1)
        text.addLayout(head)
        text.addWidget(about)
        text.addStretch(1)
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 0, 14, 0)
        lay.setSpacing(12)
        lay.addWidget(pic)
        lay.addLayout(text, 1)
        return row

    def _clicked(self, item):
        self.picked.emit(item.data(Qt.ItemDataRole.UserRole))
        self.close()

    def show_current(self, key):
        """Opens on the tab that holds the routine in use, with that row marked."""
        for i, lst in enumerate(self.lists):
            lst.clearSelection()
            for n in range(lst.count()):
                if lst.item(n).data(Qt.ItemDataRole.UserRole) == key:
                    lst.setCurrentRow(n)
                    self.tabs.setCurrentIndex(i)


class CameraProbe(QThread):
    """Opens the webcams one after the other and takes a picture from each one that answers."""

    found = Signal(int, object)

    def run(self):
        for i in range(6):
            if self.isInterruptionRequested():
                return
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            frame = None
            zoom_was = None
            if cap.isOpened():
                zoom_was = zoom_out(cap)                # show the same wide picture the app will use
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
                for _ in range(8):                     # the first pictures are often black
                    ok, f = cap.read()
                    if ok and f is not None:
                        frame = f
            zoom_back(cap, zoom_was)
            cap.release()
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                self.found.emit(i, QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


class FrameGrab(QThread):
    """Takes one picture from the webcam the way the app sees it (same size and zoom)."""

    got = Signal(object)

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index

    def run(self):
        cap = open_webcam(self.index, self.isInterruptionRequested)
        frame = None
        if cap is not None:
            zoom_was = zoom_out(cap)
            for _ in range(12):                    # the first pictures are often dark
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
            zoom_back(cap, zoom_was)
            cap.release()
        self.got.emit(frame)


def bgr_image(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class FloorPicture(QWidget):
    """The picture of the room; two clicks on the floor make the line, the ends can be dragged."""

    changed = Signal()
    HANDLE = 9

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self.pts = []              # fractions of the picture
        self.drag = None
        self.setMinimumSize(800, 450)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

    def set_image(self, img):
        self.img = img
        self.update()

    def _box(self):
        if self.img is None:
            return QRectF(self.rect())
        k = min(self.width() / self.img.width(), self.height() / self.img.height())
        w, h = self.img.width() * k, self.img.height() * k
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_screen(self, q):
        b = self._box()
        return QPointF(b.x() + q[0] * b.width(), b.y() + q[1] * b.height())

    def _to_frac(self, pos):
        b = self._box()
        return (min(max((pos.x() - b.x()) / b.width(), 0.0), 1.0), min(max((pos.y() - b.y()) / b.height(), 0.0), 1.0))

    def _near(self, pos):
        for i, q in enumerate(self.pts):
            s = self._to_screen(q)
            if (s.x() - pos.x()) ** 2 + (s.y() - pos.y()) ** 2 <= (self.HANDLE * 2) ** 2:
                return i
        return None

    def mousePressEvent(self, e):
        if self.img is None or e.button() != Qt.MouseButton.LeftButton:
            return
        pos = e.position()
        i = self._near(pos)
        if i is None:
            if len(self.pts) == 2:         # a third click starts a new line
                self.pts = []
            self.pts.append(self._to_frac(pos))
            i = len(self.pts) - 1
        self.drag = i
        self.update()
        self.changed.emit()

    def mouseMoveEvent(self, e):
        if self.drag is not None:
            self.pts[self.drag] = self._to_frac(e.position())
            self.update()
            self.changed.emit()
        else:
            self.setCursor(Qt.CursorShape.SizeAllCursor if self._near(e.position()) is not None
                           else Qt.CursorShape.CrossCursor)

    def mouseReleaseEvent(self, e):
        self.drag = None

    def paintEvent(self, _):
        th = theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(th.INK))
        b = self._box()
        if self.img is None:
            p.setPen(QColor(th.SOFT))
            p.setFont(QFont("Segoe UI", 12))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, T("Faccio una foto della stanza…"))
            return
        p.drawImage(b, self.img)
        if len(self.pts) == 2:
            a, c = self._to_screen(self.pts[0]), self._to_screen(self.pts[1])
            d = c - a
            pen = QPen(QColor(th.ACCENT), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(a - d * 0.15, c + d * 0.15)
            p.setPen(QPen(QColor(th.ACCENT), 4))
            p.drawLine(a, c)
        for q in self.pts:
            s = self._to_screen(q)
            p.setPen(QPen(QColor(th.INK), 3))
            p.setBrush(QColor(th.ACCENT))
            p.drawEllipse(s, self.HANDLE, self.HANDLE)


class FloorDialog(QDialog):
    """Lets the person show where the floor is in the picture, so the webcam can stay where it is."""

    def __init__(self, parent=None, camera=None, line=None, worker=None, image=None):
        """worker: the running webcam, asked for a clean picture. image: a picture to use (tests)."""
        super().__init__(parent)
        self.setWindowTitle(T("Segna il pavimento"))
        self.camera, self.worker, self.grabber = camera, worker, None
        self.line, self.removed = None, False
        th = theme
        title = QLabel(T("Segna il pavimento"))
        title.setStyleSheet(f"font: 600 22px 'Segoe UI'; color:{th.TEXT};")
        how = QLabel(T("Clicca due punti sul pavimento, ai due capi del tappetino o del punto dove ti sdrai. "
                     "Negli esercizi a terra l'app misura le posizioni rispetto a questa linea, "
                     "quindi la webcam può restare dov'è.\n"
                     "Mettiti di traverso rispetto alla webcam, con tutto il corpo nel quadro anche da sdraiato. "
                     "Puoi trascinare i due punti per correggerli."))
        how.setObjectName("hint")
        how.setWordWrap(True)
        self.pic = FloorPicture()
        self.pic.changed.connect(self.check)
        if line:
            self.pic.pts = [tuple(line[0]), tuple(line[1])]
        self.note = QLabel("")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)
        self.btn_again = QPushButton(T("Rifai la foto"))
        self.btn_again.clicked.connect(self.shoot)
        self.btn_remove = QPushButton(T("Togli il pavimento"))
        self.btn_remove.setObjectName("quiet")
        self.btn_remove.setVisible(bool(line))
        self.btn_remove.clicked.connect(self.remove)
        cancel = QPushButton(T("Annulla"))
        cancel.setObjectName("quiet")
        cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton(T("Salva il pavimento"))
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self.save)
        foot = QHBoxLayout()
        foot.setSpacing(12)
        foot.addWidget(self.btn_again)
        foot.addWidget(self.btn_remove)
        foot.addStretch(1)
        foot.addWidget(cancel)
        foot.addWidget(self.btn_save)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(12)
        lay.addWidget(title)
        lay.addWidget(how)
        lay.addWidget(self.pic, 1)
        lay.addWidget(self.note)
        lay.addSpacing(4)
        lay.addLayout(foot)
        self.resize(900, 720)
        if image is not None:
            self.pic.set_image(image)
        else:
            self.shoot()
        self.check()

    def shoot(self):
        """A new picture of the room: from the running webcam, or opening it for a moment."""
        self.pic.set_image(None)
        self.btn_again.setEnabled(False)
        if self.worker is not None:
            self.worker.take_snapshot()
            self._tries = 0
            self._poll()
        elif self.camera is not None:
            self.grabber = FrameGrab(self.camera, self)
            self.grabber.got.connect(self._got)
            self.grabber.start()
        self.check()

    def _poll(self):
        if self.worker.snapshot is not None:
            self._got(self.worker.snapshot)
        elif self._tries < 40 and self.worker.isRunning():
            self._tries += 1
            QTimer.singleShot(100, self._poll)
        else:
            self._got(None)

    def _got(self, frame):
        self.btn_again.setEnabled(True)
        if frame is None:
            self.note.setText(T("La webcam non ha dato nessuna immagine. Controlla che sia collegata e libera, "
                              "poi premi Rifai la foto."))
            return
        self.pic.set_image(bgr_image(frame))
        self.check()

    def check(self):
        pts = self.pic.pts
        ready = self.pic.img is not None and len(pts) == 2
        self.btn_save.setEnabled(ready)
        if self.pic.img is None:
            return
        if len(pts) < 2:
            self.note.setText(T("Clicca il primo punto sul pavimento.") if not pts else T("Ora clicca il secondo punto."))
            return
        w, h = self.pic.img.width(), self.pic.img.height()
        (x1, y1), (x2, y2) = pts
        dx, dy = (x2 - x1) * w, (y2 - y1) * h
        slant = abs(floor_angle(((0, 0), (dx, dy))))
        notes = []
        if math.hypot(dx, dy) < 0.25 * w:
            notes.append(T("La linea è corta: clicca più lontano, ai due capi del tappetino."))
        if max(y1, y2) > 0.95:
            notes.append(T("La linea è proprio in fondo all'immagine: da sdraiato parte del corpo può uscire dal quadro."))
        if slant > 35:
            notes.append(T("Il pavimento è molto storto nell'immagine: metti il tappetino più di traverso rispetto "
                         "alla webcam, le misure saranno più precise."))
        self.note.setText(" ".join(notes) or T("Pavimento inclinato di {0:.0f}° nell'immagine: l'app ne terrà conto negli "
                                               'esercizi a terra.').format(slant))

    def save(self):
        self.line = tuple(tuple(round(v, 4) for v in q) for q in self.pic.pts)
        self.accept()

    def remove(self):
        self.removed = True
        self.accept()

    def done(self, result):
        if self.grabber and self.grabber.isRunning():
            self.grabber.requestInterruption()
            self.grabber.wait(6000)
        super().done(result)


class CameraDialog(QDialog):
    """Asks which webcam to use by showing what each one sees: nobody knows their webcam by number."""

    TILE = QSize(320, 180)

    def __init__(self, parent=None, current=None, auto=False, probe=True, title=T("Scegli la webcam da usare"),
                 exclude=None):
        """auto: when only one webcam answers it is taken without asking. exclude: a webcam not to offer."""
        super().__init__(parent)
        self.setWindowTitle(T("Scegli la webcam"))
        self.current, self.auto, self.choice, self.exclude = current, auto, None, exclude
        self.names = webcam_nomi.webcam_names()
        self.tiles, self.probe = [], None
        th = theme
        title = QLabel(title)
        title.setStyleSheet(f"font: 600 22px 'Segoe UI'; color:{th.TEXT};")
        self.info = QLabel("")
        self.info.setObjectName("hint")
        self.row = QHBoxLayout()
        self.row.setSpacing(12)
        self.btn_again = QPushButton(T("Cerca di nuovo"))
        self.btn_again.setToolTip(T("Dopo aver collegato o acceso una webcam"))
        self.btn_again.clicked.connect(self.search)
        cancel = QPushButton(T("Annulla"))
        cancel.setObjectName("quiet")
        cancel.clicked.connect(self.reject)
        foot = QHBoxLayout()
        foot.setSpacing(12)
        foot.addWidget(self.btn_again)
        foot.addStretch(1)
        foot.addWidget(cancel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(12)
        lay.addWidget(title)
        lay.addWidget(self.info)
        lay.addLayout(self.row)
        lay.addSpacing(8)
        lay.addLayout(foot)
        self.lay, self.foot = lay, foot
        self.setMinimumWidth(460)
        self.setStyleSheet(
            f"QToolButton {{ background:{th.SURFACE}; color:{th.SOFT}; border:2px solid {th.SURFACE};"
            f" border-radius:8px; padding:10px 10px 8px 10px; font: 15px 'Segoe UI'; }}"
            f"QToolButton:hover {{ border-color:{th.ACCENT}; color:{th.TEXT}; }}")
        if probe:
            self.search()

    def search(self):
        for _, tile in self.tiles:
            tile.deleteLater()
        self.tiles = []
        self.info.setText(T("Cerco le webcam collegate, ci vuole qualche secondo…"))
        self.btn_again.setEnabled(False)
        self.probe = CameraProbe(self)
        self.probe.found.connect(self.add_camera)
        self.probe.finished.connect(self.searched)
        self.probe.start()

    def add_camera(self, index, img):
        if index == self.exclude:
            return
        tile = QToolButton()
        tile.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        pm = QPixmap.fromImage(img).scaled(self.TILE, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        tile.setIcon(QIcon(pm))
        tile.setIconSize(self.TILE)
        name = self.names[index] if index < len(self.names) and self.names[index] else T('Webcam {0}').format(len(self.tiles) + 1)
        tile.setText(name + (T(", quella in uso") if index == self.current else ""))
        tile.setCursor(Qt.CursorShape.PointingHandCursor)
        tile.clicked.connect(lambda _=False, i=index: self.pick(i))
        self.row.addWidget(tile)
        self.tiles.append((index, tile))

    def searched(self):
        self.btn_again.setEnabled(True)
        n = len(self.tiles)
        if n == 1 and self.auto:
            self.pick(self.tiles[0][0])
        elif n == 0:
            self.info.setText(T("Non trovo nessuna webcam. Collegane una, poi premi Cerca di nuovo."))
        elif n == 1:
            self.info.setText(T("Ho trovato una sola webcam. Clicca sull'immagine per usarla."))
        else:
            self.info.setText(T("Clicca sull'immagine della webcam che vuoi usare."))

    def pick(self, index):
        self.choice = index
        self.accept()

    def done(self, result):
        if self.probe and self.probe.isRunning():      # let it close the webcam it is looking at
            self.probe.requestInterruption()
            self.probe.wait(6000)
        super().done(result)


class SideCameraDialog(CameraDialog):
    """The second webcam, on the side: which one, whether to use it, and the calibration of the two."""

    def __init__(self, parent, main, current, calib_text):
        super().__init__(parent, current, probe=False, title=T("Scegli la webcam di lato"), exclude=main)
        self.setWindowTitle(T("Webcam di lato"))
        self.action = None
        note = QLabel(T("Mettila a circa 90 gradi dalla principale, verso di te, in verticale e alla stessa altezza "
                      "del bacino. Va bene un iPhone con Camo Studio aperto sul PC."))
        note.setObjectName("hint")
        note.setWordWrap(True)
        self.lay.insertWidget(1, note)
        cal_label = QLabel(T("Calibrazione"))
        cal_label.setObjectName("hint")
        self.cal_text = QLabel(calib_text)
        self.cal_text.setWordWrap(True)
        self.btn_cal = QPushButton(T("Calibra le due webcam"))
        self.btn_cal.setToolTip(T("Ti chiede qualche movimento davanti a tutte e due le webcam, circa un minuto"))
        self.btn_cal.clicked.connect(lambda: self._act("calibra", self.current))
        self.btn_cal.setEnabled(current is not None)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(self.cal_text, 1)
        row.addWidget(self.btn_cal)
        self.lay.insertWidget(self.lay.count() - 2, cal_label)
        self.lay.insertLayout(self.lay.count() - 2, row)
        self.btn_off = QPushButton(T("Non usare la webcam di lato"))
        self.btn_off.setObjectName("quiet")
        self.btn_off.clicked.connect(lambda: self._act("togli", None))
        self.btn_off.setVisible(current is not None)
        self.foot.insertWidget(1, self.btn_off)
        self.setMinimumWidth(620)
        self.search()

    def _act(self, action, index):
        self.action, self.choice = action, index
        self.accept()

    def pick(self, index):
        self._act("usa", index)


class SingleMenu(QMenu):
    """Drop-down of the single exercises: one column per group, all of them visible at once,
    in rows of PER_ROW columns so the menu stays narrower than the window."""

    picked = Signal(str)
    ROW = 30
    PER_ROW = 4

    def __init__(self, groups, parent=None):
        """groups: [(title, [(key, name), ...]), ...]"""
        super().__init__(parent)
        th = theme
        font = QFont("Segoe UI")
        font.setPixelSize(14)
        fm = QFontMetricsF(font)
        box = QWidget()
        lay = QGridLayout(box)
        lay.setContentsMargins(6, 2, 6, 8)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(14)
        self.lists = []
        for n, (title, items) in enumerate(groups):
            head = QLabel(T(title))
            head.setObjectName("menuhead")
            lst = QListWidget()
            lst.setFont(font)
            lst.setFrameShape(QListWidget.Shape.NoFrame)
            lst.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            lst.setCursor(Qt.CursorShape.PointingHandCursor)
            for key, name in items:
                item = QListWidgetItem(name)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setSizeHint(QSize(0, self.ROW))
                lst.addItem(item)
            lst.setFixedSize(int(max(fm.horizontalAdvance(n) for _, n in items)) + 34, len(items) * self.ROW + 2)
            lst.itemClicked.connect(self._clicked)
            lst.itemActivated.connect(self._clicked)
            col = QVBoxLayout()
            col.setSpacing(0)
            col.addWidget(head)
            col.addWidget(lst)
            col.addStretch(1)
            lay.addLayout(col, n // self.PER_ROW, n % self.PER_ROW, Qt.AlignmentFlag.AlignTop)
            self.lists.append(lst)
        box.setStyleSheet(
            f"QWidget {{ background:{th.SURFACE}; }}"
            f"QListWidget {{ border:0; outline:0; color:{th.SOFT}; }}"
            f"QListWidget::item {{ padding:0 12px; border-radius:4px; }}"
            f"QListWidget::item:hover {{ background:{th.RAISED}; color:{th.TEXT}; }}"
            f"QListWidget::item:selected {{ background:{th.RAISED}; color:{th.TEXT}; }}")
        act = QWidgetAction(self)
        act.setDefaultWidget(box)
        self.addAction(act)

    def _clicked(self, item):
        self.picked.emit(item.data(Qt.ItemDataRole.UserRole))
        self.close()

    def show_current(self, key):
        for lst in self.lists:
            lst.clearSelection()
            lst.setCurrentRow(-1)
            for n in range(lst.count()):
                if lst.item(n).data(Qt.ItemDataRole.UserRole) == key:
                    lst.setCurrentRow(n)


class MenuButton(QPushButton):
    """Button that opens a menu. The style sheet gives background, border and size; icon, text and the
    chevron are painted here, so they sit the same way with every Windows style."""

    PAD = 14

    def __init__(self, text=""):
        super().__init__(text)
        self.ink = theme.TEXT

    def paintEvent(self, ev):
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""
        opt.icon = QIcon()
        opt.features = opt.features & ~QStyleOptionButton.ButtonFeature.HasMenu
        p = QStylePainter(self)
        p.drawControl(QStyle.ControlElement.CE_PushButton, opt)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = self.PAD
        if not self.icon().isNull():
            s = self.iconSize()
            self.icon().paint(p, QRect(x, (self.height() - s.height()) // 2, s.width(), s.height()))
            x += s.width() + 8
        p.setFont(self.font())
        p.setPen(QColor(self.ink if self.isEnabled() else theme.FAINT))
        p.drawText(QRect(x, 0, self.width() - x - 30, self.height()),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        pen = QPen(QColor(theme.MUTED if self.isEnabled() else theme.FAINT), 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        x, y = self.width() - 18.0, self.height() / 2.0 + 0.5
        path = QPainterPath(QPointF(x - 4, y - 2))
        path.lineTo(x, y + 2)
        path.lineTo(x + 4, y - 2)
        p.drawPath(path)


class SettingsDialog(QDialog):
    """Choices that are set once and then left alone. Each takes effect when it is changed, except
    the language (at the next start) and the tracking precision (at the next webcam start)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(T("Impostazioni"))
        self.setMinimumWidth(520)
        th = theme
        self.setStyleSheet(
            f"QCheckBox, QRadioButton {{ spacing:10px; padding:3px 0; }}"
            f"QCheckBox::indicator, QRadioButton::indicator {{ width:16px; height:16px; background:{th.SURFACE};"
            f" border:1px solid {th.MUTED}; }}"
            f"QCheckBox::indicator {{ border-radius:4px; }}"
            f"QRadioButton::indicator {{ border-radius:9px; }}"
            f"QCheckBox::indicator:checked, QRadioButton::indicator:checked {{ background:{th.ACCENT};"
            f" border-color:{th.ACCENT}; }}"
            f"QRadioButton::indicator:disabled {{ border-color:{th.LINE}; }}"
            f"QComboBox::drop-down {{ border:0; width:24px; }}"
            f"QComboBox {{ background:{th.SURFACE}; border:0; padding:7px 10px; border-radius:6px; min-width:180px; }}"
            f"QComboBox QAbstractItemView {{ background:{th.SURFACE}; selection-background-color:{th.RAISED}; }}"
            f"QLabel#head {{ font: 600 15px 'Segoe UI'; color:{th.TEXT}; padding-top:8px; }}"
            f"QLabel#note {{ color:{th.MUTED}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(12)
        title = QLabel(T("Impostazioni"))
        title.setStyleSheet(f"font: 600 22px 'Segoe UI'; color:{th.TEXT};")
        lay.addWidget(title)

        def head(text):
            lab = QLabel(text)
            lab.setObjectName("head")
            lay.addWidget(lab)

        def note(text):
            lab = QLabel(text)
            lab.setObjectName("note")
            lab.setWordWrap(True)
            lay.addWidget(lab)
            return lab

        # language: read at start
        head(T("Lingua"))
        row = QHBoxLayout()
        row.setSpacing(12)
        lab = QLabel(T("Lingua dell'app"))
        self.lang = QComboBox()
        for code, name in lingua.LANGS.items():
            self.lang.addItem(name, code)
        self.lang.setCurrentIndex(max(0, self.lang.findData(lingua.LANG)))
        lab.setBuddy(self.lang)
        self.btn_restart = QPushButton(T("Riavvia ora"))
        self.btn_restart.setObjectName("primary")
        self.btn_restart.hide()
        row.addWidget(lab)
        row.addWidget(self.lang)
        row.addWidget(self.btn_restart)
        row.addStretch(1)
        lay.addLayout(row)
        self.lang_note = note(T("La lingua cambia al prossimo avvio di Motion Coach."))
        self.lang_note.hide()
        self.lang.currentIndexChanged.connect(self._language)
        self.btn_restart.clicked.connect(win.restart)

        # tracking
        head(T("Tracciamento"))
        heavy = os.path.exists(MODEL_HEAVY)
        self.precise = QRadioButton(T("Preciso: segue meglio mani, polsi e attrezzi, ma è più lento"))
        self.fast = QRadioButton(T("Veloce: più fluido sui computer meno potenti"))
        self.precise.setEnabled(heavy)
        (self.precise if heavy and win.opt("precise") else self.fast).setChecked(True)
        lay.addWidget(self.precise)
        lay.addWidget(self.fast)
        note(T("Vale dal prossimo avvio della webcam.") if heavy else
             T("Il modello preciso non è installato: avvia installa.bat per scaricarlo."))
        self.precise.toggled.connect(lambda on: win.settings.setValue("precise", "true" if on else "false"))

        # on the video and in the panel
        head(T("Sul video"))
        self._box(lay, "guide", T("Sagoma guida"), win.guide_on)
        self._box(lay, "fade_guide", T("Sagoma quasi invisibile quando sei in posizione"), win.opt("fade_guide"))
        self._box(lay, "dumbbell", T("Manubrio disegnato in mano"), win.opt("dumbbell"))
        head(T("Pannello"))
        self._box(lay, "rep_chart", T("Grafico del movimento nelle ripetizioni"), win.opt("rep_chart"))
        head(T("Suoni"))
        self._box(lay, "sounds", T("Suono a fine esercizio e a fine routine"), win.opt("sounds"))

        foot = QHBoxLayout()
        foot.addStretch(1)
        close = QPushButton(T("Chiudi"))
        close.setObjectName("quiet")
        close.clicked.connect(self.accept)
        foot.addWidget(close)
        lay.addSpacing(8)
        lay.addLayout(foot)

    def _box(self, lay, key, text, on):
        box = QCheckBox(text)
        box.setChecked(on)
        box.toggled.connect(lambda v: self.win.apply_option(key, v))
        lay.addWidget(box)
        return box

    def _language(self):
        code = self.lang.currentData()
        self.win.settings.setValue("language", code)
        changed = code != lingua.LANG
        self.lang_note.setVisible(changed)
        self.btn_restart.setVisible(changed)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(T("Motion Coach"))
        self.resize(1640, 940)
        self.settings = app_settings()
        self.worker = None

        self.video = VideoView()
        self.panel = Panel()

        # what to do: routines first, single exercises as the less important choice
        self.current_key = ""
        self._running = self._live = False
        self.entries = {e["key"]: e for _, tab in routine_entries() for e in tab}
        self.btn_routine = MenuButton("")
        self.btn_routine.setObjectName("pick")
        self.btn_routine.setIconSize(QSize(22, 22))
        self.btn_routine.setToolTip(T("Sequenze di esercizi già pronte, con o senza attrezzi"))
        self.routine_menu = RoutineMenu(self)
        self.routine_menu.picked.connect(self.select)
        self.routine_menu.aboutToShow.connect(lambda: self.routine_menu.show_current(self.current_key))
        self.btn_routine.setMenu(self.routine_menu)

        self.btn_single = MenuButton("")
        self.btn_single.setObjectName("single")
        self.btn_single.setToolTip(T("Un solo esercizio alla volta, fuori dalle routine"))
        weights = lambda e: e["group"] == dumbbell.GROUP
        singles = [("push_press", "Push press", dumbbell.GROUP)] + \
            [(ex["key"], ex["name"], ex["group"]) for ex in sorted(EXERCISES, key=lambda e: not weights(e))]
        groups = {}
        for key, name, grp in singles:
            groups.setdefault(grp, []).append((key, name.split(" (")[0]))
        self.single_menu = SingleMenu(list(groups.items()), self)
        self.single_menu.picked.connect(self.select)
        self.single_menu.aboutToShow.connect(lambda: self.single_menu.show_current(self.current_key))
        self.btn_single.setMenu(self.single_menu)

        # main actions, top row
        self.btn_cam = QPushButton(T("Avvia webcam"))
        self.btn_cam.setObjectName("primary")
        self.btn_stop = QPushButton(T("Ferma"))
        self.btn_file = QPushButton(T("Apri video…"))
        self.btn_prev = QPushButton(T("Precedente"))
        self.btn_prev.setToolTip(T("Torna all'esercizio precedente della routine (freccia sinistra)"))
        self.btn_next = QPushButton(T("Salta esercizio"))
        self.btn_next.setToolTip(T("Passa all'esercizio successivo della routine (freccia destra)"))
        self.guide_on = str(self.settings.value("guide", "true")).lower() != "false"
        self.btn_guide = QPushButton("")
        self.btn_guide.setObjectName("quiet")
        self.btn_guide.setToolTip(T("La sagoma è la figura disegnata sul video nella posizione da tenere"))
        self.btn_rec = QPushButton(T("Registra video"))
        self.btn_rec.setObjectName("rec")
        self.btn_rec.setCheckable(True)
        self.btn_rec.setToolTip(T("Salva il video della webcam nella cartella registrazioni"))

        # settings and the reset, bottom row: away from the buttons used all the time
        saved_cam = self.settings.value("camera")
        # None: not chosen yet. Webcam 0 is the usual one: it is saved as the number 0, which is not "nothing"
        self.camera = int(saved_cam) if saved_cam is not None and str(saved_cam).isdigit() else None
        self.btn_camera = QPushButton(T("Cambia webcam"))
        self.btn_camera.setObjectName("quiet")
        self.btn_camera.setToolTip(T("Mostra cosa vede ogni webcam collegata e fa scegliere quale usare"))
        saved_side = self.settings.value("camera2")
        self.camera2 = int(saved_side) if saved_side is not None and str(saved_side).isdigit() else None
        self.camera_name = str(self.settings.value("camera_name", "") or "") or None
        self.camera2_name = str(self.settings.value("camera2_name", "") or "") or None
        self._main_checked, self._learn_orient, self._cam_missing = False, False, None
        self._find_cameras()
        self.btn_camera2 = QPushButton(T("Imposta webcam di lato"))
        self.btn_camera2.setObjectName("quiet")
        self.btn_camera2.setToolTip(T("Una seconda webcam di lato, anche un iPhone con Camo: aggiunge la vista "
                                    "di profilo. Da qui si calibrano le due webcam"))
        self._calib_after_start = False
        self._side_msg = ""
        self.btn_floor = QPushButton(T("Segna il pavimento"))
        self.btn_floor.setObjectName("quiet")
        self.btn_floor.setToolTip(T("Per gli esercizi a terra: indica dov'è il pavimento nell'immagine, "
                                  "così la webcam può restare dov'è"))
        self.height_box = QSpinBox()
        self.height_box.setRange(120, 220)
        self.height_box.setSuffix(" cm")
        self.height_box.setValue(int(self.settings.value("height_cm", 175)))
        self.height_box.setToolTip(T("Serve a misurare in centimetri nel push press"))
        self.btn_settings = QPushButton(T("Impostazioni"))
        self.btn_settings.setObjectName("quiet")
        self.btn_settings.setToolTip(T("Lingua, precisione del tracciamento, cosa mostrare sul video e suoni"))
        self.btn_reset = QPushButton(T("Azzera conteggi"))
        self.btn_reset.setObjectName("quiet")
        self.btn_reset.setToolTip(T("Riporta a zero ripetizioni, tenute e tempi di questa sessione"))
        self.status = QLabel("")
        self.status.setObjectName("hint")
        # long messages give way to the buttons, never the other way round
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        # when the main webcam is probably not the chosen one: a line of its own, too long for the status
        self.cam_warn = QLabel("")
        self.cam_warn.setObjectName("camwarn")
        self.cam_warn.setWordWrap(True)
        self.cam_warn.hide()

        gap = 12                       # about the height of the small text, used between all controls
        bar = QHBoxLayout()
        bar.setSpacing(gap)
        lab = QLabel(T("Routine"))
        lab.setObjectName("hint")
        lab.setBuddy(self.btn_routine)
        for w in (lab, self.btn_routine, self.btn_single):
            bar.addWidget(w)
        bar.addSpacing(gap)
        for w in (self.btn_cam, self.btn_stop, self.btn_file, self.btn_prev, self.btn_next):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.btn_rec)

        def field(label, box):
            lab = QLabel(label)
            lab.setObjectName("hint")
            lab.setBuddy(box)
            foot.addWidget(lab)
            foot.addWidget(box)

        foot = QHBoxLayout()
        foot.setSpacing(gap)
        foot.addWidget(self.status, 1)
        foot.addWidget(self.btn_guide)
        foot.addSpacing(gap)
        foot.addWidget(self.btn_camera)
        foot.addWidget(self.btn_camera2)
        foot.addWidget(self.btn_floor)
        foot.addSpacing(gap)
        field(T("La tua altezza"), self.height_box)
        foot.addSpacing(gap * 2)
        foot.addWidget(self.btn_settings)
        foot.addWidget(self.btn_reset)

        left = QVBoxLayout()
        left.setSpacing(gap)
        left.addLayout(bar)
        left.addWidget(self.video, 1)
        left.addWidget(self.cam_warn)
        left.addLayout(foot)
        root = QHBoxLayout()
        root.setContentsMargins(gap, gap, 0, 0)
        root.setSpacing(gap)
        left.setContentsMargins(0, 0, 0, gap)
        root.addLayout(left, 1)
        root.addWidget(self.panel)
        box = QWidget()
        box.setLayout(root)
        self.setCentralWidget(box)
        th = theme
        self.setStyleSheet(
            f"QMainWindow, QWidget {{ background:{th.BG_APP}; color:{th.TEXT}; font: 14px 'Segoe UI'; }}"
            f"QPushButton {{ background:{th.RAISED}; border:0; padding:8px 16px; border-radius:6px; }}"
            f"QPushButton:hover {{ background:{th.LINE}; }}"
            f"QPushButton:disabled {{ color:{th.FAINT}; }}"
            f"QPushButton#primary, QPushButton#cta {{ background:{th.ACCENT}; color:{th.ink_on(th.ACCENT)};"
            f" font-weight:600; }}"
            f"QPushButton#primary:hover, QPushButton#cta:hover {{ background:{QColor(th.ACCENT).lighter(112).name()}; }}"
            f"QPushButton#cta {{ font-size:20px; padding:16px 48px; border-radius:8px; }}"
            f"QPushButton#link {{ background:transparent; color:{th.SOFT}; padding:16px 20px; font-size:15px;"
            f" text-decoration:underline; }}"
            f"QPushButton#link:hover {{ color:{th.TEXT}; }}"
            f"QPushButton#rec:checked {{ background:{th.BAD}; color:{th.ink_on(th.BAD)}; }}"
            f"QPushButton#quiet {{ background:transparent; color:{th.MUTED}; border:1px solid {th.LINE};"
            f" padding:7px 15px; }}"
            f"QPushButton#quiet:hover {{ color:{th.TEXT}; border-color:{th.MUTED}; }}"
            f"QPushButton#quiet:disabled {{ color:{th.FAINT}; }}"
            f"QLabel#hint {{ color:{th.MUTED}; }}"
            f"QLabel#camwarn {{ color:{th.TEXT}; background:{th.SURFACE}; border-left:3px solid {th.WARN};"
            f" border-radius:6px; padding:8px 12px; }}"
            f"QPushButton::menu-indicator {{ image:none; width:0; }}"
            f"QPushButton#pick {{ background:{th.SURFACE}; padding:8px 40px 8px 16px; }}"
            f"QPushButton#pick:hover {{ background:{th.RAISED}; }}"
            f"QPushButton#pick[current=\"true\"] {{ background:{th.RAISED}; font-weight:600; }}"
            f"QPushButton#pick[current=\"true\"]:hover {{ background:{th.LINE}; }}"
            f"QPushButton#single {{ background:transparent; border:1px solid {th.LINE}; padding:7px 39px 7px 15px; }}"
            f"QPushButton#single:hover {{ border-color:{th.MUTED}; }}"
            f"QPushButton#single[current=\"true\"] {{ border-color:{th.MUTED}; }}"
            f"QMenu {{ background:{th.SURFACE}; border:1px solid {th.LINE}; padding:6px; }}"
            f"QMenu::item {{ background:transparent; color:{th.SOFT}; padding:7px 36px 7px 14px; border-radius:4px; }}"
            f"QMenu::item:selected {{ background:{th.RAISED}; color:{th.TEXT}; }}"
            f"QLabel#menuhead {{ background:{th.SURFACE}; color:{th.MUTED}; font-size:12px;"
            f" padding:10px 14px 4px 14px; }}"
            f"QSpinBox {{ background:{th.SURFACE}; border:0; padding:7px 10px; border-radius:6px; }}"
            f"QToolTip {{ background:{th.SURFACE}; color:{th.TEXT}; border:1px solid {th.LINE}; padding:4px 8px; }}")

        self.select(str(self.settings.value("exercise", "") or ""))
        self.btn_cam.clicked.connect(self.start_webcam)
        self.btn_camera.clicked.connect(lambda: self.choose_camera() and self.start(self.camera))
        self.btn_floor.clicked.connect(self.mark_floor)
        self.btn_settings.clicked.connect(self.open_settings)
        self.panel.rep_chart = self.opt("rep_chart")
        self.btn_camera2.clicked.connect(self.side_camera)
        self.video.start_webcam.connect(self.start_webcam)
        self.video.open_video.connect(self.open_file)
        self.btn_file.clicked.connect(self.open_file)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_reset.clicked.connect(lambda: self.worker and self.worker.reset_reps())
        self.btn_rec.toggled.connect(self.toggle_rec)
        self.btn_prev.clicked.connect(lambda: self.worker and self.worker.skip(-1))
        self.btn_next.clicked.connect(lambda: self.worker and self.worker.skip(1))
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=self.btn_prev.click)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=self.btn_next.click)
        self.btn_guide.clicked.connect(lambda: self.toggle_guide(not self.guide_on))
        self.toggle_guide(self.guide_on)
        self.height_box.valueChanged.connect(self.height_changed)
        self._buttons(False)

    def _buttons(self, running, live=False):
        self.btn_cam.setVisible(not running)
        self.btn_stop.setVisible(running)
        self.btn_reset.setEnabled(running)
        self.btn_rec.setEnabled(running and live)
        routine = self.current_key.startswith("routine:") or self.current_key == postura.KEY
        check = self.current_key == postura.KEY
        self.btn_prev.setText(T("Ripeti la prova prima") if check else T("Precedente"))
        self.btn_next.setText(T("Salta la prova") if check else T("Salta esercizio"))
        for b in (self.btn_prev, self.btn_next):      # only make sense inside a routine
            b.setVisible(routine)
            b.setEnabled(routine and running)
        self._running, self._live = running, live
        if not running:
            self.btn_rec.setChecked(False)

    def start_webcam(self):
        if self.camera is None and not self.choose_camera(auto=True):     # first time: ask which one
            return
        self._find_cameras()
        self.start(self.camera)

    def _find_cameras(self):
        """Windows can number the webcams differently from one day to the next: find the chosen ones
        again by their name. A choice saved before names were kept gets the name it has now."""
        names = webcam_nomi.webcam_names()
        self._cam_missing = None
        if not names:
            return
        if self.camera_name and self.camera_name not in names:
            self._cam_missing = self.camera_name
        for attr in ("camera", "camera2"):
            index, name = getattr(self, attr), getattr(self, attr + "_name")
            if name and name in names:
                index = names.index(name)
                if index != getattr(self, attr):
                    setattr(self, attr, index)
                    self.settings.setValue(attr, index)
            elif not name and index is not None and index < len(names) and names[index]:
                setattr(self, attr + "_name", names[index])
                self.settings.setValue(attr + "_name", names[index])

    def _remember(self, attr, index):
        """Saves a webcam choice with its number and its name."""
        setattr(self, attr, index)
        names = webcam_nomi.webcam_names()
        name = names[index] if index is not None and index < len(names) and names[index] else None
        setattr(self, attr + "_name", name)
        for key, value in ((attr, index), (attr + "_name", name)):
            if value is None:
                self.settings.remove(key)
            else:
                self.settings.setValue(key, value)

    def _cam_id(self, attr):
        """What the floor and the calibration are saved under: the name, or the number without one."""
        return getattr(self, attr + "_name") or getattr(self, attr)

    def _floor_key(self):
        return f"floor/{self._cam_id('camera')}"

    def floor(self):
        """The floor marked for the webcam in use, as fractions of the picture, or None."""
        if self.camera is None:
            return None
        v = str(self.settings.value(self._floor_key(), "") or "")
        try:
            x1, y1, x2, y2 = (float(n) for n in v.split(","))
        except ValueError:
            return None
        return (x1, y1), (x2, y2)

    def mark_floor(self):
        if self.camera is None and not self.choose_camera(auto=True):
            return
        live = self.worker if (self.worker and getattr(self, "_live", False) and self.worker.isRunning()) else None
        dlg = FloorDialog(self, self.camera, self.floor(), live)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        key = self._floor_key()
        if dlg.removed:
            self.settings.remove(key)
            self.status.setText(T("Pavimento tolto"))
        else:
            self.settings.setValue(key, ",".join(str(v) for q in dlg.line for v in q))
            self.status.setText(T("Pavimento salvato per questa webcam"))
        if self.worker:
            self.worker.floor = self.floor()

    def _floor_hint(self):
        """Exercises on the floor and no floor marked: say that it can be done."""
        key = self.current_key
        steps = routine_steps(ROUTINE_BY_KEY[key]) if key.startswith("routine:") else [BY_KEY.get(key, {})]
        if any(s.get("floor") for s in steps) and self.floor() is None:
            self.status.setText(T("Esercizi a terra: con Segna il pavimento la webcam può restare dov'è"))

    def choose_camera(self, auto=False):
        """Lets the person pick the webcam and remembers it. True when one was chosen."""
        self.stop()
        dlg = CameraDialog(self, self.camera, auto)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return False
        self._remember("camera", dlg.choice)
        self._learn_orient = True
        return True

    def side_camera(self):
        """Choose, change or drop the webcam on the side, or calibrate the two."""
        if self.camera is None and not self.choose_camera(auto=True):
            return
        self.stop()
        self._find_cameras()
        cal = duecam.load(HERE, self._cam_id("camera"), self._cam_id("camera2")) if self.camera2 is not None else None
        dlg = SideCameraDialog(self, self.camera, self.camera2, duecam.describe(cal))
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.action == "togli":
            self._remember("camera2", None)
            self.status.setText(T("Webcam di lato tolta"))
            return
        self._remember("camera2", dlg.choice)
        self._calib_after_start = dlg.action == "calibra"
        self.start(self.camera)
        if not self._calib_after_start and duecam.load(HERE, self._cam_id("camera"), self._cam_id("camera2")) is None:
            self.status.setText(T("Webcam di lato attiva: calibrala da Imposta webcam di lato"))

    def select(self, key):
        """Makes a routine or a single exercise the thing to do. Both menus end up here."""
        if key not in self.entries and key not in BY_KEY:
            key = ROUTINES[0]["key"]
        self.current_key = key
        self.settings.setValue("exercise", key)
        self.panel.set_exercise(key)
        if self.worker and getattr(self, "_live", False):
            self._end_session()                      # the session so far goes to the diary, a new one starts
            self.session = diario.Session(key) if key != postura.KEY else None
            self._floor_hint()
        if self.worker:
            self.worker.set_exercise(key)
        e = self.entries.get(key)
        self.btn_routine.setText(e["name"] if e else T("Nessuna in uso"))
        self.btn_routine.setIcon(icons.icon(e["icon"], 22) if e else QIcon())
        self.btn_single.setText(T("Esercizi singoli") if e else T('Esercizio: {0}').format(BY_KEY[key]['name']))
        for b, on in ((self.btn_routine, bool(e)), (self.btn_single, not e)):
            b.ink = theme.TEXT if on else (theme.SOFT if b is self.btn_routine else theme.MUTED)
            b.setProperty("current", "true" if on else "false")     # restyle: the one in use stands out
            b.style().unpolish(b)
            b.style().polish(b)
        self._buttons(self._running, self._live)

    def height_changed(self, v):
        self.settings.setValue("height_cm", v)
        if self.worker:
            self.worker.analyzer.height_cm = float(v)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, T("Apri video"), self.settings.value("last_dir", REC_DIR if os.path.isdir(REC_DIR) else ""),
            "Video (*.mp4 *.mov *.avi *.mkv *.webm *.m4v)")
        if path:
            self.settings.setValue("last_dir", os.path.dirname(path))
            self.start(path)

    def start(self, source):
        self.stop(clear=False)
        self.worker = Worker(source, self.height_box.value(), self.current_key)
        self.worker.show_guide = self.guide_on
        self.worker.fade_guide = self.opt("fade_guide")
        self.worker.show_dumbbell = self.opt("dumbbell")
        self.worker.precise = self.opt("precise")
        self.worker.floor = self.floor() if isinstance(source, int) else None
        if isinstance(source, int) and self.camera2 is not None and self.camera2 != source:
            self.worker.side_index = self.camera2
            self.worker.side_cal = duecam.load(HERE, self._cam_id("camera"), self._cam_id("camera2"))
        if self._calib_after_start:
            self._calib_after_start = False
            self.worker.start_calib()
        self._side_msg = ""
        self._main_checked = False
        self.cam_warn.hide()
        self.session = diario.Session(self.current_key) \
            if isinstance(source, int) and self.current_key != postura.KEY else None
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.ended.connect(self.on_ended)
        self.worker.start()
        live = isinstance(source, int)
        self._buttons(True, live)
        self.status.setText(T("Avvio della webcam…") if live else os.path.basename(source))
        if live:
            self._floor_hint()
        self.video.wait_for_video(T("Avvio della webcam…") if live else T("Apro il video…"))

    def stop(self, clear=True):
        if self.worker:
            w, self.worker = self.worker, None
            try:
                w.frame_ready.disconnect(self.on_frame)
                w.ended.disconnect(self.on_ended)
            except (RuntimeError, TypeError):
                pass
            w.stop()
            w.wait(5000)
            self.status.setText(T('Video salvato in {0}').format(os.path.relpath(w.rec_path, HERE)) if w.rec_path else "")
        self._buttons(False)
        self._end_session()
        if clear:
            self.video.clear()

    def opt(self, key):
        """An on/off choice of the settings window."""
        return str(self.settings.value(key, "true")).lower() != "false"

    def open_settings(self):
        SettingsDialog(self).exec()

    def apply_option(self, key, on):
        """A choice changed in the settings window: saved, and used at once where it can be."""
        self.settings.setValue(key, "true" if on else "false")
        if key == "guide":
            self.toggle_guide(on)
        elif key == "rep_chart":
            self.panel.rep_chart = on
            self.panel.update()
        elif self.worker and key == "fade_guide":
            self.worker.fade_guide = on
        elif self.worker and key == "dumbbell":
            self.worker.show_dumbbell = on

    def restart(self):
        """Starts Motion Coach again: the language is read at start."""
        from PySide6.QtCore import QProcess
        args = sys.argv[1:] if FROZEN else [os.path.abspath(sys.argv[0])] + sys.argv[1:]
        if QProcess.startDetached(sys.executable, args, HERE)[0]:
            self.close()
            QApplication.instance().quit()

    def toggle_guide(self, on):
        self.guide_on = on
        self.btn_guide.setText(T("Nascondi sagoma guida") if on else T("Mostra sagoma guida"))
        self.settings.setValue("guide", "true" if on else "false")
        if self.worker:
            self.worker.show_guide = on

    def toggle_rec(self, on):
        self.btn_rec.setText(T("Ferma registrazione") if on else T("Registra video"))
        if self.worker:
            self.worker.set_recording(on)
            if on:
                self.status.setText(T("Registrazione in corso…"))
            elif self.worker.rec_path:
                self.status.setText(T('Video salvato in {0}').format(os.path.relpath(self.worker.rec_path, HERE)))

    def _end_session(self):
        """Writes the webcam session to the training diary read by the health dashboard."""
        s, self.session = getattr(self, "session", None), None
        try:
            path = diario.save(s, HERE)
        except OSError as e:
            self.status.setText(T('Diario degli allenamenti non salvato: {0}').format(e))
            return
        if path:
            self.status.setText(T('Sessione salvata nel diario ({0} in tutto)').format(len(diario.load(path)['sessioni'])))

    def _side_status(self, st):
        """Messages about the webcam on the side and its calibration, under the video."""
        side, c = st.get("cam2"), st.get("calib2")
        if c and c.get("new"):
            res = c["result"]
            if res.get("cal") and (self.camera is None or self.camera2 is None):
                msg = T("Calibrazione non salvata: manca la scelta delle webcam")
            elif res.get("cal"):
                try:
                    duecam.save(res["cal"], HERE, self._cam_id("camera"), self._cam_id("camera2"))
                    if self.worker:
                        self.worker.side_cal = duecam.load(HERE, self._cam_id("camera"), self._cam_id("camera2"))
                    msg = T("Calibrazione salvata") if res["cal"].get("buona") else T("Calibrazione salvata, ma da rifare")
                except OSError as e:
                    msg = T('Calibrazione non salvata: {0}').format(e)
            else:
                msg = T("Calibrazione non riuscita: ") + res.get("error", "")
        elif side and side.get("error"):
            msg = T('Webcam di lato: {0}. È aperto Camo Studio?').format(side['error'])
        elif side and side.get("warning"):
            msg = T('Webcam di lato: {0}. Tieni Camo Studio aperto, non ridotto a icona').format(side['warning'])
        elif side and side.get("calib_ok") is False:
            msg = T("Webcam cambiate: rifai la calibrazione")
        else:
            return
        if msg != self._side_msg:
            self._side_msg = msg
            self.status.setText(msg)

    def on_frame(self, img, st):
        self.video.show_frame(img, st)
        self.panel.set_state(st)
        self._side_status(st)
        ev = st.get("event")
        if getattr(self, "session", None):
            try:
                self.session.see(st)
            except Exception:           # the diary must never stop a workout
                self.session = None
            if ev == "routine_done":
                self._end_session()
        if st.get("mode") == "posture" and ev == "routine_done" and self._live:
            try:
                path = postura.save(st["report"], HERE)
                if path:
                    self.status.setText(T('Valutazione salvata in {0}').format(os.path.basename(path)))
            except OSError as e:
                self.status.setText(T('Valutazione non salvata: {0}').format(e))
        if ev in JINGLES:
            self.video.celebrate(CONFETTI[ev])
            if self.opt("sounds"):
                play_jingle(ev)
        if self.status.text() == T("Avvio della webcam…"):
            self.status.setText(T("Webcam attiva"))
            self._floor_hint()
        self._main_check(st)

    def _main_check(self, st):
        """Once per start: is the main webcam the one that was chosen? Windows can hand over another
        one (a webcam busy in Camo Studio, numbers changed): its picture is then turned the other way."""
        size = st.get("cam1_size")
        if self._main_checked or not size:
            return
        self._main_checked = True
        name = self.camera_name or T("webcam scelta")
        if self._cam_missing:
            self._warn(T("La {0} non c'è: controlla che sia collegata, poi premi Cambia webcam.").format(self._cam_missing))
            return
        w, h = size
        now = "verticale" if h > w else "orizzontale"
        key = f"orient/{self._cam_id('camera')}"
        saved = str(self.settings.value(key, "") or "")
        if self._learn_orient or (not saved and now == "orizzontale"):
            self._learn_orient = False
            self.settings.setValue(key, now)
            return
        if now != (saved or "orizzontale"):
            self._warn(T('Immagine {0}: forse non è la {1}. Quando la webcam scelta è occupata Windows ne '
                         "può dare un'altra: chiudi l'app che la usa (o sospendi il feed di Camo Studio), "
                         'poi premi Ferma e riavvia la webcam.').format(T(now), name))

    def _warn(self, text):
        self.cam_warn.setText(text)
        self.cam_warn.show()

    def on_ended(self, msg):
        rec = self.worker.rec_path if self.worker else None
        self.worker = None
        self._buttons(False)
        self._end_session()
        if msg == "Impossibile aprire la webcam":
            # often only busy for a moment: keep the choice, it changes only when the person picks another
            msg = (T("La webcam non si apre: forse la sta usando un'altra app o un'altra finestra di Motion Coach. "
                   "Chiudila e premi Avvia webcam, oppure Cambia webcam"))
        self.status.setText(msg or (T('Video salvato in {0}').format(os.path.relpath(rec, HERE)) if rec else T("Video finito")))
        self.video.video_ended()

    def closeEvent(self, e):
        self.stop()
        super().closeEvent(e)


def app_settings():
    """Where the choices are kept: the Windows registry, or the ini file named in MOTION_COACH_SETTINGS
    (the tests use one of their own, so they never touch the person's settings)."""
    ini = os.environ.get("MOTION_COACH_SETTINGS")
    return QSettings(ini, QSettings.Format.IniFormat) if ini else QSettings("PushPressCoach", "PushPressCoach")


def _log_crash(kind, err, tb):
    """Started without a console, so an error would vanish: keep it in a file next to the app."""
    import traceback
    with open(os.path.join(HERE, "errore.log"), "a", encoding="utf-8") as f:
        f.write(f"\n--- {datetime.now():%Y-%m-%d %H:%M:%S}\n" + "".join(traceback.format_exception(kind, err, tb)))
    sys.__excepthook__(kind, err, tb)


def _refresh_shortcut_icon(settings, icon):
    """Windows keeps showing an old picture for the Desktop shortcut: ask it to redraw when the icon file is new."""
    mark = f"{HERE}|{int(os.path.getmtime(icon)) if os.path.exists(icon) else 0}"
    if settings.value("icon_shown_for") == mark:
        return
    try:
        import ctypes
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x1000, None, None)   # SHCNE_ASSOCCHANGED, SHCNF_FLUSH
        settings.setValue("icon_shown_for", mark)
    except Exception:  # noqa: BLE001 - cosmetic only
        pass


def self_check():
    """`--verifica`: tries, without opening the window, what a new PC could be missing (tracking models,
    webcam) and writes the result to verifica.txt next to the app. Used to test the packed version."""
    lines = [T('Motion Coach, verifica del {0:%Y-%m-%d %H:%M}').format(datetime.now())]

    def track(model, make):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        with open(model, "rb") as f:
            lm = make(vision, BaseOptions(model_asset_buffer=f.read()))
        lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((360, 640, 3), np.uint8)), 0)
        lm.close()
        return "funziona"

    def cameras():
        found = []
        for i in range(4):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
            cap.release()
        return T('{0} trovate').format(len(found)) if found else T("nessuna trovata")

    steps = [
        (T("Tracking del corpo"), lambda: track(MODEL, lambda v, base: v.PoseLandmarker.create_from_options(
            v.PoseLandmarkerOptions(base_options=base, running_mode=v.RunningMode.VIDEO, num_poses=1)))),
        (T("Tracking del viso"), lambda: track(FACE_MODEL, lambda v, base: v.FaceLandmarker.create_from_options(
            v.FaceLandmarkerOptions(base_options=base, running_mode=v.RunningMode.VIDEO, num_faces=1)))),
        (T("Webcam"), cameras),
    ]
    ok = True
    for name, fn in steps:
        try:
            lines.append(f"{name}: {fn()}")
        except Exception as e:  # noqa: BLE001 - the point is to report whatever goes wrong
            ok = False
            lines.append(T('{0}: errore, {1!r}').format(name, e))
    with open(os.path.join(HERE, "verifica.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0 if ok else 1


def main():
    sys.excepthook = _log_crash
    if "--verifica" in sys.argv:
        sys.exit(self_check())
    if sys.platform == "win32":
        try:        # own taskbar button and icon instead of the generic Python one
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MotionCoach.App")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication(sys.argv)
    icon = os.path.join(RES, "icona.ico")
    if os.path.exists(icon):
        app.setWindowIcon(QIcon(icon))
    win = MainWindow()
    win.show()
    if sys.platform == "win32" and not FROZEN:
        _refresh_shortcut_icon(app_settings(), icon)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
