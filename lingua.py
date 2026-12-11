"""The language of the app: English or Italian.

Every text the app shows is written in Italian in the code and passes through T(): in English it
comes back from the catalog in lingua_en.py, in Italian it stays as it is. A text missing from the
catalog stays Italian rather than breaking anything.

The language is chosen in the settings (key "language") and read once at start: the exercise texts
are built when the modules load, so a change takes effect at the next start.
MOTION_COACH_LANG ("en" or "it") overrides the setting: the tests run in Italian with it.
"""
import os

LANGS = {"en": "English", "it": "Italiano"}
DEFAULT = "en"


def settings():
    """Where the choices are kept: the Windows registry, or the ini file named in MOTION_COACH_SETTINGS."""
    from PySide6.QtCore import QSettings
    ini = os.environ.get("MOTION_COACH_SETTINGS")
    return QSettings(ini, QSettings.Format.IniFormat) if ini else QSettings("PushPressCoach", "PushPressCoach")


def _pick():
    env = os.environ.get("MOTION_COACH_LANG", "")
    if env in LANGS:
        return env
    try:
        value = settings().value("language", "")
    except Exception:  # noqa: BLE001 - no settings yet: the default
        value = ""
    return value if value in LANGS else DEFAULT


LANG = _pick()
_EN = None


def T(text):
    """The text in the app's language."""
    global _EN
    if LANG == "it" or not isinstance(text, str):
        return text
    if _EN is None:
        from lingua_en import EN
        _EN = EN
    return _EN.get(text, text)
