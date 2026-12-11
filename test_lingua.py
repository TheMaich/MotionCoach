"""The English catalog against the code: every text passed to T() has an English version, with the
same placeholders, and the app starts and draws in English.

    python test_lingua.py            checks only
    python test_lingua.py --missing  lists the texts without English
"""
import os as _os, tempfile as _tempfile
# the tests keep their choices in a file of their own: the person's settings stay untouched
_os.environ["MOTION_COACH_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(), "impostazioni.ini")
_os.environ["MOTION_COACH_LANG"] = "en"
import ast
import json
import os
import re
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = [f for f in sorted(os.listdir(HERE)) if f.endswith(".py") and not f.startswith(("test_", "lingua"))]
FAILS = []


def check(name, ok, info=""):
    print(("ok  " if ok else "NO  ") + name, info)
    if not ok:
        FAILS.append(name)


def texts():
    """Every constant text passed to T() in the app's code: {text: "file:line"}."""
    found = {}
    for f in SOURCES:
        tree = ast.parse(open(os.path.join(HERE, f), encoding="utf-8").read())
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "T" and n.args and \
                    isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                found.setdefault(n.args[0].value, f"{f}:{n.lineno}")
    return found


def fields(s):
    return sorted((f or "", spec or "", conv or "") for _, f, spec, conv in string.Formatter().parse(s) if f is not None)


def test_catalog():
    from lingua_en import EN
    used = texts()
    missing = {k: v for k, v in used.items() if k not in EN}
    if "--missing" in sys.argv:
        json.dump(missing, sys.stdout, ensure_ascii=False, indent=1)
        print()
    check("ogni testo ha l'inglese", not missing, f"{len(used)} testi, mancano {len(missing)}: "
          + ", ".join(list(missing)[:5]))
    bad = [k for k, v in EN.items() if fields(k) != fields(v)]
    check("segnaposto uguali", not bad, ", ".join(bad[:5]))
    spaces = [k for k, v in EN.items() if (k[:1] == " ") != (v[:1] == " ") or (k[-1:] == " ") != (v[-1:] == " ")]
    check("spazi iniziali e finali uguali", not spaces, ", ".join(repr(k) for k in spaces[:5]))
    arrows = [v for v in EN.values() if re.search(r"[→←·]|->", v)]
    check("niente frecce e punti centrali", not arrows, ", ".join(arrows[:5]))


def test_english_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    qa = QApplication.instance() or QApplication(sys.argv)
    import app as A
    import lingua
    check("lingua inglese", lingua.LANG == "en")
    win = A.MainWindow()
    win.show()
    qa.processEvents()
    check("pulsanti in inglese", win.btn_cam.text() == "Start webcam", win.btn_cam.text())
    d = A.SettingsDialog(win)
    d.show()
    qa.processEvents()
    check("impostazioni in inglese", d.windowTitle() == "Settings", d.windowTitle())
    d.close()
    win.close()


if __name__ == "__main__":
    print("lingua:")
    test_catalog()
    test_english_app()
    print("FALLITI:", ", ".join(FAILS) if FAILS else "nessuno")
    sys.exit(1 if FAILS else 0)
