import os, sys, json, shutil, tempfile, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

real_stdout = sys.stdout
results = []

def say(msg):
    results.append(msg)

# Isolate AppData so tests never touch real user settings
_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_chk_settings_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

# Read expected version dynamically from version.json (single source of truth)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(_ROOT, "version.json"), "r", encoding="utf-8") as _vf:
    EXPECTED_VERSION = str(json.load(_vf)["version"]).strip()

# --- 1. version lookup: dev path ---
import update_checker
if update_checker.CURRENT_VERSION == EXPECTED_VERSION:
    say(f"OK: dev CURRENT_VERSION={EXPECTED_VERSION}")
else:
    say(f"FAIL: dev CURRENT_VERSION={update_checker.CURRENT_VERSION} (expected {EXPECTED_VERSION})")

# --- 2. version lookup: frozen path (exe dir) ---
d = tempfile.mkdtemp(prefix="mm_frozen_ver_")
try:
    with open(os.path.join(d, "version.json"), "w", encoding="utf-8") as f:
        json.dump({"version": "9.9.0"}, f)
    old = (getattr(sys, "frozen", None), sys.executable, getattr(sys, "_MEIPASS", None))
    try:
        sys.frozen = True
        sys.executable = os.path.join(d, "gui_muter.exe")
        sys._MEIPASS = d
        v = update_checker.get_installed_version()
    finally:
        if old[0] is None:
            del sys.frozen
        else:
            sys.frozen = old[0]
        sys.executable = old[1]
        if old[2] is None:
            del sys._MEIPASS
        else:
            sys._MEIPASS = old[2]
    if v == "9.9.0":
        say("OK: frozen exe-dir version lookup=9.9.0")
    else:
        say(f"FAIL: frozen lookup returned {v!r} (expected '9.9.0')")
except Exception as e:
    say("FAIL: frozen lookup raised %s: %s" % (type(e).__name__, e))
    traceback.print_exc(file=real_stdout)
finally:
    shutil.rmtree(d, ignore_errors=True)

# --- 3. open the real settings dialog offscreen ---
try:
    from PyQt5.QtWidgets import QApplication, QDialog, QScrollArea, QStackedWidget, QGroupBox, QLabel
    app = QApplication(sys.argv)

    from gui_muter import MovieMuterUI

    captured = {}
    def fake_exec(dlg):
        captured["dlg"] = dlg
        return 0
    QDialog.exec_ = fake_exec

    ui = MovieMuterUI()
    ui.open_settings()
    dlg = captured.get("dlg")
    if dlg is None:
        say("FAIL: settings dialog was not created")
    else:
        dlg.show()
        app.processEvents()

        # switch to the "Options & Updates" tab (index 3)
        stacked = dlg.findChild(QStackedWidget)
        stacked.setCurrentIndex(3)
        app.processEvents()

        # locate the scroll area wrapping the Watch Folder group
        watch = None
        for g in dlg.findChildren(QGroupBox):
            if g.title() == "Watch Folder Automation":
                watch = g
                break
        if watch is None:
            say("FAIL: Watch Folder Automation group not found")
        else:
            scroll = watch.parentWidget()
            while scroll is not None and not isinstance(scroll, QScrollArea):
                scroll = scroll.parentWidget()
            if scroll is None:
                say("FAIL: integrations tab content is NOT inside a QScrollArea")
            else:
                vbar = scroll.verticalScrollBar()
                say("scroll max=%d viewport_h=%d watch_h=%d watch_min_h=%d" % (
                    vbar.maximum(), scroll.viewport().height(),
                    watch.height(), watch.minimumSizeHint().height()))
                if vbar.maximum() > 0:
                    say("OK: options tab scrolls (scrollbar range > 0)")
                else:
                    say("FAIL: options tab has no scroll range")
                if watch.height() >= watch.minimumSizeHint().height() - 2:
                    say("OK: watch group is not squashed")
                else:
                    say("FAIL: watch group squashed: h=%d < min=%d" % (
                        watch.height(), watch.minimumSizeHint().height()))

                # scroll to the bottom and confirm the update section is reachable
                vbar.setValue(vbar.maximum())
                app.processEvents()
                for lbl in dlg.findChildren(QLabel):
                    t = lbl.text()
                    if "Current Version" in t:
                        say("version label: %s" % t)
                        if f"v{EXPECTED_VERSION}" in t:
                            say(f"OK: settings shows v{EXPECTED_VERSION}")
                        else:
                            say("FAIL: settings version label = %r" % t)
                # find the update button instead of label text
                from PyQt5.QtWidgets import QPushButton
                update_btn = None
                for b in dlg.findChildren(QPushButton):
                    if "Check for App Updates" in b.text():
                        update_btn = b
                if update_btn is not None:
                    say("OK: update button found (h=%d)" % update_btn.height())
                else:
                    say("FAIL: update button not found")

                out1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_options_tab.png")
                dlg.grab().save(out1)
                say("saved %s" % out1)

        # also grab the AI & Language tab for regression view
        stacked.setCurrentIndex(1)
        app.processEvents()
        out2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_ai_tab.png")
        dlg.grab().save(out2)
        say("saved %s" % out2)

        # bottom label of the dialog
        for lbl in dlg.findChildren(QLabel):
            if lbl.text().startswith("MovieMuter v"):
                say("footer: %s" % lbl.text())
except Exception as e:
    say("FAIL: settings dialog raised %s: %s" % (type(e).__name__, e))
    traceback.print_exc(file=real_stdout)
finally:
    shutil.rmtree(_ISO_APPDATA, ignore_errors=True)

real_stdout.write("\n".join(results) + "\nSETTINGS CHECK DONE\n")
real_stdout.flush()
sys.exit(1 if any(r.startswith("FAIL:") for r in results) else 0)
