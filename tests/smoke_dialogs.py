import os, sys, traceback
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

real_stdout = sys.stdout

from PyQt5.QtWidgets import QApplication
app = QApplication(sys.argv)

results = []

def attempt(name, fn):
    try:
        obj = fn()
        results.append("OK: %s -> %r" % (name, type(obj).__name__))
        return obj
    except Exception as e:
        results.append("FAIL: %s: %s: %s" % (name, type(e).__name__, e))
        traceback.print_exc(file=real_stdout)
        return None

# import through real modules (gui_muter redirects stdout on UI construction)
from gui_muter import MovieMuterUI, SmartRenamerUI, VerifyMutesWindow
from subtitle_censor_ui import SubtitleCensorUI
from subtitle_ui import SubtitlesTabUI

attempt("SmartRenamerUI", lambda: SmartRenamerUI(None))
attempt("SubtitleCensorUI", lambda: SubtitleCensorUI(None))
attempt("SubtitlesTabUI", lambda: SubtitlesTabUI(None))
attempt("MovieMuterUI", lambda: MovieMuterUI())

def verify():
    return VerifyMutesWindow(None, mutes=[{"word": "test", "start": 1.0, "end": 1.5}], movie_path="")
attempt("VerifyMutesWindow", verify)

real_stdout.write("\n".join(results) + "\nSMOKE TEST DONE\n")
real_stdout.flush()
