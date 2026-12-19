import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5.QtWidgets import QApplication
app = QApplication(sys.argv)

real = sys.stdout
from gui_muter import MovieMuterUI
ui = MovieMuterUI()
ui.resize(1280, 800)
ui.show()
app.processEvents()

# sanity: group is in the right panel, not the left
vt = ui.version_tracks_group
print("version_tracks_group pos in window:", vt.x(), vt.y(), file=real)
print("log_box pos/height:", ui.log_box.x(), ui.log_box.y(), ui.log_box.maximumHeight(), file=real)
print("preset_combo pos:", ui.preset_combo.x(), ui.preset_combo.y(), file=real)
print("media_card pos:", ui.media_card.x(), ui.media_card.y(), file=real)
print("stats_group pos:", ui.stats_group.x(), ui.stats_group.y(), file=real)

img = ui.grab()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main_window_layout.png")
img.save(out)
print("saved", out, file=real)
ui.close()
