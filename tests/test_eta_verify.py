import os
import shutil
import sys
import tempfile
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_eta_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

real = sys.stdout
from PyQt5.QtWidgets import QApplication, QMessageBox
app = QApplication(sys.argv)

from gui_muter import MovieMuterUI

ui = MovieMuterUI()
ui.task_start_time = time.time()

results = []

def check(name, cond, detail=""):
    results.append("%s: %s %s" % ("PASS" if cond else "FAIL", name, detail))

try:
    # --- 1. DURATION resets ETA state ---
    ui._eta_rate = 99.0
    ui._encode_start = (1, 2)
    ui._out_time_start = (1, 2)
    ui.handle_log_line("[DURATION] 7200")
    check("duration_resets_eta", ui._eta_rate is None and ui._encode_start is None and ui._out_time_start is None)

    # --- 2. small progress steps build a rate ---
    ui.handle_log_line("[PROGRESS] 2")
    time.sleep(0.6)
    ui.handle_log_line("[PROGRESS] 4")
    check("ema_rate_built", ui._eta_rate is not None and ui._eta_rate > 0, "rate=%r" % ui._eta_rate)
    check("remaining_positive", ui.remaining_seconds > 0, "rem=%d" % ui.remaining_seconds)

    # --- 3. phase jump 4 -> 75 clears the rate, no wild ETA ---
    ui.handle_log_line("[PROGRESS] 75")
    check("phase_jump_clears_rate", ui._eta_rate is None)
    check("eta_cleared_at_75", ui.remaining_seconds == 0)

    # --- 4. corrected byte-based encode ETA (divides by ds, not current_size!) ---
    ui.handle_log_line("[ORIGINAL_SIZE] 1000")
    ui.handle_log_line("[CURRENT_SIZE] 100")
    check("encode_start_set", ui._encode_start is not None)
    ui._encode_start = (time.time() - 50.0, 100.0)
    ui.handle_log_line("[CURRENT_SIZE] 150")
    # ds = 50 MB in 50s -> 1 MB/s -> remaining 850 MB -> ~850s!
    check("bytes_eta_850ish", 840 <= ui.remaining_seconds <= 865, "rem=%d" % ui.remaining_seconds)

    # --- 4b. exact FFmpeg [OUT_TIME] ETA ---
    ui.handle_log_line("[DURATION] 1000")
    ui.handle_log_line("[OUT_TIME] 100.0")
    ui._out_time_start = (time.time() - 20.0, 100.0)
    ui.handle_log_line("[OUT_TIME] 300.0")
    # dm = 200s in 20s -> 10x realtime -> remaining 700s -> ~70s!
    check("out_time_eta_70ish", 65 <= ui.remaining_seconds <= 75, "rem=%d" % ui.remaining_seconds)

    # --- 5. tick_eta fallback label during AI phase ---
    ui.remaining_seconds = 0
    ui.progress_bar.setValue(15)
    ui.btn_run.setEnabled(False)
    ui.tick_eta()
    check("ai_phase_label", "analyzing" in ui.size_label.text(), "-> %r" % ui.size_label.text())

    # --- 6. FOUND, inflected, fuzzy, & [MUTE_JSON] parsing + dedupe ---
    ui.applied_mutes = []
    ui.handle_log_line("FOUND: 'test' at 5.0s to 6.0s")
    ui.handle_log_line("FOUND: 'test' at 5.0s to 6.0s")
    ui.handle_log_line("FOUND: 'fucking' (form of 'fuck') at 9.0s to 10.0s")
    ui.handle_log_line("FUZZY MATCH: 'sheit' ~ 'shit' at 14.0s to 15.0s")
    ui.handle_log_line('[MUTE_JSON] {"word": "shit", "start": 14.0, "end": 15.0}')
    check("found_inflected_fuzzy_deduped", len(ui.applied_mutes) == 3, "mutes=%r" % ui.applied_mutes)

    # --- 7. custom-mute FOUND format parses ---
    ui.applied_mutes = []
    ui.handle_log_line("Using 2 custom/edited mutes directly.")
    ui.handle_log_line("FOUND: 'fucking' at 194.35s to 195.08s")
    check("custom_found_parses", len(ui.applied_mutes) == 1 and ui.applied_mutes[0]["start"] == 194.35)

    # --- 8. process_finished reopens verify after reapply ---
    opened = []
    ui.open_verify_window = lambda: opened.append(True)
    ui.send_discord_notification = lambda *a, **k: None
    ui.word_counts = {}
    ui.selected_words = {"test"}
    ui.final_output_path = r"C:\fake\out.mkv"
    ui.current_movie_path = r"C:\fake\src.mkv"
    ui.is_series_mode = False
    ui.is_batch_mode = False
    ui._reopen_verify_after = True
    ui.btn_run.setEnabled(False)
    ui.eta_timer.stop()
    ui.process_finished(0)
    deadline = time.time() + 2.0
    while time.time() < deadline and not opened:
        app.processEvents()
        time.sleep(0.05)
    check("reapply_reopens_verify", len(opened) == 1, "opened=%r" % opened)
    check("flag_cleared", ui._reopen_verify_after is False)

    # --- 9. normal finish keeps subtitles offer path (no reopen) ---
    opened.clear()
    ui._reopen_verify_after = False
    orig_exec = QMessageBox.exec_
    QMessageBox.exec_ = lambda self: 0
    try:
        ui.process_finished(0)
        app.processEvents()
    finally:
        QMessageBox.exec_ = orig_exec
    check("normal_finish_no_reopen", len(opened) == 0)
finally:
    ui.close()
    shutil.rmtree(_ISO_APPDATA, ignore_errors=True)

real.write("\n".join(results) + "\nLOGIC TEST DONE\n")
real.flush()
sys.exit(1 if any(r.startswith("FAIL:") for r in results) else 0)
