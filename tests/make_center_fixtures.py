"""Build test fixtures for center-only mute verification."""
import os, subprocess, sys, tempfile

T = os.environ.get("MM_CENTER_FIXTURE_DIR") or os.path.join(tempfile.gettempdir(), "moviemuter_center_fixtures")
os.makedirs(T, exist_ok=True)
CREATE = 0x08000000 if sys.platform == "win32" else 0

def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, creationflags=CREATE)
    if r.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(r.stderr[-3000:])
        sys.exit(1)
    print("ok:", os.path.basename(cmd[-1]) if cmd[-1].endswith((".mkv", ".wav")) else cmd[-1][:60])

BURSTS = "not(between(t,5,6)+between(t,15,16)+between(t,25,26.5))"

# 5.1: FC = 440Hz bursts at 5-6, 15-16, 25-26.5s; other 5 ch = constant pink noise
# (explicit join map so pad order can never scramble channel positions)
run(["ffmpeg", "-y",
     "-f", "lavfi", "-i", "color=c=black:s=64x64:r=5:d=40",
     "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=40:amplitude=0.08:sample_rate=48000",
     "-f", "lavfi", "-i", "sine=frequency=440:duration=40:sample_rate=48000",
     "-filter_complex",
     "[2:a]volume=3.0,volume=0:enable='" + BURSTS + "',aformat=channel_layouts=mono[b];"
     "[1:a]asplit=5[n1][n2][n3][n4][n5];"
     "[n1]aformat=channel_layouts=mono[f1];[n2]aformat=channel_layouts=mono[f2];"
     "[n3]aformat=channel_layouts=mono[f3];[n4]aformat=channel_layouts=mono[f4];"
     "[n5]aformat=channel_layouts=mono[f5];"
     "[f1][f2][b][f3][f4][f5]join=inputs=6:channel_layout=5.1:"
     "map=0.0-FL|1.0-FR|2.0-FC|3.0-LFE|4.0-BL|5.0-BR[a]",
     "-map", "0:v", "-map", "[a]", "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-shortest",
     os.path.join(T, "cm_51.mkv")])

# 5.1(side): same signals, layout renamed
run(["ffmpeg", "-y", "-i", os.path.join(T, "cm_51.mkv"),
     "-filter:a", "pan=5.1(side)|c0=c0|c1=c1|c2=c2|c3=c3|c4=c4|c5=c5",
     "-c:v", "copy", "-c:a", "pcm_s16le", os.path.join(T, "cm_51side.mkv")])

# Stereo: bursts on FL, noise on FR (no center at all)
run(["ffmpeg", "-y",
     "-f", "lavfi", "-i", "color=c=black:s=64x64:r=5:d=40",
     "-f", "lavfi", "-i", "anoisesrc=color=pink:duration=40:amplitude=0.08:sample_rate=48000",
     "-f", "lavfi", "-i", "sine=frequency=440:duration=40:sample_rate=48000",
     "-filter_complex",
     "[2:a]volume=3.0,volume=0:enable='" + BURSTS + "',aformat=channel_layouts=mono[b];"
     "[1:a]aformat=channel_layouts=mono[n];"
     "[b][n]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR[a]",
     "-map", "0:v", "-map", "[a]", "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-shortest",
     os.path.join(T, "cm_stereo.mkv")])

# Two-track: 5.1 main (eng) + stereo secondary (spa), both pcm
run(["ffmpeg", "-y", "-i", os.path.join(T, "cm_51.mkv"), "-i", os.path.join(T, "cm_stereo.mkv"),
     "-map", "0:v", "-map", "0:a", "-map", "1:a",
     "-c:v", "copy", "-c:a", "copy",
     "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=spa",
     os.path.join(T, "cm_2trk.mkv")])

print("FIXTURES DONE")

