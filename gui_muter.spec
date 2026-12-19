# -*- mode: python ; coding: utf-8 -*-
#
# gui_muter.spec — builds THREE executables and collects them together:
#
#   gui_muter.exe         — the windowed GUI (console=False)
#   transcribe_worker.exe — console worker running Whisper in isolation
#   subtitle_worker.exe   — console worker running Whisper for subtitle generation
#
# CUDA DLLs are downloaded on-demand into %LOCALAPPDATA%\MovieMuter\cuda_libs.

from PyInstaller.utils.hooks import collect_data_files

_COMMON_EXCLUDES = [
    'torch', 'torchaudio', 'torchvision', 'demucs',
    'setuptools', 'pkg_resources', 'pygments', 'rich', 'typer', 'click', 'markdown_it',
    'pytest', 'unittest', 'tkinter', 'matplotlib', 'scipy', 'pandas', 'IPython',
]

_GUI_EXTRA_EXCLUDES = [
    'faster_whisper', 'ctranslate2', 'onnxruntime', 'av',
    'huggingface_hub', 'tokenizers', 'hf_xet', 'ffmpeg',
]

_WORKER_EXTRA_EXCLUDES = [
    'PyQt5', 'PyQt5.QtWidgets', 'PyQt5.QtGui', 'PyQt5.QtCore',
]

_UNUSED_QT_BINS = (
    'opengl32sw.dll', 'd3dcompiler_47.dll', 'qt5quick', 'qt5qml',
    'libglesv2.dll', 'libegl.dll', 'qt5network.dll', 'qt5dbus.dll',
    'qt5websockets.dll', 'qt5multimedia', 'qt5sql', 'qt5xml', 'qt5svg',
    'qt5bluetooth', 'qt5location', 'qt5positioning', 'qt5sensors',
    'qt5serialport', 'qt5test', 'qt5webchannel', 'qt5winextras',
)


def _strip_bloat_and_stale_dlls(analysis, strip_qt=False):
    """Strip ancient unhashed VC++ runtime copies (PyQt5 ships v14.26 which crashes on
    modern Windows) and optionally strip unused Qt5 QML/Quick/OpenGL bloat.

    CRITICAL: Only match EXACT unhashed runtime DLL filenames — NEVER strip
    delvewheel-hashed private runtimes like numpy.libs/msvcp140-<hash>.dll!
    """
    blocked_vc_exact = {
        'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
        'msvcp110.dll', 'msvcp120.dll', 'msvcp100.dll',
        'vcruntime140.dll', 'vcruntime140_1.dll',
        'concrt140.dll', 'ucrtbase.dll', 'vcomp140.dll',
    }

    def _is_blocked_vc(path_low, name):
        # Never touch wheel-private *.libs/ directories (numpy.libs, av.libs, etc.)
        if '.libs/' in path_low:
            return False
        return name in blocked_vc_exact

    def keep_bin(entry):
        path_low = entry[0].replace('\\', '/').lower()
        name = path_low.rsplit('/', 1)[-1]
        if _is_blocked_vc(path_low, name):
            return False
        if strip_qt and any(name.startswith(p) for p in _UNUSED_QT_BINS):
            return False
        return True

    def keep_data(entry):
        path_low = entry[0].replace('\\', '/').lower()
        name = path_low.rsplit('/', 1)[-1]
        if _is_blocked_vc(path_low, name):
            return False
        if strip_qt and ('pyqt5/qt5/translations/' in path_low or 'pyqt5/qt5/qml/' in path_low):
            return False
        return True

    analysis.binaries = [b for b in analysis.binaries if keep_bin(b)]
    analysis.datas = [d for d in analysis.datas if keep_data(d)]


_FASTER_WHISPER_DATAS = collect_data_files('faster_whisper')

# ── Main GUI application ────────────────────────────────────────────────────
a = Analysis(
    ['gui_muter.py'],
    pathex=[],
    binaries=[],
    datas=[('version.json', '.'), ('demucs_worker.py', 'workers')],
    hiddenimports=['PyQt5.sip'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_COMMON_EXCLUDES + _GUI_EXTRA_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_bloat_and_stale_dlls(a, strip_qt=True)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='gui_muter',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['Logo.ico'],
)

# ── Transcription worker (console-mode exe) ─────────────────────────────────
worker = Analysis(
    ['step2_transcribe.py'],
    pathex=[],
    binaries=[],
    datas=_FASTER_WHISPER_DATAS,
    hiddenimports=[
        'faster_whisper',
        'ctranslate2',
        'onnxruntime',
        'huggingface_hub',
        'tokenizers',
        'numpy',
        'av',
        'engine_shared',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_COMMON_EXCLUDES + _WORKER_EXTRA_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_bloat_and_stale_dlls(worker, strip_qt=False)

worker_pyz = PYZ(worker.pure)

worker_exe = EXE(
    worker_pyz,
    worker.scripts,
    [],
    exclude_binaries=True,
    name='transcribe_worker',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

# ── Subtitle worker (console-mode exe) ──────────────────────────────────────
sub_worker = Analysis(
    ['subtitle_worker.py'],
    pathex=[],
    binaries=[],
    datas=_FASTER_WHISPER_DATAS,
    hiddenimports=[
        'faster_whisper',
        'ctranslate2',
        'onnxruntime',
        'huggingface_hub',
        'tokenizers',
        'numpy',
        'av',
        'subtitle_generator',
        'engine_shared',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_COMMON_EXCLUDES + _WORKER_EXTRA_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_bloat_and_stale_dlls(sub_worker, strip_qt=False)

sub_worker_pyz = PYZ(sub_worker.pure)

sub_worker_exe = EXE(
    sub_worker_pyz,
    sub_worker.scripts,
    [],
    exclude_binaries=True,
    name='subtitle_worker',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

# ── Collect all three exes into one dist folder ─────────────────────────────
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    worker_exe,
    worker.binaries,
    worker.datas,
    sub_worker_exe,
    sub_worker.binaries,
    sub_worker.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='gui_muter',
)
