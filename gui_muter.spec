# -*- mode: python ; coding: utf-8 -*-
#
# gui_muter.spec — builds THREE executables for MovieMuter Pro v4.0:
#
#   gui_muter.exe         — pywebview (Edge WebView2) + FastAPI desktop shell
#   transcribe_worker.exe — console worker running Whisper in isolation
#   subtitle_worker.exe   — console worker running Whisper for subtitle generation
#
# CUDA DLLs are downloaded on-demand from official PyPI NVIDIA wheels into
# %LOCALAPPDATA%\MovieMuter\cuda_libs.

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

_COMMON_EXCLUDES = [
    'torch', 'torchaudio', 'torchvision', 'demucs',
    'PyQt5', 'PyQt5.QtWidgets', 'PyQt5.QtGui', 'PyQt5.QtCore',
    'setuptools', 'pkg_resources', 'pygments', 'rich', 'typer', 'markdown_it',
    'pytest', 'unittest', 'tkinter', 'matplotlib', 'scipy', 'pandas', 'IPython',
]

_GUI_EXTRA_EXCLUDES = [
    'faster_whisper', 'ctranslate2', 'onnxruntime', 'av',
    'huggingface_hub', 'tokenizers', 'hf_xet', 'ffmpeg',
]


def _strip_stale_vc_dlls(analysis):
    """Strip unhashed system VC++ DLL copies while preserving delvewheel *.libs/."""
    blocked_vc_exact = {
        'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll',
        'msvcp110.dll', 'msvcp120.dll', 'msvcp100.dll',
        'vcruntime140.dll', 'vcruntime140_1.dll',
        'concrt140.dll', 'ucrtbase.dll', 'vcomp140.dll',
    }

    def _keep(entry):
        path_low = entry[0].replace('\\', '/').lower()
        name = path_low.rsplit('/', 1)[-1]
        if '.libs/' in path_low:
            return True
        return name not in blocked_vc_exact

    analysis.binaries = [b for b in analysis.binaries if _keep(b)]
    analysis.datas = [d for d in analysis.datas if _keep(d)]


_FASTER_WHISPER_DATAS = collect_data_files('faster_whisper')
_WEBVIEW_DATAS = (
    collect_data_files('webview')
    + collect_data_files('pythonnet')
    + collect_data_files('clr_loader')
)
_UVICORN_HIDDEN = (
    collect_submodules('uvicorn')
    + collect_submodules('websockets')
    + collect_submodules('clr_loader')
    + collect_submodules('pythonnet')
    + [
        'webview.platforms.winforms',
        'webview.platforms.edgechromium',
        'webview.platforms.win32',
        'webview.platforms.mshtml',
    ]
)

# ── Main desktop app (pywebview + FastAPI) ──────────────────────────────────
a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('version.json', '.'),
        ('demucs_worker.py', 'workers'),
        ('phoneme_aligner_worker.py', 'workers'),
        ('dubbing_worker.py', 'workers'),
        ('sep_models', 'workers/sep_models'),
        ('frontend/dist', 'frontend/dist'),
    ] + _WEBVIEW_DATAS,
    hiddenimports=[
        'backend',
        'backend.api',
        'backend.jobs',
        'backend.native_bridge',
        'backend.routes_scene_guard',
        'backend.routes_tools',
        'backend.routes_trailer',
        'backend.schemas',
        'fastapi',
        'starlette',
        'pydantic',
        'webview',
        'pythonnet',
        'clr_loader',
        'bottle',
        'proxy_tools',
        'audio_clip_extractor',
        'engine_shared',
        'express_mode',
        'sniper_mode',
        'model_manager',
        'cuda_manager',
        'vocal_separator',
        'phoneme_aligner',
        'dubbing_engine',
        'nllb_translator',
        'scene_guard_detectors',
        'scene_guard_engine',
        'scene_guard_render',
        'scene_guard_subs',
        'scene_guard_worker',
        'trailer_planner',
        'trailer_engine',
        'trailer_render',
        'update_checker',
        'smart_renamer',
        'subtitle_censor',
        'subtitle_generator',
        'subtitle_aligner',
        'watch_folder',
        'main_muter',
    ] + _UVICORN_HIDDEN,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_COMMON_EXCLUDES + _GUI_EXTRA_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_stale_vc_dlls(a)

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
        'model_manager',
        'cuda_manager',
        'vocal_separator',
        'nllb_translator',
        'scene_guard_detectors',
        'scene_guard_worker',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_COMMON_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_stale_vc_dlls(worker)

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
    excludes=_COMMON_EXCLUDES,
    noarchive=False,
    optimize=0,
)

_strip_stale_vc_dlls(sub_worker)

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
