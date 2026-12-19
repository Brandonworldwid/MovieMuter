import hashlib
import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from packaging.version import Version

import engine_shared

# Official NVIDIA CUDA 12 / cuDNN 9 redistributable wheels hosted on PyPI
NVIDIA_PYPI_PACKAGES = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
)
ALLOWED_CUDA_HOSTS = {"pypi.org", "files.pythonhosted.org"}
REQUIRED_DLLS = list(engine_shared.REQUIRED_CUDA_DLLS)


def get_search_paths():
    """Returns existing candidate folders where CUDA DLLs might live."""
    return engine_shared.get_cuda_search_paths()


def is_cuda_installed():
    """Checks if ALL required CUDA/cuDNN DLLs exist in any search path."""
    for path in get_search_paths():
        if not os.path.isdir(path):
            continue
        if all(os.path.exists(os.path.join(path, dll)) for dll in REQUIRED_DLLS):
            return True
    return False


def get_cuda_dir():
    """Returns the primary persistent directory for CUDA installations."""
    return os.path.join(engine_shared.get_appdata_dir(), "cuda_libs")


def _validate_cuda_url(url):
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme == "https" and (parsed.hostname or "").lower() in ALLOWED_CUDA_HOSTS
    except Exception:
        return False


def _resolve_pypi_win_wheel(package_name):
    """Query PyPI JSON API for the newest non-yanked win_amd64 wheel of `package_name`.

    Returns dict: {url, sha256, size, filename, version}.
    """
    meta_url = f"https://pypi.org/pypi/{package_name}/json"
    req = urllib.request.Request(
        meta_url,
        headers={
            "User-Agent": "MovieMuter-CUDA-Downloader",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = []
    for ver_str, files in (data.get("releases") or {}).items():
        for fobj in files or []:
            fname = str(fobj.get("filename") or "")
            if (
                fobj.get("packagetype") == "bdist_wheel"
                and "win_amd64" in fname.lower()
                and not fobj.get("yanked", False)
            ):
                dl_url = str(fobj.get("url") or "")
                sha = str((fobj.get("digests") or {}).get("sha256") or "").strip().lower()
                if dl_url and _validate_cuda_url(dl_url) and len(sha) == 64:
                    try:
                        candidates.append((Version(ver_str), {
                            "url": dl_url,
                            "sha256": sha,
                            "size": int(fobj.get("size") or 0),
                            "filename": fname,
                            "version": ver_str,
                        }))
                    except Exception:
                        continue

    if not candidates:
        raise RuntimeError(f"No compatible Windows x64 wheel found on PyPI for {package_name}.")
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _safe_extract_zip(zip_ref, dest_dir, on_progress=None, is_cancelled=None, only_filenames=None):
    """Extract zip safely, blocking ZipSlip path traversal outside dest_dir.

    If `only_filenames` (iterable of lowercase basenames) is provided, only matching
    files are extracted (flattened safely into `dest_dir`).
    """
    dest_real = os.path.realpath(dest_dir)
    want_names = {n.lower() for n in only_filenames} if only_filenames else None
    members = zip_ref.infolist()
    total = max(1, len(members))
    last_pct = -1

    for i, info in enumerate(members):
        if is_cancelled and is_cancelled():
            return False

        if want_names is not None:
            if info.is_dir():
                continue
            base = os.path.basename(info.filename.replace("\\", "/"))
            if base.lower() not in want_names:
                continue
            target_path = os.path.realpath(os.path.join(dest_real, base))
        else:
            target_path = os.path.realpath(os.path.join(dest_real, info.filename))

        if not (target_path == dest_real or target_path.startswith(dest_real + os.sep)):
            raise ValueError(f"Unsafe zip member path blocked: {info.filename}")

        if info.is_dir():
            os.makedirs(target_path, exist_ok=True)
        else:
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            with zip_ref.open(info, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 64)

        pct = int((i + 1) * 100 / total)
        if on_progress and pct != last_pct:
            last_pct = pct
            on_progress(pct)
    return True


try:
    from PyQt5.QtCore import QThread, pyqtSignal
except Exception:
    QThread = object
    pyqtSignal = None


if pyqtSignal is not None:
    class CudaDownloadThread(QThread):
        progress = pyqtSignal(int)
        status = pyqtSignal(str)
        download_finished = pyqtSignal(bool)

        def __init__(self, parent=None, expected_sha256=None):
            super().__init__(parent)
            self.expected_sha256 = expected_sha256

        def run(self):
            work_dir = tempfile.mkdtemp(prefix="mm_cuda_")
            staging_dir = os.path.join(work_dir, "staging")
            os.makedirs(staging_dir, exist_ok=True)
            try:
                cuda_dir = get_cuda_dir()
                print(f"DEBUG: CUDA target directory: {cuda_dir}", flush=True)
                os.makedirs(cuda_dir, exist_ok=True)

                self.status.emit("Resolving official NVIDIA CUDA 12 / cuDNN 9 wheels from PyPI...")
                self.progress.emit(2)
                wheels = []
                for pkg in NVIDIA_PYPI_PACKAGES:
                    if self.isInterruptionRequested():
                        self.download_finished.emit(False)
                        return
                    wheels.append((pkg, _resolve_pypi_win_wheel(pkg)))

                total_all = sum(max(0, w["size"]) for _, w in wheels)
                downloaded_all = 0
                last_pct = -1
                chunk_size = 1024 * 64
                required_lower = {d.lower() for d in REQUIRED_DLLS}

                for idx, (pkg, meta) in enumerate(wheels, 1):
                    if self.isInterruptionRequested():
                        self.download_finished.emit(False)
                        return

                    wheel_path = os.path.join(work_dir, f"{pkg}.whl")
                    pkg_mb = max(1, meta["size"] // (1024 * 1024))
                    self.status.emit(f"[{idx}/{len(wheels)}] Downloading {pkg} v{meta['version']} ({pkg_mb} MB)...")

                    req = urllib.request.Request(
                        meta["url"],
                        headers={"User-Agent": "MovieMuter-CUDA-Downloader"},
                    )
                    hasher = hashlib.sha256()
                    last_mb_reported = -10
                    pkg_downloaded = 0

                    with urllib.request.urlopen(req, timeout=30) as response:
                        final_url = response.geturl()
                        if final_url and not _validate_cuda_url(final_url):
                            raise RuntimeError("CUDA download redirected to an untrusted host.")
                        ctype = (response.info().get("Content-Type") or "").lower()
                        if "text/html" in ctype:
                            raise RuntimeError(f"Unexpected HTML response downloading {pkg}.")

                        expected_len = int(response.info().get("Content-Length") or meta["size"] or -1)
                        with open(wheel_path, "wb") as out_file:
                            while True:
                                if self.isInterruptionRequested():
                                    print("DEBUG: CUDA download interrupted by user", flush=True)
                                    self.download_finished.emit(False)
                                    return

                                chunk = response.read(chunk_size)
                                if not chunk:
                                    break
                                out_file.write(chunk)
                                hasher.update(chunk)
                                pkg_downloaded += len(chunk)
                                downloaded_all += len(chunk)

                                if total_all > 0:
                                    prog = min(88, 2 + int(downloaded_all * 86 / total_all))
                                    if prog != last_pct:
                                        last_pct = prog
                                        self.progress.emit(prog)
                                cur_mb = pkg_downloaded // (1024 * 1024)
                                if cur_mb - last_mb_reported >= 10:
                                    last_mb_reported = cur_mb
                                    self.status.emit(
                                        f"[{idx}/{len(wheels)}] Downloading {pkg}: {cur_mb} MB / {pkg_mb} MB"
                                    )

                        if expected_len > 0 and pkg_downloaded != expected_len:
                            raise RuntimeError(
                                f"Incomplete download for {pkg} ({pkg_downloaded} of {expected_len} bytes)."
                            )

                    actual_hash = hasher.hexdigest().lower()
                    if actual_hash != meta["sha256"]:
                        raise RuntimeError(f"SHA-256 verification failed for {pkg}! Download aborted for safety.")

                    self.status.emit(f"[{idx}/{len(wheels)}] Extracting DLLs from {pkg}...")
                    if not zipfile.is_zipfile(wheel_path):
                        raise RuntimeError(f"Downloaded wheel for {pkg} is not a valid archive.")

                    with zipfile.ZipFile(wheel_path, "r") as zip_ref:
                        ok = _safe_extract_zip(
                            zip_ref,
                            staging_dir,
                            is_cancelled=self.isInterruptionRequested,
                            only_filenames=required_lower,
                        )
                        if not ok:
                            self.download_finished.emit(False)
                            return

                    # Free temp wheel immediately to save disk space
                    try:
                        os.remove(wheel_path)
                    except OSError:
                        pass

                self.progress.emit(92)
                self.status.emit("Verifying CUDA & cuDNN DLL integrity...")

                # Verify all required DLLs exist and have valid Windows PE ('MZ') headers
                found_dlls = {}
                for root, _, files in os.walk(staging_dir):
                    for fn in files:
                        for req_dll in REQUIRED_DLLS:
                            if fn.lower() == req_dll.lower():
                                full_p = os.path.join(root, fn)
                                with open(full_p, "rb") as fcheck:
                                    if fcheck.read(2) != b"MZ":
                                        raise RuntimeError(f"Extracted {req_dll} is not a valid Windows DLL.")
                                found_dlls[req_dll] = full_p

                missing = [d for d in REQUIRED_DLLS if d not in found_dlls]
                if missing:
                    raise RuntimeError(f"Downloaded NVIDIA wheels are missing required DLLs: {', '.join(missing)}")

                # Atomic copy of verified DLLs into persistent cuda_dir
                for dll_name, src_path in found_dlls.items():
                    dst_path = os.path.join(cuda_dir, dll_name)
                    shutil.copy2(src_path, dst_path + ".tmp")
                    os.replace(dst_path + ".tmp", dst_path)

                print("DEBUG: Official NVIDIA CUDA/cuDNN DLL installation verified & complete", flush=True)
                self.progress.emit(100)
                self.status.emit("CUDA 12 / cuDNN 9 installed successfully!")
                self.download_finished.emit(True)
            except Exception as e:
                print(f"CUDA DOWNLOAD ERROR: {e}", flush=True)
                self.status.emit(f"Error: {str(e)}")
                self.download_finished.emit(False)
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
