"""Headless update checker & verified GitHub Release downloader for MovieMuter Pro."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

import engine_shared

GITHUB_RELEASE_API_URL = "https://api.github.com/repos/Brandonworldwid/MovieMuter/releases/latest"
GITHUB_RELEASES_PAGE_URL = "https://github.com/Brandonworldwid/MovieMuter/releases/latest"
GITHUB_RAW_VERSION_URL = "https://raw.githubusercontent.com/Brandonworldwid/MovieMuter/main/version.json"
ALLOWED_UPDATE_HOSTS = {
    "github.com",
    "api.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
}


def get_installed_version():
    """Read the version next to the running app (UTF-8 safe)."""
    try:
        if getattr(sys, "frozen", False):
            candidates = [
                os.path.join(os.path.dirname(sys.executable), "version.json"),
                os.path.join(getattr(sys, "_MEIPASS", ""), "version.json"),
            ]
        else:
            candidates = []
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "version.json"))
        for vfile in candidates:
            if vfile and os.path.isfile(vfile):
                with open(vfile, "r", encoding="utf-8") as f:
                    v = str(json.load(f).get("version", "")).strip()
                if v:
                    return v
    except Exception:
        pass
    return "0.0"


CURRENT_VERSION = get_installed_version()

# ─── Version comparison (SemVer-safe, trailing-zero normalized, pre-release aware) ─
_VER_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.\-]+))?(?:\+.*)?\s*$")


def _parse_version(v):
    if v is None:
        return None
    m = _VER_RE.match(str(v))
    if not m:
        return None
    nums = [int(x) for x in m.group(1).split(".")]
    pre_raw = m.group(2)
    if pre_raw:
        pre_parts = []
        for tok in re.split(r"[.\-]", pre_raw.lower()):
            if tok.isdigit():
                pre_parts.append((0, int(tok), ""))
            else:
                am = re.match(r"^([a-z]+)(\d+)$", tok)
                if am:
                    pre_parts.append((1, 0, am.group(1)))
                    pre_parts.append((0, int(am.group(2)), ""))
                else:
                    pre_parts.append((1, 0, tok))
        return nums, 0, tuple(pre_parts)
    return nums, 1, ()


def is_newer_version(latest, current):
    """Compare two version strings accurately.

    - Normalizes trailing zeros so '3.0.0' == '3.0'.
    - Pre-releases sort below final releases ('3.0.0-rc1' < '3.0.0').
    - Returns False safely on None or unparseable inputs.
    """
    p_lat = _parse_version(latest)
    p_cur = _parse_version(current)
    if p_lat is None or p_cur is None:
        return False

    lat_nums, lat_final, lat_pre = p_lat
    cur_nums, cur_final, cur_pre = p_cur
    max_len = max(len(lat_nums), len(cur_nums))
    lat_pad = tuple(lat_nums + [0] * (max_len - len(lat_nums)))
    cur_pad = tuple(cur_nums + [0] * (max_len - len(cur_nums)))

    if lat_pad != cur_pad:
        return lat_pad > cur_pad
    if lat_final != cur_final:
        return lat_final > cur_final
    return lat_pre > cur_pre


def _validate_download_url(url):
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme == "https" and (parsed.hostname or "").lower() in ALLOWED_UPDATE_HOSTS
    except Exception:
        return False


def _fetch_github_release_manifest():
    """Check GitHub Releases API (auto-discovers latest tag, Setup.exe, and SHA256SUMS.txt)."""
    req = urllib.request.Request(
        GITHUB_RELEASE_API_URL,
        headers={
            "User-Agent": f"MovieMuter/{CURRENT_VERSION}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=6) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    if not isinstance(rel, dict):
        return None
    tag = str(rel.get("tag_name") or "").strip().lstrip("vV")
    if not tag:
        return None

    exe_url = ""
    sha256_url = ""
    for asset in rel.get("assets") or []:
        name = str(asset.get("name") or "").lower()
        dl = str(asset.get("browser_download_url") or "")
        if name.endswith(".exe") and "setup" in name and not exe_url:
            exe_url = dl
        elif "sha256" in name and name.endswith(".txt") and not sha256_url:
            sha256_url = dl

    expected_sha = ""
    if sha256_url and _validate_download_url(sha256_url):
        try:
            sreq = urllib.request.Request(sha256_url, headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"})
            with urllib.request.urlopen(sreq, timeout=5) as sresp:
                text = sresp.read().decode("utf-8", errors="replace")
            for line in text.splitlines():
                m = re.match(r"^\s*([0-9a-fA-F]{64})\b", line)
                if m and ("moviemuter" in line.lower() or len(text.splitlines()) == 1):
                    expected_sha = m.group(1).lower()
                    break
        except Exception:
            pass

    body = str(rel.get("body") or "").strip()
    return {
        "version": tag,
        "release_date": str(rel.get("published_at") or "")[:10],
        "notes": body[:1200] if body else f"MovieMuter v{tag} release on GitHub",
        "download_url": exe_url,
        "release_url": str(rel.get("html_url") or GITHUB_RELEASES_PAGE_URL),
        "sha256": expected_sha,
        "source": "github",
    }


def check_for_updates():
    """Check GitHub Releases (with raw version.json fallback) for newer versions.

    Returns dict with keys: current_version, latest_version, update_available,
    release_date, notes, download_url, release_url, sha256, error.
    """
    gh_err = ""
    data = None
    try:
        data = _fetch_github_release_manifest()
    except Exception as exc:
        gh_err = str(exc)

    if not data or not data.get("version"):
        try:
            req = urllib.request.Request(
                GITHUB_RAW_VERSION_URL,
                headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw, dict):
                raw.setdefault("release_url", GITHUB_RELEASES_PAGE_URL)
                data = raw
        except Exception as exc:
            return {
                "current_version": CURRENT_VERSION,
                "latest_version": CURRENT_VERSION,
                "update_available": False,
                "error": gh_err or str(exc),
            }

    latest = str(data.get("version") or "").strip()
    return {
        "current_version": CURRENT_VERSION,
        "latest_version": latest or CURRENT_VERSION,
        "update_available": is_newer_version(latest, CURRENT_VERSION),
        "release_date": str(data.get("release_date") or ""),
        "notes": str(data.get("notes") or ""),
        "improvements": list(data.get("improvements") or []),
        "bug_fixes": list(data.get("bug_fixes") or []),
        "download_url": str(data.get("download_url") or ""),
        "release_url": str(data.get("release_url") or GITHUB_RELEASES_PAGE_URL),
        "sha256": str(data.get("sha256") or ""),
        "error": "",
    }


def download_update(url, expected_sha256=None, on_progress=None, is_cancelled=None):
    """Download and verify the update installer into a temp dir.

    Returns (ok: bool, path_or_error: str).
    """
    emit_prog = on_progress or (lambda _p: None)
    cancelled = is_cancelled or (lambda: False)
    expected = (expected_sha256 or "").strip().lower() or None

    if not _validate_download_url(url):
        return False, "Update URL host is not in the trusted allowlist."

    dl_dir = tempfile.mkdtemp(prefix="mm_update_")
    dest_path = os.path.join(dl_dir, "MovieMuter_Setup.exe")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": f"MovieMuter/{CURRENT_VERSION}"})
        hasher = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=30) as resp:
            final_url = resp.geturl()
            if final_url and not _validate_download_url(final_url):
                raise ValueError("Update download redirected to an untrusted host; aborted.")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                raise RuntimeError("Update server returned an HTML page instead of an installer.")

            total = int(resp.headers.get("Content-Length") or 0)
            if total <= 0:
                emit_prog(-1)

            downloaded = 0
            last_pct = -1
            with open(dest_path, "wb") as f:
                while True:
                    if cancelled():
                        raise RuntimeError("Download cancelled by user")
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = min(100, int(downloaded * 100 / total))
                        if pct != last_pct:
                            last_pct = pct
                            emit_prog(pct)

            if total > 0 and downloaded != total:
                raise RuntimeError(f"Incomplete download ({downloaded} of {total} bytes).")

        if not os.path.exists(dest_path) or os.path.getsize(dest_path) <= 100_000:
            raise RuntimeError("Downloaded file is incomplete or corrupted.")
        with open(dest_path, "rb") as f:
            if f.read(2) != b"MZ":
                raise RuntimeError("Downloaded file is not a valid Windows executable (missing MZ header).")
        if expected and hasher.hexdigest().lower() != expected:
            raise RuntimeError("Installer SHA-256 checksum mismatch! Installation aborted for safety.")

        emit_prog(100)
        return True, dest_path
    except Exception as exc:
        shutil.rmtree(dl_dir, ignore_errors=True)
        return False, str(exc)


def launch_installer(installer_path):
    """Stop active workers and launch the downloaded Windows installer."""
    engine_shared.stop_active_process()
    try:
        os.startfile(installer_path)
    except Exception:
        subprocess.Popen([installer_path], shell=False, creationflags=engine_shared.SUBPROCESS_FLAGS)
