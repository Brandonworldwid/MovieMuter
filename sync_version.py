"""Single source of truth for the MovieMuter version: version.json.

Reads version.json and rewrites AppVersion and VersionInfoVersion in
MovieMuter_Setup.iss so the installer, version.json, and in-app version
display can never drift apart.

Usage:
    python sync_version.py            # sync iss -> version.json value
    python sync_version.py --check    # exit 1 if out of sync (no writes)
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VERSION_JSON = os.path.join(ROOT, "version.json")
ISS_FILE = os.path.join(ROOT, "MovieMuter_Setup.iss")


def _to_four_part_version(version_str):
    nums = [int(x) for x in re.findall(r"\d+", str(version_str))[:4]]
    while len(nums) < 4:
        nums.append(0)
    return ".".join(str(n) for n in nums[:4])


def main():
    check_only = "--check" in sys.argv[1:]

    with open(VERSION_JSON, "r", encoding="utf-8") as f:
        version = str(json.load(f).get("version", "")).strip()
    if not version:
        print("ERROR: version.json has no 'version' field")
        return 1

    win_ver = _to_four_part_version(version)

    with open(ISS_FILE, "r", encoding="utf-8", newline="") as f:
        iss_text = f.read()

    new_text, count = re.subn(r"(?m)^AppVersion=[^\r\n]*", f"AppVersion={version}", iss_text)
    if count != 1:
        print(f"ERROR: expected exactly 1 AppVersion= line in MovieMuter_Setup.iss, found {count}")
        return 1

    new_text, v_count = re.subn(r"(?m)^VersionInfoVersion=[^\r\n]*", f"VersionInfoVersion={win_ver}", new_text)
    if v_count > 1:
        print(f"ERROR: expected at most 1 VersionInfoVersion= line in MovieMuter_Setup.iss, found {v_count}")
        return 1

    if new_text == iss_text:
        print(f"In sync: AppVersion={version} (VersionInfoVersion={win_ver})")
        return 0

    if check_only:
        cur = re.search(r"(?m)^AppVersion=[^\r\n]*", iss_text).group(0)
        print(f"OUT OF SYNC: version.json={version} but iss has {cur}")
        return 1

    with open(ISS_FILE, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print(f"Updated MovieMuter_Setup.iss: AppVersion={version}, VersionInfoVersion={win_ver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
