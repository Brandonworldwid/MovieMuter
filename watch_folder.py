"""
Watch Folder helpers for MovieMuter Pro (v4.0).

Filters out in-progress downloads (.part, .crdownload, etc.) and already-cleaned
MovieMuter outputs so the background watcher in backend/jobs.py only queues
completed source videos.
"""

import os

import engine_shared

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wmv", ".ts")
IGNORE_EXTS = (".part", ".crdownload", ".tmp", ".download", ".!qb")


def is_watchable_video(file_path):
    """Return True if file_path is a completed video file not already cleaned by MovieMuter."""
    if not file_path or not os.path.isfile(file_path):
        return False
    low = file_path.lower()
    if any(low.endswith(ext) for ext in IGNORE_EXTS):
        return False
    if not low.endswith(VIDEO_EXTS):
        return False
    if engine_shared.is_already_cleaned_filename(file_path):
        return False
    return True
