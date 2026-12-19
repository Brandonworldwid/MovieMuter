import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

import engine_shared


def _user_agent():
    try:
        import update_checker
        return f"MovieMuter/{update_checker.CURRENT_VERSION}"
    except Exception:
        return "MovieMuter/3.0.1"


def search_tv_show(query):
    """Search for a TV show using the TVMaze API."""
    if not query:
        return None

    try:
        url = f"https://api.tvmaze.com/search/shows?q={urllib.parse.quote(query)}"
        req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        if data and len(data) > 0:
            show = data[0]["show"]
            year = ""
            if show.get("premiered"):
                year = show["premiered"].split("-")[0]

            poster = ""
            if show.get("image") and show["image"].get("medium"):
                poster = show["image"]["medium"]

            externals = show.get("externals") or {}
            imdb_id = (externals.get("imdb") or "").strip()
            tvdb_id = externals.get("thetvdb")
            resolved_id = imdb_id or (str(tvdb_id).strip() if tvdb_id else "")

            return {
                "id": resolved_id,
                "tvmaze_id": show["id"],
                "name": show["name"],
                "year": year,
                "poster": poster,
            }
        return None
    except Exception as e:
        print(f"Error searching TV show: {e}")
        return None


def get_episodes(show_id):
    """Get all episodes for a given TVMaze show ID. Returns {(season, episode): title}."""
    try:
        url = f"https://api.tvmaze.com/shows/{show_id}/episodes"
        req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))

        episodes_map = {}
        for ep in data:
            season = ep.get("season")
            number = ep.get("number")
            name = ep.get("name")
            if season is not None and number is not None:
                episodes_map[(season, number)] = name
        return episodes_map
    except Exception as e:
        print(f"Error fetching episodes: {e}")
        return {}


_COMMON_RESOLUTIONS = {
    (1920, 1080), (1280, 720), (3840, 2160), (720, 480), (720, 576),
    (2560, 1440), (640, 480), (640, 360), (854, 480),
}


def parse_episode_from_filename(filename, target_season=None):
    """Extracts (season, episode) from a filename without matching resolutions (1920x1080),
    audio codecs (AAC2.0, AC3, HDR10, AV1, MP4), or words ending in 'e' (Type2, Phase2).
    """
    base, _ = os.path.splitext(os.path.basename(filename))

    # 1. Explicit S01E01 / S01Ep01 / S01.E01 / S01 - E01
    match = re.search(r"(?:^|[\s._\-\[\(])[sS](\d{1,2})[\s.\-_]*[eE][pP]?(\d{1,3})(?!\d)", base)
    if match:
        return int(match.group(1)), int(match.group(2))

    # 2. Explicit 1x01 format (bounded, excluding video resolutions like 1920x1080)
    for m in re.finditer(r"(?:^|[\s._\-\[\(])(\d{1,2})[xX](\d{1,3})(?!\d)", base):
        s_num, e_num = int(m.group(1)), int(m.group(2))
        if (s_num, e_num) not in _COMMON_RESOLUTIONS:
            return s_num, e_num

    # 3. "Season 1 Episode 1"
    match = re.search(r"\bseason\s*(\d{1,2})\s*episode\s*(\d{1,3})\b", base, re.IGNORECASE)
    if match:
        return int(match.group(1)), int(match.group(2))

    # 4. Target-season fallbacks
    if target_season is not None:
        # Bounded E04 / Ep04 / Episode 04 (never matches Type2, Phase2, HE265, RE2024)
        match = re.search(r"(?:^|[\s._\-\[\(])(?:ep|episode|e)[\s._\-]*(\d{1,3})(?!\d)", base, re.IGNORECASE)
        if match:
            return target_season, int(match.group(1))

        # Strip technical tokens (resolutions, codecs, audio layouts, years) before standalone number search
        temp_name = re.sub(r"\[[^\]]*\]|\{[^}]*\}", " ", base)
        temp_name = re.sub(r"\b(?:19|20)\d{2}\b", " ", temp_name)
        temp_name = re.sub(r"\b\d{3,4}x\d{3,4}\b", " ", temp_name, flags=re.IGNORECASE)
        temp_name = re.sub(r"\b\d{3,4}p\b", " ", temp_name, flags=re.IGNORECASE)
        temp_name = re.sub(r"\b(?:aac|ddp?|ac|eac|dts|mp|av|h\.?|x|hdr|sdr|v)[\s.\-]?\d+(?:\.\d+)?\b", " ", temp_name, flags=re.IGNORECASE)
        temp_name = re.sub(r"\b[257]\.[01]\b", " ", temp_name)
        temp_name = re.sub(r"\b\d+bit\b|\b[48]k\b", " ", temp_name, flags=re.IGNORECASE)

        matches = list(re.finditer(r"(?:^|[\s._\-\[\(])(\d{1,3})(?=$|[\s._\-\]\)])", temp_name))
        if matches:
            return target_season, int(matches[-1].group(1))

    return None, None


def _search_movie_itunes(query):
    """Reliable fallback using Apple's public iTunes Search API (no API key required)."""
    try:
        url = (
            "https://itunes.apple.com/search?"
            f"term={urllib.parse.quote(query)}&media=movie&entity=movie&limit=8"
        )
        req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
        with urllib.request.urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))
        results = []
        for item in data.get("results") or []:
            title = item.get("trackName")
            release = str(item.get("releaseDate") or "")
            year = release[:4] if len(release) >= 4 and release[:4].isdigit() else ""
            poster = (item.get("artworkUrl100") or "").replace("100x100bb", "600x600bb")
            if title:
                results.append({
                    "id": "",
                    "name": title,
                    "year": year,
                    "poster": poster,
                })
        return results
    except Exception as e:
        print(f"iTunes fallback movie search failed: {e}")
        return []


def search_movie(query):
    """Search for a movie using the public IMDb-proxy API with automatic iTunes fallback."""
    if not query:
        return []

    try:
        url = f"https://imdb.iamidiotareyoutoo.com/search?q={urllib.parse.quote(query)}"
        req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
        with urllib.request.urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))

        results = []
        if data.get("ok") and isinstance(data.get("description"), list):
            for item in data["description"]:
                title = item.get("#TITLE")
                year = item.get("#YEAR")
                imdb_id = item.get("#IMDB_ID") or ""
                poster = item.get("#IMG_POSTER", "")
                if title:
                    results.append({
                        "id": str(imdb_id).strip(),
                        "name": title,
                        "year": str(year) if year else "",
                        "poster": poster,
                    })
        if results:
            return results
    except Exception as e:
        print(f"IMDb proxy movie search failed ({e}); trying iTunes fallback...")

    return _search_movie_itunes(query)


def clean_movie_filename_for_search(filename):
    """Strips file extension, tags, and technical release terms to extract (cleaned_title, year_str).

    Handles 'Inception (2010).mkv', '1917 (2019).mkv', '2001 A Space Odyssey (1968).mkv',
    and 'Uncut Gems (2019).mkv' cleanly without leaving dangling '(' or emptying titles.
    """
    base, _ = os.path.splitext(os.path.basename(filename))

    # Strip MovieMuter/IMDb/edition tags first
    name = re.sub(r"\[(?:MovieMuterID|imdbid|tmdbid|tvdbid)-[^\]]*\]", " ", base, flags=re.IGNORECASE)
    name = re.sub(r"\{edition-[^}]*\}", " ", name, flags=re.IGNORECASE)

    # Replace dots and underscores with spaces; keep intra-word hyphens
    name = re.sub(r"[._]+", " ", name)
    name = re.sub(r"\s+-\s+|\s+-|-\s+", " ", name)

    # Find ALL plausible years (1900-2099); pick the LAST one that leaves non-empty title before it
    year = ""
    title_part = name
    year_matches = list(re.finditer(r"[\(\[\{]?\b((?:19|20)\d{2})\b[\)\]\}]?", name))
    for m in reversed(year_matches):
        before = re.sub(r"[\s(\[{)\]}]+", " ", name[: m.start()]).strip()
        if before:
            year = m.group(1)
            title_part = name[: m.start()]
            break

    # Strip unambiguous technical/release noise (NOT ordinary title words like Cut/Dual/Uncut/Vision/Proper)
    noise_patterns = [
        r"\b\d{3,4}p\b", r"\b[48]k\b", r"\buhd\b", r"\bbluray\b", r"\bblu[\s\-]?ray\b",
        r"\bbrrip\b", r"\bbdrip\b", r"\bdvdrip\b", r"\bwebrip\b", r"\bweb[\s\-]?dl\b",
        r"\bhdtv\b", r"\bremux\b", r"\bx26[45]\b", r"\bh\.?26[45]\b", r"\bhevc\b",
        r"\bav1\b", r"\baac\d?(?:\.\d)?\b", r"\bddp?\d?(?:\.\d)?\b", r"\bmp3\b",
        r"\bac3\b", r"\beac3\b", r"\bdts(?:-?hd)?\b", r"\batmos\b", r"\btruehd\b",
        r"\b10bit\b", r"\bhdr10\+?\b", r"\bhdr\b", r"\bdolby[\s\-]?vision\b",
        r"\byify\b", r"\brarbg\b", r"\brarefg\b", r"\bswtyblz\b", r"\b4khdhub(?:\s*com)?\b",
        r"\bmulti\b", r"\brepack\b", r"\bsubbed\b",
    ]
    for pattern in noise_patterns:
        title_part = re.sub(pattern, " ", title_part, flags=re.IGNORECASE)

    # Strip any unmatched or leftover brackets/parentheses (fixes "Inception ("!)
    title_part = re.sub(r"[\(\[\{\)\]\}]", " ", title_part)
    title = " ".join(title_part.split()).strip()
    return title, year


def get_id_tag(info, is_movie=False):
    """Constructs Jellyfin/Plex/Emby metadata ID tag string, safely ignoring None/empty."""
    if not info:
        return ""
    raw_val = info.get("id")
    if raw_val is None:
        return ""
    raw_id = str(raw_val).strip()
    if not raw_id or raw_id.lower() == "none":
        return ""

    if raw_id.startswith("tt"):
        return f" [imdbid-{raw_id}]"
    if raw_id.isdigit():
        return f" [tvdbid-{raw_id}]" if not is_movie else f" [tmdbid-{raw_id}]"
    return f" [imdbid-{raw_id}]"


def generate_folder_name(info, is_movie=False):
    """Generates sanitized Jellyfin/Plex folder name."""
    if not info:
        return ""
    name = engine_shared.sanitize_filename(info.get("name", "Unknown"))
    year_str = f" ({info['year']})" if info.get("year") else ""
    id_tag = get_id_tag(info, is_movie=is_movie)
    return f"{name}{year_str}{id_tag}"


def _extract_extension(original_path):
    """Preserve compound subtitle extensions like '.en.srt' or '.ko.ass'."""
    base_name = os.path.basename(original_path)
    m = re.search(r"(\.[a-z]{2,3}\.(?:srt|vtt|ass|ssa|sub))$", base_name, re.IGNORECASE)
    if m:
        return m.group(1)
    return os.path.splitext(base_name)[1]


def generate_new_name(original_path, show_info, episodes_map=None, target_season=None, is_movie=False):
    """Returns sanitized Jellyfin/Plex filename preserving MovieMuter tags and subtitle language suffixes."""
    if not show_info:
        return None

    year_str = f" ({show_info['year']})" if show_info.get("year") else ""

    if is_movie:
        movie_name = engine_shared.sanitize_filename(show_info.get("name", "Unknown"))
        id_tag = get_id_tag(show_info, is_movie=True)
        base_name = f"{movie_name}{year_str}{id_tag}"
    else:
        season, episode = parse_episode_from_filename(original_path, target_season)
        if season is None or episode is None:
            return None

        show_name = engine_shared.sanitize_filename(show_info.get("name", "Unknown"))
        ep_title = ""
        if episodes_map and (season, episode) in episodes_map:
            clean_ep = engine_shared.sanitize_filename(episodes_map[(season, episode)], max_len=80)
            if clean_ep and clean_ep != "Unknown":
                ep_title = f" - {clean_ep}"

        base_name = f"{show_name}{year_str} - S{season:02d}E{episode:02d}{ep_title}"

    orig_base = os.path.basename(original_path)
    tags = ""
    edition_match = re.search(r"(\{edition-[^\}]+\})", orig_base)
    id_match = re.search(r"(\[MovieMuterID-[^\]]+\])", orig_base)

    if edition_match:
        tags += f" {edition_match.group(1)}"
    if id_match:
        tags += f" {id_match.group(1)}"

    ext = _extract_extension(original_path)
    return f"{base_name}{tags}{ext}"
