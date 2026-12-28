"""Headless smoke & integration tests for the MovieMuter Pro v4.0 FastAPI backend."""

import json
import os
import shutil
import subprocess
import sys
import tempfile

# Isolate APPDATA before importing engine modules
_ISO_APPDATA = tempfile.mkdtemp(prefix="mm_api_test_")
os.environ["LOCALAPPDATA"] = _ISO_APPDATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi.testclient import TestClient  # noqa: E402
import engine_shared  # noqa: E402
from backend.api import create_app  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS: {name}")
    else:
        FAIL += 1
        print(f"FAIL: {name}" + (f" ({detail})" if detail else ""))


def main():
    work = tempfile.mkdtemp(prefix="mm_api_work_")
    try:
        token = "test-secret-token-123"
        app = create_app(frontend_dist=os.path.join(work, "missing_dist"), auth_token=token)
        headers = {"X-MM-Token": token}

        with TestClient(app) as client:
            # 1. Auth enforcement
            r_unauth = client.get("/api/health")
            check("api_rejects_missing_token", r_unauth.status_code == 401, f"status={r_unauth.status_code}")

            r_bad = client.get("/api/health", headers={"X-MM-Token": "wrong"})
            check("api_rejects_wrong_token", r_bad.status_code == 401, f"status={r_bad.status_code}")

            # 2. Health endpoint
            r_health = client.get("/api/health", headers=headers)
            check("health_ok", r_health.status_code == 200 and "version" in r_health.json(), str(r_health.text))

            # 3. Settings & presets CRUD
            r_set = client.get("/api/settings", headers=headers)
            check("settings_get_ok", r_set.status_code == 200 and "Clean" in r_set.json()["presets"])

            r_put = client.put("/api/settings", headers=headers, json={"updates": {"mute_mode": "reverse", "fuzzy_threshold": 0.85}})
            check("settings_put_ok", r_put.status_code == 200 and r_put.json()["settings"]["mute_mode"] == "reverse")

            r_ps = client.post("/api/settings/presets", headers=headers, json={"name": "FamilyTest", "words": ["damn", "hell"]})
            check("preset_create_ok", r_ps.status_code == 200)
            r_set2 = client.get("/api/settings", headers=headers)
            check("preset_listed", r_set2.json()["presets"].get("FamilyTest") == ["damn", "hell"])

            r_pd = client.delete("/api/settings/presets/FamilyTest", headers=headers)
            check("preset_delete_ok", r_pd.status_code == 200)
            r_pb = client.delete("/api/settings/presets/Clean", headers=headers)
            check("builtin_preset_protected", r_pb.status_code == 400)

            # 4. WebSocket snapshot + auth
            with client.websocket_connect(f"/ws/events?token={token}") as ws:
                snap = ws.receive_json()
                check("ws_sends_snapshot", snap.get("type") == "snapshot" and "busy" in snap, str(snap))

            try:
                with client.websocket_connect("/ws/events"):
                    check("ws_rejects_missing_token", False)
            except Exception:
                check("ws_rejects_missing_token", True)

            # 5. Synthetic media probe, scan & clip extraction
            ffmpeg = engine_shared.resolve_ffmpeg()
            src_mkv = os.path.join(work, "Sample.Movie.2026.1080p.mkv")
            subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=3",
                    "-f", "lavfi", "-i", "sine=f=440:d=3",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", src_mkv,
                ],
                check=True,
                creationflags=engine_shared.SUBPROCESS_FLAGS,
            )

            r_probe = client.post("/api/media/probe", headers=headers, json={"path": src_mkv})
            check("media_probe_ok", r_probe.status_code == 200 and len(r_probe.json()["audio_tracks"]) == 1, str(r_probe.text))

            r_scan = client.post("/api/media/scan", headers=headers, json={"folder": work})
            check("media_scan_finds_mkv", r_scan.status_code == 200 and src_mkv in r_scan.json()["files"])

            r_clip = client.get(
                "/api/verify/clip",
                headers=headers,
                params={"path": src_mkv, "start": 0.2, "end": 1.4, "audio_index": 0},
            )
            check(
                "verify_clip_returns_wav",
                r_clip.status_code == 200 and r_clip.headers.get("content-type", "").startswith("audio/wav") and r_clip.content[:4] == b"RIFF",
                f"status={r_clip.status_code}, len={len(r_clip.content)}",
            )

            # 6. Transcript search
            mid = engine_shared.get_movie_id(src_mkv)
            tpath = os.path.join(engine_shared.get_timestamps_dir(), f"{mid}.json")
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        {"word": "Hello", "start": 0.1, "end": 0.4},
                        {"word": "what", "start": 0.5, "end": 0.7},
                        {"word": "the", "start": 0.7, "end": 0.8},
                        {"word": "heck", "start": 0.8, "end": 1.1},
                        {"word": "man", "start": 1.1, "end": 1.4},
                    ],
                    f,
                )
            r_ts = client.post("/api/verify/transcript/search", headers=headers, json={"movie": src_mkv, "query": "the heck"})
            check(
                "transcript_search_phrase",
                r_ts.status_code == 200 and len(r_ts.json()["matches"]) == 1 and r_ts.json()["matches"][0]["start"] == 0.7,
                str(r_ts.text),
            )

            # 7. Subtitle align preview & presets
            srt = os.path.join(work, "test.srt")
            with open(srt, "w", encoding="utf-8") as f:
                f.write("1\n00:00:01,000 --> 00:00:02,500\nHello world\n")
            r_fps = client.get("/api/subtitles/fps-presets", headers=headers)
            check("sub_fps_presets_ok", r_fps.status_code == 200 and len(r_fps.json()["presets"]) >= 4)

            r_ap = client.post("/api/subtitles/align/preview", headers=headers, json={"sub_path": srt, "offset_sec": 2.0, "scale": 1.0})
            check(
                "sub_align_preview_ok",
                r_ap.status_code == 200 and r_ap.json()["rows"][0]["new_start"] == "00:00:03.000",
                str(r_ap.text),
            )

            r_sug = client.get("/api/subtitles/suggest", headers=headers, params={"word": "damn"})
            check("sub_suggest_ok", r_sug.status_code == 200 and bool(r_sug.json()["suggested"]))

            # 8. Smart Renamer apply + 1-click undo
            ren_src = os.path.join(work, "raw_movie_name.mkv")
            shutil.copy2(src_mkv, ren_src)
            r_app = client.post(
                "/api/renamer/apply",
                headers=headers,
                json={"items": [{"src": ren_src, "dst_name": "Clean Movie (2026).mkv"}], "create_subfolders": False},
            )
            dst_expected = os.path.join(work, "Clean Movie (2026).mkv")
            check("renamer_apply_ok", r_app.status_code == 200 and os.path.isfile(dst_expected) and not os.path.exists(ren_src))

            r_undo = client.post("/api/renamer/undo", headers=headers)
            check("renamer_undo_ok", r_undo.status_code == 200 and os.path.isfile(ren_src) and not os.path.exists(dst_expected))

            # 9. Verify Studio Re-Apply Mutes (custom_mutes dicts -> tuples, edition & audio_track_index saved)
            import time
            client.put(
                "/api/settings",
                headers=headers,
                json={"updates": {"vocal_only_mute": False, "enable_verification": False, "hybrid_subtitle_crosscheck": False, "auto_censor_subtitles": False, "export_edl_report": False, "keep_other_audio_tracks": False}},
            )
            r_reapply = client.post(
                "/api/jobs/mute",
                headers=headers,
                json={
                    "movie": src_mkv,
                    "audio_track_index": 0,
                    "edition": "DreamClean",
                    "custom_mutes": [
                        {"word": "manual_late", "start": 1.6, "end": 2.1},
                        {"word": "jesus", "start": 0.5, "end": 1.2},
                    ],
                },
            )
            check("reapply_mutes_started", r_reapply.status_code == 200, str(r_reapply.text))
            deadline = time.time() + 30.0
            final_state = {}
            while time.time() < deadline:
                st = client.get("/api/jobs/state", headers=headers).json()
                if not st.get("busy"):
                    final_state = st
                    break
                time.sleep(0.15)
            check(
                "reapply_mutes_succeeded_no_word_float_error",
                bool(final_state.get("output_file")) and os.path.isfile(final_state.get("output_file", "")) and not final_state.get("last_error"),
                str(final_state),
            )
            q_res = client.get("/api/verify/queue", headers=headers).json().get("items", [])
            q_match = next((x for x in q_res if x.get("movie") == src_mkv), None)
            check(
                "reapply_mutes_saves_sorted_queue_metadata",
                bool(q_match)
                and q_match.get("edition") == "DreamClean"
                and q_match.get("audio_track_index") == 0
                and q_match.get("output_audio_track_index") == 0
                and len(q_match.get("mutes", [])) == 2
                and q_match["mutes"][0]["word"] == "jesus"
                and q_match["mutes"][1]["word"] == "manual_late",
                str(q_match),
            )
            app.state.jobs.add_verification_entry(
                "dummy_multi_track.mkv",
                "dummy_clean.mkv",
                [{"word": "heck", "start": 1.0, "end": 1.4}],
                edition="Clean",
                audio_track_index=2,
                output_audio_track_index=0,
            )
            q_res2 = client.get("/api/verify/queue", headers=headers).json().get("items", [])
            q_dummy = next((x for x in q_res2 if x.get("movie") == "dummy_multi_track.mkv"), None)
            check(
                "verify_queue_persists_separate_output_audio_track_index",
                bool(q_dummy)
                and q_dummy.get("audio_track_index") == 2
                and q_dummy.get("output_audio_track_index") == 0,
                str(q_dummy),
            )

            # 10. [MUTES_RESET] & duplicate suppression across redo/multi-version passes
            jobs = app.state.jobs
            jobs._handle_engine_line("[MUTES_RESET]")
            jobs._handle_engine_line('[MUTE_JSON] {"word": "jesus (sub)", "start": 2984.791, "end": 2986.341}')
            jobs._handle_engine_line('[MUTE_JSON] {"word": "jesus (sub)", "start": 2984.800, "end": 2986.350}')
            check(
                "mutes_dedupes_within_pass",
                len(jobs.snapshot()["detected_mutes"]) == 1,
                str(jobs.snapshot()["detected_mutes"]),
            )
            jobs._handle_engine_line("[MUTES_RESET]")
            jobs._handle_engine_line('[MUTE_JSON] {"word": "jesus (sub)", "start": 2984.641, "end": 2986.441}')
            m_after = jobs.snapshot()["detected_mutes"]
            check(
                "mutes_reset_keeps_only_final_redo_pass",
                len(m_after) == 1
                and m_after[0]["start"] == 2984.641
                and m_after[0]["end"] == 2986.441,
                str(m_after),
            )

            # 11. Express Mode setting persistence & /api/media/probe eligibility
            r_exp_put = client.put("/api/settings", headers=headers, json={"updates": {"subtitle_express_mode": True}})
            check(
                "express_mode_setting_persists",
                r_exp_put.status_code == 200 and r_exp_put.json()["settings"].get("subtitle_express_mode") is True,
                str(r_exp_put.text),
            )
            r_probe_no_sub = client.post("/api/media/probe", headers=headers, json={"path": src_mkv})
            check(
                "media_probe_reports_express_ineligible_without_subs",
                r_probe_no_sub.status_code == 200 and r_probe_no_sub.json().get("express_eligible") is False,
                str(r_probe_no_sub.text),
            )
            sidecar_srt = os.path.splitext(src_mkv)[0] + ".srt"
            with open(sidecar_srt, "w", encoding="utf-8") as f:
                f.write("1\n00:00:01,000 --> 00:00:02,000\nHello world\n")
            r_probe_sub = client.post("/api/media/probe", headers=headers, json={"path": src_mkv})
            pj = r_probe_sub.json()
            check(
                "media_probe_reports_express_eligible_with_sidecar_srt",
                r_probe_sub.status_code == 200 and pj.get("express_eligible") is True and pj.get("express_sub_source") == "sidecar",
                str(pj),
            )

            # 12. Model & Cache Manager API validation
            r_cat = client.get("/api/models/catalog", headers=headers)
            check(
                "models_catalog_ok",
                r_cat.status_code == 200 and len(r_cat.json().get("models", [])) >= 6,
                str(r_cat.text),
            )
            r_bad_dl = client.post("/api/models/download", headers=headers, json={"model_id": "nonexistent-model"})
            check("models_download_rejects_unknown_id", r_bad_dl.status_code == 400, f"status={r_bad_dl.status_code}")
            r_bad_del = client.post("/api/models/delete", headers=headers, json={"path": work})
            check("models_delete_rejects_unsafe_path", r_bad_del.status_code == 400, f"status={r_bad_del.status_code}")

            # 13. Sniper Mode setting persistence & /api/media/probe flag
            r_sn_put = client.put("/api/settings", headers=headers, json={"updates": {"turbo_sniper_mode": True}})
            check(
                "sniper_mode_setting_persists",
                r_sn_put.status_code == 200 and r_sn_put.json()["settings"].get("turbo_sniper_mode") is True,
                str(r_sn_put.text),
            )
            with open(tpath, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "whisper_model": "sniper:large-v3-turbo+large-v3",
                        "sniper_mode": True,
                        "words": [{"word": "hello", "start": 0.1, "end": 0.4}],
                    },
                    f,
                )
            r_probe_sn = client.post("/api/media/probe", headers=headers, json={"path": src_mkv})
            check(
                "media_probe_reports_transcript_is_sniper",
                r_probe_sn.status_code == 200 and r_probe_sn.json().get("transcript_is_sniper") is True,
                str(r_probe_sn.text),
            )

            # 14. Censor mode normalization & /api/audio/censor-preview
            import step3_mute
            check(
                "normalize_mute_mode_and_bleep_aliases",
                step3_mute.normalize_mute_mode_and_bleep("soft_chime") == ("bleep", "soft_chime")
                and step3_mute.normalize_mute_mode_and_bleep("custom_wav") == ("bleep", "custom_wav")
                and step3_mute.normalize_mute_mode_and_bleep("silence", "soft_chime", use_bleep=True) == ("bleep", "soft_chime"),
            )
            for eff in ("bleep", "soft_chime", "muffle", "reverse", "silence"):
                r_prev = client.get(f"/api/audio/censor-preview?effect={eff}", headers=headers)
                check(
                    f"censor_preview_{eff}_wav",
                    r_prev.status_code == 200 and r_prev.headers.get("content-type", "").startswith("audio/wav") and r_prev.content[:4] == b"RIFF",
                    f"status={r_prev.status_code}, ct={r_prev.headers.get('content-type')}",
                )
            custom_wav = os.path.join(work, "custom_bleep.wav")
            import wave, struct
            with wave.open(custom_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack("<1600h", *([1000] * 1600)))
            r_cwav = client.get("/api/audio/censor-preview", params={"effect": "custom_wav", "custom_wav": custom_wav}, headers=headers)
            check(
                "censor_preview_custom_wav_ok",
                r_cwav.status_code == 200 and r_cwav.content[:4] == b"RIFF",
                f"status={r_cwav.status_code}",
            )
            r_cmiss = client.get("/api/audio/censor-preview", params={"effect": "custom_wav", "custom_wav": os.path.join(work, "nonexistent.wav")}, headers=headers)
            check("censor_preview_missing_custom_wav_404", r_cmiss.status_code == 404, f"status={r_cmiss.status_code}")
            r_cbad = client.get("/api/audio/censor-preview", params={"effect": "custom_wav", "custom_wav": os.path.join(work, "bad.txt")}, headers=headers)
            check("censor_preview_bad_ext_400", r_cbad.status_code == 400, f"status={r_cbad.status_code}")

            # 15. Surgical Phoneme Dip status, settings persistence, and catalog entry
            r_hlth_pa = client.get("/api/health", headers=headers)
            pa_hlth = r_hlth_pa.json().get("phoneme_aligner") or {}
            check(
                "health_reports_phoneme_aligner_status",
                r_hlth_pa.status_code == 200
                and {"available", "runtime_ready", "model_installed"}.issubset(pa_hlth.keys())
                and pa_hlth.get("engine") == "mms_fa_300m"
                and pa_hlth.get("model_id") == "mms_fa_aligner",
                str(pa_hlth),
            )
            r_rt_pa = client.get("/api/runtime/status", headers=headers)
            pa_rt = r_rt_pa.json().get("phoneme_aligner") or {}
            check(
                "runtime_status_reports_phoneme_aligner",
                r_rt_pa.status_code == 200
                and {"available", "runtime_ready", "model_installed"}.issubset(pa_rt.keys())
                and pa_rt.get("engine") == "mms_fa_300m"
                and pa_rt.get("model_id") == "mms_fa_aligner",
                str(pa_rt),
            )
            r_pa_put = client.put(
                "/api/settings",
                headers=headers,
                json={"updates": {"surgical_phoneme_dip": True, "phoneme_dip_style": "tight_word"}},
            )
            pa_cfg = (r_pa_put.json().get("settings") or {}) if r_pa_put.status_code == 200 else {}
            check(
                "phoneme_dip_settings_persist",
                r_pa_put.status_code == 200
                and pa_cfg.get("surgical_phoneme_dip") is True
                and pa_cfg.get("phoneme_dip_style") == "tight_word",
                str(r_pa_put.text),
            )
            cat_models = client.get("/api/models/catalog", headers=headers).json().get("models", [])
            aligner_item = next((m for m in cat_models if m.get("id") == "mms_fa_aligner"), None)
            check(
                "models_catalog_lists_mms_fa_aligner",
                aligner_item is not None and aligner_item.get("kind") == "aligner",
                str(aligner_item),
            )

            # 16. Dubbing Studio endpoints, status fields, and preview path traversal security
            r_dlangs = client.get("/api/dubbing/languages", headers=headers)
            dlangs = (r_dlangs.json().get("languages") or []) if r_dlangs.status_code == 200 else []
            check("dubbing_languages_returns_23", r_dlangs.status_code == 200 and len(dlangs) == 23, str(len(dlangs)))
            dub_hlth = client.get("/api/health", headers=headers).json().get("dubbing") or {}
            check(
                "health_reports_dubbing_status",
                {"available", "runtime_installed", "nllb", "active_separator_id"}.issubset(dub_hlth.keys()),
                str(dub_hlth),
            )
            dub_rt = client.get("/api/runtime/status", headers=headers).json().get("dubbing") or {}
            check(
                "runtime_status_reports_dubbing",
                {"available", "runtime_installed", "nllb", "active_separator_id"}.issubset(dub_rt.keys()),
                str(dub_rt),
            )
            r_trav = client.get(
                "/api/dubbing/preview-audio",
                params={"path": "../../secret.wav"},
                headers=headers,
            )
            check("dubbing_preview_audio_rejects_traversal", r_trav.status_code == 400, f"status={r_trav.status_code}")
            r_dmiss = client.post(
                "/api/dubbing/preview",
                headers=headers,
                json={"movie": os.path.join(work, "missing_movie.mkv"), "target_lang": "es"},
            )
            check("dubbing_preview_missing_movie_404", r_dmiss.status_code == 404, f"status={r_dmiss.status_code}")

            # 17. Visual Scene Guard endpoints and thumbnail traversal protection
            r_sg_st = client.get("/api/scene-guard/status", headers=headers)
            sg_st = r_sg_st.json() if r_sg_st.status_code == 200 else {}
            check(
                "scene_guard_status_ok",
                r_sg_st.status_code == 200 and "models" in sg_st and "video_encoder" in sg_st,
                str(sg_st),
            )
            r_sg_trav = client.get("/api/scene-guard/thumb/..%2Fsecret.jpg", headers=headers)
            check("scene_guard_thumb_rejects_traversal", r_sg_trav.status_code in (400, 404), f"status={r_sg_trav.status_code}")
            r_sg_miss = client.post(
                "/api/scene-guard/scan",
                headers=headers,
                json={"video_path": os.path.join(work, "missing_scene.mkv")},
            )
            check("scene_guard_scan_missing_movie_404", r_sg_miss.status_code == 404, f"status={r_sg_miss.status_code}")

            # 18. Trailer Studio endpoints and thumbnail traversal protection
            r_tr_cmiss = client.get("/api/trailer/cache", params={"path": os.path.join(work, "missing_tr.mkv")}, headers=headers)
            check("trailer_cache_missing_file_404", r_tr_cmiss.status_code == 404, f"status={r_tr_cmiss.status_code}")
            r_tr_cempty = client.get("/api/trailer/cache", params={"path": src_mkv}, headers=headers)
            check(
                "trailer_cache_uncached_ok",
                r_tr_cempty.status_code == 200 and r_tr_cempty.json().get("found") is False,
                str(r_tr_cempty.text),
            )
            r_tr_amiss = client.post("/api/trailer/analyze", headers=headers, json={"video_path": os.path.join(work, "missing_tr.mkv")})
            check("trailer_analyze_missing_movie_404", r_tr_amiss.status_code == 404, f"status={r_tr_amiss.status_code}")
            r_tr_rmiss = client.post("/api/trailer/render", headers=headers, json={"video_path": os.path.join(work, "missing_tr.mkv"), "clips": []})
            check("trailer_render_missing_movie_404", r_tr_rmiss.status_code == 404, f"status={r_tr_rmiss.status_code}")
            r_tr_rempty = client.post("/api/trailer/render", headers=headers, json={"video_path": src_mkv, "clips": []})
            check("trailer_render_empty_clips_400", r_tr_rempty.status_code == 400, f"status={r_tr_rempty.status_code}")
            r_tr_trav = client.get("/api/trailer/thumb/..%2F..%2Fetc%2Fpasswd", headers=headers)
            check("trailer_thumb_rejects_traversal", r_tr_trav.status_code in (400, 404), f"status={r_tr_trav.status_code}")
            r_tr_ext = client.get("/api/trailer/thumb/bad.txt", headers=headers)
            check("trailer_thumb_rejects_non_jpg", r_tr_ext.status_code in (400, 404), f"status={r_tr_ext.status_code}")

        print(f"\nSUMMARY: {PASS} passed, {FAIL} failed")
        if FAIL:
            sys.exit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(_ISO_APPDATA, ignore_errors=True)


if __name__ == "__main__":
    main()
