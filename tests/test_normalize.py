import importlib
import json
import os
import subprocess

import pytest

MODULE_UNDER_TEST = "hushnow"
mod = importlib.import_module(MODULE_UNDER_TEST)


def _sample_loudnorm_stderr():
    stats = {
        "input_i": "-21.40",
        "input_tp": "-3.20",
        "input_lra": "7.50",
        "input_thresh": "-31.80",
        "target_offset": "0.15",
    }
    return f"[Parsed_loudnorm_0 @ 0x0]\n{json.dumps(stats)}\n"


def test_measure_and_normalize_two_pass(tmp_path, monkeypatch):
    src = tmp_path / "reading.mp4"
    src.write_bytes(b"raw")
    recorded_cmds = []

    def fake_run(cmd, *args, **kwargs):
        recorded_cmds.append(cmd)
        if "-f" in cmd and "null" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=_sample_loudnorm_stderr())
        norm_out = tmp_path / "reading_norm.mp4"
        norm_out.write_bytes(b"norm")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    norm_path = mod.normalize_video_audio(str(src))
    assert norm_path == str(tmp_path / "reading_norm.mp4")
    assert len(recorded_cmds) == 2
    assert "loudnorm=I=-20.0:TP=-1.0:LRA=11.0:print_format=json" in recorded_cmds[0]
    assert "-c:v" in recorded_cmds[1] and "copy" in recorded_cmds[1]
    assert "measured_I=-21.40" in recorded_cmds[1][recorded_cmds[1].index("-af") + 1]


def test_cache_anchors_to_source_video(tmp_path, monkeypatch):
    src = tmp_path / "reading.mp4"
    norm = tmp_path / "reading_norm.mp4"
    src.write_bytes(b"raw-source")
    norm.write_bytes(b"normalized-video-bytes")

    calls = []

    def fake_transcribe(path, **kwargs):
        calls.append(path)
        return [(0.5, 1.0, "Tower")]

    monkeypatch.setattr(mod, "transcribe_raw_words", fake_transcribe)

    words = mod.get_cached_words(str(norm), use_cache=True, cache_source_path=str(src))
    assert words == [(0.5, 1.0, "Tower")]
    assert calls == [str(norm)]
    assert (tmp_path / "reading.whisper_cache.json").exists()
    assert not (tmp_path / "reading_norm.whisper_cache.json").exists()

    norm.unlink()
    cached = mod.get_cached_words(str(norm), use_cache=True, cache_source_path=str(src))
    assert cached == [(0.5, 1.0, "Tower")]
    assert len(calls) == 1


def test_main_normalizes_at_default_level_and_cleans_up(tmp_path, monkeypatch):
    src = tmp_path / "reading.mp4"
    norm = tmp_path / "reading_norm.mp4"
    src.write_bytes(b"raw")
    seen_targets = []

    def fake_normalize(path, target_lufs=mod.DEFAULT_TARGET_LUFS, force=False, **kwargs):
        seen_targets.append((path, target_lufs, force))
        norm.write_bytes(b"norm")
        return str(norm)

    monkeypatch.setattr(mod, "normalize_video_audio", fake_normalize)
    monkeypatch.setattr(mod, "get_cached_words", lambda *a, **kw: [(0.2, 0.8, "Ace")])
    monkeypatch.setattr(mod, "stitch_longform_locally", lambda *a, **kw: [(0.0, 1.15)])
    monkeypatch.setattr(mod, "export_trimmed_srt", lambda *a, **kw: None)
    monkeypatch.setattr(mod.sys, "argv", ["hushnow", "-i", str(src)])

    mod.main()

    assert seen_targets == [(str(src), mod.DEFAULT_TARGET_LUFS, False)]
    assert not os.path.exists(norm)


def test_main_dry_run_keeps_normalized_file(tmp_path, monkeypatch):
    src = tmp_path / "reading.mp4"
    norm = tmp_path / "reading_norm.mp4"
    src.write_bytes(b"raw")

    def fake_normalize(path, target_lufs=mod.DEFAULT_TARGET_LUFS, force=False, **kwargs):
        norm.write_bytes(b"norm")
        return str(norm)

    monkeypatch.setattr(mod, "normalize_video_audio", fake_normalize)
    monkeypatch.setattr(mod, "get_cached_words", lambda *a, **kw: [(0.2, 0.8, "Ace")])
    monkeypatch.setattr(mod, "get_media_duration", lambda _p: 10.0)
    monkeypatch.setattr(mod, "export_trimmed_srt", lambda *a, **kw: None)
    monkeypatch.setattr(
        mod.sys,
        "argv",
        ["hushnow", "-i", str(src), "--dry-run", "--target-lufs", "-16.0"],
    )

    mod.main()

    assert norm.exists()


@pytest.mark.parametrize("extra_args", [["--no-normalize"]])
def test_main_no_normalize_skips_loudnorm(tmp_path, monkeypatch, extra_args):
    src = tmp_path / "reading.mp4"
    src.write_bytes(b"raw")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("normalize_video_audio should not run with --no-normalize")

    monkeypatch.setattr(mod, "normalize_video_audio", fail_if_called)
    monkeypatch.setattr(mod, "get_cached_words", lambda *a, **kw: [(0.2, 0.8, "Ace")])
    monkeypatch.setattr(mod, "stitch_longform_locally", lambda *a, **kw: [(0.0, 1.15)])
    monkeypatch.setattr(mod, "export_trimmed_srt", lambda *a, **kw: None)
    monkeypatch.setattr(mod.sys, "argv", ["hushnow", "-i", str(src), *extra_args])

    mod.main()
