import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Ensure project root is on sys.path so Poetry/pytest imports hushnow.py cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hushnow

# ---------------------------------------------------------------------------
# 1. Pure Logic & Formatting Tests
# ---------------------------------------------------------------------------


def test_format_duration():
    assert hushnow.format_duration(0) == "00:00"
    assert hushnow.format_duration(65) == "01:05"
    assert hushnow.format_duration(3661) == "01:01:01"
    assert hushnow.format_duration(-5) == "00:00"


def test_format_srt_timestamp():
    assert hushnow.format_srt_timestamp(0.0) == "00:00:00,000"
    assert hushnow.format_srt_timestamp(62.345) == "00:01:02,345"
    assert hushnow.format_srt_timestamp(3723.009) == "01:02:03,009"


def test_format_size():
    assert hushnow.format_size(512) == "512.0 B"
    assert hushnow.format_size(2048) == "2.0 KB"
    assert hushnow.format_size(5 * 1024 * 1024) == "5.0 MB"


# ---------------------------------------------------------------------------
# 2. Speech Block & Filler Filtering Tests
# ---------------------------------------------------------------------------


def test_build_speech_blocks_strips_fillers_and_preserves_like():
    raw_words = [
        (1.0, 1.4, "I"),
        (1.4, 1.7, "like"),  # Intentional 'like' must be kept
        (1.7, 2.0, "this"),
        (2.1, 2.4, "um,"),  # Filler with punctuation must be stripped
        (2.5, 2.9, "card."),
        (3.0, 3.3, "Uh"),  # Capitalized filler must be stripped
        (3.4, 3.8, "seriously!"),
    ]

    blocks, kept_words = hushnow.build_speech_blocks(
        raw_words,
        filler_tokens=hushnow.FILLER_TOKENS,
        max_pause_gap=0.50,
        merge_gap=0.05,
    )

    kept_texts = [w[2] for w in kept_words]
    assert kept_texts == ["I", "like", "this", "card.", "seriously!"]
    assert blocks == [(1.0, 2.0), (2.5, 2.9), (3.4, 3.8)]


def test_build_speech_blocks_splits_on_max_pause_and_merges_micro_gaps():
    raw_words = [
        (1.0, 1.5, "First"),
        (1.6, 2.0, "part."),  # 0.10s gap -> stays together
        (3.0, 3.5, "Second"),  # 1.00s gap (> 0.50s max_pause_gap) -> splits block
        (3.55, 4.0, "part."),
    ]

    blocks, _ = hushnow.build_speech_blocks(
        raw_words,
        max_pause_gap=0.50,
        merge_gap=0.15,
    )

    assert blocks == [(1.0, 2.0), (3.0, 4.0)]


def test_compute_padded_ranges_merges_overlaps():
    segments = [(1.0, 2.0), (2.3, 3.0), (5.0, 6.0)]
    # With p_start=0.20, p_end=0.35:
    # Seg 1 -> (0.80, 2.35)
    # Seg 2 -> (2.10, 3.35) -> overlaps Seg 1, so merges into (0.80, 3.35)
    # Seg 3 -> (4.80, 6.35) -> distinct
    padded = hushnow.compute_padded_ranges(segments, p_start=0.20, p_end=0.35)
    assert len(padded) == 2
    assert padded[0] == pytest.approx((0.80, 3.35))
    assert padded[1] == pytest.approx((4.80, 6.35))


# ---------------------------------------------------------------------------
# 3. Timeline Remapping & SRT Export Tests
# ---------------------------------------------------------------------------


def test_map_time_to_trimmed():
    # Two kept ranges: [10.0, 15.0] (5s) and [25.0, 30.0] (5s)
    padded_ranges = [(10.0, 15.0), (25.0, 30.0)]

    assert hushnow.map_time_to_trimmed(12.0, padded_ranges) == pytest.approx(2.0)
    assert hushnow.map_time_to_trimmed(27.5, padded_ranges) == pytest.approx(7.5)
    # Timestamp in a cut gap snaps to boundary between segments
    assert hushnow.map_time_to_trimmed(20.0, padded_ranges) == pytest.approx(5.0)


def test_export_trimmed_srt(tmp_path):
    srt_file = tmp_path / "output.srt"
    padded_ranges = [(10.0, 14.0), (20.0, 23.0)]
    kept_words = [
        (10.2, 10.6, "The"),
        (10.6, 11.1, "Tower"),
        (11.1, 11.6, "appears."),  # Sentence end should break cue
        (20.1, 20.5, "New"),
        (20.5, 21.0, "chapter."),
    ]

    hushnow.export_trimmed_srt(str(srt_file), kept_words, padded_ranges)

    content = srt_file.read_text(encoding="utf-8")
    assert "1\n00:00:00,200 --> 00:00:01,600\nThe Tower appears.\n" in content
    assert "2\n00:00:04,100 --> 00:00:05,000\nNew chapter.\n" in content


# ---------------------------------------------------------------------------
# 4. Cache & Subprocess Mocking Tests
# ---------------------------------------------------------------------------


def test_get_cached_words_hits_and_invalidates_on_change(tmp_path, monkeypatch):
    fake_video = tmp_path / "reading.mov"
    fake_video.write_bytes(b"initial video bytes")

    mock_transcribe = MagicMock(return_value=[(1.0, 1.5, "Hello"), (1.6, 2.0, "world")])
    monkeypatch.setattr(hushnow, "transcribe_raw_words", mock_transcribe)

    # 1. Cold run: calls transcribe_raw_words and writes cache
    words_first = hushnow.get_cached_words(str(fake_video), use_cache=True)
    assert words_first == [(1.0, 1.5, "Hello"), (1.6, 2.0, "world")]
    assert mock_transcribe.call_count == 1
    assert (tmp_path / "reading.whisper_cache.json").exists()

    # 2. Warm run: loads from JSON cache without calling transcribe_raw_words
    words_second = hushnow.get_cached_words(str(fake_video), use_cache=True)
    assert words_second == words_first
    assert mock_transcribe.call_count == 1

    # 3. Modified video file: invalidates cache automatically
    fake_video.write_bytes(b"updated video bytes with different size")
    hushnow.get_cached_words(str(fake_video), use_cache=True)
    assert mock_transcribe.call_count == 2


def test_get_video_bitrate_probing(monkeypatch):
    def fake_run_stream(cmd, **kwargs):
        return SimpleNamespace(stdout="8000000\n", returncode=0)

    monkeypatch.setattr(hushnow.subprocess, "run", fake_run_stream)
    # 8,000,000 * 1.15 = 9,200,000 -> "9200k"
    assert hushnow.get_video_bitrate("dummy.mov") == "9200k"

    def fake_run_fallback(cmd, **kwargs):
        if "stream=bit_rate" in cmd:
            return SimpleNamespace(stdout="N/A\n", returncode=0)
        return SimpleNamespace(stdout="6384000\n", returncode=0)

    monkeypatch.setattr(hushnow.subprocess, "run", fake_run_fallback)
    # (6,384,000 - 384,000) * 1.15 = 6,900,000 -> "6900k"
    assert hushnow.get_video_bitrate("dummy.mov") == "6900k"


def test_cli_dry_run_end_to_end(tmp_path, monkeypatch):
    fake_video = tmp_path / "tarot_session.mov"
    fake_video.write_bytes(b"0" * 1024)
    cache_file = tmp_path / "tarot_session.whisper_cache.json"

    stat = fake_video.stat()
    cache_payload = {
        "file_sig": {"size": stat.st_size, "mtime": stat.st_mtime},
        "raw_words": [
            [1.0, 1.5, "Welcome"],
            [1.5, 1.9, "back."],
            [2.0, 2.3, "basically"],  # Will be stripped via --extra-fillers
            [5.0, 5.6, "Let's"],
            [5.6, 6.0, "begin."],
        ],
    }
    cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")
    monkeypatch.setattr(hushnow, "normalize_video_audio", lambda path, **_: path)
    monkeypatch.setattr(hushnow, "get_media_duration", lambda _: 10.0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hushnow.py",
            "-i",
            str(fake_video),
            "--extra-fillers",
            "basically",
            "--dry-run",
        ],
    )

    hushnow.main()

    expected_srt = tmp_path / "tarot_session_clean.srt"
    assert expected_srt.exists()
    srt_text = expected_srt.read_text(encoding="utf-8")
    assert "Welcome back." in srt_text
    assert "Let's begin." in srt_text
    assert "basically" not in srt_text


def test_stitch_longform_locally_ffmpeg_commands(tmp_path, monkeypatch):
    input_vid = tmp_path / "source.mov"
    output_vid = tmp_path / "source_clean.mov"
    input_vid.write_bytes(b"fake source video bytes")

    monkeypatch.setattr(
        hushnow, "get_media_duration", lambda p: 20.0 if str(p) == str(input_vid) else 8.5
    )
    monkeypatch.setattr(hushnow, "get_video_bitrate", lambda _: "9200k")

    recorded_cmds = []

    def fake_subprocess_run(cmd, **kwargs):
        recorded_cmds.append(cmd)
        # Create dummy output file on the final concat step so os.path.getsize() succeeds
        if "-f" in cmd and "concat" in cmd:
            Path(cmd[-1]).write_bytes(b"fake stitched output bytes")
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(hushnow.subprocess, "run", fake_subprocess_run)

    # Two distinct speech segments -> should produce 2 .ts chunk encodes + 1 concat remux = 3 calls
    segments = [(1.0, 4.0), (10.0, 15.0)]
    padded = hushnow.stitch_longform_locally(
        str(input_vid),
        str(output_vid),
        segments,
        p_start=0.20,
        p_end=0.35,
    )

    assert len(padded) == 2
    assert len(recorded_cmds) == 3

    # Verify first .ts chunk encoding flags
    chunk_0_cmd = recorded_cmds[0]
    assert "-ss" in chunk_0_cmd and chunk_0_cmd[chunk_0_cmd.index("-ss") + 1] == "0.800"
    assert "-to" in chunk_0_cmd and chunk_0_cmd[chunk_0_cmd.index("-to") + 1] == "4.350"
    assert "-af" in chunk_0_cmd and "afade=t=in" in chunk_0_cmd[chunk_0_cmd.index("-af") + 1]
    assert "-b:v" in chunk_0_cmd and chunk_0_cmd[chunk_0_cmd.index("-b:v") + 1] == "9200k"
    assert "-b:a" in chunk_0_cmd and chunk_0_cmd[chunk_0_cmd.index("-b:a") + 1] == "384k"
    assert "-f" in chunk_0_cmd and chunk_0_cmd[chunk_0_cmd.index("-f") + 1] == "mpegts"
    assert chunk_0_cmd[-1].endswith("chunk_00000.ts")

    # Verify final concat remux flags
    concat_cmd = recorded_cmds[2]
    assert "-f" in concat_cmd and concat_cmd[concat_cmd.index("-f") + 1] == "concat"
    assert "-bsf:a" in concat_cmd and concat_cmd[concat_cmd.index("-bsf:a") + 1] == "aac_adtstoasc"
    assert concat_cmd[-1] == str(output_vid)
    assert output_vid.exists()
