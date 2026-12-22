import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

from faster_whisper import BatchedInferencePipeline, WhisperModel

# COMPLETELY OMITTING 'LIKE' TO PRESERVE ALL INTENTIONAL USES
FILLER_TOKENS = ["uh", "um", "umm", "uhm", "ah", "ahh", "er", "erm"]
DEFAULT_TARGET_LUFS = -20.0
DEFAULT_TARGET_TP = -1.0
DEFAULT_TARGET_LRA = 11.0

# ARG DEFAULTS
DEFAULT_MAX_PAUSE = 0.66
DEFAULT_PAD_END = 0.66
DEFAULT_PAD_START = 0.66


def measure_loudness(
    file_path,
    target_lufs=DEFAULT_TARGET_LUFS,
    target_tp=DEFAULT_TARGET_TP,
    target_lra=DEFAULT_TARGET_LRA,
):
    """Runs FFmpeg loudnorm Pass 1 and returns measured loudness stats."""
    af = f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}:print_format=json"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        file_path,
        "-vn",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    matches = re.findall(r"\{[\s\S]*?\}", res.stderr)
    if not matches:
        raise RuntimeError(f"FFmpeg loudnorm produced no JSON stats for {file_path}")
    return json.loads(matches[-1])


def normalize_video_audio(
    input_path,
    target_lufs=DEFAULT_TARGET_LUFS,
    target_tp=DEFAULT_TARGET_TP,
    target_lra=DEFAULT_TARGET_LRA,
    force=False,
):
    """Normalizes audio via two-pass loudnorm while stream-copying video."""
    base_name, ext = os.path.splitext(input_path)
    norm_path = f"{base_name}_norm{ext}"

    if not force and os.path.exists(norm_path):
        if os.path.getmtime(norm_path) >= os.path.getmtime(input_path):
            print(f"⚡ Reusing normalized video: {norm_path}")
            return norm_path

    print(f"🔊 Normalizing audio to {target_lufs:.1f} LUFS (Pass 1/2: measuring)...")
    stats = measure_loudness(
        input_path,
        target_lufs=target_lufs,
        target_tp=target_tp,
        target_lra=target_lra,
    )

    af = (
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={stats['input_i']}"
        f":measured_TP={stats['input_tp']}"
        f":measured_LRA={stats['input_lra']}"
        f":measured_thresh={stats['input_thresh']}"
        f":offset={stats['target_offset']}"
        f":linear=true:print_format=summary"
    )
    print(f"🔊 Normalizing audio to {target_lufs:.1f} LUFS (Pass 2/2: copying video)...")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        input_path,
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-c:v",
        "copy",
        "-af",
        af,
        "-c:a",
        "aac",
        "-b:a",
        "384k",
        "-ar",
        "48000",
        norm_path,
    ]
    subprocess.run(cmd, check=True)
    return norm_path


def compute_padded_ranges(segments, p_start=0.20, p_end=0.35):
    """Applies start/end padding to speech blocks and merges overlapping intervals."""
    padded_ranges = []
    for start, end in segments:
        ps = max(0.0, start - p_start)
        pe = end + p_end
        if padded_ranges and ps <= padded_ranges[-1][1]:
            padded_ranges[-1] = (padded_ranges[-1][0], max(padded_ranges[-1][1], pe))
        else:
            padded_ranges.append((ps, pe))
    return padded_ranges


def transcribe_raw_words(
    video_path, model_name="deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu"
):
    """Runs Whisper once and returns raw (start, end, text) tuples for every detected word."""
    print(f"🔮 Loading local audio processing engine [{model_name}] on {device}...")
    model = WhisperModel(model_name, device=device, compute_type="int8", cpu_threads=18)
    batched_model = BatchedInferencePipeline(model=model)

    print("⏳ Analyzing voice tracking data and word timestamps...")

    vad_config = {
        "threshold": 0.22,
        "min_speech_duration_ms": 250,
        "max_speech_duration_s": 18.0,
        "min_silence_duration_ms": 750,
        "speech_pad_ms": 300,
    }

    segments, info = batched_model.transcribe(
        video_path,
        batch_size=8,
        initial_prompt="Umm, uh, err, ah, let's see what the cards say.",
        vad_filter=True,
        vad_parameters=vad_config,
        word_timestamps=True,
        beam_size=1,
        best_of=1,
        temperature=0.0,
        suppress_blank=False,
    )

    raw_words = []
    for segment in segments:
        print(f"   [VAD Segment] {segment.start:.2f}s -> {segment.end:.2f}s")
        for word in segment.words:
            raw_words.append((word.start, word.end, word.word.strip()))

    return raw_words


def get_cached_words(
    video_path,
    use_cache=True,
    model_name="deepdml/faster-whisper-large-v3-turbo-ct2",
    device="cpu",
    cache_source_path=None,
):
    """Loads raw word timestamps from JSON cache if valid, otherwise transcribes and caches them."""
    sig_target = cache_source_path or video_path
    cache_path = f"{os.path.splitext(sig_target)[0]}.whisper_cache.json"
    stat = os.stat(sig_target)
    file_sig = {"size": stat.st_size, "mtime": stat.st_mtime}

    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("file_sig") == file_sig and "raw_words" in cached:
                print(f"⚡ Loaded cached raw words: {cache_path}")
                return [tuple(w) for w in cached["raw_words"]]
        except (OSError, json.JSONDecodeError, KeyError):
            print("⚠️  Cache unreadable or outdated; re-running voice analysis...")

    raw_words = transcribe_raw_words(video_path, model_name=model_name, device=device)

    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"file_sig": file_sig, "raw_words": raw_words}, f, indent=2)
        print(f"💾 Saved raw word cache: {cache_path}")
    except OSError as e:
        print(f"⚠️  Could not write cache file ({e})")

    return raw_words


def build_speech_blocks(raw_words, filler_tokens=None, max_pause_gap=0.50, merge_gap=0.15):
    """
    Filters filler tokens and builds merged speech intervals from cached raw words.
    """
    active_fillers = {t.lower().strip() for t in (filler_tokens or FILLER_TOKENS)}
    vocal_blocks = []
    kept_words = []

    current_start = None
    current_end = None

    for w_start, w_end, text in raw_words:
        clean_word = text.lower().strip(".,!?\"'")

        # Cut on filler words
        if clean_word in active_fillers:
            if current_start is not None and current_end > current_start:
                vocal_blocks.append((current_start, current_end))
            current_start = None
            continue

        # Cut on silence gaps longer than max_pause_gap (e.g., 500ms)
        if current_end is not None and (w_start - current_end) > max_pause_gap:
            if current_start is not None and current_end > current_start:
                vocal_blocks.append((current_start, current_end))
            current_start = None

        kept_words.append((w_start, w_end, text))

        if current_start is None:
            current_start = w_start
        current_end = w_end

    if current_start is not None and current_end > current_start:
        vocal_blocks.append((current_start, current_end))

    merged_blocks = []
    if vocal_blocks:
        vocal_blocks.sort(key=lambda x: x[0])
        curr_s, curr_e = vocal_blocks[0]
        for next_s, next_e in vocal_blocks[1:]:
            if next_s - curr_e < merge_gap:
                curr_e = max(curr_e, next_e)
            else:
                merged_blocks.append((curr_s, curr_e))
                curr_s, curr_e = next_s, next_e
        merged_blocks.append((curr_s, curr_e))

    return merged_blocks, kept_words


def get_media_duration(file_path):
    """Returns total media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def get_video_bitrate(file_path, fallback="8000k"):
    """
    Probes source video bitrate (with container-bitrate fallback) and adds
    15% headroom to prevent generation loss without inflating file size.
    """
    cmd_stream = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=bit_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    res = subprocess.run(cmd_stream, capture_output=True, text=True)
    raw = res.stdout.strip()

    if raw.isdigit() and int(raw) > 0:
        target_bps = round(int(raw) * 1.15)
        return f"{max(1000, target_bps // 1000)}k"

    cmd_format = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=bit_rate",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    res_fmt = subprocess.run(cmd_format, capture_output=True, text=True)
    raw_fmt = res_fmt.stdout.strip()

    if raw_fmt.isdigit() and int(raw_fmt) > 0:
        est_video_bps = max(1_000_000, int(raw_fmt) - 384_000)
        target_bps = round(est_video_bps * 1.15)
        return f"{max(1000, target_bps // 1000)}k"

    return fallback


def format_duration(seconds):
    """Formats seconds into MM:SS or HH:MM:SS."""
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def format_size(num_bytes):
    """Formats bytes into human-readable MB or GB."""
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def stitch_longform_locally(input_video, output_video, segments, p_start=0.15, p_end=0.25):
    """
    Cuts segments via fast input-seeking (-ss/-to) into sequential MPEG-TS (.ts)
    chunks with natural speech padding and 15ms audio micro-fades to prevent clicks.
    """
    if not segments:
        print("❌ No valid speech remaining to process.")
        return None

    original_duration = get_media_duration(input_video)
    original_size = os.path.getsize(input_video)
    target_vb = get_video_bitrate(input_video)

    # Calculate padded intervals and merge any overlaps created by p_start / p_end
    padded_ranges = compute_padded_ranges(segments, p_start=p_start, p_end=p_end)

    target_duration = sum(pe - ps for ps, pe in padded_ranges)
    total_chunks = len(padded_ranges)
    print(
        f"🛠️  Rendering {total_chunks} .ts fragments @ {target_vb} video / 384k audio "
        f"(pad: -{p_start:.2f}s / +{p_end:.2f}s | est. output: {format_duration(target_duration)})..."
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        concat_list_path = os.path.join(tmp_dir, "concat.txt")
        encoded_duration = 0.0

        with open(concat_list_path, "w", encoding="utf-8") as concat_file:
            for idx, (ps, pe) in enumerate(padded_ranges):
                chunk_duration = pe - ps
                chunk_path = os.path.join(tmp_dir, f"chunk_{idx:05d}.ts")

                # 15ms micro-fade prevents waveform clicks across hard splices
                fade_d = min(0.015, chunk_duration / 4.0)
                fade_out_start = max(0.0, chunk_duration - fade_d)
                afade_filter = f"afade=t=in:st=0:d={fade_d:.4f},afade=t=out:st={fade_out_start:.4f}:d={fade_d:.4f}"

                cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ps:.3f}",
                    "-to",
                    f"{pe:.3f}",
                    "-i",
                    input_video,
                    "-af",
                    afade_filter,
                    "-c:v",
                    "h264_videotoolbox",
                    "-b:v",
                    target_vb,
                    "-profile:v",
                    "high",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "384k",
                    "-f",
                    "mpegts",
                    chunk_path,
                ]

                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    print(
                        f"\n❌ Failed on segment {idx + 1}/{total_chunks} ({ps:.2f}s - {pe:.2f}s):"
                    )
                    print(res.stderr)
                    return None

                concat_file.write(f"file '{chunk_path}'\n")
                encoded_duration += chunk_duration

                pct = (
                    min(100.0, (encoded_duration / target_duration) * 100)
                    if target_duration > 0
                    else 100.0
                )
                filled = int(pct // 4)
                bar = "█" * filled + "░" * (25 - filled)
                sys.stdout.write(
                    f"\r⚡ [{bar}] {pct:5.1f}% | Chunk {idx + 1}/{total_chunks} | {format_duration(encoded_duration)}/{format_duration(target_duration)}   "
                )
                sys.stdout.flush()

        print("\n🔗 Remuxing .ts segments into final container...")
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list_path,
            "-c",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
            "-movflags",
            "+faststart",
            output_video,
        ]

        concat_res = subprocess.run(concat_cmd, capture_output=True, text=True)
        if concat_res.returncode != 0:
            print("❌ Concatenation failed:")
            print(concat_res.stderr)
            return None

    final_duration = get_media_duration(output_video) or target_duration
    final_size = os.path.getsize(output_video)
    print(f"🚀 Perfect frame-locked file generated: {output_video}")

    if original_duration > 0:
        trimmed = max(0.0, original_duration - final_duration)
        pct_saved = (trimmed / original_duration) * 100
        print(
            f"📊 Time: {format_duration(original_duration)} ➔ {format_duration(final_duration)} "
            f"(Removed {format_duration(trimmed)} / {pct_saved:.1f}% dead air & fillers)"
        )
    if original_size > 0:
        size_diff_pct = ((final_size - original_size) / original_size) * 100
        print(
            f"💾 Size: {format_size(original_size)} ➔ {format_size(final_size)} ({size_diff_pct:+.1f}%)"
        )

    return padded_ranges


def format_srt_timestamp(seconds):
    """Formats seconds into HH:MM:SS,mmm for SRT subtitles."""
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def map_time_to_trimmed(orig_t, padded_ranges):
    """Maps an original video timestamp onto the stitched output timeline."""
    offset = 0.0
    for ps, pe in padded_ranges:
        if ps <= orig_t <= pe:
            return offset + (orig_t - ps)
        if orig_t < ps:
            return offset
        offset += pe - ps
    return offset


def export_trimmed_srt(srt_path, kept_words, padded_ranges, max_chars=42, max_duration=3.5):
    """Exports a frame-synced .srt file matching the trimmed video timeline."""
    if not kept_words or not padded_ranges:
        return

    remapped_words = []
    for w_start, w_end, text in kept_words:
        if not text:
            continue
        new_s = map_time_to_trimmed(w_start, padded_ranges)
        new_e = max(new_s + 0.05, map_time_to_trimmed(w_end, padded_ranges))
        remapped_words.append((new_s, new_e, text))

    cues = []
    cue_words = []
    cue_start = None
    cue_end = None

    for w_start, w_end, text in remapped_words:
        if cue_start is None:
            cue_start = w_start
            cue_end = w_end
            cue_words = [text]
            continue

        candidate_text = " ".join(cue_words + [text])
        pause_gap = w_start - cue_end

        if (
            len(candidate_text) > max_chars
            or (w_end - cue_start) > max_duration
            or pause_gap > 0.6
            or cue_words[-1].endswith((".", "!", "?"))
        ):
            cues.append((cue_start, cue_end, " ".join(cue_words)))
            cue_start = w_start
            cue_end = w_end
            cue_words = [text]
        else:
            cue_words.append(text)
            cue_end = w_end

    if cue_words:
        cues.append((cue_start, cue_end, " ".join(cue_words)))

    with open(srt_path, "w", encoding="utf-8") as f:
        for idx, (start, end, text) in enumerate(cues, start=1):
            f.write(
                f"{idx}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{text}\n\n"
            )

    print(f"📝 Synced SRT subtitles exported: {srt_path} ({len(cues)} cues)")


def main():
    parser = argparse.ArgumentParser(description="Core Longform Video Voice Restoration Engine.")
    parser.add_argument("-i", "--input", required=True, help="Input video path.")
    parser.add_argument("-o", "--output", help="Output video path (default: <input>_clean.mp4).")
    parser.add_argument(
        "--pad-start",
        type=float,
        default=DEFAULT_PAD_START,
        help=f"Lead-in padding before speech in seconds (default: {DEFAULT_PAD_START}).",
    )
    parser.add_argument(
        "--pad-end",
        type=float,
        default=DEFAULT_PAD_END,
        help=f"Trailing padding after speech in seconds (default: {DEFAULT_PAD_START}).",
    )
    parser.add_argument(
        "--max-pause",
        type=float,
        default=DEFAULT_MAX_PAUSE,
        help=f"Silence gap threshold in seconds before cutting (default: {DEFAULT_MAX_PAUSE}).",
    )
    parser.add_argument(
        "--extra-fillers",
        nargs="*",
        default=[],
        help="Additional filler words to strip (e.g. --extra-fillers basically literally).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable default two-pass loudnorm audio normalization before processing.",
    )
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=DEFAULT_TARGET_LUFS,
        help=f"Target integrated loudness in LUFS (default: {DEFAULT_TARGET_LUFS}).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore existing .whisper_cache.json (and re-run normalization).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview cut stats and export .srt without rendering video.",
    )

    args = parser.parse_args()
    resolved_path = os.path.abspath(os.path.expanduser(args.input))

    if not os.path.exists(resolved_path):
        print(f"❌ Target video path not found: {resolved_path}")
        sys.exit(1)

    base_name, ext = os.path.splitext(resolved_path)
    output_video = args.output if args.output else f"{base_name}_clean{ext}"

    working_path = resolved_path
    working_path = resolved_path
    created_norm_file = None

    try:
        if not args.no_normalize:
            working_path = normalize_video_audio(
                resolved_path,
                target_lufs=args.target_lufs,
                force=args.no_cache,
            )
            if working_path != resolved_path:
                created_norm_file = working_path

        raw_words = get_cached_words(
            working_path,
            use_cache=not args.no_cache,
            cache_source_path=resolved_path,
        )
        active_fillers = set(FILLER_TOKENS) | {w.lower() for w in args.extra_fillers}
        vocal_blocks, kept_words = build_speech_blocks(
            raw_words,
            filler_tokens=active_fillers,
            max_pause_gap=args.max_pause,
        )

        if args.dry_run:
            padded_ranges = compute_padded_ranges(
                vocal_blocks, p_start=args.pad_start, p_end=args.pad_end
            )
            if not padded_ranges:
                print("❌ No valid speech remaining with current thresholds.")
                return

            original_duration = get_media_duration(working_path)
            est_duration = sum(pe - ps for ps, pe in padded_ranges)
            print(
                f"🧪 Dry Run Preview ({len(padded_ranges)} fragments "
                f"| pad: -{args.pad_start:.2f}s / +{args.pad_end:.2f}s "
                f"| max-pause: {args.max_pause:.2f}s):"
            )
            if original_duration > 0:
                trimmed = max(0.0, original_duration - est_duration)
                pct_saved = (trimmed / original_duration) * 100
                print(
                    f"📊 Est. Time: {format_duration(original_duration)} ➔ "
                    f"{format_duration(est_duration)} "
                    f"(Removes {format_duration(trimmed)} / {pct_saved:.1f}% dead air & fillers)"
                )
            srt_output = f"{os.path.splitext(output_video)[0]}.srt"
            export_trimmed_srt(srt_output, kept_words, padded_ranges)
            return

        padded_ranges = stitch_longform_locally(
            working_path,
            output_video,
            vocal_blocks,
            p_start=args.pad_start,
            p_end=args.pad_end,
        )

        if padded_ranges:
            srt_output = f"{os.path.splitext(output_video)[0]}.srt"
            export_trimmed_srt(srt_output, kept_words, padded_ranges)
    finally:
        if created_norm_file and not args.dry_run and os.path.exists(created_norm_file):
            try:
                os.remove(created_norm_file)
                print(f"🧹 Removed temporary normalized video: {created_norm_file}")
            except OSError as e:
                print(f"⚠️  Could not remove temporary file {created_norm_file} ({e})")


if __name__ == "__main__":
    main()
