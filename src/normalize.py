from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

TARGET_I = -14.0
TARGET_TP = -1.0
TARGET_LRA = 11.0


def measure_loudness(
    input_path: Path,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
) -> dict[str, str]:
    """Run FFmpeg loudnorm Pass 1 and return measured loudness JSON stats."""
    af = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(input_path),
        "-vn",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    matches = re.findall(r"\{[\s\S]*?\}", proc.stderr)
    if not matches:
        raise RuntimeError(f"FFmpeg loudnorm produced no JSON stats for {input_path}")
    return json.loads(matches[-1])


def normalize_video_audio(
    input_path: Path,
    output_path: Path | None = None,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    audio_bitrate: str = "384k",
) -> Path:
    """Normalize audio in-place to a sibling file while stream-copying video."""
    src = Path(input_path)
    dst = Path(output_path) if output_path else src.with_name(f"{src.stem}_norm{src.suffix}")
    stats = measure_loudness(src, target_i=target_i, target_tp=target_tp, target_lra=target_lra)

    af = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={stats['input_i']}"
        f":measured_TP={stats['input_tp']}"
        f":measured_LRA={stats['input_lra']}"
        f":measured_thresh={stats['input_thresh']}"
        f":offset={stats['target_offset']}"
        f":linear=true:print_format=summary"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-i",
        str(src),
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
        audio_bitrate,
        "-ar",
        "48000",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst
