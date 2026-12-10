import argparse
import json
import os
import re
import sys

from faster_whisper import WhisperModel

FILLER_TOKENS = ["uh", "um", "umm", "uhm", "ah", "ahh", "er", "erm"]
DEBRIS_WORDS = [
    "and",
    "the",
    "these",
    "always",
    "call",
    "again",
    "with",
    "this",
    "here",
    "right",
    "just",
    "like",
    "so",
]
EMOTION_INDICATORS = [
    r"\bwow\b",
    r"\boh my god\b",
    r"\bhuge\b",
    r"\bmassive\b",
    r"\bshocking\b",
    r"\bunbelievable\b",
    r"\blook at that\b",
    r"\bcrazy\b",
    r"\bintense\b",
    r"\bprofound\b",
    r"\bbreakthrough\b",
    r"\bhidden\b",
    r"\bsecret\b",
]


def format_time(seconds: float) -> str:
    """Convert seconds into standard SRT timestamp format: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def format_youtube_chapter(seconds: float) -> str:
    """Convert seconds into YouTube description box format: MM:SS or HH:MM:SS"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def clean_tarot_title(text: str) -> str:
    """Polishes spacing, removes loose trailing grammar, and capitalizes terms cleanly."""
    text = re.sub(r'[.,\/#!$%\^&\*;:{}=\-_`~()?"\n]', " ", text)
    words = text.split()
    if not words:
        return ""

    while words and words[-1].lower() in DEBRIS_WORDS:
        words.pop()

    capitalized_words = []
    tarot_terms = [
        "pentacles",
        "swords",
        "cups",
        "wands",
        "of",
        "the",
        "queen",
        "king",
        "knight",
        "page",
        "ace",
        "lovers",
        "fool",
        "magician",
        "empress",
        "emperor",
        "chariot",
        "justice",
        "hermit",
        "wheel",
        "strength",
        "hanged",
        "death",
        "temperance",
        "devil",
        "tower",
        "star",
        "moon",
        "sun",
        "judgement",
        "world",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    ]

    for idx, word in enumerate(words):
        low_word = word.lower()
        if low_word in tarot_terms or idx == 0:
            if low_word in ["of", "the"] and idx != 0:
                capitalized_words.append(low_word)
            else:
                capitalized_words.append(word.capitalize())
        else:
            capitalized_words.append(word if word.isupper() else word.capitalize())

    return " ".join(capitalized_words)


def build_chapter_summary(card_name: str, full_sentence: str, index: int) -> str:
    """Generates dynamic chapter names featuring customized channel vocabulary traits."""
    clean_sentence = full_sentence.lower()
    is_emotional = (
        any(re.search(pat, clean_sentence) for pat in EMOTION_INDICATORS) or "!" in full_sentence
    )

    if any(w in clean_sentence for w in ["hopes", "fears", "hidden", "anxiety", "block"]):
        themes = ["Hopes & Fears", "Hidden Blocks", "Shadow Mirror Dynamics"]
    elif any(w in clean_sentence for w in ["future", "outcome", "manifest", "next", "coming"]):
        themes = ["Timeline Potential", "Manifestation Window", "The Path Forward"]
    elif any(w in clean_sentence for w in ["lesson", "spirit", "guide", "message", "above"]):
        themes = ["Spiritual Guidance", "Higher Self Perspective", "Alchemical Shift"]
    elif any(w in clean_sentence for w in ["action", "do", "advice", "step"]):
        themes = ["Actionable Wisdom", "Strategic Realignment", "Embodying the Energy"]
    else:
        themes = [
            "Deep Dive & Energy Breakdown",
            "Core Resonance Archetype Study",
            "Alignment Mastery Insights",
            "Subconscious Motifs Currents",
        ]

    selected_theme = themes[index % len(themes)]
    base_title = f"{card_name} - {selected_theme}"

    if is_emotional:
        prefixes = [
            "💥 CRITICAL REVEAL:",
            "🔥 MAJOR RESONANCE:",
            "✨ POTENT SHIFT:",
            "⚡ DIVINE ANCHOR:",
        ]
        base_title = f"{prefixes[index % len(prefixes)]} {base_title}"

    return base_title


def generate_dynamic_chapters(vocal_blocks, output_path):
    """Dynamically logs context chapters scaled by running timeline duration lengths."""
    print("📌 Crafting context-scaled dynamic Tarot chapters...")
    total_duration = vocal_blocks[-1]["end"] if vocal_blocks else 0.0
    calculated_gap = max(35.0, total_duration / 11.0)

    chapter_entries = ["00:00 Introduction & Energy Check-In"]
    last_chapter_time = -100.0
    recent_cards_logged = []

    card_pattern = r"\b((?:king|queen|knight|page|ace|one|two|three|four|five|six|seven|eight|nine|ten)\s+of\s+(?:pentacles|swords|cups|wands)|\bthe\s+(?:lovers|fool|magician|empress|emperor|chariot|wheel\s+of\s+fortune|tower|sun|moon|star|world|hermit|devil))\b"
    keyword_pattern = r"\b(layout|theme|meditation message|hopes and fears|overall outcome)\b"

    for idx, block in enumerate(vocal_blocks):
        marker_time = block["start"]
        text = block["text"].strip()

        if marker_time < 15.0 or len(chapter_entries) >= 24:
            continue

        card_match = re.search(card_pattern, text, re.IGNORECASE)
        keyword_match = re.search(keyword_pattern, text, re.IGNORECASE)

        if card_match:
            card_name = clean_tarot_title(card_match.group(0))
            if card_name in recent_cards_logged[-2:]:
                continue

            if marker_time - last_chapter_time >= calculated_gap:
                raw_title = build_chapter_summary(card_name, text, len(chapter_entries))
                chapter_title = clean_tarot_title(raw_title)

                timestamp = format_youtube_chapter(marker_time)
                chapter_entries.append(f"{timestamp} {chapter_title}")
                last_chapter_time = marker_time
                recent_cards_logged.append(card_name)

        elif keyword_match and not card_match:
            keyword_title = clean_tarot_title(keyword_match.group(0))
            if marker_time - last_chapter_time >= calculated_gap:
                timestamp = format_youtube_chapter(marker_time)
                chapter_entries.append(f"{timestamp} Channeling: {keyword_title}")
                last_chapter_time = marker_time

    if total_duration - last_chapter_time > calculated_gap * 0.5:
        chapter_entries.append(
            f"{format_youtube_chapter(total_duration - 10.0)} Wrap Up & Oracle Summary"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(chapter_entries))

    print(f"\n🎬 Generated YouTube Chapter Log ({len(chapter_entries)} segments created):")
    print("-" * 60)
    print("\n".join(chapter_entries))
    print("-" * 60)


def get_speech_segments(
    video_path, no_stash=False, model_name="deepdml/faster-whisper-large-v3-turbo-ct2", device="cpu"
):
    """Retrieves speech data logs via cached JSON files or processing engines."""
    base_name, _ = os.path.splitext(video_path)
    cache_path = f"{base_name}_whisper_cache.json"

    if not no_stash and os.path.exists(cache_path):
        print(f"📦 Found existing transcription stash: {cache_path}")
        try:
            with open(cache_path, "r", encoding="utf-8") as cache_file:
                return json.load(cache_file)
        except Exception:
            print("⚠️ Cache read error. Re-running transcription model.")

    print(f"🔮 Loading processing engine [{model_name}] on {device}...")
    # Leveraging performance thread configurations optimized for your environment layout
    model = WhisperModel(model_name, device=device, compute_type="int8", cpu_threads=8)

    print("⏳ Analyzing voice tracking data and transcribing audio blocks...")
    vad_config = {"min_silence_duration_ms": 1500, "speech_pad_ms": 500, "threshold": 0.35}

    segments, info = model.transcribe(
        video_path, vad_filter=True, vad_parameters=vad_config, word_timestamps=True
    )

    vocal_blocks = []
    for segment in segments:
        text = segment.text.strip()
        if text.lower() in FILLER_TOKENS:
            continue
        vocal_blocks.append({"start": segment.start, "end": segment.end, "text": text})

    vocal_blocks = sorted(vocal_blocks, key=lambda x: x["start"])
    try:
        with open(cache_path, "w", encoding="utf-8") as cache_file:
            json.dump(vocal_blocks, cache_file, indent=2, ensure_ascii=False)
        print(f"💾 Fresh transcription stash built successfully -> {cache_path}")
    except Exception:
        pass
    return vocal_blocks


def generate_srt(vocal_blocks, output_path):
    """Compiles clean, synchronized standard SubRip (.srt) subtitle blocks to disk."""
    srt_content = []
    for i, block in enumerate(vocal_blocks, start=1):
        start_time = format_time(block["start"])
        end_time = format_time(block["end"])
        srt_content.append(f"{i}\n{start_time} --> {end_time}\n{block['text']}\n")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_content))
        f.write("\n")
    print(f"📝 Subtitles exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Streamlined Tarot Channel Metadata Generator.")
    parser.add_argument("-i", "--input", required=True, help="Input video file path.")
    parser.add_argument(
        "--no-stash",
        action="store_true",
        help="Bypass existing JSON stash files and force a fresh audio re-scan.",
    )

    args = parser.parse_args()
    resolved_path = os.path.abspath(os.path.expanduser(args.input))
    if not os.path.exists(resolved_path):
        print(f"❌ Input video file path not found: {resolved_path}")
        sys.exit(1)

    base_name, _ = os.path.splitext(resolved_path)
    srt_output = f"{base_name}_subtitles.srt"
    chapters_output = f"{base_name}_chapters.txt"

    # Step 1: Fetch raw text transcription or read instant stash cache
    vocal_blocks = get_speech_segments(resolved_path, no_stash=args.no_stash)
    if not vocal_blocks:
        print("❌ Zero dialogue parsed.")
        return

    # Step 2: Compile native text subtitle layers
    generate_srt(vocal_blocks, srt_output)

    # Step 3: Run emotional scaling matrix logic for YouTube chapters
    generate_dynamic_chapters(vocal_blocks, chapters_output)
    print(
        "✨ Metadata processing complete! Clean subtitles and YouTube chapters stashed successfully."
    )


if __name__ == "__main__":
    main()
