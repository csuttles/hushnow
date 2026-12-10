# hushnow

```bash

    _/                            _/
   _/_/_/    _/    _/    _/_/_/  _/_/_/    _/_/_/      _/_/    _/      _/      _/
  _/    _/  _/    _/  _/_/      _/    _/  _/    _/  _/    _/  _/      _/      _/
 _/    _/  _/    _/      _/_/  _/    _/  _/    _/  _/    _/    _/  _/  _/  _/
_/    _/    _/_/_/  _/_/_/    _/    _/  _/    _/    _/_/        _/      _/
```

Batch editing intended for my/your tarot videos

 * transcribes and tokenizes dialogue
 * generates a timestampp map and calculates .ts files to export
 * stores (or uses) cache once initial dialogue mapping is done (useful for tuning parameters and re-running)
 * supports dry runs for tuning / info
 * probes video metadata to calibrate bitrate of exported video for efficiency
 * calculates new bitrate based on source + a small margin of padding + 384k audio stream
 * stitches together .ts files as cleaned up mp4
 * producecs .srt and stats about file size and chunks
 * progess bar on render

## Usage

```bash
cjef@jaguar:[~/src/hushnow]:(main)
[Exit: 0] 02:19: poetry run hushnow --help
usage: hushnow [-h] -i INPUT [-o OUTPUT] [--pad-start PAD_START] [--pad-end PAD_END] [--max-pause MAX_PAUSE] [--extra-fillers [EXTRA_FILLERS ...]] [--no-cache]
               [--dry-run]

Core Longform Video Voice Restoration Engine.

options:
  -h, --help            show this help message and exit
  -i, --input INPUT     Input video path.
  -o, --output OUTPUT   Output video path (default: <input>_clean.mp4).
  --pad-start PAD_START
                        Lead-in padding before speech in seconds (default: 0.20).
  --pad-end PAD_END     Trailing padding after speech in seconds (default: 0.35).
  --max-pause MAX_PAUSE
                        Silence gap threshold in seconds before cutting (default: 0.50).
  --extra-fillers [EXTRA_FILLERS ...]
                        Additional filler words to strip (e.g. --extra-fillers basically literally).
  --no-cache            Ignore existing .whisper_cache.json and re-transcribe.
  --dry-run             Preview cut stats and export .srt without rendering video.
```

## Installing

```bash
git clone https://github.com/csuttles/hushnow
cd hushnow
poetry install
```


## Running

From the root directory of the repo on your system:

```bash
poetry env activate
```

```bash
cjef@jaguar:[~/src/hushnow]:(main)
[Exit: 2] 01:48: poetry run hushnow -i ~/Movies/2026-12-07\ 20-02-15.mp4
🔮 Loading local audio processing engine [deepdml/faster-whisper-large-v3-turbo-ct2] on cpu...
⏳ Analyzing voice tracking data and word timestamps...
   [VAD Segment] 1.49s -> 36.98s
   [VAD Segment] 37.84s -> 71.39s
   [VAD Segment] 83.47s -> 104.61s
   [VAD Segment] 105.52s -> 134.32s
   [VAD Segment] 134.91s -> 167.86s
   [VAD Segment] 168.94s -> 197.58s
   [VAD Segment] 198.93s -> 228.53s
   [VAD Segment] 231.32s -> 280.21s
   [VAD Segment] 281.36s -> 320.88s
   [VAD Segment] 321.06s -> 330.92s
   [VAD Segment] 331.25s -> 354.59s
   [VAD Segment] 355.76s -> 371.68s
   [VAD Segment] 372.16s -> 397.95s
   [VAD Segment] 399.88s -> 427.32s
   [VAD Segment] 432.69s -> 460.80s
   [VAD Segment] 461.62s -> 490.99s
   [VAD Segment] 507.37s -> 526.98s
   [VAD Segment] 528.62s -> 552.50s
   [VAD Segment] 553.23s -> 579.65s
   [VAD Segment] 580.12s -> 625.39s
   [VAD Segment] 626.25s -> 659.80s
   [VAD Segment] 661.14s -> 691.72s
   [VAD Segment] 692.01s -> 728.18s
   [VAD Segment] 728.66s -> 751.98s
   [VAD Segment] 752.79s -> 787.43s
   [VAD Segment] 787.99s -> 825.52s
   [VAD Segment] 826.67s -> 863.09s
   [VAD Segment] 864.05s -> 897.44s
   [VAD Segment] 898.93s -> 942.65s
   [VAD Segment] 943.12s -> 975.06s
   [VAD Segment] 977.85s -> 994.56s
💾 Saved raw word cache: /Users/cjef/Movies/2026-12-07 20-02-15.whisper_cache.json
🛠️  Rendering 132 .ts fragments @ 8881k video / 384k audio (pad: -0.20s / +0.35s | est. output: 13:09)...
⚡ [████████████████████░░░░░]  81.4% | Chunk 99/132 | 10:43/13:09
```

...later...

```bash
💾 Saved raw word cache: /Users/cjef/Movies/2026-12-07 20-02-15.whisper_cache.json
🛠️  Rendering 132 .ts fragments @ 8881k video / 384k audio (pad: -0.20s / +0.35s | est. output: 13:09)...
⚡ [█████████████████████████] 100.0% | Chunk 132/132 | 13:09/13:09
🔗 Remuxing .ts segments into final container...
🚀 Perfect frame-locked file generated: /Users/cjef/Movies/2026-12-07 20-02-15_clean.mp4
📊 Time: 16:36 ➔ 13:14 (Removed 03:22 / 20.3% dead air & fillers)
💾 Size: 955.9 MB ➔ 1.0 GB (+12.3%)
📝 Synced SRT subtitles exported: /Users/cjef/Movies/2026-12-07 20-02-15_clean.srt (328 cues)
```

## Testing

```bash
poetry run pre-commit run --all-files
poetry run pytest -v
```
