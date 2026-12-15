---
name: keyframe
description: "Extract key frames and timestamped transcripts from video or audio files. Produces semantically distinct screenshots and optional pyannote speaker labels on Whisper transcript segments."
argument-hint: "<path to video/audio file>"
---

# $keyframe

Extract key frames and/or a timestamped transcript from a video or audio file.

## When to use

- User shares a video file and wants to understand what's in it
- User wants screenshots from a screen recording or meeting recording
- User wants a transcript of spoken content in a video or audio file

## Workflow

1. **Identify the file.** The user provides a path to a video (.mp4, .mov, .mkv) or audio (.m4a, .mp3, .wav) file.

2. **Run the command:**
   ```bash
   keyframe "<path to file>"
   ```
   For multiple files, use persistent warm batch mode (reuses loaded models and prefetches the next video at depth 1):
   ```bash
   keyframe batch "<file1>" "<file2>"
   printf '%s\n' "<file1>" "<file2>" | keyframe batch --from-stdin
   ```
   Output goes to `<input-file-folder>/<filename>_extracted/` by default (falls back to `/tmp` if that folder isn't writable). Use `-o` to override (in `keyframe batch`, `-o` sets the parent directory for per-file `<filename>_extracted/` folders; `--from-stdin` emits per-file JSON-lines status on stdout):

   Flags:
   - `--frames-only` — skip transcript
   - `--transcript-only` — skip frames
   - `--no-speaker-detection` — skip pyannote speaker detection
   - `--whisper-model medium` — transcription model (default: medium)
   - `--transcription-backend auto|mlx|faster-whisper|whisper` — automatic MLX/faster-whisper/Whisper selection or an explicit backend
   - `--diarization-device auto|cpu|mps|cuda` — speaker-detection device
   - `--stage-concurrency auto|serial|parallel` — model-stage scheduling policy
   - `--pass1-clusters 20` — more candidate frames (default: 15)
   - `--similarity-threshold` — deprecated no-op; do not tune with this flag

   On Linux x86-64, the first frame-capable run automatically provisions and
   verifies an isolated `uv venv` at
   `$XDG_DATA_HOME/keyframe/paddle-venv/<py-abi>/3.3.1-ocr3.8.0-<flavor>/`
   (default `~/.local/share/keyframe/paddle-venv/...`) containing
   `paddlepaddle==3.3.1` or `paddlepaddle-gpu==3.3.1` plus `paddleocr==3.8.0`,
   and runs OCR in an isolated worker subprocess so Paddle stays out of
   Keyframe's main venv. Each verified worker venv stores a per-venv
   `ready.json` marker. A visible NVIDIA GPU needs compute capability 7.5+ and
   CUDA 11.8+; otherwise Keyframe uses a verified CPU worker. Non-OOM GPU
   failures record a host marker at
   `$XDG_STATE_HOME/keyframe/paddle-gpu-failure.json` (default
   `~/.local/state/keyframe/paddle-gpu-failure.json`) and stay on CPU until the
   driver/GPU changes or `keyframe setup-paddle --force` is run. If both GPU and
   CPU worker setup fail, frame extraction is unavailable but
   `--transcript-only` still works. macOS continues to use Apple Vision with no
   Paddle or `uv` setup.

   The automatic backend uses pinned MLX-Whisper on Apple Silicon running macOS 14 or newer, `faster-whisper` (`float16`, CUDA) on Linux when `faster_whisper` is importable and a CUDA GPU is visible, and OpenAI Whisper elsewhere. Supported Macs resolve the exact pinned snapshot from the local cache before permitting a network download; unsupported platforms neither install MLX nor request its weights. Eligible automatic MLX or `faster-whisper` failures retry OpenAI Whisper in a fresh worker. Automatic diarization prefers MPS on Darwin ARM64, CUDA elsewhere when available, and CPU otherwise. Eligible automatic MPS compute failures retry once in a fresh CPU worker; explicit MPS and non-compute failures are strict. MPS workers disable PyTorch's implicit CPU fallback so retries cannot bypass scheduler admission or evidence. Speaker detection is attempted by default when `HF_TOKEN` exists; pyannote then adds segment-level labels to Whisper segments. To enable it, accept the pyannote model terms at `https://huggingface.co/pyannote/speaker-diarization-community-1`, create a Hugging Face token at `https://huggingface.co/settings/tokens`, and export it as `HF_TOKEN`. If `HF_TOKEN` is missing or pyannote access fails, Keyframe warns and keeps the unlabeled Whisper transcript. The two exact known harmless pyannote warnings are condensed; unrelated warnings stay visible, and malformed diarization rows cannot be published.

   In automatic concurrency mode, independent stages can overlap after 10%-headroom admission. macOS uses physical-memory pressure evidence with a bounded `vm_stat` fallback and never counts swap. MLX transcription, MPS diarization, and MPS frames share the Apple accelerator and remain serialized. CPU diarization retains the existing overlap behavior, including a fresh admission decision before a fallback can overlap frames.

   Reliable intervals select one of the five normal topology expressions or ten retry-aware variants. `T`, `R`, `D`, `F`, `M`, and `E` are transcription, failed MPS attempt, successful diarization, frames, transcript merge/output, and manifest enrichment/promotion.

3. **Present results.** Read the transcript first; treat it as narrative authority for what was said. Use `frames/manifest.json` as the frame triage index. Describe only what is visibly shown in frame images, and distinguish “frame visibly shows X” from “speaker said X near this timestamp.”

## Output

```
<output_dir>/
  frames/
    frame_000064_4.00s.png
    captions.json
    manifest.json
  sampling.checkpoint.npz     # Durable Pass 1 sampling checkpoint reused on matching retry
  transcript.raw.json         # Durable raw transcript before speaker assignment
  diarization.json            # Current successful pyannote checkpoint, when run
  transcript.txt              # Speaker-labeled when pyannote labels overlap
  transcript.json             # Includes speaker only on labeled segments
```

`sampling.checkpoint.npz` is reused on retry when the video and Pass 1 settings match, and `transcript.raw.json` remains available if a later independent stage fails.

## Grounding Rules

- Never claim annotations, highlights, arrows, red marks, or callouts unless directly visible.
- If uncertain, say “no annotations visible” or “unclear.”
- Do not describe transcript content as if it appears visually in the frame.

## Installation

If `keyframe` is not found: install via `mise-en-place` (`mise-en-place install keyframe`) or `uv tool` with managed Python 3.12 (`uv tool install --python 3.12 --python-preference only-managed git+ssh://git@github.com/charlesnpx/keyframe.git && keyframe install-skills`).

If Linux Paddle worker setup fails, run `keyframe setup-paddle --force`; use
`keyframe setup-paddle --json` for machine-readable diagnostics, or set
`KEYFRAME_PADDLE_TIMEOUT` / `--timeout <seconds>` (no overall download timeout
by default; `0` disables timeouts).
