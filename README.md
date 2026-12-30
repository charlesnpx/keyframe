# keyframe

Extract key frames and timestamped, optionally speaker-labeled transcripts from video files using OCR, CLIP, Whisper, and pyannote. All models run locally.

## Install

```bash
# via mise-en-place (recommended; uses uv tool with managed Python 3.12 and syncs skills)
mise-en-place install keyframe

# or directly via uv tool with managed Python 3.12
uv tool install --python 3.12 --python-preference only-managed git+ssh://git@github.com/charlesnpx/keyframe.git
uv tool install --python 3.12 --python-preference only-managed git+https://github.com/charlesnpx/keyframe.git
uv tool install --force --reinstall --python 3.12 --python-preference only-managed .

# install Claude Code / Codex skills (when installing directly without mise-en-place)
keyframe install-skills
keyframe install-skills --install --target all --json --install-root /tmp/keyframe-skill-stage
```

`--install-root` is intended for delegated installers such as `mise-en-place`.
It stages files under the supplied directory as if it were `$HOME` and reports
the staged absolute paths in JSON.

### Prerequisites

- `uv` (recommended; `uv tool install --python 3.12 --python-preference only-managed` fetches standalone Python 3.12 automatically, including on hosts whose default Python is 3.14+).
- Keyframe's runtime environment supports Python 3.11, 3.12, or 3.13 (Python 3.12 is recommended; Python 3.14 is not supported for the Keyframe venv).
- ffmpeg (required by Whisper for audio extraction)
  ```bash
  brew install ffmpeg
  ```
- Optional for speaker detection: `HF_TOKEN` with access to the pyannote diarization model.
  Accept the model terms at <https://huggingface.co/pyannote/speaker-diarization-community-1>,
  create a token at <https://huggingface.co/settings/tokens>, then export it:
  ```bash
  export HF_TOKEN=hf_...
  ```

Linux frame extraction is supported on x86-64. NVIDIA acceleration requires a
visible CUDA GPU with compute capability 7.5 or newer and a driver/runtime that
supports CUDA 11.8 or newer. AMD ROCm, Linux ARM, and Windows Paddle GPU setup
are not supported.

### SSL issues

If you hit SSL cert errors when models download for the first time:

```bash
# Install Python's default certificates (fixes most SSL issues)
/Applications/Python\ 3.12/Install\ Certificates.command

# Or if behind a corporate proxy, point to your CA bundle
export SSL_CERT_FILE=/path/to/corporate-ca-bundle.crt
```

### Model downloads (first run)

These download automatically on first use and are cached:
- **CLIP ViT-B-32** (~350MB) — image/text embeddings
- **Whisper medium** (~1.4GB) -- MLX-Whisper on supported Apple Silicon Macs, `faster-whisper` (`float16`, CUDA) on Linux CUDA when available, OpenAI Whisper elsewhere
- **pyannote speaker diarization** — segment-level speaker labels when `HF_TOKEN` is configured
- **Isolated Linux PaddleOCR worker** -- `paddlepaddle==3.3.1` (or `paddlepaddle-gpu==3.3.1`) plus `paddleocr==3.8.0` provisioned automatically into a dedicated `uv venv` on the first Linux frame extraction

MLX dependencies and weights are gated to Apple Silicon running macOS 14 or
newer. Linux, Windows, Intel Macs, and older macOS releases do not install MLX
and do not request MLX model weights. On a supported Mac, Keyframe resolves the
exact pinned MLX revision from the local Hugging Face cache first. It permits a
network download only when that exact snapshot is genuinely absent, so a warm
run does not wait on online model resolution.

On Linux x86-64, Keyframe keeps `paddlepaddle`, `paddlepaddle-gpu`, and
`paddleocr` completely out of its main environment. On the first frame-capable
run, Keyframe probes `nvidia-smi`, respects `CUDA_VISIBLE_DEVICES`, and selects
the highest compatible official Paddle wheel (`cu130`, `cu129`, `cu126`, or
`cu118`, or `cpu` when no eligible NVIDIA GPU is visible). Keyframe bundles `uv`
as a Linux x86-64 dependency so seedless and `uv tool` installs can provision
the worker without `pip` or `ensurepip`.

The worker is created as an isolated `uv venv` at
`$XDG_DATA_HOME/keyframe/paddle-venv/<py-abi>/3.3.1-ocr3.8.0-<flavor>/`
(default `~/.local/share/keyframe/paddle-venv/...`) containing
`paddlepaddle==3.3.1` or `paddlepaddle-gpu==3.3.1` together with
`paddleocr==3.8.0`. Downloads are cached under
`$XDG_CACHE_HOME/keyframe/uv/paddle-<flavor>/` and
`$XDG_CACHE_HOME/keyframe/uv/paddleocr/` for offline reuse. Before promoting a
staged worker venv, Keyframe spawns the isolated OCR worker subprocess and runs
a live smoke prediction; once verified, it writes a per-venv `ready.json`
marker inside the worker directory.

If GPU worker initialization or verification fails for a non-OOM reason,
Keyframe falls back to CPU and writes a host GPU failure marker at
`$XDG_STATE_HOME/keyframe/paddle-gpu-failure.json` (default
`~/.local/state/keyframe/paddle-gpu-failure.json`) so subsequent runs do not
repeatedly retry the failing GPU on the same driver and GPU UUID. The marker
clears automatically when the NVIDIA driver or GPU changes, or when you run
`keyframe setup-paddle --force`. On Linux x86-64, `keyframe install-skills`
also offers to run `keyframe setup-paddle` right away. `keyframe setup-paddle`
reports any obsolete legacy `$XDG_DATA_HOME/keyframe/paddle/` directory, and
`--force` removes it. Run or retry setup manually with:

```bash
keyframe setup-paddle
keyframe setup-paddle --force
keyframe setup-paddle --json
keyframe setup-paddle --timeout 1800
```

`keyframe setup-paddle [--force] [--json] [--timeout <seconds>]` streams
download progress to `stderr` (so `--json` stdout stays valid). Paddle runtime
download and install commands have no overall wall-clock timeout by default
(with a 300s per-request `UV_HTTP_TIMEOUT` unless overridden), while worker
verification defaults to 300 seconds. Set `KEYFRAME_PADDLE_TIMEOUT` or pass
`--timeout <seconds>` to set an explicit timeout (`0` disables the timeout). If
neither a GPU nor a CPU worker can be provisioned (for example, a fresh offline
install), frame extraction stops with the repair command while
`--transcript-only` remains available. macOS continues to use Apple Vision with
no Paddle or `uv` setup.

### Optional NVIDIA text recognition

Linux x86-64 users with CUDA Paddle 3.3.1, PaddleOCR 3.8.0 and PaddleX 3.8.0
can return the highest probability and its index directly from the GPU.
The classifier uses the same weights and full softmax. This option reduces
the data copied from GPU memory. It leaves frame selection settings unchanged.

After a standard run caches the PP-OCRv6 medium recognition model, run the
following from the source checkout with Python 3.11–3.13. Use a new directory
outside the checkout. The builder checks both input and output files and
copies the model parameters locally. It needs no network access.

```bash
graph="$HOME/.cache/keyframe/ocr-top1"
python3 scripts/build_ocr_top1.py "$graph"
KEYFRAME_OCR_TOP1_DIR="$graph" keyframe video.mp4 -o ./output-dir
```

Use `--source PATH` on the builder for a different local model cache.
The graph directory passed to Keyframe must be absolute. Look for
`GPU top-1 OCR decoded` in the log to confirm use. Leave the variable unset
for standard OCR. If the graph fails validation, the worker uses standard
OCR. Apple Vision and CPU OCR do not use this graph.

## Usage

### Full extraction (frames + transcript)

```bash
keyframe video.mp4
keyframe video.mp4 -o ./output-dir
```

### Read speech while frames are still processing

For a full extraction, launch the command as a background job and keep its
log open. Give each job a fresh log and output directory. Keyframe flushes a
line with a JSON object after each available speech milestone. Match its
`directory` and `run_id` to this job. In queue mode these lines go to stderr.

* `[speech] words` means you can search `transcript.raw.json` for words and
  times. Speaker assignment is pending. This line is optional.
* `[speech] ready` means all listed transcript files are ready to read.
  Check `segments`, `labeled` and `mixed` before attributing speech. A job
  with no speech or no usable speaker labels can still reach this point.

You can inspect a time immediately with `keyframe look video.mp4 --at 02:10.5 --count 6`.
Use the original video for that lookup. Wait for a successful full extraction
before using the folder for saved images, OCR, evidence or timeline queries.
Earlier files can survive in a reused folder, and frame processing can fail
after speech succeeds. Always check the command's final status.

### Frames only

```bash
keyframe video.mp4 --frames-only
```

### Inspect a moment

```bash
keyframe look video.mp4 --at 02:10.5
keyframe look video.mp4 --at 02:10.5 --count 6
keyframe look ./extraction --range 02:10 02:20 --max-frames 12 --json
keyframe evidence ./extraction --at 02:10.5
keyframe evidence ./extraction --range 02:10 02:20
```

An extraction folder must contain a timeline pointing to the original video.
You can also pass a relocated video directly. Times accept seconds, MM:SS
or HH:MM:SS.s. A point query returns the first frame at or after that time.
A range covers up to 60 seconds at two samples per second, including an
aligned endpoint. The first sample and the largest local changes are kept
in capture order. The default limit is 12 images including the first. Check
the reported omitted times with a narrower range. Small changes and events
between samples can be missed. Every request creates its own directory in
the system temporary folder or under `-o`. This command uses FFmpeg and
image comparisons without loading models.

### Transcript only

```bash
keyframe video.mp4 --transcript-only
keyframe recording.m4a --transcript-only
```

### Transcript without speaker detection

Speaker detection is enabled by default when `HF_TOKEN` is present. To keep the transcript unlabeled:

```bash
keyframe recording.m4a --transcript-only --no-speaker-detection
```

### Backend and concurrency controls

```bash
# Automatic: MLX on a supported Mac, faster-whisper on Linux CUDA, OpenAI Whisper elsewhere
keyframe recording.m4a --transcript-only --transcription-backend auto

# Force faster-whisper (CUDA float16 on Linux)
keyframe recording.m4a --transcript-only --transcription-backend faster-whisper

# Force the portable OpenAI Whisper backend
keyframe recording.m4a --transcript-only --transcription-backend whisper

# Force CPU speaker detection even when MPS or CUDA is available
keyframe recording.m4a --transcript-only --diarization-device cpu

# Force serial stages for a memory-constrained machine
keyframe recording.m4a --transcript-only --stage-concurrency serial
```

`--transcription-backend` accepts `auto|mlx|faster-whisper|whisper`. Explicit
`--transcription-backend mlx` or `--transcription-backend faster-whisper` fails
during preflight on unsupported or unprepared machines, before importing the
backend or acquiring a model. `auto` can recover from an eligible MLX or
`faster-whisper` import, acquisition, load, or inference failure by exiting that
worker and starting a fresh OpenAI Whisper worker. Explicit
`--diarization-device mps` likewise fails during preflight when MPS is
unavailable. Automatic MPS diarization retries once on CPU only for a typed MPS
model-initialization or inference compute failure; explicit MPS is strict, and
authentication, acquisition, decoding, and checkpoint failures do not trigger
that fallback. MPS workers force PyTorch's implicit CPU fallback off so every
CPU retry is admitted and reported by Keyframe.

### Batch / queue mode

Process multiple recordings in one persistent process to avoid per-file Python startup and model reloads. A bounded depth-1 CPU prefetch worker probes and decodes the next video while the current video runs on GPU:

```bash
# Process explicit files (outputs go next to each file, or under -o as <stem>_extracted/)
keyframe batch video1.mp4 video2.mp4 -o ./outputs

# Stream newline-delimited paths from stdin and emit per-file JSON-lines status on stdout
printf '%s\n' video1.mp4 video2.mp4 | keyframe batch --from-stdin -o ./outputs
```

In `--from-stdin` mode, human logs are routed to `stderr` so `stdout` contains one JSON status object per processed file (`status: "ok" | "error" | "cancelled"`). A failure on one file is isolated and reported while remaining files continue; the process exits non-zero if any file failed or was interrupted.

### As a Claude Code skill

```
/keyframe ~/Downloads/meeting-recording.mp4
```

### As a Codex skill

```
$keyframe ~/Downloads/meeting-recording.mp4
```

## Commands

| Command | Description |
|---------|-------------|
| `keyframe <file>` | Extract frames + transcript |
| `keyframe extract <file>` | Same as above (explicit subcommand) |
| `keyframe batch <file ...>` | Process multiple files with warm models and depth-1 prefetch |
| `keyframe batch --from-stdin` | Read newline-delimited paths from stdin and emit JSON-lines status |
| `keyframe setup-paddle [--force] [--json] [--timeout <seconds>]` | Report, install, or repair the isolated Linux PaddleOCR worker venv |
| `keyframe install-skills` | Install Claude Code and Codex skills |

## Flags

| Flag | Default | Description |
|------|---------|-------------|
| `-o, --output` | `<input-file-folder>/<video>_extracted/` | Output directory (falls back to `/tmp` if the input folder isn't writable) |
| `--frames-only` | | Skip transcript extraction |
| `--transcript-only` | | Skip frame extraction |
| `-i, --sample-interval` | `0.5` | Sample one frame every N seconds |
| `-c, --pass1-clusters` | `15` | CLIP moments that can be added between stable screens (1-64) |
| `--max-clustering-memory-mb` | `2048` | Memory admission limit for each isolated average-linkage worker |
| `--max-frame-cache-mb` | `8192` | Maximum size of the temporary, lossless candidate-frame cache |
| `--frame-cache-dir` | OS temp directory | Override the directory used for the temporary candidate-frame cache |
| `--max-images` | `400` | Maximum number of saved images; the log lists the time of each screen over the limit |
| `--debug-qa-targets` | off | JSON target windows for diagnosing missed images |
| `-w, --whisper-model` | `medium` | Whisper model: tiny/base/small/medium/large |
| `--transcript-format` | `txt` | Output format: txt/srt/vtt/json |
| `--transcription-backend` | `auto` | Transcription backend: auto/mlx/faster-whisper/whisper |
| `--diarization-device` | `auto` | Speaker-detection device: auto/cpu/mps/cuda |
| `--stage-concurrency` | `auto` | Transcript-stage policy: auto/serial/parallel |
| `--no-speaker-detection` | | Skip pyannote speaker detection |

## How it works

### Key frame extraction

1. **Pass 1 (sampling):** Decode one frame every 0.5 seconds and compare it with the previous sample and with the last stable screen. A small copy finds large changes by region. The full-size frame finds small changes. A screen that stays for about one second becomes a stable period. The saved image of a period is a sample in which no control is covered and nothing moves. Of equal samples, it is the one nearest to the middle. Areas that change all the time, such as a camera tile or a countdown, do not start new periods. CLIP vectors are made from small crops.

2. **Small changes:** OCR reads only the changed area, before and after. A real change to a number, ID, status or control label makes a new screen. Look-alike characters count as equal.

3. **Selection:** Periods of the same screen are joined, and each period keeps its own time. One full-size image of each screen goes into a private, lossless cache under the OS temporary directory (or `--frame-cache-dir`), and OCR reads it once. A short screen with no new text is dropped, then the image limit is applied. On Linux x86-64, OCR runs in the isolated PaddleOCR worker subprocess on the selected `gpu:N` or `cpu` device and exits between stages to release VRAM; if GPU initialization or its first prediction fails and succeeds on CPU, that frame is retried once and the run continues on CPU. On macOS, Apple Vision handles OCR directly with no Paddle or `uv` setup.

### Transcript extraction

Whisper always provides the transcript text and segment boundaries. `auto`
selects pinned MLX-Whisper weights on Apple Silicon running macOS 14 or newer,
`faster-whisper` (`float16`, CUDA) on Linux when `faster_whisper` is importable
and a CUDA GPU is visible, and OpenAI Whisper elsewhere (on CUDA when available
and CPU otherwise).
PyTorch MPS is not used for transcription because it was only marginally faster
and materially changed the tested transcript.

When `HF_TOKEN` is set, pyannote detects speakers with
`pyannote/speaker-diarization-community-1`. Keyframe assigns words to
speaker turns by the duration of their overlap, then splits the transcript
at speaker changes. It smooths brief isolated flips within a phrase.
When a lightweight pre-check confirms a single speaker, Keyframe skips full speaker
clustering and labels the recording as `SPEAKER_00`. Speaker
detection shows stage-prefixed progress after model loading and audio decoding.
On Darwin ARM64, automatic speaker detection prefers Torch MPS; elsewhere it
prefers CUDA when available and then CPU. Explicit unavailable MPS or CUDA
requests fail during preflight. An automatic MPS compute failure retries once
in a fresh CPU worker after a new scheduler admission decision. Explicit MPS
requests and non-compute failures remain strict.
MPS workers disable PyTorch's implicit CPU fallback so unsupported kernels
cannot bypass scheduler admission or fallback evidence.
If `HF_TOKEN` is missing or speaker detection fails, Keyframe warns and keeps
the unlabeled Whisper transcript. The two known harmless pyannote warnings
about unavailable TorchCodec decoding and a too-short pooling window are
condensed; changed or unrelated warnings remain visible. Every pyannote row is
validated for finite, non-negative timestamps, positive duration, and a
non-empty speaker before the diarization checkpoint can be published.

Each model stage runs in a disposable spawned process. In `auto` concurrency
mode, stages using independent resources may overlap only when the model-aware
memory check (including 10% headroom) admits them. This retains MLX/CUDA
transcription overlap with CPU diarization and CPU transcription overlap with
MPS diarization. CPU transcription plus CPU diarization additionally requires
at least four CPUs. On macOS, automatic admission uses `memory_pressure -Q`
with physical memory from `sysctl`; a bounded `vm_stat` calculation is the
fallback, and swap is never counted. MLX transcription, MPS diarization, and
MPS frame extraction all share the Apple accelerator and therefore run
serially. A full run makes a fresh scheduling decision after transcription and
again before any CPU diarization fallback. CPU diarization can overlap
MPS/CUDA frames when current pressure admits it; if MPS fails while independent
CPU frame work is already running, the CPU retry starts after those frames.
Linux frame scheduling accounts for the Paddle OCR device separately from the
Torch CLIP device, so GPU OCR remains mutually exclusive with another
stage using that CUDA device even when Torch frame models run on CPU.
`parallel` may override
CPU-count and memory admission with a warning, but never shared-accelerator
exclusion.

Without a diarization retry, reliable parent-monotonic intervals select one of
five full-run critical paths:
`max(T + F, D) + M + E`, `max(T, D) + F + M + E`,
`T + max(D, F) + M + E`, `T + D + F + M + E`, or
`T + F + M + E`. Here `T`, `D`, and `F` are transcription, diarization, and
frame intervals. `M` counts only speaker merge and output time outside the
frame intervals. If they overlap, `speech_publication` reports the full merge
and write time. `E` is timeline assembly and frame publication. A failed MPS
attempt is represented separately as `R`. Then
ten retry-aware expressions also cover a failed MPS attempt overlapping CPU
frames before the CPU retry begins. The scheduler derives
the expression from recorded stage intervals rather than inferring overlap from
launch intent.

The raw transcript checkpoint is atomically published as soon as transcription
finishes, before speaker assignment. A later diarization or frame failure does
not erase that completed checkpoint. The raw checkpoint keeps each word and
its timing. The timeline and final transcripts omit word lists.

Speaker labels such as `SPEAKER_00` are local to one recording. When voices
overlap for at least 0.75 seconds and a quarter of the spoken time, or half of the
words lack usable timing, text output marks the segment `[mixed]` and JSON includes
`"mixed": true`. Shorter overlaps have no mark. Check the recording
before attributing a statement in one of these segments to a specific person.

## Reading an extraction

Start with `timeline.txt`. Search for the relevant words or times and read the
surrounding lines. Each S row is speech. One row joins up to 20 seconds from the
same speaker when no image or gap falls inside it. Gaps longer than two seconds
between transcript segments get a marker. Verify the audio before concluding
a speaker stopped. Each F row names one lossless image,
with capture time rounded to tenths. For precise times, use `evidence` on a surrounding range and match the image ID. Open the file before
describing the screen. Speech may refer to a past or future screen.

The short text beside an image is a fallible OCR difference from the previous
capture. A likely new page gets a heading. Search `ocr.txt` for the full text
by image ID or to locate a control, number or label. An image gap of 30 seconds
or longer gets an explicit marker. Even a shorter gap can hide a change.
Use `keyframe look VIDEO --range START END` to check the original. It returns
large changes as images and lists the times of possible small changes, such as
one digit. Compare those times with `--at`. The first half-second bucket starts
at START. Each nonempty bucket contributes its first decoded frame. The tool
then ranks those samples by changes in brightness and color. With `--json`,
`sample_times` lists all samples and `frames` lists the images returned.
A change can fall between samples or be missed by the ranking step.

Once a transition is located, use `keyframe look VIDEO --at 12.48 --count 6`
to read up to six successive decoded frames starting at or after 12.48 seconds.
This bypasses ranking and preserves repeated frames. Use 1–12 frames, within
60 seconds of the request. Cite only the filenames and times you checked.
If displayed times coincide, report the frame order and the tie.
A later first frame leaves the intervening time unverified.

`not saved` rows list screen changes without their own image. Each has a reason:

| Reason | What it means |
|---|---|
| `similar picture F012` | An approximate comparison found no confirmed difference from F012. Small details can differ |
| `text only F012` | Only the recognized text matches. The picture can differ |
| `over image limit` | A distinct state that `--max-images` removed, with the most similar image |
| `partly loaded` | Much less text than the named image, and nothing new |
| `possible change` | Pixels without text changed. Nothing confirms a new state |
| `control covered` | The cursor covered a checkbox or option that then had a new state. The time of the click is not known |
| `brief` | The screen did not stay still for long enough |

A row shows at most five times. `3 times to 00:02:10.0` means that one entry joins three
separate events. To find the images for a time, use `keyframe evidence FOLDER --at TIME` or
`--range START END`. It reads the manifest and does not need the video:

| Result | What it means |
|---|---|
| `captured` | An image of that time. Only this shows the screen at the time itself |
| `lead only` | An image of another time, with the estimated period that an approximate comparison of pictures, or of text only, links to it. `uncertain` names listed changes in the same period |
| `not saved` | Each change without its own image, with its period, reason and place |
| `no linked image` | Times without a capture or similarity lead. A square bracket includes the endpoint and a parenthesis excludes it |
| `nearest` | The captures before and after, if no image is linked. They can show other screens |

A similarity lead verifies the image at its own capture time. A second visit needs
a separate observation. Use `keyframe look --at` with the source and cite the actual
returned time, which can be later than requested. Range searches select from
half-second samples and can miss brief changes. If no change is listed, a change
can still have been missed.
Periods include their start and exclude their end. A point link applies only to that instant.
For a range, `--json` gives the boundary flags in `uncovered_intervals`. A link alone
cannot establish that a state persisted. If only samples were checked, say “I saw
no dialog in the frames I checked. It could have appeared between them.”

## Output structure

```
output_dir/
  timeline.txt
  ocr.txt
  frames/
    F001_00-00-00.5.webp
    F002_00-00-18.5.webp
    diagnostics/
      manifest.json
  sampling.checkpoint.npz
  transcript.raw.json
  diarization.json
  transcript.txt
  transcript.json
```

The available files depend on the extraction mode. The sampling checkpoint is
reusable when the source and first-pass settings match. The raw transcript is
saved before speaker assignment. Diarization results belong to the current run.
Machine-readable times retain precision and subtitles follow their own formats.
The diagnostics distinguish capture timestamps from repeated occurrences,
each with its interval, representative and match reason. Repeated occurrences
do not prove that all visible details match. Indexes and images are staged
and checked before publication.

## Diagnosing missed images

Create a local JSON file with entries like this one.

```json
{"targets": [{"time": 75.5, "tolerance": 0.5, "label": "dialog"}]}
```

Run `keyframe video.mp4 --frames-only --debug-qa-targets targets.json -o run`.
See `run/frames/diagnostics/debug_qa_trace.json`. Times and tolerances are in
seconds. `captured` means a saved image falls in the window. Check the actual
image. A repeated period of a saved screen does not count as a capture. For a miss,
`cause` and `cause_detail` name the step that lost it, and `stable_screens` lists
the stable periods in the window.

When rerunning with a different image limit, copy the sampling checkpoint
to a new output directory to preserve the first result. Keyframe verifies the
source and sampling settings before reusing it.

## Tips

- For UI recordings with many important states: try `--pass1-clusters 20`
- Default transcription uses `--whisper-model medium` and `--transcription-backend auto`
- Use `--no-speaker-detection` when you want an unlabeled transcript or do not want to use `HF_TOKEN`
- CLIP adds images for visual changes between stable screens; text comparison decides the final selection.
