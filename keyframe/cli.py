#!/usr/bin/env python3
"""
keyframe CLI — Extract key frames and transcripts from video files.

Usage:
    keyframe video.mp4
    keyframe video.mp4 -o ./output
    keyframe video.mp4 --frames-only
    keyframe video.mp4 --transcript-only
    keyframe look video.mp4 --range 00:04 00:12
    keyframe evidence ./extraction --at 00:04
    keyframe batch video1.mp4 video2.mp4
    keyframe batch --from-stdin
    keyframe install-skills
    keyframe setup-paddle
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import tomllib
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any


def _skill_bundle_dir() -> Path:
    """Resolve the bundled skill directory (works both in dev and installed)."""
    return Path(__file__).resolve().parent.parent / "skill"


def _version() -> str:
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.exists():
        try:
            return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        except Exception:
            pass
    try:
        return importlib_metadata.version("keyframe")
    except importlib_metadata.PackageNotFoundError:
        return "0.0.0"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _home_for_install(install_root: str | None) -> Path:
    return Path(install_root).expanduser().resolve() if install_root else Path.home()


def _target_specs(target: str = "all", install_root: str | None = None) -> dict[str, tuple[Path, Path]]:
    skill_dir = _skill_bundle_dir()
    home = _home_for_install(install_root)
    codex_home = home / ".codex" if install_root else Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    specs = {
        "claude": (skill_dir / "SKILL.md", home / ".claude" / "skills" / "keyframe" / "SKILL.md"),
        "codex": (skill_dir / "codex" / "SKILL.md", codex_home / "skills" / "keyframe" / "SKILL.md"),
    }
    if target == "all":
        return specs
    return {target: specs[target]}


def delegated_result(
    operation: str,
    target: str = "all",
    *,
    perform: bool = False,
    install_root: str | None = None,
) -> dict:
    result = {
        "schema": 1,
        "name": "keyframe",
        "version": _version(),
        "operation": operation,
        "kind": "delegated",
        "targets": {},
        "warnings": [],
    }
    if target == "tools":
        result["targets"]["tools"] = {"files": []}
        return result
    for target_name, (src, dst) in _target_specs(target, install_root).items():
        if operation == "install" and perform:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif operation == "uninstall" and perform:
            dst.unlink(missing_ok=True)
        rec = {"path": str(dst.resolve())}
        if operation == "install" and dst.exists():
            rec["sha256"] = _sha256(dst)
        result["targets"][target_name] = {"files": [rec]}
    return result


def install_skills(target: str = "all", *, json_mode: bool = False, install_root: str | None = None) -> list[str]:
    """Install bundled skills for Claude Code and Codex CLI."""
    result = delegated_result("install", target, perform=True, install_root=install_root)
    if json_mode:
        print(json.dumps(result, indent=2))
        return []
    if target == "tools":
        return ["Tools target is managed by mise-en-place"]
    installed = []
    for target_name, info in result["targets"].items():
        for f in info["files"]:
            installed.append(f"{target_name.title()} skill → {f['path']}")
    return installed


def _offer_paddle_setup() -> None:
    if platform.system() != "Linux" or platform.machine().lower() != "x86_64":
        return
    is_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
    if is_tty:
        try:
            answer = input(
                "Run `keyframe setup-paddle` now to prepare Linux Paddle OCR? [y/N] "
            )
        except (EOFError, KeyboardInterrupt):
            return
        if answer.strip().lower() in {"y", "yes"}:
            cmd_setup_paddle(
                argparse.Namespace(force=False, json=False, timeout=None)
            )
    else:
        print(
            "Tip: run `keyframe setup-paddle` to prepare the isolated Linux "
            "Paddle OCR worker before your first video job."
        )


def cmd_install_skills(args):
    target = getattr(args, "target", "all") if args is not None else "all"
    operation = "install"
    if getattr(args, "plan", False):
        operation = "plan"
    elif getattr(args, "uninstall", False):
        operation = "uninstall"
    json_mode = bool(getattr(args, "json", False))
    install_root = getattr(args, "install_root", None)
    if operation != "install" or json_mode:
        result = delegated_result(
            operation,
            target,
            perform=operation != "plan",
            install_root=install_root,
        )
        if json_mode:
            print(json.dumps(result, indent=2))
        else:
            for target_name, info in result["targets"].items():
                print(f"{operation} {target_name}:")
                for f in info["files"]:
                    print(f"  {f['path']}")
        return

    installed = install_skills(target, install_root=install_root)
    if installed:
        for msg in installed:
            print(f"  ✓ {msg}")
    else:
        print("  No supported CLIs found (claude, codex).")
        print("  Install Claude Code or Codex CLI first.")

    if not install_root:
        _offer_paddle_setup()


def _resolve_out_dir(video: Path, output: str | None) -> Path:
    """Resolve and create the output directory for an extraction run.

    When ``--output`` is not given, default to a folder next to the input file
    (``<input-file-folder>/<stem>_extracted``). If that folder isn't writable,
    fall back to ``/tmp``. An explicit ``--output`` is always honored verbatim.

    The directory is created here so the fallback triggers on the actual failure
    (EAFP) rather than a separate, advisory ``os.access`` pre-check.
    """
    if output:
        out_dir = Path(output)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    preferred = video.parent / f"{video.stem}_extracted"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path("/tmp") / f"{video.stem}_extracted"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _transcript_config(args):
    from keyframe.transcript_cli import TranscriptRunConfig

    return TranscriptRunConfig(
        model_name=args.whisper_model,
        fmt=args.transcript_format,
        transcription_backend=getattr(args, "transcription_backend", "auto"),
        diarization_device=getattr(args, "diarization_device", "auto"),
        stage_concurrency=getattr(args, "stage_concurrency", "auto"),
        speaker_detection=not bool(getattr(args, "no_speaker_detection", False)),
    )


def _preflight_transcript(args):
    from keyframe.transcript_cli import preflight_transcript_run

    return preflight_transcript_run(_transcript_config(args))


def _run_transcript(video: Path, out_dir: Path, preflight, *, supervisor=None):
    from keyframe.transcript_cli import run_supervised_transcript

    if supervisor is None:
        return run_supervised_transcript(video, out_dir, preflight)
    return run_supervised_transcript(
        video,
        out_dir,
        preflight,
        supervisor=supervisor,
    )


def _frame_config(
    args,
    *,
    device: str | None = None,
    ocr_device: str | None = None,
    paddle_runtime: Any | None = None,
):
    from keyframe.pipeline import KeyframeExtractionConfig

    return KeyframeExtractionConfig(
        sample_interval=args.sample_interval,
        pass1_clusters=args.pass1_clusters,
        device=device,
        ocr_device=ocr_device,
        paddle_runtime=paddle_runtime,
        max_images=getattr(args, "max_images", 400),
        max_clustering_memory_mb=getattr(args, "max_clustering_memory_mb", 2048),
        max_frame_cache_mb=getattr(args, "max_frame_cache_mb", 8192),
        frame_cache_dir=(
            Path(args.frame_cache_dir)
            if getattr(args, "frame_cache_dir", None)
            else None
        ),
        verbose_trace=bool(getattr(args, "verbose_trace", False)),
        debug_qa_targets_path=(
            Path(args.debug_qa_targets)
            if getattr(args, "debug_qa_targets", None)
            else None
        ),
        video_timing=getattr(args, "_video_timing", None),
    )


@dataclass(frozen=True)
class _RuntimePreflight:
    transcript_preflight: Any = None
    paddle_runtime: Any = None
    ocr_device: str = "cpu"
    frame_device: str | None = None


def _preflight_runtime(
    args,
    *,
    do_frames: bool,
    do_transcript: bool,
    err_stream=None,
) -> _RuntimePreflight:
    err = sys.stderr if err_stream is None else err_stream
    transcript_preflight = None
    if do_transcript:
        from keyframe.transcript import TranscriptionError

        try:
            transcript_preflight = _preflight_transcript(args)
        except (ValueError, TranscriptionError) as exc:
            print(f"Error: {exc}", file=err, flush=True)
            raise SystemExit(2) from None

    paddle_runtime = None
    ocr_device = "cpu"
    frame_device: str | None = None
    if do_frames:
        from keyframe.frame_preflight import (
            FramePreflightError,
            preflight_frame_runtime,
            resolve_frame_execution_device,
        )

        try:
            print("Frame runtime: loading dependencies...", flush=True)
            runtime = preflight_frame_runtime()
            paddle_runtime = runtime.paddle_runtime
            ocr_device = (
                paddle_runtime.ocr_device
                if paddle_runtime is not None and paddle_runtime.ocr_device is not None
                else "cpu"
            )
            if transcript_preflight is not None:
                from keyframe.full_pipeline import resolve_frame_device

                frame_device = resolve_frame_device(transcript_preflight)
            else:
                frame_device = resolve_frame_execution_device(runtime)
            _frame_config(
                args,
                device=frame_device,
                ocr_device=ocr_device,
                paddle_runtime=paddle_runtime,
            )
        except (FramePreflightError, ValueError) as exc:
            print(f"Error: {exc}", file=err, flush=True)
            raise SystemExit(2) from None
    else:
        try:
            _frame_config(args)
        except ValueError as exc:
            print(f"Error: {exc}", file=err, flush=True)
            raise SystemExit(2) from None

    return _RuntimePreflight(
        transcript_preflight=transcript_preflight,
        paddle_runtime=paddle_runtime,
        ocr_device=ocr_device,
        frame_device=frame_device,
    )


def _run_decode_phase(
    video: Path,
    args,
    *,
    frame_device: str | None = None,
    spill_dir: Path | None = None,
    cancel_event=None,
):
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.orchestrator import DecodePhase
    from keyframe.pipeline.trace import NoOpTraceSink

    cfg = _frame_config(args, device=frame_device)
    effective_spill_dir = spill_dir if spill_dir is not None else cfg.frame_cache_dir
    phase = DecodePhase(
        spill_dir=effective_spill_dir,
        cancel_check=(cancel_event.is_set if cancel_event is not None else None),
    )
    return phase.run(video, make_context(cfg, NoOpTraceSink()))


def _run_frame_generation(
    video: Path,
    out_dir: Path,
    args,
    session,
    *,
    frame_device: str | None = None,
    ocr_device: str | None = None,
    paddle_runtime: Any | None = None,
    predecoded=None,
    gpu_scheduler=None,
    preloader=None,
):
    from keyframe.frame_generation import StagedFrameGeneration
    from keyframe.pipeline import extract_keyframes

    if session.staging is None:
        raise RuntimeError("frame generation session did not initialize staging paths")
    extract_kwargs = {
        "report_output_dir": out_dir / "frames",
    }
    if predecoded is not None:
        extract_kwargs["predecoded"] = predecoded
    if gpu_scheduler is not None:
        extract_kwargs["gpu_scheduler"] = gpu_scheduler
    if preloader is not None:
        extract_kwargs["preloader"] = preloader
    result = extract_keyframes(
        video,
        session.staging.frames,
        _frame_config(
            args,
            device=frame_device,
            ocr_device=ocr_device,
            paddle_runtime=paddle_runtime,
        ),
        **extract_kwargs,
    )
    return StagedFrameGeneration.from_extraction(session, result)


def _has_matching_sampling_checkpoint(
    out_dir: Path,
    video: Path,
    args: argparse.Namespace,
    *,
    frame_device: str | None,
) -> bool:
    from keyframe.artifacts import sampling_checkpoint_path

    checkpoint_file = sampling_checkpoint_path(out_dir)
    if not checkpoint_file.is_file():
        return False
    from keyframe.pipeline.sampling_checkpoint import (
        has_matching_sampling_checkpoint,
    )

    return has_matching_sampling_checkpoint(
        checkpoint_file,
        video_path=video,
        config=_frame_config(args, device=frame_device),
    )


def _run_full_pipeline(
    video: Path,
    out_dir: Path,
    args,
    preflight,
    supervisor,
    *,
    paddle_runtime: Any | None = None,
    ocr_device: str | None = None,
    predecoded=None,
    preloader=None,
):
    from keyframe.full_pipeline import (
        resolve_frame_device,
        run_supervised_full_pipeline,
    )
    from keyframe.stage_scheduler import GpuScheduler

    frame_device = resolve_frame_device(preflight)
    stage_concurrency = getattr(
        getattr(preflight, "config", None),
        "stage_concurrency",
        getattr(args, "stage_concurrency", "auto"),
    )
    gpu_scheduler = GpuScheduler(stage_concurrency)

    checkpoint_ready = (
        _has_matching_sampling_checkpoint(
            out_dir,
            video,
            args,
            frame_device=frame_device,
        )
        if predecoded is None
        else False
    )

    will_decode = predecoded is None and not checkpoint_ready
    effective_paddle_runtime = paddle_runtime
    effective_ocr_device = ocr_device or (
        getattr(paddle_runtime, "ocr_device", None)
        if paddle_runtime is not None
        else None
    )
    active_preloader = preloader
    owns_preloader = False
    if active_preloader is None:
        if effective_paddle_runtime is not None:
            from keyframe.frames import ModelPreloader

            active_preloader = ModelPreloader(
                device=frame_device,
                need_ocr=True,
                ocr_device=effective_ocr_device or "cpu",
                paddle_runtime=effective_paddle_runtime,
            )
            owns_preloader = True

    def frame_decode_runner(cancel_event=None):
        if supervisor.staging is None:
            raise RuntimeError("frame decode session did not initialize staging paths")
        spill_dir = (
            Path(args.frame_cache_dir)
            if getattr(args, "frame_cache_dir", None)
            else supervisor.staging.root / "clip-crops"
        )
        return _run_decode_phase(
            video,
            args,
            frame_device=frame_device,
            spill_dir=spill_dir,
            cancel_event=cancel_event,
        )

    def frame_runner(decoded=None, *, gpu_scheduler=gpu_scheduler):
        effective_predecoded = decoded if decoded is not None else predecoded
        frame_kwargs: dict[str, Any] = {
            "frame_device": frame_device,
        }
        if effective_ocr_device is not None:
            frame_kwargs["ocr_device"] = effective_ocr_device
        if effective_paddle_runtime is not None:
            frame_kwargs["paddle_runtime"] = effective_paddle_runtime
        if effective_predecoded is not None:
            frame_kwargs["predecoded"] = effective_predecoded
        if gpu_scheduler is not None:
            frame_kwargs["gpu_scheduler"] = gpu_scheduler
        if active_preloader is not None:
            frame_kwargs["preloader"] = active_preloader
        return _run_frame_generation(
            video,
            out_dir,
            args,
            supervisor,
            **frame_kwargs,
        )

    try:
        if active_preloader is not None:
            verify_ocr = getattr(active_preloader, "verify_ocr_ready", None)
            if callable(verify_ocr):
                verify_ocr()
            live_ocr_device = getattr(active_preloader, "ocr_device", None)
            if isinstance(live_ocr_device, str) and live_ocr_device:
                effective_ocr_device = live_ocr_device

        pipeline_kwargs: dict[str, Any] = {
            "supervisor": supervisor,
            "frame_device": frame_device,
            "frame_runner": frame_runner,
            "frame_decode_runner": (
                frame_decode_runner if will_decode else None
            ),
            "gpu_scheduler": gpu_scheduler,
        }
        if effective_ocr_device is not None:
            pipeline_kwargs["ocr_device"] = effective_ocr_device
        return run_supervised_full_pipeline(
            video,
            out_dir,
            preflight,
            **pipeline_kwargs,
        )
    finally:
        if owns_preloader and active_preloader is not None:
            active_preloader.shutdown()


def _frame_session(out_dir: Path, *, with_transcript: bool):
    if with_transcript:
        from keyframe.stage_supervisor import StageSupervisor
        from keyframe.transcript_cli import print_stage_progress

        return StageSupervisor(
            out_dir,
            progress_callback=print_stage_progress,
        )
    from keyframe.frame_generation import FrameGenerationSession

    return FrameGenerationSession(out_dir)


def _print_frame_result(result) -> None:
    print(f"\n  {result.final_frame_count} key frames")
    print(f"  Saved to: {result.output_dir.resolve()}")


def cmd_extract(args):
    from keyframe.media_preflight import (
        MediaPreflightError,
        probe_media,
        resolve_extraction_mode,
        resolve_readable_media_file,
    )

    try:
        video = resolve_readable_media_file(args.video)
        media = probe_media(video)
        mode = resolve_extraction_mode(
            media,
            frames_only=bool(args.frames_only),
            transcript_only=bool(args.transcript_only),
        )
    except MediaPreflightError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None

    do_frames = mode.do_frames
    do_transcript = mode.do_transcript
    if mode.notice:
        print(f"Note: {mode.notice}")
    setattr(args, "_video_timing", media.selected_video_timing)
    preflight = _preflight_runtime(
        args,
        do_frames=do_frames,
        do_transcript=do_transcript,
    )
    transcript_preflight = preflight.transcript_preflight

    try:
        out_dir = _resolve_out_dir(video, args.output)
    except OSError as exc:
        print(f"Error: could not create output directory: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    print(f"Output: {out_dir.resolve()}\n")

    t0 = time.time()
    session_context = (
        _frame_session(out_dir, with_transcript=do_transcript)
        if do_frames
        else nullcontext(None)
    )
    from keyframe.output_session import OutputSessionError

    try:
        with session_context as session:
            if do_frames and do_transcript:
                print("=" * 60)
                print("FULL EXTRACTION")
                print("=" * 60)
                if session is None:
                    raise RuntimeError("full extraction session was not initialized")
                if transcript_preflight is None:
                    raise RuntimeError("transcript preflight was not initialized")
                full_result = _run_full_pipeline(
                    video,
                    out_dir,
                    args,
                    transcript_preflight,
                    session,
                    paddle_runtime=preflight.paddle_runtime,
                    ocr_device=preflight.ocr_device,
                )
                _print_frame_result(full_result.frames)
            elif do_frames:
                print("=" * 60)
                print("KEY FRAME EXTRACTION")
                print("=" * 60)
                if session is None:
                    raise RuntimeError("frame generation session was not initialized")
                frame_generation = _run_frame_generation(
                    video,
                    out_dir,
                    args,
                    session,
                    frame_device=preflight.frame_device,
                    ocr_device=preflight.ocr_device,
                    paddle_runtime=preflight.paddle_runtime,
                )
                _print_frame_result(frame_generation.promote())
            elif do_transcript:
                print(f"\n{'=' * 60}")
                print("TRANSCRIPT EXTRACTION")
                print("=" * 60)

                if transcript_preflight is None:
                    raise RuntimeError("transcript preflight was not initialized")
                _run_transcript(
                    video,
                    out_dir,
                    transcript_preflight,
                )
    except OutputSessionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    # ── Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done in {elapsed:.1f}s")
    print(f"Output: {out_dir.resolve()}")

    files = sorted(out_dir.rglob("*"))
    files = [
        f
        for f in files
        if f.is_file() and f.name != "keyframe-output.lock"
    ]
    print(f"\nFiles ({len(files)}):")
    for f in files:
        rel = f.relative_to(out_dir)
        size_kb = f.stat().st_size / 1024
        print(f"  {rel}  ({size_kb:.0f} KB)")


def _build_extract_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keyframe",
        description="Extract key frames and transcripts from video files.\n\n"
                    "Usage:\n"
                    "  keyframe video.mp4\n"
                    "  keyframe extract video.mp4\n"
                    "  keyframe video.mp4 -o ./output\n"
                    "  keyframe look video.mp4 --range 00:04 00:12\n"
                    "  keyframe evidence ./extraction --at 00:04\n"
                    "  keyframe batch video1.mp4 video2.mp4\n"
                    "  keyframe batch --from-stdin\n"
                    "  keyframe setup-paddle\n"
                    "  keyframe install-skills",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_version()}",
    )
    _add_extract_args(parser)
    return parser


def _parse_extract_args(argv):
    argv = list(argv)
    if argv and argv[0] == "extract":
        argv = argv[1:]
    return _build_extract_parser().parse_args(argv)


def _build_batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keyframe batch",
        description="Process multiple media files in one warm process with depth-1 prefetch.\n\n"
                    "Usage:\n"
                    "  keyframe batch video1.mp4 video2.mp4\n"
                    "  keyframe batch --from-stdin -o ./outputs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "videos",
        nargs="*",
        metavar="VIDEO",
        help="Paths to input video/audio files",
    )
    parser.add_argument(
        "--from-stdin",
        action="store_true",
        help="Read newline-delimited media paths from stdin and emit JSON-lines status on stdout",
    )
    _add_shared_extract_flags(parser, batch_mode=True)
    return parser


def _parse_batch_args(argv):
    parser = _build_batch_parser()
    args = parser.parse_args(list(argv))
    if not args.from_stdin and not args.videos:
        parser.error("provide at least one VIDEO path or pass --from-stdin")
    if args.from_stdin and args.videos:
        parser.error("cannot combine positional VIDEO paths with --from-stdin")
    return args


def cmd_batch(args) -> int:
    """Run persistent warm batch/queue extraction across multiple media files."""

    from keyframe.batch import run_batch

    return run_batch(
        args,
        videos=args.videos,
        from_stdin=args.from_stdin,
    ).exit_code


def _positive_float_arg(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return parsed


def _non_negative_float_arg(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite non-negative number") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be a finite non-negative number")
    return parsed


def _positive_int_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _probability_arg(value: str) -> float:
    parsed = _positive_float_arg(value)
    if parsed > 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _build_setup_paddle_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="keyframe setup-paddle")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retry GPU detection and setup after a recorded failure",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the Paddle runtime selection as JSON",
    )
    parser.add_argument(
        "--timeout",
        type=_non_negative_float_arg,
        default=None,
        help=(
            "Timeout in seconds for Paddle runtime download/install commands "
            "(0 disables the timeout; overrides KEYFRAME_PADDLE_TIMEOUT)"
        ),
    )
    return parser


def cmd_setup_paddle(args) -> int:
    """Report or repair the isolated Linux PaddleOCR worker virtualenv."""

    from keyframe.paddle_runtime import (
        PaddleSetupError,
        PaddleVenvManager,
        PaddleWorkerSelection,
    )

    json_mode = bool(getattr(args, "json", False))
    progress = (
        (lambda message: print(message, file=sys.stderr, flush=True))
        if json_mode
        else (lambda message: print(f"Paddle setup: {message}", flush=True))
    )
    try:
        result = PaddleVenvManager(
            progress=progress,
            download_timeout=getattr(args, "timeout", None),
        ).ensure(
            force=bool(getattr(args, "force", False)),
            report_legacy=True,
        )
        exit_code = 1 if result.status == "error" else 0
    except PaddleSetupError as exc:
        result = exc.result or PaddleWorkerSelection(
            status="error",
            reason=str(exc),
        )
        exit_code = 1

    if json_mode:
        print(json.dumps(result.to_dict(), sort_keys=True))
    else:
        distribution = (
            f"{result.distribution}=={result.version}"
            if result.distribution and result.version
            else "none"
        )
        print(f"Paddle runtime: {result.status}")
        print(f"  Distribution: {distribution}")
        if result.paddleocr_version:
            print(f"  PaddleOCR: {result.paddleocr_version}")
        print(f"  OCR device: {result.ocr_device or 'not applicable'}")
        print(f"  CUDA flavor: {result.cuda_flavor or 'none'}")
        if result.venv_dir:
            print(f"  Venv dir: {result.venv_dir}")
        if result.worker_python:
            print(f"  Worker python: {result.worker_python}")
        print(f"  Changed: {'yes' if result.changed else 'no'}")
        print(f"  Reason: {result.reason}")
        if exit_code:
            print(
                "  Frame extraction is unavailable; transcript-only operation remains usable.",
                file=sys.stderr,
            )
    return exit_code


def _cmd_look(argv: list[str]) -> None:
    from keyframe.look import MAX_RANGE_SECONDS, look, parse_time

    parser = argparse.ArgumentParser(
        prog="keyframe look",
        description="Read original frames without loading models. Times are elapsed seconds, MM:SS or HH:MM:SS.s.",
    )
    parser.add_argument("video", type=Path, help="Source video or extraction folder with timeline.txt")
    when = parser.add_mutually_exclusive_group(required=True)
    when.add_argument("--at", type=parse_time, metavar="TIME", help="First frame at or after TIME")
    when.add_argument(
        "--range", type=parse_time, nargs=2, metavar=("START", "END"),
        help=f"Sample half-second buckets from START through END, up to {MAX_RANGE_SECONDS} seconds",
    )
    parser.add_argument("--count", type=_positive_int_arg,
                        help="With --at, return up to N consecutive decoded frames (1–12, within 60 seconds)")
    parser.add_argument("--max-frames", type=_positive_int_arg, default=12,
                        help="Keep the first frame and largest changes (default 12 total)")
    parser.add_argument("-o", "--output", type=Path, help="Parent of a new result folder (default system temp)")
    parser.add_argument("--json", action="store_true", help="Print machine-readable results")
    args = parser.parse_args(argv)
    if args.count is not None and args.at is None:
        parser.error("--count requires --at")
    start, end = args.range or (args.at, None)
    try:
        result = look(args.video, start=start, end=end, limit=args.max_frames,
                      output=args.output, count=args.count)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result))
    else:
        for frame in result["frames"]:
            print(frame["time"], frame["path"], sep="  ")
        for notice in result["notices"]:
            print(notice)
        if result["omitted_count"]:
            print("Omitted times:", ", ".join(result["omitted_times"]))
        if result["small_change_times"]:
            print("Possible small changes:", ", ".join(result["small_change_times"]))


def _cmd_evidence(argv: list[str]) -> None:
    from keyframe.evidence import find_evidence, format_evidence
    from keyframe.look import parse_time

    parser = argparse.ArgumentParser(
        prog="keyframe evidence",
        description="Find the saved images for a time or a range, without the video. "
                    "'captured' is an image of that time. 'lead only' is an image that an approximate comparison "
                    "of pictures or text links to that time. 'not saved' is a change without its own image.",
    )
    parser.add_argument("folder", type=Path, help="Extraction folder")
    when = parser.add_mutually_exclusive_group(required=True)
    when.add_argument("--at", type=parse_time, metavar="TIME", help="One moment")
    when.add_argument("--range", type=parse_time, nargs=2, metavar=("START", "END"), help="A range of any length")
    parser.add_argument("--json", action="store_true", help="Print machine-readable results")
    args = parser.parse_args(argv)
    try:
        found = find_evidence(args.folder, *(args.range or (args.at, args.at)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(found) if args.json else format_evidence(found))


def main():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(line_buffering=True)
    if len(sys.argv) > 1 and sys.argv[1] == "look":
        _cmd_look(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == "evidence":
        _cmd_evidence(sys.argv[2:])
        return

    if len(sys.argv) > 1 and sys.argv[1] == "install-skills":
        parser = argparse.ArgumentParser(prog="keyframe install-skills")
        parser.add_argument("--target", choices=["claude", "codex", "tools", "all"], default="all")
        op = parser.add_mutually_exclusive_group()
        op.add_argument("--plan", action="store_true", help="Print intended files without writing")
        op.add_argument("--install", action="store_true", help="Install skill files (default)")
        op.add_argument("--uninstall", action="store_true", help="Remove skill files")
        parser.add_argument("--json", action="store_true", help="Emit mise-en-place delegated-installer JSON on stdout")
        parser.add_argument("--install-root", help="Stage install under this absolute directory as if it were HOME")
        cmd_install_skills(parser.parse_args(sys.argv[2:]))
        return

    if len(sys.argv) > 1 and sys.argv[1] == "setup-paddle":
        code = cmd_setup_paddle(_build_setup_paddle_parser().parse_args(sys.argv[2:]))
        if code:
            raise SystemExit(code)
        return

    if len(sys.argv) > 1 and sys.argv[1] == "batch":
        code = cmd_batch(_parse_batch_args(sys.argv[2:]))
        if code:
            raise SystemExit(code)
        return

    # Direct extraction and the explicit `extract` alias share one parser.
    parser = _build_extract_parser()
    argv = sys.argv[1:]
    if argv and argv[0] == "extract":
        argv = argv[1:]
    args = parser.parse_args(argv)

    if not args.video:
        parser.print_help()
        return

    cmd_extract(args)


def _add_shared_extract_flags(parser, *, batch_mode: bool = False):
    output_help = (
        "Parent output directory for per-video <video>_extracted/ folders "
        "(default: next to each input file, falling back to /tmp if not writable)"
        if batch_mode
        else "Output directory (default: <input-file-folder>/<video>_extracted/, "
             "falls back to /tmp if that folder isn't writable)"
    )
    parser.add_argument("--output", "-o", default=None, help=output_help)

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frames-only", action="store_true",
                      help="Only extract key frames, skip transcript")
    mode.add_argument("--transcript-only", action="store_true",
                      help="Only extract transcript, skip key frames")

    parser.add_argument("--sample-interval", "-i", type=_positive_float_arg, default=0.5,
                        help="Sample one frame every N seconds (default: 0.5)")
    parser.add_argument("--pass1-clusters", "-c", type=_positive_int_arg, default=15,
                        help="Number of CLIP clusters in pass 1 (1-64, default: 15)")
    parser.add_argument("--max-clustering-memory-mb", type=_positive_int_arg, default=2048,
                        help="Maximum memory admitted for an isolated clustering worker (default: 2048)")
    parser.add_argument("--max-frame-cache-mb", type=_positive_int_arg, default=8192,
                        help="Maximum lossless candidate cache size in MiB (default: 8192)")
    parser.add_argument("--frame-cache-dir", default=None,
                        help="Directory for temporary candidate frames (default: the OS temp directory)")
    parser.add_argument("--max-images", type=_positive_int_arg, default=400,
                        help="Maximum number of saved images (default: 400)")
    parser.add_argument("--verbose-trace", action="store_true",
                        help="Write structured pipeline trace snapshots for debugging")
    parser.add_argument("--debug-qa-targets", default=None,
                        help="Internal QA debug: JSON target windows to trace through extraction stages")
    parser.add_argument("--whisper-model", "-w", default="medium",
                        choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model size (default: medium)")
    parser.add_argument("--transcript-format", default="txt",
                        choices=["txt", "srt", "vtt", "json"],
                        help="Transcript format (default: txt)")
    parser.add_argument("--transcription-backend", default="auto",
                        choices=["auto", "mlx", "faster-whisper", "whisper"],
                        help="Transcription backend (default: auto)")
    parser.add_argument("--diarization-device", default="auto",
                        choices=["auto", "cpu", "mps", "cuda"],
                        help="Speaker-detection device (default: auto)")
    parser.add_argument("--stage-concurrency", default="auto",
                        choices=["auto", "serial", "parallel"],
                        help="Transcript-stage concurrency policy (default: auto)")
    parser.add_argument("--no-speaker-detection", action="store_true",
                        help="Skip pyannote speaker detection even when HF_TOKEN is set")


def _add_extract_args(parser):
    parser.add_argument("video", nargs="?", help="Path to input video/audio file")
    _add_shared_extract_flags(parser, batch_mode=False)


if __name__ == "__main__":
    main()
