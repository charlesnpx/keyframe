from __future__ import annotations

from collections.abc import Callable, Sequence
import gc
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any

from keyframe.pipeline.config import KeyframeExtractionConfig, KeyframeExtractionResult
from keyframe.pipeline.context import RunContext, make_context
from keyframe.pipeline.contracts import (
    Candidate,
    CandidateBatch,
    FeatureOutput,
    OutputArtifacts,
    SampleTable,
)
from keyframe.pipeline.qa_targets import write_debug_qa_trace
from keyframe.pipeline.screens import group_screens
from keyframe.pipeline.selection import (
    Drop,
    apply_limit,
    clip_candidates,
    drop_repeats,
    possible_changes,
    screen_candidates,
    unsaved_changes,
)
from keyframe.pipeline.trace import NoOpTraceSink, SnapshotTraceSink, TraceSink


def _default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _get_ocr_engine(preloader: Any, *, propagate_cuda_oom: bool = False) -> Any:
    getter = preloader.get_ocr_engine
    accepts_flag = False
    try:
        params = inspect.signature(getter).parameters.values()
        accepts_flag = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            or (
                param.name == "propagate_cuda_oom"
                and param.kind
                in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            )
            for param in params
        )
    except (TypeError, ValueError):
        accepts_flag = False
    engine = (
        getter(propagate_cuda_oom=propagate_cuda_oom)
        if accepts_flag
        else getter()
    )
    if engine is not None and hasattr(engine, "propagate_cuda_oom"):
        engine.propagate_cuda_oom = bool(propagate_cuda_oom)
    return engine


def _sample_step_seconds(timestamps: list[float]) -> float:
    diffs = [
        float(b) - float(a)
        for a, b in zip(timestamps, timestamps[1:])
        if float(b) > float(a)
    ]
    if not diffs:
        return 0.5
    diffs.sort()
    return float(diffs[len(diffs) // 2])


def _media_duration_seconds(timestamps: list[float], ctx: RunContext) -> float:
    timing = getattr(ctx.config, "video_timing", None)
    duration = getattr(timing, "duration_seconds", None)
    if isinstance(duration, (int, float)) and duration > 0:
        return float(duration)
    if not timestamps:
        return 0.0
    return float(max(timestamps)) + _sample_step_seconds(timestamps)


def _run_ocr(
    work: Callable[[Any], Any], preloader: Any, device: str, gpu_scheduler: Any | None,
) -> Any:
    """Run work with the OCR engine, and always release the engine afterwards."""
    from keyframe.frames import _empty_device_cache

    def run(lease: Any) -> Any:
        coscheduled = bool(getattr(lease, "coscheduled_at_launch", False))
        try:
            return work(_get_ocr_engine(preloader, propagate_cuda_oom=coscheduled))
        finally:
            preloader.release_ocr_engine()

    if gpu_scheduler is None:
        return run(None)
    from keyframe.stage_scheduler import frame_phase_demand

    ocr_device = str(getattr(preloader, "ocr_device", "cpu") or "cpu")
    return gpu_scheduler.run_phase(
        frame_phase_demand("frames.ocr", device=ocr_device),
        run,
        cleanup_on_oom=lambda: (
            preloader.shutdown(),
            gc.collect(),
            _empty_device_cache(device),
        ),
    )


class DecodePhase:
    """CPU-only Pass 1 phase: decode, stable screens, and 224x224 crops."""

    name = "decode"

    def __init__(
        self,
        *,
        max_clip_crop_buffer_mb: float = 512.0,
        spill_dir: Path | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.max_clip_crop_buffer_mb = float(max_clip_crop_buffer_mb)
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self.cancel_check = cancel_check

    def run(self, video_path: Path, ctx: RunContext) -> Any:
        from keyframe.pipeline.streaming import decode_video

        decoded = decode_video(
            video_path,
            ctx.config.sample_interval,
            video_timing=ctx.config.video_timing,
            max_clip_crop_buffer_mb=self.max_clip_crop_buffer_mb,
            spill_dir=self.spill_dir,
            cancel_check=self.cancel_check,
        )
        return decoded


class ClipEmbedPhase:
    """GPU Pass 1 phase: embed buffered 224x224 crops in batches and release CLIP."""

    name = "clip_embed"

    def __init__(
        self,
        preloader: Any,
        device: str,
        *,
        batch_size: int = 32,
        gpu_scheduler: Any | None = None,
    ) -> None:
        self.preloader = preloader
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.gpu_scheduler = gpu_scheduler

    def _run_embed_once(self, decoded: Any) -> Any:
        if str(self.device).split(":")[0] != "cuda":
            return self._ordered_embed(decoded)
        import torch

        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            return self._ordered_embed(decoded)
        finally:
            torch.set_num_threads(previous)

    def _ordered_embed(self, decoded: Any) -> Any:
        from keyframe.frames import CLIPEncoder
        from keyframe.pipeline.streaming import embed_clip_crops

        clip = CLIPEncoder(device=self.device, preloaded=self.preloader.get_clip())
        try:
            return embed_clip_crops(
                decoded,
                embed_images=lambda batch: clip.embed_images(batch, batch_size=len(batch)),
                batch_size=self.batch_size,
                cleanup_buffer=False,
            )
        finally:
            clip.cleanup()
            self.preloader.release_clip()

    def run(self, decoded: Any, ctx: RunContext) -> tuple[SampleTable, FeatureOutput]:
        from keyframe.frames import _empty_device_cache
        from keyframe.stage_scheduler import frame_phase_demand

        print("\n── Pass 1: streaming CLIP visual embedding ──")
        t_clip = time.monotonic()
        try:
            if self.gpu_scheduler is not None:
                embeddings = self.gpu_scheduler.run_phase(
                    frame_phase_demand("frames.clip_embed", device=self.device),
                    lambda _lease: self._run_embed_once(decoded),
                    cleanup_on_oom=lambda: (
                        self.preloader.shutdown(),
                        gc.collect(),
                        _empty_device_cache(self.device),
                    ),
                )
            else:
                embeddings = self._run_embed_once(decoded)
        finally:
            decoded.cleanup()
        ctx.metadata["stage_timings_seconds"]["clip_embed"] = round(time.monotonic() - t_clip, 3)
        print(f"  Embedded {len(decoded.timestamps)} frames -> {embeddings.shape}")
        return (
            decoded.samples,
            FeatureOutput(decoded.screens, decoded.brief, embeddings, decoded.sampling_timing),
        )


def _propose(
    samples: SampleTable, features: FeatureOutput, preloader: Any, device: str,
    gpu_scheduler: Any | None, ctx: RunContext,
) -> tuple[tuple[Candidate, ...], list[dict[str, object]]]:
    """Read the small changes, join the periods of each screen, and add CLIP moments."""
    from keyframe.frames import read_text
    from keyframe.text_change import read_changes, text_changed

    timings = ctx.metadata["stage_timings_seconds"]
    places = [
        (index, position) for index, screen in enumerate(features.screens)
        for position in range(len(screen.crops))
    ]
    crops = [features.screens[index].crops[position] for index, position in places]
    t_changes = time.monotonic()
    changes, uncertain = _run_ocr(
        lambda engine: read_changes(crops, lambda image: read_text(image, engine)),
        preloader, device, gpu_scheduler,
    ) if crops else ({}, set())
    timings["change_ocr"] = round(time.monotonic() - t_changes, 3)

    t_proposal = time.monotonic()
    groups = group_screens(
        features.screens, {places[number]: change for number, change in changes.items()}, text_changed,
    )
    screens = screen_candidates(groups, samples)
    clip = clip_candidates(
        features, samples, ctx.config.pass1_clusters,
        max_memory_mb=ctx.config.max_clustering_memory_mb,
    )
    timings["proposal"] = round(time.monotonic() - t_proposal, 3)
    print(
        f"\n── Screens: {len(features.screens)} stable periods, {len(changes)} of {len(crops)} "
        f"small changes are real, {len(screens)} screens, {len(clip)} CLIP moments ──"
    )
    ctx.trace.exit("proposal.screens", CandidateBatch("proposal.screens", screens))
    ctx.trace.exit("proposal.clip", CandidateBatch("proposal.clip", clip))
    possible = possible_changes(features.screens, {places[number] for number in uncertain}, samples)
    return tuple(sorted((*screens, *clip), key=lambda candidate: candidate.sample_idx)), possible


def _select(
    candidates: Sequence[Candidate], scores: dict[int, tuple[float, ...]], ctx: RunContext,
) -> tuple[tuple[Candidate, ...], list[Drop]]:
    distinct, repeats = drop_repeats(candidates, scores)
    ctx.trace.exit("selection.distinct", CandidateBatch("selection.distinct", distinct))
    final, over_limit = apply_limit(distinct, scores, ctx.config.max_images)
    ctx.trace.exit("selection.final", CandidateBatch("selection.final", final))
    print(
        f"\n── Selection: {len(candidates)} candidates, {len(repeats)} repeats, "
        f"{len(distinct)} distinct states, {len(over_limit)} over the limit of {ctx.config.max_images}, {len(final)} images ──"
    )
    for drop in over_limit:
        print(f"  Over the limit: {drop.candidate.timestamp:.1f}s")
    return final, sorted((*repeats, *over_limit), key=lambda drop: drop.candidate.sample_idx)


def _write_output(
    final: Sequence[Candidate], drops: Sequence[Drop], frames: Any, samples: SampleTable,
    features: FeatureOutput, possible: Sequence[dict[str, object]], output_dir: Path, ctx: RunContext,
) -> OutputArtifacts:
    from keyframe.frames import save_results
    from keyframe.manifest import write_manifest
    from keyframe.timeline import build_id, write_indexes

    t_output = time.monotonic()
    save_results(final, frames, output_dir)
    timings = ctx.metadata["stage_timings_seconds"]
    timings["output"] = round(time.monotonic() - t_output, 3)
    metadata = {
        "build": build_id(),
        "source": ctx.metadata["source"],
        "duration": _media_duration_seconds(samples.timestamps, ctx),
        "runtime": ctx.metadata["runtime"],
        "sampling_timing": features.sampling_timing,
        "stage_timings_seconds": dict(timings),
        "selection": {
            "max_images": ctx.config.max_images,
            "distinct_states": len(final) + sum(drop.reason == "limit" for drop in drops),
            "dropped": [drop.to_dict() for drop in drops],
        },
        "unsaved": unsaved_changes(final, drops, features.brief, samples.timestamps, possible),
    }
    manifest_path = write_manifest(final, output_dir, metadata=metadata)
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["frames"]
    timeline_path = write_indexes(
        output_dir, Path(metadata["source"]), metadata["duration"], rows,
        unsaved=metadata["unsaved"], prefix=ctx.metadata["frame_prefix"],
    )
    ctx.trace.exit("output.write_manifest", {
        "timeline_path": str(timeline_path),
        "manifest_path": str(manifest_path),
        "final_frame_count": len(final),
    })
    return OutputArtifacts(Path(timeline_path), Path(manifest_path), metadata)


def _build_trace_sink(config: KeyframeExtractionConfig, trace_sink: TraceSink | None) -> TraceSink:
    if trace_sink is not None:
        return trace_sink
    if config.verbose_trace or config.debug_qa_targets_path is not None:
        return SnapshotTraceSink()
    return NoOpTraceSink()


def extract_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    config: KeyframeExtractionConfig | None = None,
    *,
    trace_sink: TraceSink | None = None,
    report_output_dir: str | Path | None = None,
    predecoded: Any | None = None,
    gpu_scheduler: Any | None = None,
    spill_dir: str | Path | None = None,
    preloader: Any | None = None,
) -> KeyframeExtractionResult:
    """Run the shared key-frame extraction pipeline and write frame artifacts."""
    from keyframe.frames import ModelPreloader, _empty_device_cache
    from keyframe.pipeline.sampling_checkpoint import (
        resolve_sampling_checkpoint_path,
        try_load_sampling_checkpoint,
        write_sampling_checkpoint,
    )

    cfg = config or KeyframeExtractionConfig()
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    device = cfg.device or _default_device()
    trace = _build_trace_sink(cfg, trace_sink)
    ctx = make_context(cfg, trace)
    ctx.metadata["source"] = str(video_path.resolve())
    ctx.metadata["frame_prefix"] = "frames/" if report_output_dir else ""
    effective_spill_dir = (
        Path(spill_dir)
        if spill_dir is not None
        else cfg.frame_cache_dir
        if cfg.frame_cache_dir is not None
        else (output_dir.parent if output_dir.parent.exists() else None)
    )

    owns_preloader = preloader is None
    if preloader is None:
        preloader = ModelPreloader(
            device=device,
            need_ocr=True,
            ocr_device=cfg.ocr_device,
            paddle_runtime=cfg.paddle_runtime,
        )
    t0 = time.time()
    stage_timings: dict[str, float] = {}
    ctx.metadata["stage_timings_seconds"] = stage_timings
    pipeline_trace_path: Path | None = None
    debug_qa_trace_path: Path | None = None
    frame_cache = None

    try:
        verify_ocr = getattr(preloader, "verify_ocr_ready", None)
        needs_ocr_verify = getattr(preloader, "needs_ocr_verification", True)
        if callable(verify_ocr) and needs_ocr_verify:
            t_ocr_preflight = time.monotonic()
            ocr_device = str(getattr(preloader, "ocr_device", "cpu") or "cpu")
            if gpu_scheduler is not None and ocr_device.startswith("gpu:"):
                from keyframe.stage_scheduler import frame_phase_demand

                ran_ocr_preflight = gpu_scheduler.run_phase(
                    frame_phase_demand("frames.ocr", device=ocr_device),
                    lambda lease: verify_ocr(
                        propagate_cuda_oom=bool(
                            getattr(lease, "coscheduled_at_launch", False)
                        )
                    ),
                    cleanup_on_oom=lambda: (
                        preloader.shutdown(),
                        gc.collect(),
                        _empty_device_cache(device),
                    ),
                )
            else:
                ran_ocr_preflight = verify_ocr()
            if ran_ocr_preflight:
                stage_timings["ocr_preflight"] = round(
                    time.monotonic() - t_ocr_preflight, 3
                )

        checkpoint_path = resolve_sampling_checkpoint_path(
            output_dir,
            report_output_dir=report_output_dir,
        )
        t_checkpoint = time.monotonic()
        loaded = try_load_sampling_checkpoint(
            checkpoint_path,
            video_path=video_path,
            config=cfg,
        )
        if loaded is not None:
            samples, features = loaded
            stage_timings["sampling_checkpoint_load"] = round(
                time.monotonic() - t_checkpoint, 3
            )
            if predecoded is not None and hasattr(predecoded, "cleanup"):
                predecoded.cleanup()
            print(
                f"\n-- Resuming Pass 1 from sampling checkpoint: {checkpoint_path} "
                f"({samples.sample_count} samples) --"
            )
        else:
            decoded = predecoded
            if decoded is None:
                decoded = DecodePhase(spill_dir=effective_spill_dir).run(video_path, ctx)
            stage_timings["decode"] = round(float(decoded.decode_seconds), 3)
            samples, features = ClipEmbedPhase(
                preloader, device, gpu_scheduler=gpu_scheduler
            ).run(decoded, ctx)
            try:
                saved_checkpoint = write_sampling_checkpoint(
                    checkpoint_path,
                    video_path=video_path,
                    config=cfg,
                    samples=samples,
                    features=features,
                )
            except OSError as exc:
                print(
                    f"Warning: could not save sampling checkpoint {checkpoint_path}: {exc}",
                    file=sys.stderr,
                )
            else:
                print(f"  Saved sampling checkpoint: {saved_checkpoint}")

        if samples.sample_count < 4:
            print("Too few frames.", file=sys.stderr)
            sys.exit(1)
        ctx.trace.exit("sampling", samples)
        ctx.trace.exit("features", features)

        candidates, possible = _propose(samples, features, preloader, device, gpu_scheduler, ctx)

        from keyframe.frames import ocr_candidates
        from keyframe.pipeline.streaming import CandidateFrameCache, overlap_candidate_ocr

        t_cache = time.monotonic()
        frame_cache = CandidateFrameCache(
            cache_root=cfg.frame_cache_dir,
            max_bytes=int(cfg.max_frame_cache_mb) * 1024 * 1024,
        )
        indices = {candidate.sample_idx: candidate.frame_idx for candidate in candidates}

        def recognize(provider):
            return _run_ocr(
                lambda engine: ocr_candidates(candidates, provider, engine),
                preloader, device, gpu_scheduler,
            )

        frames, (candidates, scores) = overlap_candidate_ocr(
            video_path, indices, cache=frame_cache, samples=samples,
            consume=recognize, timings=stage_timings,
        )
        overlap_wall = round(time.monotonic() - t_cache, 3)
        ctx.trace.exit("evidence.ocr", CandidateBatch("evidence.ocr", candidates))

        t_selection = time.monotonic()
        final, drops = _select(candidates, scores, ctx)
        stage_timings["selection"] = round(time.monotonic() - t_selection, 3)

        runtime_metadata = {
            "frame_device": str(device),
            "paddle_ocr_device": preloader.ocr_device,
        }
        runtime_metadata["cache_and_ocr_wall_seconds"] = overlap_wall
        print(f"  Cache and OCR (overlapping): {overlap_wall:.3f}s wall")
        paddle_runtime = preloader.paddle_runtime
        if paddle_runtime is not None and hasattr(paddle_runtime, "to_dict"):
            paddle_metadata = paddle_runtime.to_dict()
            paddle_metadata.pop("changed", None)
            runtime_metadata["paddle"] = paddle_metadata
        ctx.metadata["runtime"] = runtime_metadata

        artifacts = _write_output(final, drops, frames, samples, features, possible, output_dir, ctx)

        if isinstance(trace, SnapshotTraceSink):
            if cfg.verbose_trace:
                pipeline_trace_path = output_dir / "diagnostics" / "pipeline_trace.json"
                trace.write(pipeline_trace_path)
            if cfg.debug_qa_targets_path is not None:
                debug_qa_trace_path = write_debug_qa_trace(
                    trace_records=trace.records,
                    targets_path=cfg.debug_qa_targets_path,
                    video=str(video_path),
                    output_path=output_dir / "diagnostics" / "debug_qa_trace.json",
                )

        elapsed = time.time() - t0
        phase_summary = ", ".join(
            f"{phase}={seconds:.2f}s"
            for phase, seconds in stage_timings.items()
        )
        print(f"\n{'='*60}")
        if phase_summary:
            print(f"Frame extraction done in {elapsed:.1f}s ({phase_summary})")
        else:
            print(f"Frame extraction done in {elapsed:.1f}s")
        print(f"{samples.sample_count} samples -> {len(candidates)} candidates -> {len(final)} images")
        if report_output_dir is None:
            print(f"Saved to: {output_dir.resolve()}")
            print(f"Timeline: {artifacts.timeline_path}")
            print(f"Manifest: {artifacts.manifest_path}")
            if pipeline_trace_path:
                print(f"Pipeline trace: {pipeline_trace_path}")
            if debug_qa_trace_path:
                print(f"Debug QA trace: {debug_qa_trace_path}")
        else:
            print("Frame generation staged; awaiting validation and promotion.")

        return KeyframeExtractionResult(
            final=final,
            output_dir=Path(output_dir),
            timeline_path=artifacts.timeline_path,
            manifest_path=artifacts.manifest_path,
            manifest_metadata=artifacts.manifest_metadata,
            sampled_frame_count=samples.sample_count,
            candidate_count=len(candidates),
            final_frame_count=len(final),
            pipeline_trace_path=pipeline_trace_path,
            debug_qa_trace_path=debug_qa_trace_path,
            frame_device=str(device),
            ocr_device=preloader.ocr_device,
        )
    finally:
        if predecoded is not None and hasattr(predecoded, "cleanup"):
            predecoded.cleanup()
        if frame_cache is not None:
            frame_cache.cleanup()
        if owns_preloader:
            preloader.shutdown()
            gc.collect()
            _empty_device_cache(device)
        else:
            preloader.release_ocr_engine()
