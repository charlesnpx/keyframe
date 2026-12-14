from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
import gc
import inspect
import sys
import time

from keyframe.pipeline.config import KeyframeExtractionConfig, KeyframeExtractionResult
from keyframe.pipeline.context import make_context, RunContext
from keyframe.pipeline.contracts import (
    CandidateBatch,
    CandidateRecord,
    FeatureOutput,
    FrameStore,
    OutputArtifacts,
    ProposalOutput,
    SampleTable,
    SamplingOutput,
    TemporalOutput,
    as_candidate_record,
    candidate_records,
    candidate_to_manifest_row,
)
from keyframe.pipeline.primary_selection import (
    _coverage_candidate_pool,
    _coverage_window_bounds,
    _distributed_window_subset,
    select_primary_candidates,
)
from keyframe.pipeline.qa_targets import write_debug_qa_trace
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


def _call_verify_ocr_ready(
    verify_ocr: Callable[..., Any],
    *,
    propagate_cuda_oom: bool = False,
) -> Any:
    accepts_flag = False
    try:
        params = inspect.signature(verify_ocr).parameters.values()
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
    return (
        verify_ocr(propagate_cuda_oom=propagate_cuda_oom)
        if accepts_flag
        else verify_ocr()
    )


def _candidate_batch(stage: str, candidates, metadata: dict[str, Any] | None = None) -> CandidateBatch:
    return CandidateBatch(stage=stage, candidates=candidate_records(candidates), metadata=metadata or {})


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


def _balanced_durable_cap_order(
    candidates: list[CandidateRecord],
    score_key,
) -> list[CandidateRecord]:
    remaining = list(candidates)
    ordered: list[CandidateRecord] = []
    selected_by_window: dict[int, int] = {}

    def window_id(candidate: CandidateRecord) -> int:
        if candidate.temporal.temporal_window_id is not None:
            return int(candidate.temporal.temporal_window_id)
        if candidate.temporal.coverage_window_ids:
            return int(candidate.temporal.coverage_window_ids[0])
        return -1

    while remaining:
        minimum_count = min(
            selected_by_window.get(window_id(candidate), 0)
            for candidate in remaining
        )
        eligible = [
            candidate
            for candidate in remaining
            if selected_by_window.get(window_id(candidate), 0) == minimum_count
        ]
        chosen = max(eligible, key=score_key)
        remaining.remove(chosen)
        ordered.append(chosen)
        chosen_window = window_id(chosen)
        selected_by_window[chosen_window] = selected_by_window.get(chosen_window, 0) + 1
    return ordered


def _select_pass1_candidates(
    *,
    clip_emb,
    timestamps,
    frame_indices,
    scenes,
    cluster_allocs,
    dhashes,
    frame_metrics=None,
    source_sharpness=None,
    max_clustering_memory_mb: int = 2048,
) -> tuple[tuple[CandidateRecord, ...], dict[int, int], dict[int, int]]:
    from keyframe.frames import clip_oversegment
    from keyframe.pipeline.streaming import average_linkage_labels

    all_candidates: list[dict[str, Any]] = []
    sample_clusters: dict[int, int] = {}
    sample_scenes: dict[int, int] = {}
    cluster_offset = 0

    for scene_id, ((s_start, s_end), scene_clusters) in enumerate(zip(scenes, cluster_allocs)):
        for sample_idx in range(s_start, s_end + 1):
            sample_scenes[sample_idx] = scene_id
        if scene_clusters <= 0:
            continue

        scene_emb = clip_emb[s_start:s_end + 1]
        scene_ts = timestamps[s_start:s_end + 1]
        scene_fi = frame_indices[s_start:s_end + 1]
        scene_clusters = min(scene_clusters, len(scene_emb))

        if scene_clusters < 2 or len(scene_emb) < 2:
            if frame_metrics is not None:
                best = max(
                    range(len(scene_emb)),
                    key=lambda i: float(frame_metrics.sharpness[s_start + i]),
                )
                sharpness = float(frame_metrics.sharpness[s_start + best])
            else:
                raise RuntimeError("streaming proposal selection requires frame metrics")
            all_candidates.append({
                "sample_idx": s_start + best,
                "frame_idx": scene_fi[best],
                "timestamp": scene_ts[best],
                "clip_cluster": cluster_offset,
                "clip_cluster_size": len(scene_emb),
                "sharpness": float(sharpness),
                "cluster_role": "single",
                "scene_id": scene_id,
            })
            for sample_idx in range(s_start, s_end + 1):
                sample_clusters[sample_idx] = cluster_offset
            cluster_offset += 1
            continue

        scene_labels = average_linkage_labels(
            scene_emb,
            scene_clusters,
            max_memory_mb=max_clustering_memory_mb,
        )
        scene_cands, scene_labels = clip_oversegment(
            scene_emb,
            scene_ts,
            scene_fi,
            scene_clusters,
            frames=None,
            dhashes=dhashes[s_start:s_end + 1],
            max_reps_per_cluster=2,
            return_labels=True,
            labels=scene_labels,
            sharpness_values=(
                source_sharpness[s_start:s_end + 1]
                if source_sharpness is not None and len(source_sharpness) >= s_end + 1
                else frame_metrics.sharpness[s_start:s_end + 1]
            ),
        )
        for local_idx, label in enumerate(scene_labels):
            sample_clusters[s_start + local_idx] = cluster_offset + int(label)
        scene_cands = [
            {
                **row,
                "sample_idx": s_start + row["sample_idx"],
                "clip_cluster": row["clip_cluster"] + cluster_offset,
                "scene_id": scene_id,
            }
            for row in scene_cands
        ]
        cluster_offset += scene_clusters
        all_candidates.extend(scene_cands)

    candidates = tuple(
        as_candidate_record(row).with_visual(
            dhash=dhashes[int(row["sample_idx"])],
            dhash_hex=f"{dhashes[int(row['sample_idx'])]:016x}",
        )
        for row in sorted(all_candidates, key=lambda c: c["timestamp"])
    )
    return candidates, sample_clusters, sample_scenes


class SamplingStage:
    name = "sampling"

    def run(self, video_path: Path, ctx: RunContext) -> SamplingOutput:
        from keyframe.frames import sample_frames

        frames, timestamps, frame_indices = sample_frames(str(video_path), ctx.config.sample_interval)
        if len(frames) < 4:
            print("Too few frames.", file=sys.stderr)
            sys.exit(1)
        out = SamplingOutput(
            frame_store=FrameStore(frames=list(frames)),
            samples=SampleTable(
                timestamps=[float(ts) for ts in timestamps],
                frame_indices=[int(idx) for idx in frame_indices],
            ),
        )
        ctx.trace.exit(self.name, out)
        return out


class DecodeAndMetricsPhase:
    """CPU-only Pass 1 phase: decode, inline scene detect, metrics, and 224x224 crops."""

    name = "decode_and_metrics"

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
        from keyframe.pipeline.streaming import decode_video_metrics

        t_decode = time.monotonic()
        decoded = decode_video_metrics(
            video_path,
            ctx.config.sample_interval,
            video_timing=ctx.config.video_timing,
            scene_detect_max_fps=ctx.config.scene_detect_max_fps,
            scene_threshold=ctx.config.scene_threshold,
            max_clip_crop_buffer_mb=self.max_clip_crop_buffer_mb,
            spill_dir=self.spill_dir,
            cancel_check=self.cancel_check,
        )
        stage_timings = ctx.metadata.setdefault("stage_timings_seconds", {})
        stage_timings["decode_and_metrics"] = round(time.monotonic() - t_decode, 3)
        return decoded


class ClipEmbedPhase:
    """GPU Pass 1 phase: embed buffered 224x224 crops in batches of 32 and release CLIP."""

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

    def run(self, decoded: Any, ctx: RunContext) -> tuple[SamplingOutput, FeatureOutput]:
        from keyframe.frames import _empty_device_cache
        from keyframe.stage_scheduler import frame_phase_demand

        print("\n── Pass 1: streaming CLIP visual embedding ──")
        t_clip = time.monotonic()
        try:
            if self.gpu_scheduler is not None:
                demand = frame_phase_demand("frames.clip_embed", device=self.device)
                streamed = self.gpu_scheduler.run_phase(
                    demand,
                    lambda _lease: self._run_embed_once(decoded),
                    cleanup_on_oom=lambda: (
                        self.preloader.shutdown(),
                        gc.collect(),
                        _empty_device_cache(self.device),
                    ),
                )
            else:
                streamed = self._run_embed_once(decoded)
        finally:
            decoded.cleanup()
        stage_timings = ctx.metadata.setdefault("stage_timings_seconds", {})
        stage_timings["clip_embed"] = round(time.monotonic() - t_clip, 3)
        if len(streamed.timestamps) < 4:
            print("Too few frames.", file=sys.stderr)
            sys.exit(1)
        sampling = SamplingOutput(
            frame_store=FrameStore(frames=[]),
            samples=SampleTable(
                timestamps=streamed.timestamps,
                frame_indices=streamed.frame_indices,
            ),
        )
        features = FeatureOutput(
            dhashes=streamed.dhashes,
            clip_embeddings=streamed.clip_embeddings,
            frame_metrics=streamed.frame_metrics,
            source_sharpness=streamed.source_sharpness,
            pixel_digests=streamed.pixel_digests,
            frame_sizes=streamed.frame_sizes,
            sampling_timing=streamed.sampling_timing,
            detected_scenes=streamed.detected_scenes,
        )
        print(f"  Embedded {len(streamed.timestamps)} frames -> {streamed.clip_embeddings.shape}")
        ctx.trace.exit("sampling", sampling)
        ctx.trace.exit("features.dhash", {"dhash_count": len(features.dhashes)})
        ctx.trace.exit("features.clip", features)
        return sampling, features


class StreamingAnalysisStage:
    """First decode: compact sample metadata and bounded CLIP batches only."""

    name = "streaming_analysis"

    def __init__(
        self,
        preloader: Any,
        device: str,
        *,
        max_clip_crop_buffer_mb: float = 512.0,
        spill_dir: Path | None = None,
        gpu_scheduler: Any | None = None,
        predecoded: Any | None = None,
    ):
        self.preloader = preloader
        self.device = device
        self.max_clip_crop_buffer_mb = float(max_clip_crop_buffer_mb)
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self.gpu_scheduler = gpu_scheduler
        self.predecoded = predecoded

    def run(self, video_path: Path, ctx: RunContext) -> tuple[SamplingOutput, FeatureOutput]:
        if self.predecoded is not None:
            decoded = self.predecoded
            stage_timings = ctx.metadata.setdefault("stage_timings_seconds", {})
            stage_timings["decode_and_metrics"] = round(
                float(getattr(decoded, "decode_seconds", 0.0)), 3
            )
        else:
            decoded = DecodeAndMetricsPhase(
                max_clip_crop_buffer_mb=self.max_clip_crop_buffer_mb,
                spill_dir=self.spill_dir,
            ).run(video_path, ctx)
        return ClipEmbedPhase(
            self.preloader,
            self.device,
            gpu_scheduler=self.gpu_scheduler,
        ).run(decoded, ctx)


class FeatureStage:
    name = "features"

    def __init__(self, preloader: Any, device: str):
        self.preloader = preloader
        self.device = device

    def run(self, sampling: SamplingOutput, ctx: RunContext) -> FeatureOutput:
        from keyframe.dedupe import compute_dhash
        from keyframe.frames import CLIPEncoder

        frames = sampling.frame_store.frames
        dhashes = [compute_dhash(frame) for frame in frames]

        print("\n── Pass 1: CLIP visual embedding ──")
        clip = CLIPEncoder(device=self.device, preloaded=self.preloader.get_clip())
        clip_emb = clip.embed_images(frames)
        print(f"  Embedded {len(frames)} frames -> {clip_emb.shape}")
        clip.cleanup()
        del clip
        self.preloader.release_clip()

        out = FeatureOutput(dhashes=dhashes, clip_embeddings=clip_emb)
        ctx.trace.exit("features.dhash", {"dhash_count": len(dhashes)})
        ctx.trace.exit("features.clip", out)
        return out


class TemporalStage:
    name = "temporal"

    def run(self, video_path: Path, sampling: SamplingOutput, features: FeatureOutput, ctx: RunContext) -> TemporalOutput:
        from keyframe.frames import detect_scenes
        from keyframe.scoring import (
            allocate_clusters_by_novelty,
            coalesce_tiny_scenes,
        )

        timestamps = sampling.samples.timestamps
        dhashes = features.dhashes
        n_clusters = min(ctx.config.pass1_clusters, len(timestamps) // 2)
        if features.detected_scenes is not None:
            scenes = list(features.detected_scenes)
            print(
                f"\n── Scene detection (inline Pass 1, {len(scenes)} "
                f"{'scene' if len(scenes) == 1 else 'scenes'}) ──"
            )
        else:
            scenes = detect_scenes(
                str(video_path),
                timestamps,
                threshold=ctx.config.scene_threshold,
            )
        scenes, scene_coalescence = coalesce_tiny_scenes(
            scenes, timestamps, dhashes, return_trace=True
        )
        if scene_coalescence["coalesced_scene_count"] != scene_coalescence["original_scene_count"]:
            print(
                "  Coalesced scenes: "
                f"{scene_coalescence['original_scene_count']} -> "
                f"{scene_coalescence['coalesced_scene_count']}"
            )
        cluster_budget = n_clusters
        cluster_allocs = allocate_clusters_by_novelty(scenes, cluster_budget, dhashes, floor=1)
        print(f"  Cluster allocation budget: {sum(cluster_allocs)} candidates")
        out = TemporalOutput(
            scenes=list(scenes),
            scene_coalescence=scene_coalescence,
            cluster_allocs=list(cluster_allocs),
            sample_clusters={},
            sample_scenes={},
            sample_temporal_windows={},
        )
        ctx.trace.exit("temporal.scenes", out)
        ctx.trace.exit("temporal.cluster_allocation", out)
        return out


class ProposalStage:
    name = "proposal"

    def run(
        self,
        sampling: SamplingOutput,
        features: FeatureOutput,
        temporal: TemporalOutput,
        ctx: RunContext,
    ) -> ProposalOutput:
        from keyframe.scoring import (
            assign_temporal_window_ids,
            build_rescue_shortlist,
            rescue_window_seconds,
        )
        timestamps = sampling.samples.timestamps
        frame_indices = sampling.samples.frame_indices
        n_clusters = min(ctx.config.pass1_clusters, len(timestamps) // 2)
        frame_metrics = features.frame_metrics
        if frame_metrics is None:
            raise RuntimeError("streaming proposal selection requires frame metrics")

        candidates, sample_clusters, sample_scenes = _select_pass1_candidates(
            clip_emb=features.clip_embeddings,
            timestamps=timestamps,
            frame_indices=frame_indices,
            scenes=temporal.scenes,
            cluster_allocs=temporal.cluster_allocs,
            dhashes=features.dhashes,
            frame_metrics=frame_metrics,
            source_sharpness=features.source_sharpness,
            max_clustering_memory_mb=ctx.config.max_clustering_memory_mb,
        )
        temporal.sample_clusters = sample_clusters
        temporal.sample_scenes = sample_scenes

        window_seconds = rescue_window_seconds(timestamps)
        temporal_window_ids = assign_temporal_window_ids(
            timestamps,
            sample_scenes,
            window_seconds=window_seconds,
        )
        temporal.sample_temporal_windows = {
            sample_idx: int(window_id)
            for sample_idx, window_id in enumerate(temporal_window_ids)
        }
        candidates = tuple(
            cand.with_selection(
                proxy_content_score=float(cand.selection.proxy_content_score or 0.0),
            ).with_temporal(
                scene_id=sample_scenes.get(int(cand.sample_idx)),
                temporal_window_id=(
                    temporal_window_ids[int(cand.sample_idx)]
                    if int(cand.sample_idx) < len(temporal_window_ids)
                    else None
                ),
                temporal_window_seconds=(
                    window_seconds
                    if int(cand.sample_idx) < len(temporal_window_ids)
                    else None
                ),
            )
            for cand in candidates
        )
        duration_seconds = _media_duration_seconds(timestamps, ctx)
        coverage_pool = _coverage_candidate_pool(
            timestamps=timestamps,
            frame_indices=frame_indices,
            dhashes=features.dhashes,
            clip_embeddings=features.clip_embeddings,
            frame_metrics=frame_metrics,
            coverage_interval_seconds=ctx.config.coverage_interval_seconds,
            minimum_settled_dwell_seconds=ctx.config.minimum_settled_dwell_seconds,
            duration_seconds=duration_seconds,
            sample_scenes=sample_scenes,
        )
        primary_selection = select_primary_candidates(
            semantic_candidates=candidates,
            coverage_pool=coverage_pool,
            timestamps=timestamps,
            frame_indices=frame_indices,
            dhashes=features.dhashes,
            clip_embeddings=features.clip_embeddings,
            frame_metrics=frame_metrics,
            sample_scenes=sample_scenes,
            coverage_interval_seconds=ctx.config.coverage_interval_seconds,
            minimum_settled_dwell_seconds=ctx.config.minimum_settled_dwell_seconds,
            duration_seconds=duration_seconds,
            max_primary_candidates=ctx.config.max_primary_candidates,
        )
        candidates = primary_selection.candidates
        coverage_window_count = len(
            _coverage_window_bounds(
                duration_seconds,
                ctx.config.coverage_interval_seconds,
            )
        )
        represented_coverage_windows = sorted(
            {
                int(window_id)
                for candidate in candidates
                for window_id in candidate.temporal.coverage_window_ids
            }
        )
        ctx.metadata["coverage"] = {
            "coverage_interval_seconds": ctx.config.coverage_interval_seconds,
            "minimum_settled_dwell_seconds": ctx.config.minimum_settled_dwell_seconds,
            "coverage_window_count": coverage_window_count,
            "represented_coverage_window_ids": represented_coverage_windows,
            "primary_candidate_capacity": ctx.config.max_primary_candidates,
            **primary_selection.metadata,
        }
        ctx.trace.exit("temporal.sample_context", temporal)
        ctx.trace.exit(
            "proposal.durable_state_fill",
            _candidate_batch(
                "proposal.durable_state_fill",
                primary_selection.durable_state_fill,
                primary_selection.metadata,
            ),
        )

        pass1_primary = [c for c in candidates if c.visual.cluster_role != "alt"]
        cluster_alt = [c for c in candidates if c.visual.cluster_role == "alt"]
        ctx.trace.exit("proposal.pass1_primary", _candidate_batch("proposal.pass1_primary", pass1_primary))
        ctx.trace.exit("proposal.cluster_alt", _candidate_batch("proposal.cluster_alt", cluster_alt))

        (
            shortlist,
            proxy_rows,
            rescue_budget,
            rescue_ocr_cap,
            temporal_window_count,
            scene_count,
            legacy_proxy_dropped_count,
        ) = build_rescue_shortlist(
            None,
            timestamps,
            frame_indices,
            candidates,
            n_clusters,
            sample_clusters=sample_clusters,
            sample_scenes=sample_scenes,
            frame_metrics=frame_metrics,
            frame_count=len(timestamps),
        )
        candidates = tuple(
            cand.with_selection(proxy_content_score=float(proxy_rows[int(cand.sample_idx)]["proxy_content_score"]))
            if 0 <= int(cand.sample_idx) < len(proxy_rows)
            else cand
            for cand in candidates
        )
        shortlist = tuple(
            row.with_visual(
                dhash=features.dhashes[int(row.sample_idx)],
                dhash_hex=f"{features.dhashes[int(row.sample_idx)]:016x}",
            )
            for row in shortlist
        )
        rescue_metadata = {
            "rescue_budget": int(rescue_budget),
            "rescue_ocr_cap": int(rescue_ocr_cap),
            "temporal_window_count": int(temporal_window_count),
            "scene_count": int(scene_count),
            "legacy_proxy_dropped_count": int(legacy_proxy_dropped_count),
        }
        ctx.trace.exit(
            "proposal.rescue_shortlist",
            _candidate_batch("proposal.rescue_shortlist", shortlist, rescue_metadata),
        )
        return ProposalOutput(
            candidates=candidates,
            rescue_shortlist=shortlist,
            proxy_rows=proxy_rows,
            rescue_budget=rescue_budget,
            rescue_ocr_cap=rescue_ocr_cap,
            temporal_window_count=temporal_window_count,
            scene_count=scene_count,
            legacy_proxy_dropped_count=legacy_proxy_dropped_count,
            frame_metrics=frame_metrics,
        )


class RescueEvidenceStage:
    name = "evidence.rescue_ocr_batch"

    def __init__(self, preloader: Any, *, gpu_scheduler: Any | None = None):
        self.preloader = preloader
        self.gpu_scheduler = gpu_scheduler

    def run(
        self,
        proposal: ProposalOutput,
        sampling: SamplingOutput,
        ctx: RunContext,
        features: FeatureOutput | None = None,
    ) -> None:
        if self.gpu_scheduler is not None:
            from keyframe.stage_scheduler import frame_phase_demand

            ocr_device = str(getattr(self.preloader, "ocr_device", "cpu") or "cpu")
            demand = frame_phase_demand("frames.rescue_ocr", device=ocr_device)
            self.gpu_scheduler.run_phase(
                demand,
                lambda lease: self._run_once(
                    proposal,
                    sampling,
                    ctx,
                    features=features,
                    coscheduled=bool(getattr(lease, "coscheduled_at_launch", False)),
                ),
                cleanup_on_oom=lambda: (
                    self.preloader.shutdown(),
                    gc.collect(),
                ),
            )
            return
        self._run_once(proposal, sampling, ctx, features=features)

    def _run_once(
        self,
        proposal: ProposalOutput,
        sampling: SamplingOutput,
        ctx: RunContext,
        features: FeatureOutput | None = None,
        *,
        coscheduled: bool = False,
    ) -> None:
        import numpy as np

        from keyframe.dedupe import hamming
        from keyframe.frames import (
            _comparison_primary_sample_idxs,
            attach_rescue_ocr_metadata,
            ocr_candidates,
        )
        from keyframe.scoring import assign_dwell_ids

        shortlist = proposal.rescue_shortlist
        frames = sampling.frame_store.frames
        if not shortlist:
            print("  Rescue shortlist: 0 frames")
            return
        shortlist = tuple(
            row.with_visual(
                sharpness=(
                    proposal.frame_metrics.sharpness_for(row.sample_idx)
                    if proposal.frame_metrics is not None
                    else row.visual.sharpness
                )
            )
            for row in shortlist
        )
        proposal.rescue_shortlist = shortlist
        print(
            f"  Rescue shortlist: {len(shortlist)} frames, "
            f"budget {proposal.rescue_budget}, OCR cap {proposal.rescue_ocr_cap}"
        )
        comparison_idxs = _comparison_primary_sample_idxs(proposal.candidates, shortlist)
        candidate_by_idx = {int(cand.sample_idx): cand for cand in proposal.candidates}
        comparison_primaries = [
            candidate_by_idx[sample_idx]
            for sample_idx in sorted(comparison_idxs)
            if sample_idx in candidate_by_idx
        ]
        ocr_engine = _get_ocr_engine(
            self.preloader,
            propagate_cuda_oom=coscheduled,
        )
        primary_ocr_texts: list[str] = []
        ocrd_primaries: tuple[CandidateRecord, ...] = ()
        if comparison_primaries:
            primary_ocr_texts, ocrd_primaries = ocr_candidates(
                tuple(comparison_primaries),
                frames,
                preloaded_engine=ocr_engine,
            )

        ocrd_primary_by_idx = {
            int(cand.sample_idx): cand
            for cand in proposal.candidates
            if cand.evidence.ocr_text is not None
        }
        for cand in ocrd_primaries:
            if cand.evidence.ocr_text is not None:
                ocrd_primary_by_idx[int(cand.sample_idx)] = cand

        dhashes = features.dhashes if features is not None else None
        frame_metrics = proposal.frame_metrics
        dwell_ids: list[int] = []
        primaries_by_dwell: dict[int, list[CandidateRecord]] = {}
        if dhashes and frame_metrics is not None and ocrd_primary_by_idx:
            dwell_ids = assign_dwell_ids(dhashes)
            for sample_idx in sorted(ocrd_primary_by_idx):
                if 0 <= sample_idx < len(dwell_ids):
                    primaries_by_dwell.setdefault(int(dwell_ids[sample_idx]), []).append(
                        ocrd_primary_by_idx[sample_idx]
                    )

        owns_images = bool(getattr(frames, "is_disk_backed", False))
        shortlist_for_ocr: list[CandidateRecord] = []
        for cand in shortlist:
            cand_idx = int(cand.sample_idx)
            if (
                cand.evidence.ocr_text is not None
                or not primaries_by_dwell
                or not (0 <= cand_idx < len(dwell_ids))
            ):
                shortlist_for_ocr.append(cand)
                continue
            same_dwell_primaries = primaries_by_dwell.get(int(dwell_ids[cand_idx]), ())
            if not same_dwell_primaries:
                shortlist_for_ocr.append(cand)
                continue
            cand_dhash = int(dhashes[cand_idx])
            eligible_primaries = []
            for prev in same_dwell_primaries:
                prev_idx = int(prev.sample_idx)
                if hamming(cand_dhash, int(dhashes[prev_idx])) != 0:
                    continue
                content_delta = frame_metrics.content_delta_between(cand_idx, prev_idx)
                if content_delta is None or float(content_delta) >= 0.25:
                    continue
                eligible_primaries.append(prev)
            if not eligible_primaries:
                shortlist_for_ocr.append(cand)
                continue

            matched_primary = None
            img_cand = frames[cand_idx]
            try:
                arr_cand = np.asarray(img_cand)
                if arr_cand.size > 0:
                    for prev in eligible_primaries:
                        img_prev = frames[int(prev.sample_idx)]
                        try:
                            arr_prev = np.asarray(img_prev)
                            if arr_prev.shape != arr_cand.shape:
                                continue
                            if (
                                np.array_equal(arr_cand, arr_prev)
                                or int(
                                    np.max(
                                        np.abs(
                                            arr_cand.astype(np.int16)
                                            - arr_prev.astype(np.int16)
                                        )
                                    )
                                )
                                <= 2
                            ):
                                matched_primary = prev
                                break
                        finally:
                            if owns_images:
                                img_prev.close()
            finally:
                if owns_images:
                    img_cand.close()

            if matched_primary is not None:
                shortlist_for_ocr.append(
                    cand.with_evidence(
                        ocr_text=str(matched_primary.evidence.ocr_text),
                        ocr_cache_source="exact_static_reuse",
                    )
                )
            else:
                shortlist_for_ocr.append(cand)

        shortlist_ocr_texts, ocrd_shortlist = ocr_candidates(
            tuple(shortlist_for_ocr),
            frames,
            preloaded_engine=ocr_engine,
        )
        ocr_batch = tuple(ocrd_primaries) + tuple(ocrd_shortlist)
        rescue_ocr_texts = list(primary_ocr_texts) + list(shortlist_ocr_texts)
        ocr_batch = attach_rescue_ocr_metadata(ocr_batch, rescue_ocr_texts)
        updated_by_idx = {int(cand.sample_idx): cand for cand in ocr_batch}
        proposal.rescue_shortlist = tuple(updated_by_idx.get(int(row.sample_idx), row) for row in shortlist)
        proposal.candidates = tuple(updated_by_idx.get(int(cand.sample_idx), cand) for cand in proposal.candidates)
        print(
            "  Rescue OCR comparison primaries: "
            f"{len(comparison_primaries)} cached selected candidates"
        )
        ctx.trace.exit(self.name, _candidate_batch(self.name, ocr_batch))


class RescueSelectionStage:
    name = "selection.after_rescue"

    def run(self, proposal: ProposalOutput, sampling: SamplingOutput, features: FeatureOutput, ctx: RunContext) -> tuple[CandidateRecord, ...]:
        from keyframe.scoring import assign_dwell_ids, promote_rescue_candidates, rescue_promotion_preflight_report

        candidates = proposal.candidates
        shortlist = proposal.rescue_shortlist
        if not shortlist:
            promoted = tuple(sorted(candidates, key=lambda c: c.timestamp))
            ctx.trace.exit("selection.promoted_rescue_only", _candidate_batch("selection.promoted_rescue_only", []))
            ctx.trace.exit(self.name, _candidate_batch(self.name, promoted))
            return promoted
        dwell_ids = assign_dwell_ids(features.dhashes)
        candidates = tuple(
            cand.with_temporal(dwell_id=dwell_ids[int(cand.sample_idx)])
            if 0 <= int(cand.sample_idx) < len(dwell_ids)
            else cand
            for cand in candidates
        )
        shortlist = tuple(
            row.with_temporal(dwell_id=dwell_ids[int(row.sample_idx)])
            if 0 <= int(row.sample_idx) < len(dwell_ids)
            else row
            for row in shortlist
        )
        promoted = promote_rescue_candidates(
            candidates,
            shortlist,
            dwell_ids,
            rescue_budget=proposal.rescue_budget,
            clip_embeddings=features.clip_embeddings,
        )
        if ctx.config.verbose_trace or ctx.config.debug_qa_targets_path is not None:
            preflight = rescue_promotion_preflight_report(
                candidates,
                shortlist,
                promoted,
                dwell_ids,
                proposal.rescue_budget,
                features.clip_embeddings,
            )
            ctx.trace.decision(
                "selection.rescue_promotion_preflight",
                "promotion_preflight",
                preflight,
            )
        rescue_count = sum(1 for cand in promoted if cand.selection.rescue_origin)
        print(f"  Rescue promotion: {len(candidates)} -> {len(promoted)} candidates ({rescue_count} promoted)")
        promoted_rescue_only = [cand for cand in promoted if cand.selection.rescue_origin]
        ctx.trace.exit(
            "selection.promoted_rescue_only",
            _candidate_batch("selection.promoted_rescue_only", promoted_rescue_only),
        )
        ctx.trace.exit(self.name, _candidate_batch(self.name, promoted))
        return promoted


class FinalEvidenceStage:
    name = "evidence.final_ocr"

    def __init__(self, preloader: Any, device: str, *, gpu_scheduler: Any | None = None):
        self.preloader = preloader
        self.device = device
        self.gpu_scheduler = gpu_scheduler

    def run(self, candidates: tuple[CandidateRecord, ...], sampling: SamplingOutput, ctx: RunContext) -> tuple[CandidateRecord, ...]:
        from keyframe.dedupe import clean_ocr_token_sets
        from keyframe.frames import (
            _build_hybrid_captions,
            _build_ocr_token_sets,
            _empty_device_cache,
            _filter_ocr_tokens,
            attach_ocr_token_attribution,
            caption_candidates,
            ocr_candidates,
        )

        frames = sampling.frame_store.frames
        t_florence = time.monotonic()
        if self.gpu_scheduler is not None:
            from keyframe.stage_scheduler import frame_phase_demand

            def _run_florence(_lease: Any) -> tuple[list[str], tuple[CandidateRecord, ...]]:
                try:
                    return caption_candidates(
                        candidates,
                        frames,
                        device=self.device,
                        preloaded=self.preloader.get_florence(),
                    )
                finally:
                    self.preloader.release_florence()

            florence_captions, candidates = self.gpu_scheduler.run_phase(
                frame_phase_demand("frames.florence_caption", device=self.device),
                _run_florence,
                cleanup_on_oom=lambda: (
                    self.preloader.shutdown(),
                    gc.collect(),
                    _empty_device_cache(self.device),
                ),
            )
        else:
            try:
                florence_captions, candidates = caption_candidates(
                    candidates, frames, device=self.device, preloaded=self.preloader.get_florence()
                )
            finally:
                self.preloader.release_florence()
        florence_seconds = time.monotonic() - t_florence

        t_final_ocr = time.monotonic()
        if self.gpu_scheduler is not None:
            from keyframe.stage_scheduler import frame_phase_demand

            ocr_device = str(getattr(self.preloader, "ocr_device", "cpu") or "cpu")

            def _run_final_ocr(lease: Any) -> tuple[list[str], tuple[CandidateRecord, ...]]:
                coscheduled = bool(getattr(lease, "coscheduled_at_launch", False))
                try:
                    return ocr_candidates(
                        candidates,
                        frames,
                        preloaded_engine=_get_ocr_engine(
                            self.preloader,
                            propagate_cuda_oom=coscheduled,
                        ),
                    )
                finally:
                    self.preloader.release_ocr_engine()

            ocr_texts, candidates = self.gpu_scheduler.run_phase(
                frame_phase_demand("frames.rescue_ocr", device=ocr_device),
                _run_final_ocr,
                cleanup_on_oom=lambda: (
                    self.preloader.shutdown(),
                    gc.collect(),
                    _empty_device_cache(self.device),
                ),
            )
        else:
            try:
                ocr_texts, candidates = ocr_candidates(
                    candidates, frames, preloaded_engine=self.preloader.get_ocr_engine()
                )
            finally:
                self.preloader.release_ocr_engine()

        filtered_ocr = _filter_ocr_tokens(ocr_texts)
        _florence_caps, _ocr_caps, _has_ocr, candidates = _build_hybrid_captions(
            filtered_ocr, florence_captions, candidates
        )
        ocr_token_sets = _build_ocr_token_sets(filtered_ocr)
        ocr_token_sets = clean_ocr_token_sets(ocr_token_sets)
        candidates = attach_ocr_token_attribution(candidates, ocr_texts, filtered_ocr, ocr_token_sets)
        final_ocr_seconds = time.monotonic() - t_final_ocr
        stage_timings = ctx.metadata.setdefault("stage_timings_seconds", {})
        stage_timings["florence"] = round(florence_seconds, 3)
        stage_timings["final_ocr"] = round(final_ocr_seconds, 3)
        ctx.trace.exit(self.name, _candidate_batch(self.name, candidates))
        return candidates


class SelectionStage:
    name = "selection.retained_after_alt"

    def run(self, candidates: tuple[CandidateRecord, ...], ctx: RunContext) -> tuple[CandidateRecord, ...]:
        from keyframe.dedupe import retain_cluster_alternates

        retained = retain_cluster_alternates(candidates)
        print(f"  Cluster alternate retention: {len(candidates)} -> {len(retained)} candidates")
        ctx.trace.exit(self.name, _candidate_batch(self.name, retained))
        return retained


class SurvivalStage:
    name = "survival"

    def run(
        self,
        candidates: list[dict[str, Any]],
        sampling: SamplingOutput,
        features: FeatureOutput,
        ctx: RunContext,
        frame_metrics=None,
    ) -> tuple[CandidateRecord, ...]:
        from keyframe.dedupe import (
            adjacent_same_screen_dedupe,
            content_area_duplicate_veto,
            filter_low_information_candidates,
            global_candidate_dedupe,
            near_time_dedupe,
        )
        from keyframe.merge import union_find_merge

        frames = sampling.frame_store.frames
        dhashes = features.dhashes
        deduped = near_time_dedupe(
            candidates,
            [set(c.evidence.ocr_tokens) for c in candidates],
            dhashes,
            frame_metrics=frame_metrics,
            clip_embeddings=features.clip_embeddings,
        )
        print(f"  Near-time dedupe: {len(candidates)} -> {len(deduped)} candidates")
        ctx.trace.exit("survival.after_near_dedupe", _candidate_batch("survival.after_near_dedupe", deduped))

        deduped_token_sets = [set(c.evidence.ocr_tokens) for c in deduped]
        globally_deduped = global_candidate_dedupe(
            deduped,
            deduped_token_sets,
            dhashes,
            frame_metrics=frame_metrics,
            clip_embeddings=features.clip_embeddings,
        )
        print(f"  Global conservative dedupe: {len(deduped)} -> {len(globally_deduped)} candidates")
        ctx.trace.exit("survival.after_global_dedupe", _candidate_batch("survival.after_global_dedupe", globally_deduped))

        filtered = filter_low_information_candidates(globally_deduped, frames, frame_metrics=frame_metrics)
        print(f"  Low-information filter: {len(globally_deduped)} -> {len(filtered)} candidates")
        ctx.trace.exit("survival.after_low_info_filter", _candidate_batch("survival.after_low_info_filter", filtered))

        adjacent_deduped = adjacent_same_screen_dedupe(
            filtered,
            dhashes=dhashes,
            frame_metrics=frame_metrics,
            clip_embeddings=features.clip_embeddings,
        )
        print(f"  Adjacent same-screen dedupe: {len(filtered)} -> {len(adjacent_deduped)} candidates")
        ctx.trace.exit("survival.after_adjacent_dedupe", _candidate_batch("survival.after_adjacent_dedupe", adjacent_deduped))

        deduped_token_sets = [set(c.evidence.ocr_tokens) for c in adjacent_deduped]
        deduped_has_ocr = [len(tokens) >= 3 for tokens in deduped_token_sets]
        final = union_find_merge(
            adjacent_deduped,
            deduped_token_sets,
            deduped_has_ocr,
            frames,
            dhashes=dhashes,
            frame_metrics=frame_metrics,
            clip_embeddings=features.clip_embeddings,
        )
        post_veto, dropped_duplicates = content_area_duplicate_veto(
            final,
            frames,
            frame_metrics=frame_metrics,
            dhashes=dhashes,
            clip_embeddings=features.clip_embeddings,
        )
        print(f"  Content-area duplicate veto: {len(final)} -> {len(post_veto)} candidates")
        ctx.trace.exit(
            "survival.after_content_area_veto",
            _candidate_batch(
                "survival.after_content_area_veto",
                post_veto,
                {"dropped_duplicates": dropped_duplicates},
            ),
        )
        ctx.trace.exit("survival.final_pre_cap", _candidate_batch("survival.final_pre_cap", post_veto))

        capped = post_veto
        cap_drops: list[dict[str, Any]] = []
        max_output_frames = ctx.config.max_output_frames
        if max_output_frames is not None and max_output_frames >= 0 and len(post_veto) > max_output_frames:
            coverage = [
                cand
                for cand in post_veto
                if cand.selection.selection_role == "coverage"
                or "coverage" in cand.lineage.lineage_roles
            ]
            if len(coverage) > max_output_frames:
                ranked_coverage = _distributed_window_subset(
                    coverage,
                    max_output_frames,
                )
                ranked = ranked_coverage
            else:
                coverage_idxs = {int(cand.sample_idx) for cand in coverage}
                durable = [
                    cand
                    for cand in post_veto
                    if int(cand.sample_idx) not in coverage_idxs
                    and (
                        cand.temporal.durable_state_group_id is not None
                        or cand.selection.selection_role == "durable_state"
                        or "durable_state" in cand.lineage.lineage_roles
                    )
                ]
                durable_idxs = {int(cand.sample_idx) for cand in durable}
                structured = [
                    cand
                    for cand in post_veto
                    if int(cand.sample_idx) not in coverage_idxs
                    and int(cand.sample_idx) not in durable_idxs
                    and (
                        cand.selection.rescue_reason == "structured_delta"
                        or cand.selection.retention_reason not in {None, "none"}
                        or bool(cand.evidence.field_signature)
                    )
                ]
                structured_idxs = {int(cand.sample_idx) for cand in structured}
                remaining = [
                    cand
                    for cand in post_veto
                    if int(cand.sample_idx) not in coverage_idxs
                    and int(cand.sample_idx) not in durable_idxs
                    and int(cand.sample_idx) not in structured_idxs
                ]

                def score_key(cand: CandidateRecord) -> tuple[int, float, float, int]:
                    return (
                        len(cand.evidence.ocr_tokens),
                        float(
                            cand.selection.candidate_score
                            or cand.selection.score
                            or cand.visual.sharpness
                            or 0.0
                        ),
                        -float(cand.timestamp),
                        -int(cand.sample_idx),
                    )

                ranked = [
                    *coverage,
                    *_balanced_durable_cap_order(durable, score_key),
                    *sorted(structured, key=score_key, reverse=True),
                    *sorted(remaining, key=score_key, reverse=True),
                ]
            kept_idxs = {int(cand.sample_idx) for cand in ranked[:max_output_frames]}
            capped = tuple(cand for cand in post_veto if int(cand.sample_idx) in kept_idxs)
            cap_drops = [
                {
                    "sample_idx": int(cand.sample_idx),
                    "timestamp": float(cand.timestamp),
                    "reason": "max_output_frames",
                }
                for cand in post_veto
                if int(cand.sample_idx) not in kept_idxs
            ]
            print(f"  Output cap: {len(post_veto)} -> {len(capped)} candidates")
        cap_pressure = (
            max(0, len(post_veto) - int(max_output_frames))
            if max_output_frames is not None and max_output_frames >= 0
            else 0
        )
        ctx.metadata["survival"] = {
            "max_output_frames": max_output_frames,
            "cap_pressure": cap_pressure,
            "cap_dropped_frames": cap_drops,
            "content_area_duplicate_drops": dropped_duplicates,
        }
        ctx.trace.exit(
            "survival.final_post_cap",
            _candidate_batch(
                "survival.final_post_cap",
                capped,
                {
                    "max_output_frames": max_output_frames,
                    "cap_pressure": cap_pressure,
                    "cap_dropped_frames": cap_drops,
                    "content_area_duplicate_drops": dropped_duplicates,
                },
            ),
        )
        return capped


class OutputStage:
    name = "output"

    def run(
        self,
        final: tuple[CandidateRecord, ...],
        sampling: SamplingOutput,
        features: FeatureOutput,
        temporal: TemporalOutput,
        output_dir: Path,
        rescue_budget: int,
        rescue_ocr_cap: int,
        temporal_window_count: int,
        scene_count: int,
        legacy_proxy_dropped_count: int,
        pre_rescue_candidate_count: int,
        ctx: RunContext,
    ) -> OutputArtifacts:
        from keyframe.frames import save_results
        from keyframe.manifest import write_manifest

        frames = sampling.frame_store.frames
        t_output = time.monotonic()
        caption_log_path = save_results(final, frames, output_dir)
        stage_timings = ctx.metadata.setdefault("stage_timings_seconds", {})
        stage_timings["output"] = round(time.monotonic() - t_output, 3)
        manifest_metadata = {
            "runtime": ctx.metadata.get("runtime", {}),
            "sampling_timing": features.sampling_timing,
            "stage_timings_seconds": dict(stage_timings),
            "coverage": ctx.metadata.get("coverage", {}),
            "scene_coalescence": temporal.scene_coalescence,
            "output_cap": {
                "max_output_frames": ctx.config.max_output_frames,
                "applied": ctx.config.max_output_frames is not None,
                "cap_pressure": (ctx.metadata.get("survival") or {}).get("cap_pressure")
                if isinstance(ctx.metadata.get("survival"), dict)
                else 0,
                "dropped_frames": (ctx.metadata.get("survival") or {}).get("cap_dropped_frames", [])
                if isinstance(ctx.metadata.get("survival"), dict)
                else [],
                "content_area_duplicate_drops": (ctx.metadata.get("survival") or {}).get("content_area_duplicate_drops", [])
                if isinstance(ctx.metadata.get("survival"), dict)
                else [],
            },
            "rescue": {
                "pre_rescue_candidate_count": pre_rescue_candidate_count,
                "rescue_budget": rescue_budget,
                "rescue_ocr_cap": rescue_ocr_cap,
                "temporal_window_count": temporal_window_count,
                "scene_count": scene_count,
                "legacy_proxy_dropped_count": legacy_proxy_dropped_count,
            },
        }
        manifest_rows = [
            candidate_to_manifest_row(
                cand,
                filename=f"frame_{cand.frame_idx:06d}_{cand.timestamp:.2f}s.png",
            )
            for cand in final
        ]
        manifest_path = write_manifest(manifest_rows, output_dir, metadata=manifest_metadata)
        ctx.trace.exit("output.write_manifest", {
            "caption_log_path": str(caption_log_path),
            "manifest_path": str(manifest_path),
            "final_frame_count": len(final),
        })
        return OutputArtifacts(
            caption_log_path=Path(caption_log_path),
            manifest_path=Path(manifest_path),
            manifest_metadata=manifest_metadata,
        )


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
    effective_spill_dir = (
        Path(spill_dir)
        if spill_dir is not None
        else cfg.frame_cache_dir
        if cfg.frame_cache_dir is not None
        else (output_dir.parent if output_dir.parent.exists() else None)
    )

    if cfg.similarity_threshold != 0.85:
        print(
            "Warning: --similarity-threshold is deprecated and currently ignored; "
            "deterministic merge vetoes are used instead.",
            file=sys.stderr,
        )

    owns_preloader = preloader is None
    if preloader is None:
        preloader = ModelPreloader(
            device=device,
            need_florence=True,
            need_ocr=True,
            ocr_device=cfg.ocr_device or "cpu",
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
                    frame_phase_demand("frames.rescue_ocr", device=ocr_device),
                    lambda lease: _call_verify_ocr_ready(
                        verify_ocr,
                        propagate_cuda_oom=bool(
                            getattr(lease, "coscheduled_at_launch", False)
                        ),
                    ),
                    cleanup_on_oom=lambda: (
                        preloader.shutdown(),
                        gc.collect(),
                        _empty_device_cache(device),
                    ),
                )
            else:
                ran_ocr_preflight = _call_verify_ocr_ready(verify_ocr)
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
            sampling, features = loaded
            stage_timings["sampling_checkpoint_load"] = round(
                time.monotonic() - t_checkpoint, 3
            )
            if predecoded is not None and hasattr(predecoded, "cleanup"):
                predecoded.cleanup()
            if sampling.samples.sample_count < 4:
                print("Too few frames.", file=sys.stderr)
                sys.exit(1)
            print(
                f"\n-- Resuming Pass 1 from sampling checkpoint: {checkpoint_path} "
                f"({sampling.samples.sample_count} samples) --"
            )
            ctx.trace.exit("sampling", sampling)
            ctx.trace.exit("features.dhash", {"dhash_count": len(features.dhashes)})
            ctx.trace.exit("features.clip", features)
        else:
            sampling, features = StreamingAnalysisStage(
                preloader,
                device,
                spill_dir=effective_spill_dir,
                gpu_scheduler=gpu_scheduler,
                predecoded=predecoded,
            ).run(video_path, ctx)
            try:
                saved_checkpoint = write_sampling_checkpoint(
                    checkpoint_path,
                    video_path=video_path,
                    config=cfg,
                    sampling=sampling,
                    features=features,
                )
            except OSError as exc:
                print(
                    f"Warning: could not save sampling checkpoint {checkpoint_path}: {exc}",
                    file=sys.stderr,
                )
            else:
                print(f"  Saved sampling checkpoint: {saved_checkpoint}")

        t_scene = time.monotonic()
        temporal = TemporalStage().run(video_path, sampling, features, ctx)
        stage_timings["scene_detect"] = round(time.monotonic() - t_scene, 3)

        t_proposal = time.monotonic()
        proposal = ProposalStage().run(sampling, features, temporal, ctx)
        stage_timings["proposal"] = round(time.monotonic() - t_proposal, 3)
        pre_rescue_candidate_count = len(proposal.candidates)

        # The second decode is intentionally delayed until selection has
        # reduced the source video to its finite pass-1/rescue candidate union.
        # From here onward every image access is lazy and disk-backed.
        from keyframe.pipeline.streaming import CandidateFrameCache, cache_candidate_frames

        t_cache = time.monotonic()
        candidate_union = {
            int(candidate.sample_idx)
            for candidate in (*proposal.candidates, *proposal.rescue_shortlist)
        }
        frame_cache = CandidateFrameCache(
            cache_root=cfg.frame_cache_dir,
            max_bytes=int(cfg.max_frame_cache_mb) * 1024 * 1024,
        )
        sampling.frame_store.frames = cache_candidate_frames(
            video_path,
            cfg.sample_interval,
            candidate_indices=candidate_union,
            frame_indices=sampling.samples.frame_indices,
            frame_sizes=features.frame_sizes,
            pixel_digests=features.pixel_digests,
            cache=frame_cache,
        )
        stage_timings["candidate_cache"] = round(time.monotonic() - t_cache, 3)

        t_rescue_ocr = time.monotonic()
        RescueEvidenceStage(preloader, gpu_scheduler=gpu_scheduler).run(
            proposal, sampling, ctx, features=features
        )
        stage_timings["rescue_ocr"] = round(time.monotonic() - t_rescue_ocr, 3)
        candidates = RescueSelectionStage().run(proposal, sampling, features, ctx)
        post_rescue_candidate_count = len(candidates)
        candidates = tuple(
            cand.with_visual(
                dhash=(
                    cand.visual.dhash
                    if cand.visual.dhash is not None
                    else features.dhashes[cand.sample_idx]
                ),
                dhash_hex=(
                    cand.visual.dhash_hex
                    if cand.visual.dhash_hex is not None
                    else f"{features.dhashes[cand.sample_idx]:016x}"
                ),
                sharpness=(
                    cand.visual.sharpness
                    if cand.visual.sharpness is not None
                    else (
                        proposal.frame_metrics.sharpness_for(cand.sample_idx)
                        if proposal.frame_metrics is not None
                        else None
                    )
                ),
            )
            for cand in candidates
        )

        candidates = FinalEvidenceStage(
            preloader, device, gpu_scheduler=gpu_scheduler
        ).run(candidates, sampling, ctx)

        t_survival = time.monotonic()
        retained = SelectionStage().run(candidates, ctx)
        final = SurvivalStage().run(retained, sampling, features, ctx, frame_metrics=proposal.frame_metrics)
        stage_timings["survival"] = round(time.monotonic() - t_survival, 3)

        runtime_metadata = {
            "frame_device": str(device),
            "paddle_ocr_device": preloader.ocr_device,
        }
        paddle_runtime = preloader.paddle_runtime
        if paddle_runtime is not None and hasattr(paddle_runtime, "to_dict"):
            paddle_metadata = paddle_runtime.to_dict()
            paddle_metadata.pop("changed", None)
            runtime_metadata["paddle"] = paddle_metadata
        ctx.metadata["runtime"] = runtime_metadata

        artifacts = OutputStage().run(
            final,
            sampling,
            features,
            temporal,
            output_dir,
            proposal.rescue_budget,
            proposal.rescue_ocr_cap,
            proposal.temporal_window_count,
            proposal.scene_count,
            proposal.legacy_proxy_dropped_count,
            pre_rescue_candidate_count,
            ctx,
        )

        if isinstance(trace, SnapshotTraceSink):
            if cfg.verbose_trace:
                pipeline_trace_path = output_dir / "pipeline_trace.json"
                trace.write(pipeline_trace_path)
            if cfg.debug_qa_targets_path is not None:
                debug_qa_trace_path = write_debug_qa_trace(
                    trace_records=trace.records,
                    targets_path=cfg.debug_qa_targets_path,
                    video=str(video_path),
                    output_path=output_dir / "debug_qa_trace.json",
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
        print(f"Pass 1: {sampling.samples.sample_count} sampled -> {post_rescue_candidate_count} CLIP candidates")
        print(f"Pass 2: {post_rescue_candidate_count} captioned -> {len(final)} final frames")
        if report_output_dir is None:
            print(f"Saved to: {output_dir.resolve()}")
            print(f"Caption log: {artifacts.caption_log_path}")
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
            caption_log_path=artifacts.caption_log_path,
            manifest_path=artifacts.manifest_path,
            manifest_metadata=artifacts.manifest_metadata,
            sampled_frame_count=sampling.samples.sample_count,
            pre_rescue_candidate_count=pre_rescue_candidate_count,
            post_rescue_candidate_count=post_rescue_candidate_count,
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
