#!/usr/bin/env python3
"""
Video, model, OCR, and output helpers used by the shared keyframe pipeline.

The executable path delegates to keyframe.pipeline.extract_keyframes; this
module keeps the model-bound helpers that are still shared by the orchestrator
and focused postmortem tests.

Dependencies:
    pip install opencv-python torch transformers open-clip-torch scikit-learn numpy pillow
"""

import cv2
import gc
import numpy as np
import os
import re
import torch
from collections import Counter
from dataclasses import is_dataclass, replace
from PIL import Image
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering
import argparse
import sys
import json

from keyframe.import_safety import defer_optional_pyav_import

with defer_optional_pyav_import():
    import open_clip
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

from keyframe.dedupe import (
    clean_ocr_token_sets,
    hamming,
)
from keyframe.evidence import field_section_signatures, normalized_ocr_line_signatures
from keyframe.merge import build_ocr_token_sets
from keyframe.paddle_ocr_client import (
    DEFAULT_PREDICT_TIMEOUT,
    PaddleOCRClient,
    PaddleOCRCudaOOMError,
    PaddleOCRRuntimeError,
)
from keyframe.scoring import score_candidate_for_rep
from keyframe.stage_scheduler import normalize_device_accelerator
from keyframe.pipeline.contracts import CandidateRecord, candidate_records, candidate_to_caption_log_row
from keyframe.visual import laplacian_sharpness


# ── Video sampling ──────────────────────────────────────────────────────────

def sample_frames(video_path, interval_seconds=0.5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: could not open {video_path}", file=sys.stderr)
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0

    print(f"Video: {video_path}")
    print(f"  {width}x{height}, {fps:.1f} fps, {total_frames} frames, {duration:.1f}s")

    interval_frames = max(1, int(interval_seconds * fps))
    frames, timestamps, frame_indices = [], [], []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval_frames == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            timestamps.append(frame_idx / fps)
            frame_indices.append(frame_idx)
        frame_idx += 1

    cap.release()
    print(f"  Sampled {len(frames)} frames at {interval_seconds}s intervals")
    return frames, timestamps, frame_indices


# ── Scene detection ──────────────────────────────────────────────────────

def detect_scenes(video_path, timestamps, threshold=27.0, frame_skip=0):
    """Run pySceneDetect ContentDetector and return scene boundaries as
    (start_idx, end_idx) tuples indexed into the timestamps/frames arrays."""
    from keyframe.pipeline.streaming import scene_list_to_sample_ranges

    with defer_optional_pyav_import():
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector

    print(f"\n── Scene detection (ContentDetector, threshold={threshold}) ──")
    video = open_video(video_path)
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold))
    sm.detect_scenes(video, frame_skip=int(frame_skip), show_progress=True)
    scene_list = sm.get_scene_list()
    scenes = scene_list_to_sample_ranges(scene_list, timestamps)

    if not scene_list:
        print("  No scene cuts detected — treating entire video as one scene")
        return scenes

    print(f"  Detected {len(scenes)} scenes:")
    for i, (s, e) in enumerate(scenes):
        print(f"    Scene {i}: frames {s}-{e} "
              f"({timestamps[s]:.1f}s - {timestamps[e]:.1f}s, "
              f"{e - s + 1} frames)")
    return scenes


# ── Parallel model preloading ─────────────────────────────────────────────

def _load_clip(device, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
    """Load CLIP model (called in background thread)."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


def _florence_dtype(device):
    """Pick Florence-2 dtype based on device.

    fp16 on CUDA/MPS halves the model footprint vs fp32. CPU stays fp32 because
    fp16 CPU kernels are slow and not always supported.
    """
    dev = str(device)
    if dev.startswith("cuda") or dev == "mps":
        return torch.float16
    return torch.float32


def _load_florence(device):
    """Load Florence-2 model + processor (called in background thread)."""
    model_name = "florence-community/Florence-2-base"
    processor = AutoProcessor.from_pretrained(model_name)
    model = Florence2ForConditionalGeneration.from_pretrained(
        model_name, dtype=_florence_dtype(device),
    ).to(device)
    model.eval()
    return model, processor


def _empty_device_cache(device):
    dev = str(device)
    if dev == "mps":
        if (
            hasattr(torch, "mps")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            torch.mps.empty_cache()
    elif dev.startswith("cuda"):
        is_initialized = getattr(torch.cuda, "is_initialized", None)
        if is_initialized is None or is_initialized():
            torch.cuda.empty_cache()


_WARM_IDLE_VRAM_RESERVE_BYTES = 6 * 1024**3


def _move_torch_module(model, target_device):
    moved = model.to(target_device)
    return model if moved is None else moved


class ModelPreloader:
    """Lazily loads each model on first access and releases or offloads on demand.

    With ``keep_warm=False`` (default), each ``release_*`` drops the cached
    model, runs a GC pass, and frees device memory.

    With ``keep_warm=True`` (used by ``keyframe batch``), PyTorch models stay
    resident on GPU when VRAM headroom accommodates them or offload to CPU via
    ``.to("cpu")`` when VRAM headroom is tight so subsequent videos reactivate
    them without reloading weights from disk.
    """

    def __init__(
        self,
        device="mps",
        need_florence=True,
        need_ocr=True,
        ocr_device=None,
        paddle_runtime=None,
        *,
        keep_warm=False,
        vram_probe=None,
    ):
        self._device = device
        self._need_florence = need_florence
        self._need_ocr = need_ocr and not _is_macos()
        self._ocr_device_explicit = ocr_device is not None
        self._ocr_device = (
            str(ocr_device)
            if ocr_device is not None
            else str(getattr(paddle_runtime, "ocr_device", None) or "cpu")
        )
        self._paddle_runtime = paddle_runtime
        self._keep_warm = bool(keep_warm)
        self._vram_probe = vram_probe

        self._clip = None
        self._florence = None
        self._ocr = None
        self._ocr_verified = False
        self._ocr_verified_device = None
        self._clip_resident_device = None
        self._florence_resident_device = None

    @property
    def clip_device(self):
        return self._clip_resident_device

    @property
    def florence_device(self):
        return self._florence_resident_device

    def _usable_vram_bytes(self, accelerator):
        if not accelerator or not accelerator.startswith("cuda:"):
            return None
        from keyframe.stage_scheduler import (
            gpu_vram_safety_margin_bytes,
            probe_gpu_vram_resources,
        )

        probe = self._vram_probe or probe_gpu_vram_resources
        try:
            devices = probe()
        except Exception:
            return None
        for gpu in devices or ():
            if getattr(gpu, "accelerator", None) == accelerator:
                return int(gpu.free_vram_bytes) - gpu_vram_safety_margin_bytes(
                    int(gpu.total_vram_bytes)
                )
        return None

    def _can_retain_on_gpu(self, reserve_bytes, *, accelerator=None):
        target_accel = accelerator or normalize_device_accelerator(str(self._device or ""))
        if target_accel is None:
            return True
        if not target_accel.startswith("cuda:"):
            return False
        usable = self._usable_vram_bytes(target_accel)
        if usable is None:
            return False
        return usable >= int(reserve_bytes)

    def _move_torch_bundle(self, slot, target_device):
        bundle = getattr(self, f"_{slot}")
        if bundle is None:
            return
        model, *rest = bundle
        model = _move_torch_module(model, target_device)
        setattr(self, f"_{slot}", (model, *rest))
        setattr(self, f"_{slot}_resident_device", str(target_device))

    def _offload_torch_model(self, slot):
        if getattr(self, f"_{slot}") is None:
            return False
        if str(self._device) == "cpu" or getattr(self, f"_{slot}_resident_device") == "cpu":
            return False
        self._move_torch_bundle(slot, "cpu")
        gc.collect()
        _empty_device_cache(self._device)
        return True

    def _get_torch_model(self, slot, *, other_slot, phase_key, label, loader):
        if self._keep_warm:
            from keyframe.stage_scheduler import MIB, PHASE_VRAM_MIB

            phase_bytes = PHASE_VRAM_MIB[phase_key] * MIB
            if (
                getattr(self, f"_{other_slot}") is not None
                and getattr(self, f"_{other_slot}_resident_device") not in (None, "cpu")
                and not self._can_retain_on_gpu(phase_bytes)
            ):
                self._offload_torch_model(other_slot)
            if self._ocr is not None and self.ocr_device.startswith("gpu:"):
                frame_accel = normalize_device_accelerator(str(self._device or ""))
                ocr_accel = normalize_device_accelerator(self.ocr_device)
                if (
                    frame_accel is not None
                    and frame_accel == ocr_accel
                    and not self._can_retain_on_gpu(
                        phase_bytes * 2,
                        accelerator=ocr_accel,
                    )
                ):
                    self.release_ocr_engine(force=True)

        if getattr(self, f"_{slot}") is None:
            print(f"  Loading {label}...")
            setattr(self, f"_{slot}", loader(self._device))
            setattr(self, f"_{slot}_resident_device", str(self._device))
        elif getattr(self, f"_{slot}_resident_device") != str(self._device):
            self._move_torch_bundle(slot, self._device)
        return getattr(self, f"_{slot}")

    def _release_torch_model(self, slot, *, force=False):
        if getattr(self, f"_{slot}") is None:
            return
        if self._keep_warm and not force:
            if str(self._device) == "cpu":
                return
            if self._can_retain_on_gpu(_WARM_IDLE_VRAM_RESERVE_BYTES):
                return
            self._offload_torch_model(slot)
            return
        setattr(self, f"_{slot}", None)
        setattr(self, f"_{slot}_resident_device", None)
        gc.collect()
        _empty_device_cache(self._device)

    def get_clip(self):
        return self._get_torch_model(
            "clip",
            other_slot="florence",
            phase_key="frames.clip_embed",
            label="CLIP",
            loader=_load_clip,
        )

    def get_florence(self):
        if not self._need_florence:
            raise RuntimeError("Florence-2 was not requested")
        return self._get_torch_model(
            "florence",
            other_slot="clip",
            phase_key="frames.florence_caption",
            label="Florence-2",
            loader=_load_florence,
        )

    def _resolve_paddle_runtime(self, *, force=False, cpu_only=False):
        from keyframe.paddle_runtime import PaddleSetupError, PaddleVenvManager

        if not force and self._paddle_runtime is not None:
            if getattr(self._paddle_runtime, "worker_python", None):
                return self._paddle_runtime

        manager = PaddleVenvManager()
        try:
            selection = (
                manager.ensure_cpu(force=force)
                if cpu_only
                else manager.ensure(force=force)
            )
        except PaddleSetupError as exc:
            raise PaddleOCRRuntimeError(
                f"PaddleOCR worker setup failed: {exc}"
            ) from exc
        if not getattr(selection, "usable", False) or not getattr(
            selection, "worker_python", None
        ):
            detail = (
                getattr(selection, "reason", None)
                or f"status={getattr(selection, 'status', None)!r}"
            )
            raise PaddleOCRRuntimeError(
                f"PaddleOCR worker is unavailable: {detail}"
            )
        self._paddle_runtime = selection
        if not self._ocr_device_explicit or getattr(selection, "status", None) == "cpu":
            self._ocr_device = str(getattr(selection, "ocr_device", None) or "cpu")
        return selection

    def _effective_ocr_device(self, selection):
        sel_device = getattr(selection, "ocr_device", None)
        sel_status = getattr(selection, "status", None)
        if not self._ocr_device_explicit:
            return str(sel_device or self._ocr_device or "cpu")
        if sel_status == "cpu":
            return "cpu"
        return str(self._ocr_device or sel_device or "cpu")

    @staticmethod
    def _resolve_ocr_timeout():
        from keyframe.paddle_runtime import _resolve_download_timeout

        timeout, disabled = _resolve_download_timeout()
        if disabled:
            return None
        if timeout is not None:
            return timeout
        return DEFAULT_PREDICT_TIMEOUT

    def _sync_ocr_state_from_client(self, client, *, cpu_selection=None, reason=None):
        if client is None:
            return
        live_device = str(getattr(client, "device", self._ocr_device) or self._ocr_device)
        self._ocr_device = live_device
        if (
            self._paddle_runtime is not None
            and is_dataclass(self._paddle_runtime)
            and live_device == "cpu"
            and (
                getattr(self._paddle_runtime, "status", None) == "gpu"
                or reason is not None
            )
        ):
            live_python = getattr(client, "worker_python", None) or getattr(
                self._paddle_runtime, "worker_python", None
            )
            fallback_reason = (
                reason
                or getattr(client, "gpu_fallback_reason", None)
                or getattr(self._paddle_runtime, "gpu_failure", None)
            )
            updates = {
                "status": "cpu",
                "ocr_device": "cpu",
                "worker_python": str(live_python) if live_python is not None else None,
                "gpu_failure": fallback_reason,
                "reason": fallback_reason or getattr(self._paddle_runtime, "reason", ""),
            }
            if (
                cpu_selection is not None
                and live_python is not None
                and str(live_python) == str(getattr(cpu_selection, "worker_python", ""))
            ):
                updates["distribution"] = cpu_selection.distribution
                updates["cuda_flavor"] = None
                updates["venv_dir"] = cpu_selection.venv_dir
            self._paddle_runtime = replace(self._paddle_runtime, **updates)

    def _handle_gpu_fallback(self, reason, *, client=None, cpu_selection=None):
        from keyframe.gpu_probe import probe_nvidia
        from keyframe.paddle_runtime import record_gpu_worker_failure

        driver_version = None
        gpu_uuid = None
        try:
            probe = probe_nvidia()
            if probe.selected_device is not None:
                driver_version = probe.selected_device.driver_version
                gpu_uuid = probe.selected_device.uuid
        except Exception:
            pass

        recorded = False
        try:
            record_gpu_worker_failure(
                reason,
                driver_version=driver_version,
                gpu_uuid=gpu_uuid,
            )
            recorded = True
        except Exception as state_error:
            print(
                "Warning: CPU OCR fallback succeeded, but the GPU failure state "
                f"could not be recorded: {type(state_error).__name__}: {state_error}",
                file=sys.stderr,
            )

        self._ocr_device = "cpu"
        self._ocr_verified_device = "cpu"
        self._sync_ocr_state_from_client(
            client,
            cpu_selection=cpu_selection,
            reason=reason,
        )
        retry_note = (
            " and suppressing automatic GPU retry until "
            "`keyframe setup-paddle --force`"
            if recorded
            else ""
        )
        print(
            f"Warning: {reason}; continuing this run on CPU{retry_note}.",
            file=sys.stderr,
        )

    def _create_ocr_client(self, selection, *, device, propagate_cuda_oom=False):
        cpu_fallback_selection = []

        def _ensure_cpu_worker():
            from keyframe.paddle_runtime import PaddleSetupError, PaddleVenvManager

            try:
                cpu_sel = PaddleVenvManager().ensure_cpu()
            except PaddleSetupError as exc:
                raise PaddleOCRRuntimeError(
                    f"CPU PaddleOCR worker setup failed: {exc}"
                ) from exc
            if not getattr(cpu_sel, "usable", False) or not getattr(
                cpu_sel, "worker_python", None
            ):
                detail = getattr(cpu_sel, "reason", None) or "unusable CPU worker"
                raise PaddleOCRRuntimeError(
                    f"CPU PaddleOCR worker is unavailable: {detail}"
                )
            cpu_fallback_selection.append(cpu_sel)
            return cpu_sel.worker_python

        client_ref = []

        def _on_gpu_fallback(_phase, reason):
            client = client_ref[0] if client_ref else None
            self._handle_gpu_fallback(
                reason,
                client=client,
                cpu_selection=(
                    cpu_fallback_selection[-1] if cpu_fallback_selection else None
                ),
            )

        client = PaddleOCRClient(
            worker_python=selection.worker_python,
            device=device,
            propagate_cuda_oom=propagate_cuda_oom,
            timeout=self._resolve_ocr_timeout(),
            ensure_cpu_worker=_ensure_cpu_worker,
            on_gpu_fallback=_on_gpu_fallback,
        )
        client_ref.append(client)
        return client

    def get_ocr_engine(self, *, propagate_cuda_oom=False):
        if not self._need_ocr:
            return None
        if self._keep_warm and self.ocr_device.startswith("gpu:"):
            from keyframe.stage_scheduler import MIB, PHASE_VRAM_MIB

            ocr_accel = normalize_device_accelerator(self.ocr_device)
            if not self._can_retain_on_gpu(
                PHASE_VRAM_MIB["frames.rescue_ocr"] * MIB * 2,
                accelerator=ocr_accel,
            ):
                self._offload_torch_model("clip")
                self._offload_torch_model("florence")
        if self._ocr is None:
            selection = self._resolve_paddle_runtime()
            effective_device = self._effective_ocr_device(selection)
            self._ocr_device = effective_device
            print(f"  Loading PaddleOCR on {self._ocr_device}...")
            self._ocr = self._create_ocr_client(
                selection,
                device=self._ocr_device,
                propagate_cuda_oom=propagate_cuda_oom,
            )
        elif hasattr(self._ocr, "propagate_cuda_oom"):
            self._ocr.propagate_cuda_oom = bool(propagate_cuda_oom)
        return self._ocr

    @property
    def needs_ocr_verification(self):
        return bool(
            self._need_ocr
            and (not self._ocr_verified or self._ocr_verified_device != self.ocr_device)
        )

    def verify_ocr_ready(self, *, propagate_cuda_oom=False):
        if not self.needs_ocr_verification:
            if self._ocr is not None and not getattr(self._ocr, "is_alive", True):
                self._ocr = None
            return False
        reprovisioned = False
        while True:
            engine = self.get_ocr_engine(propagate_cuda_oom=propagate_cuda_oom)
            print(f"  Verifying PaddleOCR readiness on {self.ocr_device}...")
            try:
                engine.verify()
                self._sync_ocr_state_from_client(engine)
                self._ocr_verified = True
                self._ocr_verified_device = self.ocr_device
                break
            except (FileNotFoundError, OSError) as exc:
                self.release_ocr_engine(force=True)
                if reprovisioned:
                    raise PaddleOCRRuntimeError(
                        "PaddleOCR worker executable could not be spawned after "
                        f"reprovision: {exc}"
                    ) from exc
                reprovisioned = True
                self._resolve_paddle_runtime(
                    force=True,
                    cpu_only=(self._ocr_device == "cpu"),
                )
            except BaseException:
                self.release_ocr_engine(force=True)
                raise
        if self.ocr_device.startswith("gpu:"):
            self.release_ocr_engine()
        return True

    @property
    def ocr_device(self):
        if self._ocr is not None:
            return str(getattr(self._ocr, "device", self._ocr_device))
        return self._ocr_device

    @property
    def paddle_runtime(self):
        return self._paddle_runtime

    def release_clip(self, *, force=False):
        self._release_torch_model("clip", force=force)

    def release_florence(self, *, force=False):
        self._release_torch_model("florence", force=force)

    def release_ocr_engine(self, *, force=False):
        if self._ocr is None:
            return
        self._sync_ocr_state_from_client(self._ocr)
        if self._keep_warm and not force:
            if not self._ocr_device.startswith("gpu:"):
                return
            ocr_accel = normalize_device_accelerator(self._ocr_device)
            if self._can_retain_on_gpu(
                _WARM_IDLE_VRAM_RESERVE_BYTES,
                accelerator=ocr_accel,
            ):
                return
        client = self._ocr
        self._ocr = None
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    def prepare_for_external_gpu_work(self):
        if not self._keep_warm:
            return
        moved_torch = False
        for slot in ("clip", "florence"):
            bundle = getattr(self, f"_{slot}")
            resident = getattr(self, f"_{slot}_resident_device")
            if bundle is not None and resident not in (None, "cpu"):
                self._move_torch_bundle(slot, "cpu")
                moved_torch = True
        released_ocr = False
        if self._ocr is not None and self.ocr_device.startswith("gpu:"):
            self.release_ocr_engine(force=True)
            released_ocr = True
        if moved_torch:
            gc.collect()
        if (moved_torch or released_ocr) and str(self._device).startswith("cuda"):
            _empty_device_cache(self._device)

    def shutdown(self):
        self.release_clip(force=True)
        self.release_florence(force=True)
        self.release_ocr_engine(force=True)
        self._ocr_verified = False
        self._ocr_verified_device = None


# ── CLIP model (shared across passes) ──────────────────────────────────────

class CLIPEncoder:
    """Wraps CLIP model for both image and text embedding in a single space."""

    def __init__(self, device="mps", model_name="ViT-B-32", pretrained="laion2b_s34b_b79k",
                 preloaded=None):
        self.device = device
        if preloaded:
            print(f"  Using preloaded CLIP ({model_name})...")
            self.model, self.preprocess, self.tokenizer = preloaded
        else:
            print(f"  Loading CLIP ({model_name})...")
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained, device=device
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
            self.model.eval()

    def embed_images(self, frames, batch_size=32):
        all_emb = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            images = torch.stack([self.preprocess(img) for img in batch]).to(self.device)
            with torch.no_grad(), torch.amp.autocast(device_type=str(self.device)):
                features = self.model.encode_image(images)
            features = features / features.norm(dim=-1, keepdim=True)
            all_emb.append(features.float().cpu().numpy())
        return np.vstack(all_emb).astype(np.float32)

    def embed_texts(self, texts):
        tokens = self.tokenizer(texts).to(self.device)
        with torch.no_grad(), torch.amp.autocast(device_type=str(self.device)):
            features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float().cpu().numpy().astype(np.float32)

    def cleanup(self):
        del self.model, self.tokenizer
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()


# ── Pass 1: CLIP image embedding + over-segmentation ───────────────────────

def _laplacian_sharpness(pil_img):
    """Score frame sharpness via Laplacian variance (higher = sharper)."""
    return laplacian_sharpness(pil_img)


def clip_oversegment(
    embeddings,
    timestamps,
    frame_indices,
    n_clusters,
    frames=None,
    transcript_density=None,
    dhashes=None,
    max_reps_per_cluster=1,
    alt_dhash_threshold=12,
    alt_clip_distance_threshold=0.08,
    alt_sharpness_ratio_floor=0.5,
    return_labels=False,
    labels=None,
    sharpness_values=None,
):
    print(f"  Over-segmenting into {n_clusters} clusters...")
    if labels is None:
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters, metric="cosine", linkage="average",
        )
        labels = clustering.fit_predict(embeddings)
    labels = np.asarray(labels, dtype=np.int64)
    if len(labels) != len(embeddings):
        raise ValueError("cluster labels must match the embedding count")

    candidates = []
    for cid in range(n_clusters):
        mask = labels == cid
        idxs = np.where(mask)[0]

        scored = []
        for idx in idxs:
            if sharpness_values is not None:
                sharpness = float(sharpness_values[idx])
            elif frames is not None:
                sharpness = _laplacian_sharpness(frames[idx])
            else:
                raise ValueError("frames or sharpness_values are required for representative scoring")
            if dhashes is not None and idx < len(dhashes):
                left = dhashes[idx - 1] if idx > 0 else dhashes[idx]
                right = dhashes[idx + 1] if idx + 1 < len(dhashes) else dhashes[idx]
                dwell_bonus = 1.0 if max(hamming(dhashes[idx], left), hamming(dhashes[idx], right)) <= 6 else 0.0
            else:
                dwell_bonus = 0.0
            cand = CandidateRecord(
                sample_idx=int(idx),
                frame_idx=frame_indices[idx],
                timestamp=float(timestamps[idx]),
            ).with_visual(sharpness=float(sharpness)).with_selection(end_of_dwell_bonus=float(dwell_bonus))
            density = 0.0 if transcript_density is None else transcript_density.get(idx, 0.0)
            scored.append((score_candidate_for_rep(cand, None, density, dwell_bonus), idx, sharpness))
        best_score, best, best_sharpness = max(scored)

        selected = [{
            "sample_idx": int(best),
            "frame_idx": frame_indices[best],
            "timestamp": timestamps[best],
            "clip_cluster": cid,
            "clip_cluster_size": int(mask.sum()),
            "sharpness": float(best_sharpness),
            "candidate_score": float(best_score),
        }]

        if max_reps_per_cluster >= 2 and len(scored) > 1:
            alt_choices = []
            best_embedding = embeddings[best]
            best_hash = dhashes[best] if dhashes is not None and best < len(dhashes) else None
            for score, idx, sharpness in scored:
                if idx == best:
                    continue
                sharpness_ratio = float(sharpness) / max(float(best_sharpness), 1e-9)
                if sharpness_ratio < alt_sharpness_ratio_floor:
                    continue
                clip_distance = float(1.0 - np.dot(best_embedding, embeddings[idx]))
                dhash_distance = None
                if best_hash is not None and dhashes is not None and idx < len(dhashes):
                    dhash_distance = hamming(best_hash, dhashes[idx])
                diverse_by_hash = dhash_distance is not None and dhash_distance >= alt_dhash_threshold
                diverse_by_clip = clip_distance > alt_clip_distance_threshold
                if not (diverse_by_hash or diverse_by_clip):
                    continue
                if diverse_by_hash:
                    reason = "dhash"
                    diversity_distance = float(dhash_distance)
                else:
                    reason = "clip"
                    diversity_distance = clip_distance
                alt_choices.append((score, idx, sharpness, reason, diversity_distance, sharpness_ratio))

            if alt_choices:
                alt_score, alt, alt_sharpness, reason, distance, ratio = max(alt_choices)
                selected[0]["cluster_role"] = "primary"
                selected.append({
                    "sample_idx": int(alt),
                    "frame_idx": frame_indices[alt],
                    "timestamp": timestamps[alt],
                    "clip_cluster": cid,
                    "clip_cluster_size": int(mask.sum()),
                    "sharpness": float(alt_sharpness),
                    "candidate_score": float(alt_score),
                    "cluster_role": "alt",
                    "cluster_alt_reason": reason,
                    "cluster_diversity_distance": float(distance),
                    "cluster_sharpness_ratio": float(ratio),
                })
            else:
                selected[0]["cluster_role"] = "single"
        else:
            selected[0]["cluster_role"] = "single"

        candidates.extend(selected)

    candidates.sort(key=lambda c: c["timestamp"])
    print(f"  → {len(candidates)} candidates")
    for c in candidates:
        print(f"    {c['timestamp']:5.1f}s  (cluster {c['clip_cluster']}, "
              f"{c['clip_cluster_size']} frames)")
    if return_labels:
        return candidates, labels
    return candidates


# ── Pass 2: Florence-2 captioning ──────────────────────────────────────────

def caption_candidates(candidates, frames, device="mps", preloaded=None, batch_size=4):
    candidates = candidate_records(candidates)
    print(f"\n── Pass 2: Florence-2 captioning ({len(candidates)} frames) ──")

    if preloaded:
        print("  Using preloaded Florence-2...")
        model, processor = preloaded
    else:
        model_name = "florence-community/Florence-2-base"
        processor = AutoProcessor.from_pretrained(model_name)
        model = Florence2ForConditionalGeneration.from_pretrained(
            model_name, dtype=_florence_dtype(device),
        ).to(device)
        model.eval()

    prompt = "<MORE_DETAILED_CAPTION>"

    captions = []
    updated_candidates = []
    owns_images = bool(getattr(frames, "is_disk_backed", False))
    batch_size = max(1, int(batch_size))
    for start in range(0, len(candidates), batch_size):
        batch_candidates = candidates[start:start + batch_size]
        candidate_images = [frames[c.sample_idx] for c in batch_candidates]
        try:
            batch_inputs = processor(
                text=[prompt] * len(batch_candidates),
                images=candidate_images,
                return_tensors="pt",
                padding=True,
            ).to(device)

            # Cast pixel inputs to the model's compute dtype (fp16 on CUDA/MPS).
            model_dtype = next(model.parameters()).dtype
            if "pixel_values" in batch_inputs and batch_inputs["pixel_values"].dtype != model_dtype:
                batch_inputs["pixel_values"] = batch_inputs["pixel_values"].to(model_dtype)

            with torch.no_grad():
                generated_ids = model.generate(
                    **batch_inputs,
                    max_new_tokens=80,
                    do_sample=False,
                )
            generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=False)
            for offset, (cand, text, img) in enumerate(zip(batch_candidates, generated_texts, candidate_images)):
                parsed = processor.post_process_generation(
                    text, task=prompt, image_size=(img.width, img.height)
                )
                caption = parsed.get(prompt, text)
                captions.append(caption)
                updated_candidates.append(cand.with_evidence(caption=caption))
                print(f"  [{start + offset + 1}/{len(candidates)}] {cand.timestamp:5.1f}s -> \"{caption[:120]}\"")
        finally:
            if owns_images:
                for image in candidate_images:
                    image.close()

    del model, processor
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()
    return captions, tuple(updated_candidates)


# ── Pass 2b: PaddleOCR text extraction ───────────────────────────────────



def _ocr_apple_vision(img):
    """Use macOS Vision framework for hardware-accelerated OCR."""
    import Vision
    from Foundation import NSURL
    from Quartz import CIImage
    import tempfile

    # Vision needs a file path or CIImage — write temp PNG
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img.save(f, format="PNG")
        tmp_path = f.name

    try:
        img_url = NSURL.fileURLWithPath_(tmp_path)
        ci_image = CIImage.imageWithContentsOfURL_(img_url)

        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)

        handler = Vision.VNImageRequestHandler.alloc().initWithCIImage_options_(
            ci_image, None
        )
        success, error = handler.performRequests_error_([request], None)
        if not success:
            return []

        lines = []
        for obs in request.results():
            text = obs.topCandidates_(1)[0].string()
            conf = obs.confidence()
            if conf > 0.5:
                lines.append(text)
        return lines
    finally:
        os.unlink(tmp_path)


def _ocr_paddle(img, ocr_engine):
    """Use the isolated PaddleOCR worker on non-macOS."""
    if hasattr(img, "convert"):
        img_array = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    else:
        img_array = np.asarray(img)
    result = ocr_engine.predict(img_array)

    lines = []
    for item in result or ():
        if not isinstance(item, dict):
            continue
        if "text" in item and "score" in item:
            if float(item["score"]) > 0.7:
                lines.append(str(item["text"]))
        else:
            rec_texts = item.get("rec_texts", [])
            rec_scores = item.get("rec_scores", [])
            for text, score in zip(rec_texts, rec_scores):
                if score > 0.7:
                    lines.append(text)
    return lines


def _is_macos():
    import platform
    return platform.system() == "Darwin"


def ocr_candidates(
    candidates,
    frames,
    preloaded_engine=None,
    *,
    ocr_device=None,
    paddle_runtime=None,
):
    """Run OCR on each candidate frame. Uses Apple Vision on macOS, PaddleOCR elsewhere."""
    candidates = candidate_records(candidates)
    use_apple = _is_macos()
    backend = "Apple Vision" if use_apple else "PaddleOCR"
    print(f"\n── Pass 2b: OCR text extraction ({len(candidates)} frames, {backend}) ──")

    need_ocr = any(cand.evidence.ocr_text is None for cand in candidates)
    paddle_engine = None
    ad_hoc_preloader = None
    if not use_apple and need_ocr:
        if preloaded_engine is not None:
            paddle_engine = preloaded_engine
        else:
            ad_hoc_preloader = ModelPreloader(
                device="cpu",
                need_florence=False,
                need_ocr=True,
                ocr_device=ocr_device,
                paddle_runtime=paddle_runtime,
            )
            paddle_engine = ad_hoc_preloader.get_ocr_engine()

    ocr_texts = []
    updated_candidates = []
    owns_images = bool(getattr(frames, "is_disk_backed", False))
    reprovisioned = False
    try:
        for i, cand in enumerate(candidates):
            if cand.evidence.ocr_text is not None:
                raw_text = str(cand.evidence.ocr_text)
                ocr_texts.append(raw_text)
                updated_candidates.append(cand)
                preview = raw_text[:120] if raw_text else "(no text)"
                print(f"  [{i+1}/{len(candidates)}] {cand.timestamp:5.1f}s -> "
                      f"cached, {len(raw_text)} chars: \"{preview}\"")
                continue

            img = frames[cand.sample_idx]
            try:
                if use_apple:
                    lines = _ocr_apple_vision(img)
                else:
                    try:
                        lines = _ocr_paddle(img, paddle_engine)
                    except (FileNotFoundError, OSError) as exc:
                        if ad_hoc_preloader is None or reprovisioned:
                            raise
                        reprovisioned = True
                        ad_hoc_preloader.release_ocr_engine(force=True)
                        ad_hoc_preloader._resolve_paddle_runtime(
                            force=True,
                            cpu_only=(ad_hoc_preloader.ocr_device == "cpu"),
                        )
                        paddle_engine = ad_hoc_preloader.get_ocr_engine()
                        try:
                            lines = _ocr_paddle(img, paddle_engine)
                        except (FileNotFoundError, OSError) as retry_exc:
                            raise PaddleOCRRuntimeError(
                                "PaddleOCR worker executable could not be spawned after "
                                f"reprovision: {retry_exc}"
                            ) from retry_exc
            finally:
                if owns_images:
                    img.close()

            raw_text = " ".join(lines)
            ocr_texts.append(raw_text)
            updated_candidates.append(cand.with_evidence(ocr_text=raw_text))
            preview = raw_text[:120] if raw_text else "(no text)"
            print(f"  [{i+1}/{len(candidates)}] {cand.timestamp:5.1f}s -> "
                  f"{len(lines)} lines, {len(raw_text)} chars: \"{preview}\"")
    finally:
        if ad_hoc_preloader is not None:
            ad_hoc_preloader.shutdown()

    return ocr_texts, tuple(updated_candidates)


def _normalize_token(word):
    """Lowercase and strip punctuation for DF comparison."""
    return re.sub(r'[^\w\s]', '', word.lower())


def _filter_ocr_tokens(all_ocr_texts, max_tokens=70, df_cutoff=0.5):
    """Drop words that appear in >df_cutoff fraction of frames (UI chrome), keep the rest."""
    n = len(all_ocr_texts)
    if n == 0:
        return all_ocr_texts

    # Build normalized token sets per frame for DF calculation
    tokenized = []
    for text in all_ocr_texts:
        normed = {_normalize_token(w) for w in text.split() if _normalize_token(w)}
        tokenized.append(normed)

    df = Counter()
    for tokens in tokenized:
        df.update(tokens)

    filtered = []
    for text in all_ocr_texts:
        words = text.split()
        kept = [w for w in words if df[_normalize_token(w)] / n <= df_cutoff]
        filtered.append(" ".join(kept[:max_tokens]))
    return filtered


def _build_hybrid_captions(filtered_ocr, florence_captions, candidates,
                           min_ocr_chars=30):
    """Tag each candidate with its caption source and log the hybrid decision.

    Returns (florence_captions, ocr_captions, has_ocr) — the merge step
    embeds Florence-2 and OCR separately to avoid CLIP's 77-token limit.
    """
    print(f"\n── Hybrid caption analysis ──")
    candidates = candidate_records(candidates)
    has_ocr = []
    updated_candidates = []
    for i, (ocr, flor) in enumerate(zip(filtered_ocr, florence_captions)):
        has = len(ocr) >= min_ocr_chars
        has_ocr.append(has)
        tag = "both" if has else "florence"
        cand = candidates[i]
        updated_candidates.append(cand.with_evidence(caption_source=tag))
        display = f"{flor[:60]} + OCR({len(ocr)}ch)" if has else flor[:100]
        print(f"  [{i+1}/{len(filtered_ocr)}] {candidates[i].timestamp:5.1f}s -> "
              f"[{tag}] \"{display}\"")
    n_both = sum(has_ocr)
    print(f"  → {n_both} with OCR signal, {len(has_ocr) - n_both} Florence-2 only")
    return florence_captions, filtered_ocr, has_ocr, tuple(updated_candidates)


def _build_ocr_token_sets(filtered_ocr_texts):
    """Build normalized token sets from filtered OCR texts for Jaccard comparison."""
    return build_ocr_token_sets(filtered_ocr_texts, _normalize_token)


def _normalize_rescue_token(word):
    token = re.sub(r"^[^\w.-]+|[^\w.-]+$", "", word.lower())
    token = re.sub(r"[^\w.-]", "", token)
    return token


def _build_rescue_token_sets(raw_ocr_texts, max_tokens=120):
    """Build discovery-oriented tokens that preserve source/content references."""
    rescue_sets = []
    for text in raw_ocr_texts:
        tokens = []
        for word in text.split():
            token = _normalize_rescue_token(word)
            if not token:
                continue
            if len(token) > 48:
                continue
            if token.startswith(("http", "www")) or "users" in token or "downloads" in token:
                continue
            tokens.append(token)
        rescue_sets.append(set(tokens[:max_tokens]))
    return rescue_sets


def attach_ocr_token_attribution(candidates, raw_ocr_texts, filtered_ocr_texts, cleaned_token_sets):
    candidates = candidate_records(candidates)
    raw_token_sets = _build_ocr_token_sets(raw_ocr_texts)
    filtered_token_sets = _build_ocr_token_sets(filtered_ocr_texts)
    rescue_token_sets = _build_rescue_token_sets(raw_ocr_texts)
    updated_candidates = []
    for cand, raw_text, raw_tokens, filtered_tokens, cleaned_tokens, rescue_tokens in zip(
        candidates, raw_ocr_texts, raw_token_sets, filtered_token_sets, cleaned_token_sets, rescue_token_sets
    ):
        raw_count = len(raw_tokens)
        filtered_count = len(filtered_tokens)
        cleaned_count = len(cleaned_tokens)
        updated = cand.with_evidence(
            ocr_tokens=tuple(sorted(cleaned_tokens)),
            dedupe_tokens=tuple(sorted(cleaned_tokens)),
            rescue_tokens=tuple(sorted(rescue_tokens)),
            ocr_line_signature=normalized_ocr_line_signatures(raw_text),
            field_signature=field_section_signatures(raw_text, rescue_tokens | cleaned_tokens),
            raw_token_count=raw_count,
            filtered_token_count=filtered_count,
            cleaned_token_count=cleaned_count,
            cleaning_attrition_ratio=0.0 if raw_count == 0 else round((raw_count - cleaned_count) / raw_count, 4),
        ).with_selection(
            retention_reason=cand.selection.retention_reason or "none",
        )
        reasons_seen = set(cand.lineage.retention_reasons_seen) | {updated.selection.retention_reason or "none"}
        roles = set(cand.lineage.lineage_roles)
        if cand.visual.cluster_role:
            roles.add(str(cand.visual.cluster_role))
        updated_candidates.append(
            updated.with_lineage(
                retention_reasons_seen=tuple(sorted(reasons_seen)),
                lineage_roles=tuple(sorted(roles)),
            )
        )
    return tuple(updated_candidates)


def attach_rescue_ocr_metadata(candidates, raw_ocr_texts):
    """Attach temporary split OCR tokens while preserving raw OCR as cache."""
    candidates = candidate_records(candidates)
    filtered_ocr = _filter_ocr_tokens(raw_ocr_texts)
    dedupe_token_sets = clean_ocr_token_sets(_build_ocr_token_sets(filtered_ocr))
    rescue_token_sets = _build_rescue_token_sets(raw_ocr_texts)
    updated_candidates = []
    for cand, raw_text, filtered_text, dedupe_tokens, rescue_tokens in zip(
        candidates, raw_ocr_texts, filtered_ocr, dedupe_token_sets, rescue_token_sets
    ):
        raw_tokens = _build_ocr_token_sets([raw_text])[0]
        filtered_tokens = _build_ocr_token_sets([filtered_text])[0]
        updated_candidates.append(
            cand.with_evidence(
                ocr_text=raw_text,
                ocr_cache_source=cand.evidence.ocr_cache_source or "rescue",
                ocr_tokens=tuple(sorted(dedupe_tokens)),
                dedupe_tokens=tuple(sorted(dedupe_tokens)),
                rescue_tokens=tuple(sorted(rescue_tokens)),
                ocr_line_signature=normalized_ocr_line_signatures(raw_text),
                field_signature=field_section_signatures(raw_text, rescue_tokens | dedupe_tokens),
                raw_token_count=len(raw_tokens),
                filtered_token_count=len(filtered_tokens),
                cleaned_token_count=len(dedupe_tokens),
            )
        )
    return tuple(updated_candidates)


def _comparison_primary_sample_idxs(candidates, shortlist):
    candidates = candidate_records(candidates)
    shortlist = candidate_records(shortlist)
    selected: set[int] = set()
    for rescue in shortlist:
        rescue_ts = float(rescue.timestamp)
        rescue_cluster = rescue.visual.clip_cluster
        rescue_scene = rescue.temporal.scene_id

        same_cluster = [
            cand for cand in candidates
            if rescue_cluster is not None and cand.visual.clip_cluster == rescue_cluster
        ]
        same_scene = [
            cand for cand in candidates
            if rescue_scene is not None and cand.temporal.scene_id == rescue_scene
        ]
        for pool in (same_cluster, same_scene):
            if not pool:
                continue
            primary = min(
                pool,
                key=lambda cand: abs(float(cand.timestamp) - rescue_ts),
            )
            selected.add(int(primary.sample_idx))
    return selected


# ── Output ──────────────────────────────────────────────────────────────────

def save_results(selected, frames, output_dir):
    """Save selected frames to disk.

    `frames` may be a list (indexed by sample_idx) or a mapping
    {sample_idx: PIL.Image} containing only the selected frames. The mapping
    form lets callers free the full frames list before saving.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    owns_images = bool(getattr(frames, "is_disk_backed", False))
    for s in selected:
        if isinstance(s, CandidateRecord):
            ts = s.timestamp
            fidx = s.frame_idx
            sample_idx = s.sample_idx
        else:
            ts = s["timestamp"]
            fidx = s["frame_idx"]
            sample_idx = s["sample_idx"]
        path = out / f"frame_{fidx:06d}_{ts:.2f}s.png"
        image = frames[sample_idx]
        try:
            image.save(str(path))
        finally:
            if owns_images:
                image.close()
        if isinstance(s, CandidateRecord):
            rows.append(candidate_to_caption_log_row(s, path=path))
        else:
            row = dict(s)
            row["path"] = str(path)
            rows.append(row)

    log = [{
        "file": Path(s["path"]).name,
        "timestamp": s["timestamp"],
        "caption": s.get("caption", ""),
        "caption_cluster": s.get("caption_cluster"),
        "merged_from": s.get("merged_from"),
        "merged_captions": s.get("merged_captions", []),
        "merged_timestamps": s.get("merged_timestamps", []),
        "merged_from_sample_idxs": s.get("merged_from_sample_idxs", [s["sample_idx"]]),
        "clip_cluster": s.get("clip_cluster"),
        "clip_cluster_size": s.get("clip_cluster_size"),
        "split_from_generic": s.get("split_from_generic", False),
        "ocr_text": s.get("ocr_text", ""),
        "ocr_cache_source": s.get("ocr_cache_source"),
        "ocr_tokens": s.get("ocr_tokens", []),
        "dhash": s.get("dhash_hex") or (f"{int(s['dhash']):016x}" if "dhash" in s else None),
        "caption_source": s.get("caption_source", "florence"),
        "cluster_role": s.get("cluster_role"),
        "retention_reason": s.get("retention_reason", "none"),
        "retention_reasons_seen": s.get("retention_reasons_seen", [s.get("retention_reason", "none")]),
        "retention_candidate_reason": s.get("retention_candidate_reason"),
        "retention_rejected_reason": s.get("retention_rejected_reason"),
        "rescue_origin": s.get("rescue_origin"),
        "rescue_reason": s.get("rescue_reason"),
        "rescue_origins_seen": s.get("rescue_origins_seen", [s.get("rescue_origin")] if s.get("rescue_origin") else []),
        "rescue_priorities_seen": s.get("rescue_priorities_seen", [s.get("rescue_priority")] if s.get("rescue_priority") is not None else []),
        "proxy_content_score": s.get("proxy_content_score"),
        "proposal_lane": s.get("proposal_lane"),
        "rescue_priority": s.get("rescue_priority"),
        "dwell_id": s.get("dwell_id"),
        "temporal_window_id": s.get("temporal_window_id"),
        "lineage_roles": s.get("lineage_roles", [s.get("cluster_role")] if s.get("cluster_role") else []),
        "ocr_line_signature": s.get("ocr_line_signature", []),
        "field_signature": s.get("field_signature", []),
        "raw_token_count": s.get("raw_token_count", 0),
        "filtered_token_count": s.get("filtered_token_count", 0),
        "cleaned_token_count": s.get("cleaned_token_count", len(s.get("ocr_tokens", []))),
        "cleaning_attrition_ratio": s.get("cleaning_attrition_ratio", 0.0),
        "low_information_filter_reason": s.get("low_information_filter_reason"),
        "dedupe_stage": s.get("dedupe_stage"),
        "merge_reason": s.get("merge_reason"),
    } for s in rows]

    log_path = out / "captions.json"
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)

    return log_path


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Two-pass key frame extraction: CLIP over-segment → Florence-2 caption merge."
    )
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--output-dir", "-o", default="frames",
                        help="Output directory (default: frames)")
    parser.add_argument("--sample-interval", "-i", type=float, default=0.5,
                        help="Sample one frame every N seconds (default: 0.5)")
    parser.add_argument("--pass1-clusters", "-c", type=int, default=15,
                        help="Number of CLIP clusters in pass 1 (1-64, default: 15)")
    parser.add_argument("--max-clustering-memory-mb", type=int, default=2048,
                        help="Maximum memory admitted for an isolated clustering worker (default: 2048)")
    parser.add_argument("--max-frame-cache-mb", type=int, default=8192,
                        help="Maximum lossless candidate cache size in MiB (default: 8192)")
    parser.add_argument("--frame-cache-dir", default=None,
                        help="Directory for temporary candidate frames (default: the OS temp directory)")
    parser.add_argument("--similarity-threshold", "-t", type=float, default=0.85,
                        help="Deprecated no-op; deterministic merge vetoes are used")
    parser.add_argument("--max-output-frames", type=int, default=None,
                        help="Optional final frame cap applied after scoring and dedupe")

    args = parser.parse_args()
    from keyframe.pipeline import KeyframeExtractionConfig, extract_keyframes

    result = extract_keyframes(
        args.video,
        args.output_dir,
        KeyframeExtractionConfig(
            sample_interval=args.sample_interval,
            pass1_clusters=args.pass1_clusters,
            similarity_threshold=args.similarity_threshold,
            max_output_frames=args.max_output_frames,
            max_clustering_memory_mb=args.max_clustering_memory_mb,
            max_frame_cache_mb=args.max_frame_cache_mb,
            frame_cache_dir=Path(args.frame_cache_dir) if args.frame_cache_dir else None,
        ),
    )

    print(f"\nFinal key frames:")
    for s in result.final:
        if isinstance(s, CandidateRecord):
            filename = f"frame_{s.frame_idx:06d}_{s.timestamp:.2f}s.png"
            caption = s.evidence.caption or ""
        else:
            filename = Path(s.get("path", "")).name
            caption = str(s.get("caption", ""))
        print(f"  {filename}  \"{caption[:100]}\"")


if __name__ == "__main__":
    main()
