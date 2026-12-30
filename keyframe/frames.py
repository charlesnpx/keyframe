"""Model, OCR and output helpers used by the shared keyframe pipeline."""

import gc
import numpy as np
import os
import torch
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import is_dataclass, replace
from PIL import Image
from pathlib import Path
from typing import Any
import sys

from keyframe.import_safety import defer_optional_pyav_import

with defer_optional_pyav_import():
    import open_clip

from keyframe.paddle_ocr_client import (
    DEFAULT_PREDICT_TIMEOUT,
    PaddleOCRClient,
    PaddleOCRRuntimeError,
)
from keyframe.stage_scheduler import normalize_device_accelerator
from keyframe.pipeline.contracts import Candidate


# ── Parallel model preloading ─────────────────────────────────────────────

def _load_clip(device, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
    """Load CLIP model (called in background thread)."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, device=device
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()
    return model, preprocess, tokenizer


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
        need_ocr=True,
        ocr_device=None,
        paddle_runtime=None,
        *,
        keep_warm=False,
        vram_probe=None,
    ):
        self._device = device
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
        self._ocr = None
        self._ocr_verified_device = None
        self._cpu_fallback_selection = None
        self._clip_resident_device = None

    @property
    def clip_device(self):
        return self._clip_resident_device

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

    def _move_clip(self, target_device):
        model, *rest = self._clip
        self._clip = (_move_torch_module(model, target_device), *rest)
        self._clip_resident_device = str(target_device)

    def _offload_clip(self):
        if self._clip is None or "cpu" in (str(self._device), self._clip_resident_device):
            return
        self._move_clip("cpu")
        gc.collect()
        _empty_device_cache(self._device)

    def get_clip(self):
        if self._keep_warm and self._ocr is not None and self.ocr_device.startswith("gpu:"):
            from keyframe.stage_scheduler import MIB, PHASE_VRAM_MIB

            frame_accel = normalize_device_accelerator(str(self._device or ""))
            ocr_accel = normalize_device_accelerator(self.ocr_device)
            if (
                frame_accel is not None
                and frame_accel == ocr_accel
                and not self._can_retain_on_gpu(
                    PHASE_VRAM_MIB["frames.clip_embed"] * MIB * 2,
                    accelerator=ocr_accel,
                )
            ):
                self.release_ocr_engine(force=True)
        if self._clip is None:
            print("  Loading CLIP...")
            self._clip = _load_clip(self._device)
            self._clip_resident_device = str(self._device)
        elif self._clip_resident_device != str(self._device):
            self._move_clip(self._device)
        return self._clip

    def _resolve_paddle_runtime(self, *, force=False, cpu_only=False, update_state=True):
        from keyframe.paddle_runtime import PaddleSetupError, PaddleVenvManager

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
        if update_state:
            self._paddle_runtime = selection
        return selection

    def _effective_ocr_device(self, selection):
        sel_device = getattr(selection, "ocr_device", None)
        sel_status = getattr(selection, "status", None)
        if not self._ocr_device_explicit:
            return str(sel_device or self._ocr_device or "cpu")
        if sel_status == "cpu":
            return "cpu"
        return str(self._ocr_device or sel_device or "cpu")

    def _sync_ocr_state_from_client(self, client, *, reason=None):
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
            cpu_selection = self._cpu_fallback_selection
            if (
                cpu_selection is not None
                and live_python is not None
                and str(live_python)
                == str(getattr(cpu_selection, "worker_python", ""))
            ):
                updates["distribution"] = cpu_selection.distribution
                updates["cuda_flavor"] = None
                updates["venv_dir"] = cpu_selection.venv_dir
                updates["version"] = cpu_selection.version
                updates["paddleocr_version"] = cpu_selection.paddleocr_version
                updates["worker_python"] = str(cpu_selection.worker_python)
            self._paddle_runtime = replace(self._paddle_runtime, **updates)

    def _handle_gpu_fallback(self, reason, *, client=None):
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
        self._sync_ocr_state_from_client(client, reason=reason)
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

    def _ensure_cpu_worker(self):
        cpu_sel = self._resolve_paddle_runtime(
            force=False,
            cpu_only=True,
            update_state=False,
        )
        self._cpu_fallback_selection = cpu_sel
        return cpu_sel.worker_python

    def _reprovision_worker(self, failed_device):
        repaired = self._resolve_paddle_runtime(
            force=True,
            cpu_only=(failed_device == "cpu"),
        )
        device = self._effective_ocr_device(repaired)
        self._ocr_device = device
        return repaired.worker_python, device

    def _create_ocr_client(self, selection, *, device, propagate_cuda_oom=False):
        from keyframe.paddle_runtime import resolve_paddle_timeout

        return PaddleOCRClient(
            worker_python=selection.worker_python,
            device=device,
            propagate_cuda_oom=propagate_cuda_oom,
            timeout=resolve_paddle_timeout(default=DEFAULT_PREDICT_TIMEOUT),
            ensure_cpu_worker=self._ensure_cpu_worker,
            on_gpu_fallback=lambda _phase, reason: self._handle_gpu_fallback(
                reason,
                client=self._ocr,
            ),
            reprovision_worker=self._reprovision_worker,
        )

    def get_ocr_engine(self, *, propagate_cuda_oom=False):
        if not self._need_ocr:
            return None
        if self._keep_warm and self.ocr_device.startswith("gpu:"):
            from keyframe.stage_scheduler import MIB, PHASE_VRAM_MIB

            ocr_accel = normalize_device_accelerator(self.ocr_device)
            if not self._can_retain_on_gpu(
                PHASE_VRAM_MIB["frames.ocr"] * MIB * 2,
                accelerator=ocr_accel,
            ):
                self._offload_clip()
        if self._ocr is None:
            if self._paddle_runtime is not None and getattr(
                self._paddle_runtime, "worker_python", None
            ):
                selection = self._paddle_runtime
            else:
                selection = self._resolve_paddle_runtime(
                    cpu_only=(self._ocr_device_explicit and self._ocr_device == "cpu")
                )
            self._ocr_device = self._effective_ocr_device(selection)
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
            and self._ocr_verified_device != self.ocr_device
        )

    def verify_ocr_ready(self, *, propagate_cuda_oom=False):
        if not self.needs_ocr_verification:
            if self._ocr is not None and not getattr(self._ocr, "is_alive", True):
                self._ocr = None
            return False
        engine = self.get_ocr_engine(propagate_cuda_oom=propagate_cuda_oom)
        print(f"  Verifying PaddleOCR readiness on {self.ocr_device}...")
        try:
            engine.verify()
            self._sync_ocr_state_from_client(engine)
            self._ocr_verified_device = self.ocr_device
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
        if (
            self._ocr is not None
            and getattr(self._ocr, "gpu_fallback_reason", None)
            and getattr(self._paddle_runtime, "status", None) == "gpu"
        ):
            self._sync_ocr_state_from_client(self._ocr)
        return self._paddle_runtime

    def release_clip(self, *, force=False):
        if self._clip is None:
            return
        if self._keep_warm and not force:
            if not self._can_retain_on_gpu(_WARM_IDLE_VRAM_RESERVE_BYTES):
                self._offload_clip()
            return
        self._clip = None
        self._clip_resident_device = None
        gc.collect()
        _empty_device_cache(self._device)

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
        moved_torch = self._clip is not None and self._clip_resident_device != "cpu"
        if moved_torch:
            self._move_clip("cpu")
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
        self.release_ocr_engine(force=True)
        self._ocr_verified_device = None
        self._cpu_fallback_selection = None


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


# ── OCR ───────────────────────────────────────────────────────────────────

APPLE_LINE_SCORE = 0.5
PADDLE_LINE_SCORE = 0.7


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
            area = obs.boundingBox()
            left, bottom = area.origin.x, area.origin.y
            right, top = left + area.size.width, bottom + area.size.height
            lines.append({"text": text, "score": float(conf), "box": [
                round(left * img.width), round((1 - top) * img.height),
                round(right * img.width), round((1 - bottom) * img.height),
            ]})
        return lines
    finally:
        os.unlink(tmp_path)


def _is_macos():
    import platform
    return platform.system() == "Darwin"


def read_text(image: Image.Image, engine: Any) -> list[dict[str, Any]]:
    """Return rows of text, score and box, from Apple Vision on macOS and PaddleOCR elsewhere."""
    return _ocr_apple_vision(image) if _is_macos() else engine.predict(image) or []


def ocr_candidates(
    candidates: Sequence[Candidate], frames: Mapping[int, Image.Image], engine: Any,
) -> tuple[tuple[Candidate, ...], dict[int, tuple[float, ...]]]:
    """Read each candidate once. Return the lines, and their scores by sample."""
    print(f"\n── OCR text extraction ({len(candidates)} frames) ──")
    minimum = APPLE_LINE_SCORE if _is_macos() else PADDLE_LINE_SCORE
    result = []
    scores = {}
    for number, candidate in enumerate(candidates, 1):
        with frames[candidate.sample_idx] as image:
            rows = [row for row in read_text(image, engine) if float(row["score"]) > minimum]
            size = image.size
        lines = tuple(str(row["text"]) for row in rows)
        scores[candidate.sample_idx] = tuple(float(row["score"]) for row in rows)
        boxes = tuple(tuple(map(int, row["box"])) if row.get("box") else None for row in rows)
        result.append(replace(candidate, ocr_lines=lines, line_boxes=boxes, size=size))
        print(f"  [{number}/{len(candidates)}] {candidate.timestamp:5.1f}s -> {len(lines)} lines")
    return tuple(result), scores


# ── Output ──────────────────────────────────────────────────────────────────

def save_results(
    selected: Sequence[Candidate], frames: Mapping[int, Image.Image], output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    from keyframe.timeline import frame_name

    def save(item: tuple[int, Candidate]) -> None:
        index, candidate = item
        with frames[candidate.sample_idx] as image:
            image.save(out / frame_name(index, candidate.timestamp), format="WEBP", lossless=True, method=0)

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(save, enumerate(selected, 1)))
