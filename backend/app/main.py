from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import shutil
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import yaml
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
WEBUI_DIR = BACKEND_DIR.parent
DEFAULT_TOPOBRAIN_ROOT = WEBUI_DIR / "topobrain_core"
TOPOBRAIN_ROOT = Path(os.environ.get("TOPOBRAIN_ROOT", DEFAULT_TOPOBRAIN_ROOT)).resolve()
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", TOPOBRAIN_ROOT / "configs" / "train_diffusion.yaml")).resolve()
JOBS_DIR = Path(os.environ.get("JOBS_DIR", BACKEND_DIR / "jobs")).resolve()


def default_checkpoint_path() -> Path:
    return TOPOBRAIN_ROOT / "checkpoint" / "checkpoint_105000.pt"


CHECKPOINT_PATH = Path(os.environ.get("CHECKPOINT_PATH", default_checkpoint_path())).resolve()

def load_module_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


model_module = load_module_from_path("topobrain_model", TOPOBRAIN_ROOT / "src" / "model.py")
diffusion_module = load_module_from_path("topobrain_diffusion", TOPOBRAIN_ROOT / "src" / "diffusion.py")
AnatomyGuidedUNet = model_module.AnatomyGuidedUNet
GaussianDiffusion = diffusion_module.GaussianDiffusion


@dataclass
class JobState:
    job_id: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "Queued"
    error: str | None = None
    mode: str = "preview"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    total_patches: int | None = None
    completed_patches: int = 0
    eta_seconds: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "mode": self.mode,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "total_patches": self.total_patches,
            "completed_patches": self.completed_patches,
            "eta_seconds": self.eta_seconds,
        }


class ModelRegistry:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: AnatomyGuidedUNet | None = None
        self.diffusion: GaussianDiffusion | None = None
        self.config: dict[str, Any] | None = None
        self.checkpoint_path = CHECKPOINT_PATH
        self.load_error: str | None = None

    def load(self) -> None:
        self.load_error = None
        if not self.checkpoint_path.exists():
            raise RuntimeError(f"Checkpoint not found: {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        if isinstance(checkpoint, dict) and "config" in checkpoint:
            config = checkpoint["config"]
        else:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)

        model_cfg = config["model"]
        diffusion_cfg = config["diffusion"]
        dataset_cfg = config.get("dataset", {})
        use_t2 = dataset_cfg.get("use_t2", False)

        self.model = AnatomyGuidedUNet(
            in_channels=model_cfg.get("in_channels", 2 if use_t2 else 1),
            cond_channels=model_cfg.get("cond_channels", 1),
            out_channels=model_cfg.get("out_channels", 1),
            num_classes=model_cfg.get("num_classes", 4),
            features=tuple(model_cfg.get("features", (32, 64, 128, 256))),
            use_attention=model_cfg.get("use_attention", False),
        ).to(self.device)

        self.diffusion = GaussianDiffusion(
            model=self.model,
            timesteps=diffusion_cfg.get("timesteps", 1000),
            beta_schedule=diffusion_cfg.get("beta_schedule", "cosine"),
            loss_type=diffusion_cfg.get("loss_type", "l1"),
        ).to(self.device)

        if isinstance(checkpoint, dict) and "ema" in checkpoint:
            state_dict = checkpoint["ema"]
        elif isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.diffusion.eval()
        self.config = config

    def require_diffusion(self) -> GaussianDiffusion:
        if self.diffusion is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        return self.diffusion


registry = ModelRegistry()
jobs: dict[str, JobState] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        registry.load()
    except Exception as exc:
        registry.load_error = str(exc)
        print(f"Warning: model failed to load: {exc}", file=sys.stderr)
    yield


app = FastAPI(title="Topo-Brain Inference API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
JOBS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(JOBS_DIR)), name="outputs")


@app.get("/health")
def health() -> dict[str, Any]:
    if registry.load_error is not None:
        status = "error"
    elif registry.diffusion is not None:
        status = "ok"
    else:
        status = "uninitialized"
    return {
        "status": status,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "error": registry.load_error,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return {
        "checkpoint_path": str(registry.checkpoint_path),
        "topobrain_root": str(TOPOBRAIN_ROOT),
        "config_path": str(CONFIG_PATH),
        "device": str(registry.device),
        "config": registry.config,
    }


@app.post("/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    input_3t: UploadFile = File(...),
    target_7t: UploadFile | None = File(None),
    mask: UploadFile | None = File(None),
    mode: str = Form(...),
    overlap: int = Form(32),
    seed: int | None = Form(None),
) -> dict[str, str]:
    if mode not in {"preview", "full"}:
        raise HTTPException(status_code=400, detail="mode must be 'preview' or 'full'")
    if mode == "full" and overlap < 0:
        raise HTTPException(status_code=400, detail="overlap must be non-negative")
    registry.require_diffusion()

    job_id = uuid.uuid4().hex
    job_dir = JOBS_DIR / job_id
    uploads_dir = job_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=False)

    paths = {
        "input_3t": await save_upload(input_3t, uploads_dir),
        "target_7t": await save_upload(target_7t, uploads_dir) if target_7t else None,
        "mask": await save_upload(mask, uploads_dir) if mask else None,
    }

    jobs[job_id] = JobState(job_id=job_id, mode=mode)
    background_tasks.add_task(run_job, job_id, paths, mode, overlap, seed)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    state = jobs.get(job_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return state.as_dict()


@app.get("/jobs/{job_id}/artifacts")
def list_artifacts(job_id: str) -> dict[str, Any]:
    job_dir = JOBS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")
    artifacts = []
    for path in sorted(job_dir.iterdir()):
        if path.is_file() and path.name not in {"artifacts.zip"}:
            artifacts.append(
                {
                    "name": path.name,
                    "kind": artifact_kind(path),
                    "url": f"/outputs/{job_id}/{path.name}" if path.suffix.lower() == ".png" else f"/jobs/{job_id}/download/{path.name}",
                    "download_url": f"/jobs/{job_id}/download/{path.name}",
                    "size": path.stat().st_size,
                }
            )
    return {"job_id": job_id, "artifacts": artifacts}


@app.get("/jobs/{job_id}/download/{name}")
def download_artifact(job_id: str, name: str) -> FileResponse:
    job_dir = (JOBS_DIR / job_id).resolve()
    if name == "artifacts.zip":
        zip_path = job_dir / "artifacts.zip"
        make_zip(job_dir, zip_path)
        return FileResponse(zip_path, filename=name)

    path = (job_dir / name).resolve()
    if not str(path).startswith(str(job_dir)) or not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path, filename=path.name)


async def save_upload(upload: UploadFile, out_dir: Path) -> Path:
    if not (upload.filename or "").endswith((".nii", ".nii.gz")):
        raise HTTPException(status_code=400, detail=f"{upload.filename} must be .nii or .nii.gz")
    safe_name = Path(upload.filename or "upload.nii.gz").name
    out_path = out_dir / safe_name
    with open(out_path, "wb") as f:
        while chunk := await upload.read(1024 * 1024):
            f.write(chunk)
    return out_path


def run_job(job_id: str, paths: dict[str, Path | None], mode: str, overlap: int, seed: int | None) -> None:
    state = jobs[job_id]
    job_dir = JOBS_DIR / job_id
    try:
        state.status = "running"
        state.message = "Loading NIfTI volumes"
        state.updated_at = time.time()
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        input_vol, input_nii = load_normalized_nii(paths["input_3t"], label="input_3t")
        target_vol = None
        if paths.get("target_7t"):
            target_vol, _ = load_normalized_nii(paths["target_7t"], label="target_7t")
            require_same_shape(input_vol, target_vol, "target_7t")

        mask_arr = None
        if paths.get("mask"):
            mask_arr = load_mask(paths["mask"], input_vol.shape)

        if mode == "preview":
            run_preview(state, job_dir, input_vol, target_vol, input_nii.affine)
        else:
            run_full(state, job_dir, input_vol, target_vol, mask_arr, input_nii.affine, overlap)

        state.status = "completed"
        state.progress = 1.0
        state.message = "Completed"
        state.eta_seconds = 0
    except Exception as exc:
        state.status = "failed"
        state.error = str(exc)
        state.message = "Failed"
    finally:
        state.updated_at = time.time()


def load_normalized_nii(path: Path | None, label: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    if path is None:
        raise ValueError(f"{label} is required")
    nii = nib.load(str(path))
    data = nii.get_fdata().astype(np.float32)
    data_min = float(np.nanmin(data))
    data_max = float(np.nanmax(data))
    if not np.isfinite(data).all():
        raise ValueError(f"{label} contains NaN or infinite values")
    if data_min < -1.0001 or data_max > 1.0001:
        raise ValueError(
            f"{label} is not normalized to [-1, 1] (min={data_min:.4f}, max={data_max:.4f}). "
            "Run the Topo-Brain preprocessing pipeline with diffusion normalization, then upload the preprocessed NIfTI."
        )
    return np.clip(data, -1.0, 1.0), nii


def require_same_shape(reference: np.ndarray, other: np.ndarray, label: str) -> None:
    if other.shape != reference.shape:
        raise ValueError(f"{label} shape {other.shape} does not match input_3t shape {reference.shape}")


def run_preview(state: JobState, job_dir: Path, input_vol: np.ndarray, target_vol: np.ndarray | None, affine: np.ndarray) -> None:
    patch_size = resolved_patch_size()
    state.message = "Running 64^3 preview patch"
    state.progress = 0.15
    state.updated_at = time.time()

    crop_in = center_crop_or_pad(input_vol, patch_size)
    crop_target = center_crop_or_pad(target_vol, patch_size) if target_vol is not None else None
    inp = torch.from_numpy(crop_in).float().unsqueeze(0).unsqueeze(0).to(registry.device)
    with torch.no_grad():
        generated, _ = registry.require_diffusion().p_sample_loop(conditioning=inp, shape=inp.shape, return_all=True)
    generated_np = generated.detach().cpu().numpy().squeeze().astype(np.float32)

    nib.save(nib.Nifti1Image(generated_np, affine), job_dir / "generated_patch.nii.gz")
    save_comparison_plot(crop_in, generated_np, crop_target, job_dir / "generated_patch.png")
    state.progress = 0.95


def run_full(
    state: JobState,
    job_dir: Path,
    input_vol: np.ndarray,
    target_vol: np.ndarray | None,
    user_mask: np.ndarray | None,
    affine: np.ndarray,
    overlap: int,
) -> None:
    patch_size = resolved_patch_size()
    if overlap >= patch_size:
        raise ValueError(f"overlap must be smaller than patch size ({patch_size})")

    brain_mask = user_mask if user_mask is not None else make_brain_mask(input_vol)
    pred_vol, seg_vol = tiled_inference_with_progress(
        registry.require_diffusion(),
        input_vol,
        registry.device,
        state,
        patch_size=patch_size,
        overlap=overlap,
    )
    pred_masked = pred_vol.copy()
    pred_masked[~brain_mask] = input_vol[~brain_mask]

    nib.save(nib.Nifti1Image(pred_vol.astype(np.float32), affine), job_dir / "predicted_7T_raw.nii.gz")
    nib.save(nib.Nifti1Image(pred_masked.astype(np.float32), affine), job_dir / "predicted_7T.nii.gz")
    nib.save(nib.Nifti1Image(seg_vol.astype(np.uint8), affine), job_dir / "predicted_seg.nii.gz")

    if target_vol is not None:
        voxel_spacing = tuple(np.abs(np.diag(affine)[:3]))
        metrics = compute_metric_set("SegMask" if user_mask is not None else "Threshold", brain_mask, pred_vol, target_vol, input_vol, voxel_spacing)
        metrics_dict = {
            metrics["label"]: {
                "ssim": float(metrics["ssim_masked"]),
                "psnr": float(metrics["psnr_masked"]),
                "dice": float(metrics["dice"]),
                "hd95_mm": float(metrics["hd95_mm"]),
            },
            "ssim": float(metrics["ssim_masked"]),
            "psnr": float(metrics["psnr_masked"]),
            "dice": float(metrics["dice"]),
            "hd95_mm": float(metrics["hd95_mm"]),
        }
        with open(job_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2)

    state.message = "Saving multi-view PNGs"
    save_multi_view(input_vol, pred_masked, target_vol, job_dir, tag="eval")


def resolved_patch_size() -> int:
    config = registry.config or {}
    patch_size = config.get("dataset", {}).get("patch_size", [64, 64, 64])
    return int(patch_size[0])


def center_crop_or_pad(vol: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, size, size), dtype=np.float32)
    src_slices = []
    dst_slices = []
    for dim in vol.shape:
        start = max(0, dim // 2 - size // 2)
        end = min(dim, start + size)
        src_slices.append(slice(start, end))
        length = end - start
        dst_start = max(0, (size - length) // 2)
        dst_slices.append(slice(dst_start, dst_start + length))
    out[tuple(dst_slices)] = vol[tuple(src_slices)]
    return out


def _tukey_window_1d(n: int, alpha: float = 0.5) -> np.ndarray:
    if alpha <= 0:
        return np.ones(n)
    if alpha >= 1:
        return np.hanning(n)
    w = np.ones(n)
    taper = int(alpha * n / 2)
    w[:taper] = 0.5 * (1 - np.cos(np.pi * np.arange(taper) / taper))
    w[-taper:] = 0.5 * (1 - np.cos(np.pi * np.arange(taper, 0, -1) / taper))
    return w


def tiled_inference_with_progress(
    diffusion: GaussianDiffusion,
    input_vol: np.ndarray,
    device: torch.device,
    state: JobState,
    patch_size: int = 64,
    overlap: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    D, H, W = input_vol.shape
    stride = patch_size - overlap
    num_classes = int((registry.config or {}).get("model", {}).get("num_classes", 4))

    output_acc = np.zeros((D, H, W), dtype=np.float64)
    seg_acc = np.zeros((num_classes, D, H, W), dtype=np.float64)
    weight_acc = np.zeros((D, H, W), dtype=np.float64)

    alpha = overlap / patch_size
    w1d = _tukey_window_1d(patch_size, alpha=alpha)
    window = (w1d[None, None, :] * w1d[None, :, None] * w1d[:, None, None]).astype(np.float64)

    def get_starts(length: int, ps: int, st: int) -> list[int]:
        starts = list(range(0, length - ps + 1, st))
        if starts and starts[-1] + ps < length:
            starts.append(length - ps)
        if not starts:
            starts = [max(0, (length - ps) // 2)]
        return starts

    d_starts = get_starts(D, patch_size, stride)
    h_starts = get_starts(H, patch_size, stride)
    w_starts = get_starts(W, patch_size, stride)
    total = len(d_starts) * len(h_starts) * len(w_starts)
    state.total_patches = total
    state.completed_patches = 0
    start_time = time.time()

    for ds in d_starts:
        for hs in h_starts:
            for ws in w_starts:
                patch = input_vol[ds : ds + patch_size, hs : hs + patch_size, ws : ws + patch_size]
                actual_shape = patch.shape
                if actual_shape != (patch_size, patch_size, patch_size):
                    padded = np.zeros((patch_size, patch_size, patch_size), dtype=np.float32)
                    padded[: actual_shape[0], : actual_shape[1], : actual_shape[2]] = patch
                    patch = padded

                inp = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred, seg = diffusion.p_sample_loop(conditioning=inp, shape=inp.shape, return_all=True)

                pred_np = pred.detach().cpu().numpy().squeeze()
                pred_np = pred_np[: actual_shape[0], : actual_shape[1], : actual_shape[2]]
                win = window[: actual_shape[0], : actual_shape[1], : actual_shape[2]]
                output_acc[ds : ds + actual_shape[0], hs : hs + actual_shape[1], ws : ws + actual_shape[2]] += pred_np * win
                weight_acc[ds : ds + actual_shape[0], hs : hs + actual_shape[1], ws : ws + actual_shape[2]] += win

                if seg is not None:
                    seg_np = seg.detach().cpu().numpy().squeeze()
                    seg_np = seg_np[:, : actual_shape[0], : actual_shape[1], : actual_shape[2]]
                    for c in range(min(seg_np.shape[0], seg_acc.shape[0])):
                        seg_acc[c, ds : ds + actual_shape[0], hs : hs + actual_shape[1], ws : ws + actual_shape[2]] += seg_np[c] * win

                state.completed_patches += 1
                elapsed = max(time.time() - start_time, 1e-6)
                rate = state.completed_patches / elapsed
                remaining = max(total - state.completed_patches, 0)
                state.eta_seconds = remaining / rate if rate > 0 else None
                state.progress = 0.05 + 0.85 * (state.completed_patches / total)
                state.message = f"Processed {state.completed_patches}/{total} patches"
                state.updated_at = time.time()

    mask = weight_acc > 0
    output_vol = np.zeros_like(output_acc, dtype=np.float32)
    output_vol[mask] = (output_acc[mask] / weight_acc[mask]).astype(np.float32)
    for c in range(seg_acc.shape[0]):
        seg_acc[c][mask] /= weight_acc[mask]
    seg_vol = np.argmax(seg_acc, axis=0).astype(np.uint8)
    return output_vol, seg_vol


def load_mask(mask_path: Path | None, ref_shape: tuple[int, ...]) -> np.ndarray:
    if mask_path is None:
        return np.ones(ref_shape, dtype=bool)
    mask = nib.load(str(mask_path)).get_fdata().astype(np.float32)
    if mask.shape != ref_shape:
        raise ValueError(f"Mask shape {mask.shape} does not match volume shape {ref_shape}")
    mask_bool = mask > 0.5
    if not mask_bool.any():
        mask_bool = np.ones(ref_shape, dtype=bool)
    return mask_bool


def make_brain_mask(input_vol: np.ndarray, threshold: float = -0.95) -> np.ndarray:
    mask = input_vol > threshold
    return mask if mask.any() else np.ones_like(input_vol, dtype=bool)


def compute_metrics(pred_np: np.ndarray, target_np: np.ndarray) -> tuple[float, float]:
    pred_np = np.clip(pred_np, -1.0, 1.0)
    target_np = np.clip(target_np, -1.0, 1.0)
    pred_01 = (pred_np + 1.0) / 2.0
    tgt_01 = (target_np + 1.0) / 2.0
    return float(structural_similarity(tgt_01, pred_01, data_range=1.0)), float(peak_signal_noise_ratio(tgt_01, pred_01, data_range=1.0))


def compute_dice_coefficient(pred_np: np.ndarray, target_np: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred_binary = (pred_np > 0.0).astype(np.float32)
    target_binary = (target_np > 0.0).astype(np.float32)
    if mask is not None:
        pred_binary = pred_binary[mask]
        target_binary = target_binary[mask]
    intersection = np.sum(pred_binary * target_binary)
    denominator = np.sum(pred_binary) + np.sum(target_binary)
    return float((2.0 * intersection / denominator) if denominator > 0 else 1.0)


def compute_hd95(pred_np: np.ndarray, target_np: np.ndarray, mask: np.ndarray | None = None, voxel_spacing: tuple[float, ...] = (1.0, 1.0, 1.0)) -> float:
    try:
        from scipy.ndimage import binary_dilation, distance_transform_edt
    except ImportError:
        return float("nan")

    pred_binary = (pred_np > 0.0).astype(bool)
    target_binary = (target_np > 0.0).astype(bool)
    if mask is not None:
        pred_binary = pred_binary & mask
        target_binary = target_binary & mask
    if not pred_binary.any() or not target_binary.any():
        return float("nan")
    pred_surface = binary_dilation(pred_binary) ^ pred_binary
    target_surface = binary_dilation(target_binary) ^ target_binary
    if not pred_surface.any() or not target_surface.any():
        return float("nan")
    dist_pred_to_target = distance_transform_edt(~target_binary, sampling=voxel_spacing)
    dist_target_to_pred = distance_transform_edt(~pred_binary, sampling=voxel_spacing)
    return float(np.percentile(np.concatenate([dist_pred_to_target[pred_surface], dist_target_to_pred[target_surface]]), 95))


def compute_metric_set(label: str, brain_mask: np.ndarray, pred_vol: np.ndarray, target_vol: np.ndarray, input_vol: np.ndarray, voxel_spacing: tuple[float, ...]) -> dict[str, Any]:
    pred_for_metrics = pred_vol.copy()
    pred_for_metrics[~brain_mask] = target_vol[~brain_mask]
    ssim_masked, psnr_masked = compute_metrics(pred_for_metrics, target_vol)
    dice_masked = compute_dice_coefficient(pred_vol, target_vol, mask=brain_mask)
    hd95_masked = compute_hd95(pred_vol, target_vol, mask=brain_mask, voxel_spacing=voxel_spacing)

    if brain_mask.any():
        coords = np.argwhere(brain_mask)
        lo = coords.min(axis=0)
        hi = coords.max(axis=0) + 1
        pred_bb = pred_for_metrics[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        tgt_bb = target_vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        ssim_brain, psnr_brain = compute_metrics(pred_bb, tgt_bb)
    else:
        ssim_brain, psnr_brain = float("nan"), float("nan")

    D, H, W = input_vol.shape
    if min(D, H, W) >= 64:
        cd, ch, cw = D // 2, H // 2, W // 2
        crop_pred = pred_for_metrics[cd - 32 : cd + 32, ch - 32 : ch + 32, cw - 32 : cw + 32]
        crop_tgt = target_vol[cd - 32 : cd + 32, ch - 32 : ch + 32, cw - 32 : cw + 32]
        ssim_crop, psnr_crop = compute_metrics(crop_pred, crop_tgt)
    else:
        ssim_crop, psnr_crop = float("nan"), float("nan")

    return {
        "label": label,
        "ssim_masked": ssim_masked,
        "psnr_masked": psnr_masked,
        "ssim_brain": ssim_brain,
        "psnr_brain": psnr_brain,
        "ssim_crop": ssim_crop,
        "psnr_crop": psnr_crop,
        "dice": dice_masked,
        "hd95_mm": hd95_masked,
    }


def save_comparison_plot(input_vol: np.ndarray, gen_vol: np.ndarray, target_vol: np.ndarray | None, save_path: Path) -> None:
    sl = input_vol.shape[2] // 2
    items = [("Input (3T)", np.rot90(input_vol[:, :, sl])), ("Generated (7T)", np.rot90(gen_vol[:, :, sl]))]
    if target_vol is not None:
        items.append(("Ground Truth (7T)", np.rot90(target_vol[:, :, sl])))
    fig, axes = plt.subplots(1, len(items), figsize=(5 * len(items), 5))
    if len(items) == 1:
        axes = [axes]
    for ax, (title, img) in zip(axes, items):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=14)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def save_multi_view(input_vol: np.ndarray, pred_vol: np.ndarray, target_vol: np.ndarray | None, output_dir: Path, tag: str = "full") -> None:
    D, H, W = input_vol.shape
    slices_info = {
        "axial": {"func": lambda v, s: v[s, :, :], "positions": [D // 4, D // 2, 3 * D // 4]},
        "coronal": {"func": lambda v, s: v[:, s, :], "positions": [H // 4, H // 2, 3 * H // 4]},
        "sagittal": {"func": lambda v, s: v[:, :, s], "positions": [W // 4, W // 2, 3 * W // 4]},
    }
    all_vols = [v for v in [input_vol, pred_vol, target_vol] if v is not None]
    vmin = min(float(v.min()) for v in all_vols)
    vmax = max(float(v.max()) for v in all_vols)
    for view_name, info in slices_info.items():
        for pos in info["positions"]:
            inp_sl = np.rot90(info["func"](input_vol, pos))
            pred_sl = np.rot90(info["func"](pred_vol, pos))
            ncols = 4 if target_vol is not None else 2
            fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
            axes[0].imshow(inp_sl, cmap="gray", vmin=vmin, vmax=vmax)
            axes[0].set_title("Input 3T", fontsize=12)
            axes[0].axis("off")
            axes[1].imshow(pred_sl, cmap="gray", vmin=vmin, vmax=vmax)
            axes[1].set_title("Predicted 7T", fontsize=12)
            axes[1].axis("off")
            if target_vol is not None:
                tgt_sl = np.rot90(info["func"](target_vol, pos))
                axes[2].imshow(tgt_sl, cmap="gray", vmin=vmin, vmax=vmax)
                axes[2].set_title("Target 7T", fontsize=12)
                axes[2].axis("off")
                im = axes[3].imshow(np.abs(pred_sl - tgt_sl), cmap="hot", vmin=0, vmax=1.0)
                axes[3].set_title("Abs Error", fontsize=12)
                axes[3].axis("off")
                plt.colorbar(im, ax=axes[3], fraction=0.046)
            plt.suptitle(f"{view_name.capitalize()} - slice {pos}", fontsize=14)
            plt.tight_layout()
            plt.savefig(output_dir / f"{tag}_{view_name}_slice{pos:03d}.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
            plt.close(fig)


def artifact_kind(path: Path) -> str:
    if path.suffix.lower() == ".png":
        return "png"
    if path.name.endswith(".nii.gz") or path.suffix.lower() == ".nii":
        return "nifti"
    if path.suffix.lower() == ".json":
        return "json"
    return "file"


def make_zip(job_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in job_dir.iterdir():
            if path.is_file() and path.name != zip_path.name:
                zf.write(path, arcname=path.name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))
