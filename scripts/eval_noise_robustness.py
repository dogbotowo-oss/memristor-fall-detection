"""Input-noise robustness sweep (Gaussian, salt-and-pepper, Poisson) on frozen LOSO thresholds.

Supports both full-precision (loso_fold{fold}_seed11.pth) and binary HRS/LRS
(loso_fold{fold}_binary_seed11.pth) checkpoints across the 11-level noise grid
with PSNR-driven pose degradation below 30 dB (Figure S8 and Supplementary Note S7).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_loso as ev
import fall_detector as fd

DEFAULT_LEVELS = [0.0, 0.0005, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 0.875]
POISSON_PEAKS = {
    0.0005: 20000.0,
    0.0020: 10000.0,
    0.0050: 2000.0,
    0.0100: 1000.0,
    0.0200: 500.0,
    0.0500: 200.0,
    0.1000: 80.0,
    0.2000: 30.0,
    0.5000: 12.0,
    0.8750: 3.0,
}


def poisson_peak_for_level(level: float) -> float:
    nearest = min(POISSON_PEAKS, key=lambda k: abs(k - float(level)))
    if abs(nearest - float(level)) <= 1e-7:
        return POISSON_PEAKS[nearest]
    return max(3.0, 20.0 / max(float(level), 1e-4))


def apply_frame_noise(
    frames: np.ndarray,
    noise_type: str,
    level_index: int,
    level: float,
    seed_key: str,
) -> tuple[np.ndarray, float | None]:
    if level_index == 0 or level <= 0.0:
        return frames, None
    seed = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    x = frames.astype(np.float32, copy=False)
    if noise_type == "gaussian":
        out = x + rng.normal(0.0, 0.30 * level, x.shape).astype(np.float32)
    elif noise_type == "saltpepper":
        u = rng.random(x.shape, dtype=np.float32)
        out = x.copy()
        out[u < 0.5 * level] = 0.0
        out[(u >= 0.5 * level) & (u < level)] = 1.0
    elif noise_type == "poisson":
        peak = poisson_peak_for_level(level)
        out = rng.poisson(np.clip(x, 0.0, 1.0).astype(np.float64) * peak).astype(np.float32) / peak
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    out = np.clip(out, 0.0, 1.0)
    mse = float(np.mean(np.square(x - out, dtype=np.float64)))
    psnr_db = float(-10.0 * math.log10(max(mse, 1e-12)))
    return out, psnr_db


def degrade_pose_keypoints(keypoints: np.ndarray, psnr_db: float | None, seed_key: str) -> np.ndarray:
    if psnr_db is None or psnr_db >= 30.0:
        return keypoints
    severity = min(1.0, max(0.0, (30.0 - psnr_db) / 24.0))
    seed = int(hashlib.sha256((seed_key + "|pose").encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    degraded = keypoints.astype(np.float32, copy=True)
    block_mask = np.repeat(rng.random((len(degraded) + 14) // 15) < severity, 15)[: len(degraded)]
    jitter = rng.normal(0.0, 0.2 * severity, degraded[:, :, :2].shape).astype(np.float32)
    valid = degraded[:, :, 2] > 0
    degraded[:, :, :2][valid] += jitter[valid]
    degraded[block_mask] = 0.0
    return degraded


def pose_features_from_keypoints(keypoints: np.ndarray, fps: float) -> np.ndarray:
    t_len = len(keypoints)
    if t_len <= 0:
        return np.zeros((0, fd.POSE_FEATURE_DIM), dtype=np.float32)
    head_y, head_ok = fd._pose_group_y(keypoints, [fd._POSE_NOSE])
    hip_y, hip_ok = fd._pose_group_y(keypoints, [fd._POSE_L_HIP, fd._POSE_R_HIP])
    ctr_y, ctr_ok = fd._pose_group_y(
        keypoints, [fd._POSE_L_SHOULDER, fd._POSE_R_SHOULDER, fd._POSE_L_HIP, fd._POSE_R_HIP]
    )
    head_yi = fd._pose_interp_gaps(head_y, head_ok, fd.POSE_MAX_INTERP_GAP)
    hip_yi = fd._pose_interp_gaps(hip_y, hip_ok, fd.POSE_MAX_INTERP_GAP)
    ctr_yi = fd._pose_interp_gaps(ctr_y, ctr_ok, fd.POSE_MAX_INTERP_GAP)

    valid = (~np.isnan(head_yi)) & (~np.isnan(hip_yi)) & (~np.isnan(ctr_yi))
    head_yi = np.nan_to_num(head_yi, nan=0.0)
    hip_yi = np.nan_to_num(hip_yi, nan=0.0)
    ctr_yi = np.nan_to_num(ctr_yi, nan=0.0)

    def _vel(series: np.ndarray) -> np.ndarray:
        vel = np.zeros(t_len, dtype=np.float64)
        vel[1:] = (series[1:] - series[:-1]) * fps
        return vel

    head_vy = _vel(head_yi) * fd.POSE_VEL_SCALE
    hip_vy = _vel(hip_yi) * fd.POSE_VEL_SCALE
    ctr_vy = _vel(ctr_yi) * fd.POSE_VEL_SCALE
    head_ay = np.zeros(t_len, dtype=np.float64)
    head_ay[1:] = (head_vy[1:] - head_vy[:-1]) * fps * fd.POSE_ACC_SCALE
    head_vy[~valid] = 0.0
    hip_vy[~valid] = 0.0
    ctr_vy[~valid] = 0.0
    head_ay[~valid] = 0.0

    features = np.stack(
        [head_yi, head_vy, head_ay, hip_yi, hip_vy, ctr_yi, ctr_vy, valid.astype(np.float64)],
        axis=1,
    )
    return features.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run input-noise robustness sweep on LOSO checkpoints.")
    parser.add_argument("--gmdcsa-dir", type=Path, required=True, help="Root folder containing Subject 1..4.")
    parser.add_argument("--thresholds-csv", type=Path, required=True, help="CSV with columns fold,threshold.")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--model-pattern", type=str, default="loso_fold{fold}_binary_seed11.pth")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--pose-cache-dir", type=Path, default=REPO_ROOT / "pose_cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "noise_eval_outputs")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with args.thresholds_csv.open(encoding="utf-8-sig") as fh:
        fold_thresholds = {int(r["fold"]): float(r["threshold"]) for r in csv.DictReader(fh)}

    orig_read = fd.read_video_frames
    orig_pose = fd.load_pose_frame_features
    for fold, threshold in sorted(fold_thresholds.items()):
        model_path = args.models_dir / args.model_pattern.format(fold=fold)
        model, config = fd.load_model_checkpoint(model_path, device)
        config["pose_cache_dir"] = str(args.pose_cache_dir)
        videos = sorted(fd.list_video_files(args.gmdcsa_dir / f"Subject {fold}"))

        for noise_type in ("gaussian", "saltpepper", "poisson"):
            for lvl_idx, level in enumerate(DEFAULT_LEVELS):
                n_rep = args.repeats if lvl_idx > 0 else 1
                for rep in range(n_rep):
                    out_file = args.out_dir / f"fold{fold}_{noise_type}_lvl{lvl_idx}_rep{rep}.json"
                    if out_file.exists():
                        continue

                    psnr_by_video: dict[str, float | None] = {}

                    def noisy_read(video_path: Path, **kwargs):
                        frames, fps = orig_read(video_path, **kwargs)
                        key = f"{fold}|{video_path.parent.name}|{video_path.stem}|{noise_type}|{lvl_idx}|{rep}"
                        noisy_frames, psnr_db = apply_frame_noise(frames, noise_type, lvl_idx, level, key)
                        psnr_by_video[str(video_path)] = psnr_db
                        return noisy_frames, fps

                    def degraded_pose(video_path: Path, num_frames: int, fps: float, pose_cache_dir: Path):
                        psnr_db = psnr_by_video.get(str(video_path))
                        if psnr_db is None or psnr_db >= 30.0:
                            return orig_pose(video_path, num_frames, fps, pose_cache_dir)
                        cache_file = fd.find_pose_cache_file(video_path, pose_cache_dir)
                        if cache_file is None or not cache_file.is_file():
                            return orig_pose(video_path, num_frames, fps, pose_cache_dir)
                        with np.load(cache_file, allow_pickle=False) as saved:
                            kpts = saved["keypoints"].astype(np.float32)
                        if len(kpts) != num_frames:
                            idx = np.clip(np.round(np.linspace(0, len(kpts) - 1, num_frames)).astype(np.int64), 0, len(kpts) - 1)
                            kpts = kpts[idx]
                        key = f"{fold}|{video_path.parent.name}|{video_path.stem}|{noise_type}|{lvl_idx}|{rep}"
                        return pose_features_from_keypoints(degrade_pose_keypoints(kpts, psnr_db, key), fps)

                    fd.read_video_frames = noisy_read
                    fd.load_pose_frame_features = degraded_pose
                    try:
                        preds, metrics = ev.evaluate_at_threshold(
                            model, config, videos, threshold, args.data_dir, args.pose_cache_dir, device
                        )
                    finally:
                        fd.read_video_frames = orig_read
                        fd.load_pose_frame_features = orig_pose

                    valid_psnrs = [v for v in psnr_by_video.values() if v is not None]
                    mean_psnr = float(np.mean(valid_psnrs)) if valid_psnrs else None
                    out_file.write_text(
                        json.dumps(
                            {
                                "fold": fold,
                                "noise": noise_type,
                                "level_index": lvl_idx,
                                "level": level,
                                "repeat": rep,
                                "mean_psnr_db": mean_psnr,
                                "metrics": metrics,
                                "predictions": preds,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    print(f"Saved {out_file.name}: BA={metrics['balanced_accuracy']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
