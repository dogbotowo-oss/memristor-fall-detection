"""Four-fold leave-one-subject-out (LOSO) evaluation for fall_detector.py."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import fall_detector as fd

CAL_SUBJECT = {1: 3, 2: 3, 3: 4, 4: 3}


def video_true_label(video_path: Path) -> int:
    label_id = int(fd.infer_video_level_label_id(video_path, "fall"))
    return 1 if label_id in {fd.LABEL_NAME_TO_ID["pre_fall"], fd.LABEL_NAME_TO_ID["fall"]} else 0


def predict_video(
    model,
    config: dict[str, object],
    video_path: Path,
    data_dir: Path,
    pose_cache_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    window_size = int(config.get("window_size", 16))
    image_size = int(config.get("image_size", 64))
    infer_stride = int(config.get("infer_stride", 4))
    use_crossbar = bool(config.get("use_crossbar", True))
    use_device_dynamics = bool(config.get("use_device_dynamics", False))
    crossbar_readout_noise_scale = float(config.get("crossbar_readout_noise_scale", 0.0))
    use_pixel_human = bool(config.get("use_pixel_human", False))
    use_silhouette_human = bool(config.get("use_silhouette_human", False))
    pixel_grid_size = int(config.get("pixel_grid_size", 20))

    if use_crossbar:
        hrs_values, lrs_values = fd.load_conductance_pair(data_dir)
    else:
        hrs_values = np.array([0.1], dtype=np.float32)
        lrs_values = np.array([0.9], dtype=np.float32)

    device_dynamics = (
        fd.load_device_dynamics(data_dir)
        if use_crossbar and (use_device_dynamics or crossbar_readout_noise_scale > 0)
        else None
    )

    frames, fps = fd.read_video_frames(
        video_path,
        image_size=image_size,
        use_pixel_human=use_pixel_human,
        use_silhouette_human=use_silhouette_human,
        pixel_grid_size=pixel_grid_size,
    )
    pose_features = None
    if bool(config.get("use_snn_pose_input", False)):
        pose_features = fd.load_pose_frame_features(video_path, len(frames), fps, pose_cache_dir)

    inference = fd.predict_video_frames(
        model=model,
        frames=frames,
        fps=fps,
        window_size=window_size,
        stride=infer_stride,
        use_crossbar=use_crossbar,
        hrs_values=hrs_values,
        lrs_values=lrs_values,
        device_dynamics=device_dynamics,
        crossbar_readout_noise_scale=crossbar_readout_noise_scale,
        device=device,
        batch_size=max(1, int(config.get("batch_size", 8))),
        fall_prob_threshold=0.0,
        fall_margin_threshold=0.0,
        min_fall_duration_sec=0.0,
        pose_frame_features=pose_features,
    )
    return {
        "video_path": str(video_path),
        "fps": float(fps),
        "num_frames": int(inference["num_frames"]),
        "frame_probabilities": inference["frame_probabilities"],
        "true_label": video_true_label(video_path),
    }


def classify_video(result: dict[str, object], threshold: float) -> int:
    frame_probs = np.asarray(result["frame_probabilities"], dtype=np.float32)
    fps = float(result["fps"])
    frame_preds = fd.calibrate_frame_predictions(
        frame_probs,
        fps=fps,
        fall_prob_threshold=float(threshold),
        fall_margin_threshold=0.0,
        min_fall_duration_sec=0.0,
    )
    segment = fd.select_process_segment(
        frame_probs,
        frame_preds,
        fps,
        fall_prob_threshold=float(threshold),
        fall_margin_threshold=0.0,
        min_fall_duration_sec=0.0,
    )
    return 1 if segment is not None else 0


def compute_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    tp = sum(1 for r in rows if r["true_label"] == 1 and r["pred_label"] == 1)
    tn = sum(1 for r in rows if r["true_label"] == 0 and r["pred_label"] == 0)
    fp = sum(1 for r in rows if r["true_label"] == 0 and r["pred_label"] == 1)
    fn = sum(1 for r in rows if r["true_label"] == 1 and r["pred_label"] == 0)
    total = len(rows)
    accuracy = (tp + tn) / total if total else 0.0
    adl_specificity = tn / (tn + fp) if (tn + fp) else 0.0
    fall_recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    balanced_accuracy = 0.5 * (adl_specificity + fall_recall)
    return {
        "total": total,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "adl_specificity": adl_specificity,
        "fall_recall": fall_recall,
        "precision": precision,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def scan_thresholds(
    model,
    config: dict[str, object],
    videos: list[Path],
    data_dir: Path,
    pose_cache_dir: Path,
    device: torch.device,
    cap: float = 0.70,
    criterion: str = "f1",
) -> tuple[list[dict[str, object]], float]:
    cached = [predict_video(model, config, vp, data_dir, pose_cache_dir, device) for vp in videos]
    thresholds = [round(float(v), 2) for v in np.arange(0.35, 0.91, 0.05)]
    scan_rows: list[dict[str, object]] = []
    best_key = None
    best_thr = thresholds[0]

    for thr in thresholds:
        eval_rows = [
            {
                "video_path": item["video_path"],
                "true_label": int(item["true_label"]),
                "pred_label": classify_video(item, thr),
            }
            for item in cached
        ]
        metrics = compute_metrics(eval_rows)
        scan_rows.append({"threshold": thr, **metrics})
        if thr > cap + 1e-9:
            continue
        if criterion == "f1":
            rec = float(metrics["fall_recall"])
            prec = float(metrics["precision"])
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
            key = (round(f1, 9), thr)
        else:
            key = (
                round(float(metrics["balanced_accuracy"]), 9),
                round(float(metrics["adl_specificity"]), 9),
                thr,
            )
        if best_key is None or key > best_key:
            best_key = key
            best_thr = thr
    return scan_rows, best_thr


def evaluate_at_threshold(
    model,
    config: dict[str, object],
    videos: list[Path],
    threshold: float,
    data_dir: Path,
    pose_cache_dir: Path,
    device: torch.device,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = []
    for vp in videos:
        item = predict_video(model, config, vp, data_dir, pose_cache_dir, device)
        rows.append(
            {
                "video_path": str(vp),
                "true_label": int(item["true_label"]),
                "pred_label": classify_video(item, threshold),
            }
        )
    metrics = compute_metrics(rows)
    return rows, {"threshold": float(threshold), **metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate four-fold LOSO fall-detection checkpoints.")
    parser.add_argument("--gmdcsa-dir", type=Path, required=True, help="Root folder containing Subject 1..4.")
    parser.add_argument("--zenodo-val-dir", type=Path, required=True, help="Validation split of the TU Wien dataset.")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--model-pattern", type=str, default="loso_fold{fold}_seed11.pth")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--pose-cache-dir", type=Path, default=REPO_ROOT / "pose_cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval_outputs")
    parser.add_argument("--criterion", choices=("f1", "balanced_accuracy"), default="f1")
    parser.add_argument("--threshold-cap", type=float, default=0.70)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    zenodo_val = sorted(fd.list_video_files(args.zenodo_val_dir))

    summaries = []
    for fold in args.folds:
        model_path = args.models_dir / args.model_pattern.format(fold=fold)
        model, config = fd.load_model_checkpoint(model_path, device)
        config["pose_cache_dir"] = str(args.pose_cache_dir)

        cal_dir = args.gmdcsa_dir / f"Subject {CAL_SUBJECT[fold]}"
        test_dir = args.gmdcsa_dir / f"Subject {fold}"
        val_videos = sorted(dict.fromkeys(zenodo_val + fd.list_video_files(cal_dir)))
        test_videos = sorted(fd.list_video_files(test_dir))

        scan_rows, thr = scan_thresholds(
            model, config, val_videos, args.data_dir, args.pose_cache_dir,
            device, cap=args.threshold_cap, criterion=args.criterion,
        )
        pred_rows, summary = evaluate_at_threshold(
            model, config, test_videos, thr, args.data_dir, args.pose_cache_dir, device,
        )
        summary["fold"] = fold
        summaries.append(summary)

        (args.out_dir / f"fold{fold}_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        with (args.out_dir / f"fold{fold}_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["video_path", "true_label", "pred_label"])
            w.writeheader()
            w.writerows(pred_rows)

        print(
            f"Fold {fold}: thr={thr:.2f} BA={summary['balanced_accuracy']*100:.2f}% "
            f"Acc={summary['accuracy']*100:.2f}% Spec={summary['adl_specificity']*100:.2f}% "
            f"Rec={summary['fall_recall']*100:.2f}% (TP={summary['tp']} TN={summary['tn']} "
            f"FP={summary['fp']} FN={summary['fn']})",
            flush=True,
        )

    if len(summaries) > 1:
        for key in ("balanced_accuracy", "accuracy", "adl_specificity", "fall_recall"):
            vals = [s[key] * 100.0 for s in summaries]
            print(f"Macro {key}: {statistics.mean(vals):.2f} +/- {statistics.stdev(vals):.2f}%")


if __name__ == "__main__":
    main()
