"""Build video-level and optional frame-level label CSVs for GMDCSA-24."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".m4v", ".mkv"}
LABEL_BY_FOLDER = {"fall": 1, "adl": 0}


def iter_videos(root: Path):
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        parts = path.relative_to(root).parts
        if len(parts) < 3:
            continue
        subject, category = parts[0], parts[1]
        label = LABEL_BY_FOLDER.get(category.lower())
        if label is None:
            continue
        yield path, subject, category, label


def frame_count(video: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GMDCSA-24 video/frame label CSVs.")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root containing Subject N folders.")
    parser.add_argument("--out", type=Path, default=Path("data/video_labels.csv"))
    parser.add_argument("--frames-video", type=str, default=None, help="Relative path to one clip for frame labels.")
    parser.add_argument("--frames-out", type=Path, default=Path("data/fall_video_frame_labels.csv"))
    args = parser.parse_args()

    rows = [
        {
            "video_name": video.name,
            "relative_path": video.relative_to(args.root).as_posix(),
            "subject": subject,
            "category": category,
            "label_id": label,
        }
        for video, subject, category, label in iter_videos(args.root)
    ]
    if not rows:
        raise SystemExit(f"No videos found under {args.root}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {args.out} ({len(rows)} clips)")

    if args.frames_video:
        target = args.root / args.frames_video
        if not target.exists():
            raise SystemExit(f"Video not found: {target}")
        label = LABEL_BY_FOLDER[target.parent.name.lower()]
        n = frame_count(target)
        args.frames_out.parent.mkdir(parents=True, exist_ok=True)
        with args.frames_out.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["video_name", "frame_index", "label_id"])
            w.writerows((target.name, i, label) for i in range(n))
        print(f"Wrote {args.frames_out} ({n} frames)")


if __name__ == "__main__":
    main()
