"""Dataset analysis for the hybrid_reading set.

This script produces publication-ready plots that describe the image geometry,
bounding-box and polygon statistics, and the impact of different training
resolutions (with a spotlight on 640x256).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover - dependency check
    raise SystemExit(
        "pandas is required. Install via `pip install pandas matplotlib pillow seaborn`."
    ) from exc

try:
    import seaborn as sns
except ImportError:  # pragma: no cover - optional style
    sns = None


@dataclass
class LetterboxStat:
    target: Tuple[int, int]
    used_ratio: float
    scale: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the hybrid_reading dataset")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Root directory containing images/, detect_labels/, segment_labels/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation_results/hybrid_reading_analysis"),
        help="Where to save plots and CSV summaries",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="640x256,640x320,640x640,512x512",
        help="Comma separated list of target sizes to evaluate (e.g., 640x256,512x512)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images for quick debugging",
    )
    return parser.parse_args()


def parse_size_list(size_str: str) -> List[Tuple[int, int]]:
    sizes: List[Tuple[int, int]] = []
    for chunk in size_str.split(","):
        chunk = chunk.strip().lower()
        if not chunk:
            continue
        if "x" not in chunk:
            raise ValueError(f"Invalid size spec: {chunk}")
        w_str, h_str = chunk.split("x", 1)
        sizes.append((int(w_str), int(h_str)))
    return sizes


def load_images(images_root: Path, max_images: int | None = None) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for split in ["train", "val", "test"]:
        for img_path in sorted((images_root / split).iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(img_path) as img:
                w, h = img.size
            records.append(
                {
                    "split": split,
                    "stem": img_path.stem,
                    "path": str(img_path),
                    "width": w,
                    "height": h,
                    "aspect": w / h,
                }
            )
            if max_images is not None and len(records) >= max_images:
                break
        if max_images is not None and len(records) >= max_images:
            break
    return pd.DataFrame.from_records(records)


def _read_yolo_boxes(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return boxes
    with label_path.open("r") as fh:
        for line in fh:
            if not line.strip():
                continue
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            boxes.append((cls, cx, cy, w, h))
    return boxes


def load_boxes(detect_root: Path, image_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, row in image_df.iterrows():
        label_path = detect_root / row["split"] / f"{row['stem']}.txt"
        boxes = _read_yolo_boxes(label_path)
        for cls, cx, cy, w, h in boxes:
            rows.append(
                {
                    "split": row["split"],
                    "stem": row["stem"],
                    "cls": cls,
                    "cx": cx,
                    "cy": cy,
                    "w_norm": w,
                    "h_norm": h,
                    "w_px": w * row["width"],
                    "h_px": h * row["height"],
                    "area_norm": w * h,
                }
            )
    return pd.DataFrame.from_records(rows)


def polygon_area(xs: List[float], ys: List[float]) -> float:
    # Shoelace formula for polygon area in normalized coordinates.
    s = 0.0
    n = len(xs)
    for i in range(n):
        j = (i + 1) % n
        s += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(s) * 0.5


def load_segments(segment_root: Path, image_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for _, row in image_df.iterrows():
        label_path = segment_root / row["split"] / f"{row['stem']}.txt"
        if not label_path.exists():
            continue
        with label_path.open("r") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                cls = int(float(parts[0]))
                coords = list(map(float, parts[1:]))
                xs = coords[0::2]
                ys = coords[1::2]
                if len(xs) < 3:
                    continue
                area_norm = polygon_area(xs, ys)
                rows.append(
                    {
                        "split": row["split"],
                        "stem": row["stem"],
                        "cls": cls,
                        "area_norm": area_norm,
                        "area_px": area_norm * row["width"] * row["height"],
                    }
                )
    return pd.DataFrame.from_records(rows)


def letterbox_stats(image_df: pd.DataFrame, targets: List[Tuple[int, int]]) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    for w_tgt, h_tgt in targets:
        used_areas: List[float] = []
        scales: List[float] = []
        for _, row in image_df.iterrows():
            scale = min(w_tgt / row["width"], h_tgt / row["height"])
            used = (row["width"] * scale) * (row["height"] * scale)
            used_ratio = used / (w_tgt * h_tgt)
            used_areas.append(used_ratio)
            scales.append(scale)
        records.append(
            {
                "target": f"{w_tgt}x{h_tgt}",
                "used_ratio_mean": float(np.mean(used_areas)),
                "used_ratio_median": float(np.median(used_areas)),
                "scale_median": float(np.median(scales)),
                "scale_p10": float(np.percentile(scales, 10)),
                "scale_p90": float(np.percentile(scales, 90)),
            }
        )
    return pd.DataFrame.from_records(records)


def setup_style():
    if sns is not None:
        sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    })


def plot_aspect_ratio(image_df: pd.DataFrame, target_aspect: float, out: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = max(20, int(np.sqrt(len(image_df))))
    ax.hist(image_df["aspect"], bins=bins, color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.axvline(target_aspect, color="#C44E52", linestyle="--", label=f"Target {target_aspect:.2f}")
    ax.axvline(image_df["aspect"].median(), color="#55A868", linestyle=":", label="Median")
    ax.set_xlabel("Image aspect ratio (W/H)")
    ax.set_ylabel("Count")
    ax.set_title("Image aspect ratio distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_size_scatter(image_df: pd.DataFrame, target: Tuple[int, int], out: Path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(image_df["width"], image_df["height"], s=10, alpha=0.35, color="#4C72B0")
    ax.axvline(target[0], color="#C44E52", linestyle="--", label=f"Target W={target[0]}")
    ax.axhline(target[1], color="#C44E52", linestyle="--", label=f"Target H={target[1]}")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("Image size scatter")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_bbox_heatmap(box_df: pd.DataFrame, out: Path):
    if box_df.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    hb = ax.hexbin(box_df["w_px"], box_df["h_px"], gridsize=40, cmap="viridis", xscale="log", yscale="log")
    ax.set_xlabel("BBox width (px)")
    ax.set_ylabel("BBox height (px)")
    ax.set_title("BBox size density (original scale)")
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Count")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_scaled_box_cdf(box_df: pd.DataFrame, image_df: pd.DataFrame, target: Tuple[int, int], out: Path):
    if box_df.empty:
        return
    # Align boxes with image scale factors.
    img_scales: Dict[Tuple[str, str], float] = {}
    for _, row in image_df.iterrows():
        scale = min(target[0] / row["width"], target[1] / row["height"])
        img_scales[(row["split"], row["stem"])] = scale

    scaled_mins: List[float] = []
    for _, row in box_df.iterrows():
        scale = img_scales.get((row["split"], row["stem"]), 1.0)
        scaled_w = row["w_px"] * scale
        scaled_h = row["h_px"] * scale
        scaled_mins.append(min(scaled_w, scaled_h))

    scaled_mins = np.array(scaled_mins)
    sorted_vals = np.sort(scaled_mins)
    cdf = np.linspace(0, 1, len(sorted_vals), endpoint=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sorted_vals, cdf, color="#4C72B0")
    ax.axvline(8, color="#C44E52", linestyle="--", label="8 px threshold")
    ax.set_xscale("log")
    ax.set_xlabel("Min side after scaling to target (px)")
    ax.set_ylabel("CDF")
    ax.set_title(f"BBox min-side CDF @ {target[0]}x{target[1]}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_letterbox_bars(stats_df: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(stats_df["target"], 1.0 - stats_df["used_ratio_median"], color="#C44E52", alpha=0.8)
    ax.set_ylabel("Median wasted area ratio")
    ax.set_xlabel("Target size")
    ax.set_title("Letterbox efficiency across target sizes")
    for idx, row in stats_df.iterrows():
        ax.text(idx, 1.0 - row["used_ratio_median"] + 0.01, f"{row['used_ratio_median']:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()

    targets = parse_size_list(args.sizes)
    target_primary = targets[0]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    images_root = args.dataset_dir / "images"
    detect_root = args.dataset_dir / "detect_labels"
    segment_root = args.dataset_dir / "segment_labels"

    image_df = load_images(images_root, args.max_images)
    box_df = load_boxes(detect_root, image_df)
    seg_df = load_segments(segment_root, image_df)

    # Summary CSVs.
    image_df.to_csv(args.output_dir / "images_meta.csv", index=False)
    box_df.to_csv(args.output_dir / "bboxes.csv", index=False)
    seg_df.to_csv(args.output_dir / "segments.csv", index=False)

    # Plots.
    plot_aspect_ratio(image_df, target_primary[0] / target_primary[1], args.output_dir / "aspect_ratio_hist.png")
    plot_size_scatter(image_df, target_primary, args.output_dir / "image_size_scatter.png")
    plot_bbox_heatmap(box_df, args.output_dir / "bbox_size_heatmap.png")
    plot_scaled_box_cdf(box_df, image_df, target_primary, args.output_dir / "bbox_scaled_cdf.png")

    stats_df = letterbox_stats(image_df, targets)
    stats_df.to_csv(args.output_dir / "letterbox_stats.csv", index=False)
    plot_letterbox_bars(stats_df, args.output_dir / "letterbox_waste.png")

    # Quick textual summary for console.
    print("=== Image geometry ===")
    print(image_df[["width", "height", "aspect"]].describe())
    print("=== BBox stats ===")
    if not box_df.empty:
        print(box_df[["w_px", "h_px", "area_norm"]].describe())
    print("=== Letterbox (median used area ratio) ===")
    print(stats_df[["target", "used_ratio_mean", "used_ratio_median", "scale_median"]])


if __name__ == "__main__":
    main()
