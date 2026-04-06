from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class ImageInfo:
    dataset: str
    src_path: str
    stem: str
    ext: str
    width: int
    height: int
    orientation: str
    aspect_ratio: float
    brightness: float
    contrast: float
    colorfulness: float
    edge_density: float
    bucket: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select representative images for PTQ rep_data from FCDB, FLMS, and KU_PCP."
    )
    parser.add_argument("--fcdb-dir", required=True, help="Path to FCDB/data")
    parser.add_argument("--flms-dir", required=True, help="Path to FLMS/image")
    parser.add_argument("--kupcp-dir", required=True, help="Path to KU_PCP/train_img")
    parser.add_argument("--out-dir", required=True, help="Path to ptq/rep_data")
    parser.add_argument("--fcdb-count", type=int, default=60)
    parser.add_argument("--flms-count", type=int, default=30)
    parser.add_argument("--kupcp-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--clear-out-dir", action="store_true", help="Delete existing files in output dir before writing")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def iter_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS])


def compute_edge_density(gray: np.ndarray) -> float:
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    return float((gx + gy) / 2.0)


def compute_colorfulness(rgb: np.ndarray) -> float:
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    rg = np.abs(r - g)
    yb = np.abs(0.5 * (r + g) - b)
    std_rg, std_yb = np.std(rg), np.std(yb)
    mean_rg, mean_yb = np.mean(rg), np.mean(yb)
    return float(math.sqrt(std_rg**2 + std_yb**2) + 0.3 * math.sqrt(mean_rg**2 + mean_yb**2))


def analyze_image(dataset: str, path: Path) -> ImageInfo | None:
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            rgb = np.asarray(im)
    except Exception:
        return None

    h, w = rgb.shape[:2]
    gray = rgb.mean(axis=2).astype(np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    colorfulness = compute_colorfulness(rgb)
    edge_density = compute_edge_density(gray)
    aspect_ratio = float(w / h) if h else 1.0

    if aspect_ratio > 1.08:
        orientation = "landscape"
    elif aspect_ratio < 0.92:
        orientation = "portrait"
    else:
        orientation = "squareish"

    return ImageInfo(
        dataset=dataset,
        src_path=str(path),
        stem=path.stem,
        ext=path.suffix.lower(),
        width=w,
        height=h,
        orientation=orientation,
        aspect_ratio=aspect_ratio,
        brightness=brightness,
        contrast=contrast,
        colorfulness=colorfulness,
        edge_density=edge_density,
    )


def quantile_edges(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) == 0:
        return (0.0, 0.0)
    q1 = float(np.quantile(arr, 0.33))
    q2 = float(np.quantile(arr, 0.66))
    return (q1, q2)


def bin3(value: float, edges: Tuple[float, float]) -> str:
    q1, q2 = edges
    if value <= q1:
        return "low"
    if value <= q2:
        return "mid"
    return "high"


def assign_buckets(items: List[ImageInfo]) -> None:
    brightness_edges = quantile_edges([x.brightness for x in items])
    contrast_edges = quantile_edges([x.contrast for x in items])
    color_edges = quantile_edges([x.colorfulness for x in items])
    edge_edges = quantile_edges([x.edge_density for x in items])

    for item in items:
        item.bucket = "|".join([
            item.orientation,
            bin3(item.brightness, brightness_edges),
            bin3(item.contrast, contrast_edges),
            bin3(item.colorfulness, color_edges),
            bin3(item.edge_density, edge_edges),
        ])


def diversified_select(items: List[ImageInfo], k: int, seed: int) -> List[ImageInfo]:
    if k >= len(items):
        return list(items)

    rng = random.Random(seed)
    items = list(items)
    assign_buckets(items)

    buckets: Dict[str, List[ImageInfo]] = defaultdict(list)
    for item in items:
        buckets[item.bucket].append(item)

    for key in buckets:
        rng.shuffle(buckets[key])

    bucket_order = sorted(
        buckets.keys(),
        key=lambda b: (-len(buckets[b]), b)
    )

    selected: List[ImageInfo] = []
    seen_paths = set()

    while len(selected) < k:
        progressed = False
        for bucket in bucket_order:
            if not buckets[bucket]:
                continue
            cand = buckets[bucket].pop()
            if cand.src_path in seen_paths:
                continue
            selected.append(cand)
            seen_paths.add(cand.src_path)
            progressed = True
            if len(selected) >= k:
                break
        if not progressed:
            break

    if len(selected) < k:
        leftovers = [x for x in items if x.src_path not in seen_paths]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: k - len(selected)])

    return selected[:k]


def ensure_dir(path: Path, clear: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if clear:
        for child in path.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
    else:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())


def build_output_name(dataset: str, idx: int, ext: str) -> str:
    prefix_map = {
        "fcdb": "fcdb",
        "flms": "flms",
        "kupcp": "kupcp",
    }
    return f"{prefix_map[dataset]}_{idx:04d}{ext}"


def load_dataset(dataset_key: str, folder: Path) -> List[ImageInfo]:
    paths = iter_images(folder)
    infos: List[ImageInfo] = []
    for p in paths:
        info = analyze_image(dataset_key, p)
        if info is not None:
            infos.append(info)
    if not infos:
        raise RuntimeError(f"No readable images found in {folder}")
    return infos


def main() -> None:
    args = parse_args()

    dataset_dirs = {
        "fcdb": Path(args.fcdb_dir),
        "flms": Path(args.flms_dir),
        "kupcp": Path(args.kupcp_dir),
    }
    requested_counts = {
        "fcdb": args.fcdb_count,
        "flms": args.flms_count,
        "kupcp": args.kupcp_count,
    }

    for key, folder in dataset_dirs.items():
        if not folder.exists():
            raise FileNotFoundError(f"Directory not found for {key}: {folder}")

    all_infos = {key: load_dataset(key, folder) for key, folder in dataset_dirs.items()}
    selected = {
        key: diversified_select(all_infos[key], requested_counts[key], seed=args.seed + i)
        for i, key in enumerate(["fcdb", "flms", "kupcp"])
    }

    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "selection_manifest.csv"
    summary_path = out_dir / "selection_summary.json"

    if not args.dry_run:
        ensure_dir(out_dir, clear=args.clear_out_dir)

    manifest_rows: List[dict] = []

    for dataset_key in ["fcdb", "flms", "kupcp"]:
        for idx, item in enumerate(selected[dataset_key], start=1):
            out_name = build_output_name(dataset_key, idx, item.ext)
            out_path = out_dir / out_name
            if not args.dry_run:
                copy_or_link(Path(item.src_path), out_path, args.copy_mode)
            row = asdict(item)
            row["output_name"] = out_name
            manifest_rows.append(row)

    summary = {
        "seed": args.seed,
        "requested_counts": requested_counts,
        "actual_counts": {k: len(v) for k, v in selected.items()},
        "source_dirs": {k: str(v) for k, v in dataset_dirs.items()},
        "output_dir": str(out_dir),
        "copy_mode": args.copy_mode,
    }

    if not args.dry_run:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "dataset", "src_path", "output_name", "stem", "ext", "width", "height",
                    "orientation", "aspect_ratio", "brightness", "contrast",
                    "colorfulness", "edge_density", "bucket"
                ],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print("Selection finished")
    print(json.dumps(summary, indent=2))
    for k in ["fcdb", "flms", "kupcp"]:
        print(f"- {k}: selected {len(selected[k])} of {len(all_infos[k])} available images")
    if args.dry_run:
        print("Dry run only. No files were copied.")
    else:
        print(f"Manifest written to: {manifest_path}")
        print(f"Summary written to:  {summary_path}")


if __name__ == "__main__":
    main()
