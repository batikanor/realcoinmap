import argparse
import csv
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image
from averaging import METHOD_TO_FUNC


WORKSPACE_ROOT = Path("/Users/batikanorpava/Documents/other_development/2025-10-07-culture-hackathon-berlin-stabi")
CN_DATASET_DIR = WORKSPACE_ROOT / "CN_dataset_v1"
MINTS_DIR = CN_DATASET_DIR / "dataset_mints"
OUTPUT_ROOT = WORKSPACE_ROOT / "experiment_2" / "precomputed_averages"


def list_mints_with_images(mints_dir: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    for entry in sorted(mints_dir.iterdir()):
        if entry.is_dir():
            images = [p for p in sorted(entry.glob("*.jpg"))]
            if images:
                index[entry.name] = images
    return index


def method_pixel_mean(image_paths: List[Path], target_size: Tuple[int, int]) -> Image.Image:
    acc: np.ndarray | None = None
    count = 0
    for p in image_paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB").resize(target_size, Image.BILINEAR)
                arr = np.asarray(im, dtype=np.float32)
                if acc is None:
                    acc = np.zeros_like(arr, dtype=np.float32)
                acc += arr
                count += 1
        except Exception:
            continue
    if acc is None or count == 0:
        raise ValueError("No valid images loaded")
    acc /= float(count)
    acc = np.clip(acc, 0, 255).astype(np.uint8)
    return Image.fromarray(acc, mode="RGB")


SUPPORTED_METHODS = {
    "pixel_mean": method_pixel_mean,  # legacy internal
    # Use shared implementations too
    **METHOD_TO_FUNC,
}


@dataclass
class Task:
    mint: str
    image_paths: List[Path]
    method: str
    size: Tuple[int, int]
    out_dir: Path


def _process_task(task: Task) -> Tuple[str, str, Path, int]:
    func = SUPPORTED_METHODS[task.method]
    img = func(task.image_paths, task.size)
    task.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = task.out_dir / f"{task.mint}.jpg"
    img.save(out_path, format="JPEG", quality=90)
    return (task.mint, task.method, out_path, len(task.image_paths))


def main():
    parser = argparse.ArgumentParser(description="Precompute average images per mint.")
    parser.add_argument("--method", default="all", choices=["all"] + list(SUPPORTED_METHODS.keys()), help="Aggregation method to use or 'all' for every method")
    parser.add_argument("--nmf-parts", type=int, default=16, help="Number of NMF components for nmf_parts")
    parser.add_argument("--nmf-l1", type=float, default=0.0, help="L1 ratio for NMF sparsity (0..1)")
    parser.add_argument("--nmf-iters", type=int, default=300, help="Max iterations for NMF")
    parser.add_argument("--width", type=int, default=256, help="Target width")
    parser.add_argument("--height", type=int, default=256, help="Target height")
    parser.add_argument("--max-per-mint", type=int, default=100, help="Limit images per mint for speed")
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1), help="Parallel workers")
    parser.add_argument("--mints", nargs="*", help="Optional subset of mint names to process")
    args = parser.parse_args()

    size = (args.width, args.height)
    mint_index = list_mints_with_images(MINTS_DIR)

    if args.mints:
        mint_index = {k: v for k, v in mint_index.items() if k in set(args.mints)}

    methods = list(SUPPORTED_METHODS.keys()) if args.method == "all" else [args.method]

    tasks: List[Task] = []
    for method in methods:
        out_dir = OUTPUT_ROOT / method
        for mint, paths in mint_index.items():
            tasks.append(Task(mint=mint, image_paths=paths[: args.max_per_mint], method=method, size=size, out_dir=out_dir))

    results: List[Tuple[str, str, Path, int]] = []
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            for res in pool.imap_unordered(_process_task, tasks):
                results.append(res)
    else:
        for t in tasks:
            results.append(_process_task(t))

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_ROOT / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mint", "method", "image_path", "num_inputs"])
        for mint, method, path, count in sorted(results, key=lambda x: x[0]):
            writer.writerow([mint, method, str(path), count])

    print(f"Wrote {len(results)} results to {manifest_path}")


if __name__ == "__main__":
    main()


