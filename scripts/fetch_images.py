"""Download only the images a split needs (COCO: the sampled instances' images, ~150 MB instead of
the 1 GB val2017 zip). Uses each loader's `ensure_image`, so files land where the loader reads
them (COCO: <data>/coco_val2017/val2017_samples/). Existing files are skipped; safe to rerun.

Usage: python scripts/fetch_images.py --config configs/p2_coco_box.yaml [--splits test]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from promptshift.config import load_config
from promptshift.data import get_dataset
from promptshift.paths import get_paths


def fetch_all(ds, ids: list[str], workers: int = 8, retries: int = 3) -> list[str]:
    """ensure_image for every id (in parallel); returns the ids that still failed."""

    def one(image_id: str) -> str | None:
        for attempt in range(retries):
            try:
                ds.ensure_image(image_id)
                return None
            except Exception as e:  # network hiccup: retry, then report
                if attempt == retries - 1:
                    print(f"failed {image_id}: {e}", flush=True)
                time.sleep(1 + attempt)
        return image_id

    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, res in enumerate(pool.map(one, ids), 1):
            if res is not None:
                failed.append(res)
            if k % 100 == 0 or k == len(ids):
                print(f"  {k}/{len(ids)} images ready", flush=True)
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=None, help="default: the config's split")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = get_paths(args.root).ensure()
    name = cfg["dataset"]
    ds = get_dataset(name, paths.data, cfg["data"], paths.splits / f"{name}.json")
    if not hasattr(ds, "ensure_image"):
        print(f"{name}: images come with the dataset download; nothing to fetch")
        return 0
    samples = sorted({i for s in args.splits or [cfg["split"]] for i in ds.ids(s)})
    by_file = {ds.image_path(i).name: i for i in samples}  # COCO: instances share images
    ids = sorted(by_file.values())
    print(f"{name}: {len(samples)} samples, {len(ids)} image files")
    failed = fetch_all(ds, ids, args.workers)
    if failed:
        print(f"{len(failed)} images failed; rerun this script")
        return 1
    print("all images present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
