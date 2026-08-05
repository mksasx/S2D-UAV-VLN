#!/usr/bin/env python3
"""Convert xView GeoJSON horizontal boxes into DOTA quadrilateral annotations."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path


def slug(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value.lower())).strip("_")


def read_labels(path: Path) -> dict[int, str]:
    labels = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            identifier, name = line.split(":", 1)
            labels[int(identifier)] = slug(name)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: expected id:name") from error
    if not labels:
        raise ValueError(f"No class labels found in {path}")
    return labels


def parse_bounds(value) -> tuple[float, float, float, float] | None:
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    if len(values) != 4:
        return None
    x1, y1, x2, y2 = map(float, values)
    if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def link_or_copy(source: Path, destination: Path, copy_images: bool) -> None:
    if destination.exists():
        return
    if copy_images:
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--geojson", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--class-labels",
        type=Path,
        default=project_root / "configs/mmrotate/xview_class_labels.txt",
    )
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-images", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be in (0, 1)")

    labels = read_labels(args.class_labels)
    document = json.loads(args.geojson.read_text(encoding="utf-8"))
    features = document.get("features")
    if not isinstance(features, list):
        raise ValueError("xView annotation must be a GeoJSON FeatureCollection")
    annotations: dict[str, list[str]] = defaultdict(list)
    skipped = 0
    for feature in features:
        properties = feature.get("properties", {})
        image_id = str(properties.get("image_id", ""))
        class_id = int(properties.get("type_id", -1))
        bounds = parse_bounds(properties.get("bounds_imcoords"))
        if not image_id or class_id not in labels or bounds is None:
            skipped += 1
            continue
        x1, y1, x2, y2 = bounds
        annotations[image_id].append(
            f"{x1:g} {y1:g} {x2:g} {y1:g} {x2:g} {y2:g} {x1:g} {y2:g} "
            f"{labels[class_id]} 0"
        )

    image_paths = {
        path.name: path
        for pattern in ("*.tif", "*.tiff")
        for path in args.images.rglob(pattern)
    }
    usable = sorted(set(annotations) & set(image_paths))
    if len(usable) < 2:
        raise ValueError("Fewer than two annotated xView images were found")
    random.Random(args.seed).shuffle(usable)
    val_count = max(1, round(len(usable) * args.val_fraction))
    split_ids = {"val": set(usable[:val_count]), "train": set(usable[val_count:])}
    written_boxes = 0
    for split, identifiers in split_ids.items():
        image_dir = args.output / split / "images"
        annotation_dir = args.output / split / "annfiles"
        image_dir.mkdir(parents=True, exist_ok=True)
        annotation_dir.mkdir(parents=True, exist_ok=True)
        for identifier in sorted(identifiers):
            source = image_paths[identifier]
            destination = image_dir / (source.stem + ".tif")
            link_or_copy(source, destination, args.copy_images)
            lines = annotations[identifier]
            (annotation_dir / f"{source.stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            written_boxes += len(lines)
    print(
        json.dumps(
            {
                "train_images": len(split_ids["train"]),
                "val_images": len(split_ids["val"]),
                "boxes": written_boxes,
                "skipped_annotations": skipped,
                "output": str(args.output.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
