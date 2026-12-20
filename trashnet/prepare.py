import argparse
import csv
import hashlib
import json
import random
import shutil
import tempfile
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .config import CLASSES, CLASS_COUNTS, DATA, MANIFEST, SEED

ARCHIVE_URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
ARCHIVE_SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def download_archive(path):
    if path.exists():
        return
    with tempfile.TemporaryDirectory(dir=DATA) as scratch:
        download = Path(scratch) / path.name
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as source, download.open("wb") as target:
            shutil.copyfileobj(source, target)
        verify_archive(download)
        download.replace(path)


def verify_archive(path):
    with path.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"The TrashNet archive does not match the original ZIP: {path}")


def extract_images(archive, images):
    if images.is_dir():
        return
    with tempfile.TemporaryDirectory(dir=DATA) as scratch:
        staged = Path(scratch) / images.name
        with zipfile.ZipFile(archive) as zipped:
            for item in zipped.infolist():
                parts = PurePosixPath(item.filename).parts
                if len(parts) != 3 or parts[0] != images.name or parts[1] not in CLASSES:
                    continue
                label, filename = parts[1:]
                if not filename.lower().endswith(".jpg") or "\\" in filename or ":" in filename:
                    continue
                output = staged / label / filename
                output.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(item) as source, output.open("xb") as target:
                    shutil.copyfileobj(source, target)
        counts = {label: len(list((staged / label).glob("*.jpg"))) for label in CLASSES}
        if counts != CLASS_COUNTS:
            raise ValueError(f"Unexpected count of images in the ZIP: {counts}")
        if not staged.resolve().is_relative_to(DATA.resolve()) or not images.resolve().is_relative_to(DATA.resolve()):
            raise ValueError("Image extraction must stay inside the project data folder.")
        try:
            staged.rename(images)
        except FileExistsError:
            if not images.is_dir():
                raise


def build_manifest(images, seed):
    rng = random.Random(seed)
    image_groups = defaultdict(list)
    for label in CLASSES:
        paths = sorted((images / label).glob("*.jpg"))
        if len(paths) != CLASS_COUNTS[label]:
            raise ValueError(f"Expected {CLASS_COUNTS[label]} {label} images, got {len(paths)}.")
        for path in paths:
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            image_groups[sha256].append({"path": path.relative_to(DATA).as_posix(), "label": label, "sha256": sha256})

    by_class = defaultdict(list)
    excluded = []
    for copies in image_groups.values():
        originals = {row["label"] for row in copies}
        if len(originals) > 1:
            excluded.extend({**row, "reason": "conflicting_label", "kept_path": ""} for row in copies)
        else:
            kept, *duplicates = copies
            by_class[kept["label"]].append(kept)
            excluded.extend({**row, "reason": "duplicate", "kept_path": kept["path"]} for row in duplicates)

    rows = []
    for examples in by_class.values():
        rng.shuffle(examples)
        counts = Counter()
        for row in examples:
            split = max(SPLIT_RATIOS, key=lambda name: SPLIT_RATIOS[name] * len(examples) - counts[name])
            counts[split] += 1
            rows.append({**row, "split": split})
    return sorted(rows, key=lambda row: (row["split"], row["label"], row["path"])), excluded


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        with staged.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def prepare(seed):
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / "dataset-resized.zip"
    images = DATA / "dataset-resized"
    download_archive(archive)
    verify_archive(archive)
    extract_images(archive, images)
    rows, excluded = build_manifest(images, seed)
    write_csv(MANIFEST, rows)
    write_csv(DATA / "excluded_images.csv", excluded, ("path", "label", "sha256", "reason", "kept_path"))
    summary = {
        "source": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256,
        "seed": seed,
        "original_images": sum(CLASS_COUNTS.values()),
        "images": len(rows),
        "excluded": dict(Counter(row["reason"] for row in excluded)),
        "classes": list(CLASSES),
        "counts": {name: dict(Counter(row["label"] for row in rows if row["split"] == name)) for name in SPLIT_RATIOS},
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} images: {dict(Counter(row['split'] for row in rows))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify and split the original TrashNet images.")
    parser.add_argument("--seed", type=int, default=SEED)
    prepare(parser.parse_args().seed)
