"""Prepare a small, video-disjoint VOT-ST2020 benchmark from the official archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import random
from pathlib import Path
import subprocess
from urllib.parse import urljoin
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image
import torch

from train_level0 import FRAMES, SIZE


MANIFEST = "https://data.votchallenge.net/vot2020/shortterm/description.json"


def download(url, path):
    partial = path.with_suffix(".partial")
    command = ["curl", "-fsSL", "--continue-at", "-", "--connect-timeout", "15", "--max-time", "150",
               url, "-o", str(partial)]
    # Restart curl between retries so it resumes from the newest byte offset.
    for _ in range(4):
        attempt = subprocess.run(command)
        if attempt.returncode == 0 or (path.suffix == ".zip" and is_zipfile(partial)):
            partial.replace(path)
            return
    attempt.check_returncode()


def get_sequences(root, subset):
    root.mkdir(parents=True, exist_ok=True)
    filename, first, last = {
        "original": ("manifest.json", 0, 36),
        "motion": ("motion_manifest.json", 36, 52),
        "level1": ("level1_manifest.json", 52, 60),
    }[subset]
    manifest = root / filename
    if not manifest.exists():
        original = root / "description.json"
        if not original.exists():
            download(MANIFEST, original)
        sequences = json.loads(original.read_text())["sequences"]
        sequences.sort(key=lambda s: (s["channels"]["color"]["compressed"], s["name"]))
        manifest.write_text(json.dumps(sequences[first:last], indent=2) + "\n")
    sequences = json.loads(manifest.read_text())
    if len(sequences) != last - first or len({sequence["name"] for sequence in sequences}) != len(sequences):
        raise ValueError(f"expected {last - first} distinct sequences")

    fetch_archives(root, sequences, MANIFEST)
    return sequences


def fetch_archives(root, sequences, manifest):
    def get_archives(sequence):
        for kind, archive in (("annotations", sequence["annotations"]), ("color", sequence["channels"]["color"])):
            path = root / f"{sequence['name']}-{kind}.zip"
            if not is_zipfile(path):
                download(urljoin(manifest, archive["url"]), path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(get_archives, sequences))


def video_boxes(root, name):
    with ZipFile(root / f"{name}-annotations.zip") as annotations:
        rows = annotations.read("groundtruth.txt").decode().splitlines()
    boxes = []
    for row in rows:
        if row.startswith("m"):
            boxes.append(tuple(map(int, row[1:].split(",", 4)[:4])))
        elif row.strip() in {"", "0", "1", "2"}:
            boxes.append((0, 0, 0, 0))
        elif row.count(",") == 3:
            box = tuple(map(float, row.split(",")))
            boxes.append(box if np.isfinite(box).all() else (0, 0, 0, 0))
        else:
            raise ValueError(f"Unexpected annotation format in {name}")
    return np.array(boxes)


def annotated_starts(boxes, offsets, stride):
    return [start for start in range(0, len(boxes) - offsets[-1], stride)
            if not (boxes[start + offsets, 2:] <= 0).any()]


def load_video(root, sequence, stride, rng, rgb=False, frame_step=3):
    name = sequence["name"]
    boxes = video_boxes(root, name)
    if int(sequence["fps"]) != 30:
        raise ValueError(f"{name}: expected 30 fps")
    with ZipFile(root / f"{name}-color.zip") as archive:
        frames = sorted(entry for entry in archive.namelist() if entry.lower().endswith(".jpg"))
        return crop_video(archive, frames, boxes, name, stride, rng, rgb, frame_step)


def crop_video(archive, frames, boxes, name, stride, rng, rgb=False, frame_step=3):
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    clips, labels = [], []
    offsets = np.arange(FRAMES) * frame_step
    mode, image_size = ("RGB", 256) if rgb else ("L", SIZE)
    if len(frames) != len(boxes):
        raise ValueError(f"{name}: {len(frames)} images, {len(boxes)} annotations")
    for start in annotated_starts(boxes, offsets, stride):
        indexes = start + offsets
        # All crop coordinates come from the first observed box and seeded spatial jitter.
        side = max(64, 5 * max(boxes[start, 2:]))
        cx, cy = (centers[start] + side * np.array([rng.uniform(-0.1, 0.1) for _ in range(2)]))
        left, top = cx - side / 2, cy - side / 2
        crop = (left, top, left + side, top + side)
        clip = []
        for index in indexes:
            with Image.open(io.BytesIO(archive.read(frames[index]))) as frame:
                image = frame.convert(mode).transform(
                    (image_size, image_size), Image.Transform.EXTENT, crop, Image.Resampling.BILINEAR
                )
            clip.append(np.asarray(image))
        clips.append(clip)
        labels.append((centers[indexes] - [left, top]) * (SIZE / side))
    if not clips:
        raise ValueError(f"{name} has no valid annotated windows")
    images = torch.from_numpy(np.asarray(clips))
    images = images.permute(0, 1, 4, 2, 3) if rgb else images[:, :, None]
    return images, torch.tensor(np.asarray(labels)).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rgb", action="store_true", help="256×256 RGB inputs; keep labels in 32×32 crop units")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--motion-holdout", dest="subset", action="store_const", const="motion",
                        help="Prepare 8 validation and 8 new test videos")
    subset.add_argument("--level1-holdout", dest="subset", action="store_const", const="level1",
                        help="Prepare the final 8 previously unused test videos")
    parser.set_defaults(subset="original")
    args = parser.parse_args()
    sequences = get_sequences(args.source, args.subset)
    rng = random.Random({"original": 101, "motion": 220314, "level1": 520124}[args.subset])
    rng.shuffle(sequences)
    args.output.mkdir(parents=True, exist_ok=False)
    groups = {
        "original": (("train", sequences[:24], 4), ("probe", sequences[24:30], 8), ("test", sequences[30:], 8)),
        "motion": (("validation", sequences[:8], 8), ("test", sequences[8:], 8)),
        "level1": (("test", sequences, 8),),
    }[args.subset]
    for split, group, stride in groups:
        images, centers, names = [], [], []
        for sequence in group:
            frames, center = load_video(args.source, sequence, stride, rng, args.rgb)
            images.append(frames)
            centers.append(center)
            names.extend([sequence["name"]] * len(frames))
            print(f"{split} {sequence['name']}: {len(frames)} clips", flush=True)
        torch.save({"images": torch.cat(images), "centers": torch.cat(centers), "videos": names},
                   args.output / f"{split}.pt")


if __name__ == "__main__":
    main()
