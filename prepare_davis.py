"""Build video-disjoint forecasting clips from the DAVIS 2017 480p archive."""

import argparse
import io
import json
import random
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image
import torch

from prepare_vot import download
from train_level0 import FRAMES, SIZE


ARCHIVE = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
FRAME_STEP = 3


def read_video(archive, root, name, stride, rng, frame_step=FRAME_STEP):
    image_prefix = f"{root}/JPEGImages/480p/{name}/"
    mask_prefix = f"{root}/Annotations/480p/{name}/"
    frames = sorted(path for path in archive.namelist() if path.startswith(image_prefix) and path.endswith(".jpg"))
    masks = sorted(path for path in archive.namelist() if path.startswith(mask_prefix) and path.endswith(".png"))
    if not frames or [Path(path).stem for path in frames] != [Path(path).stem for path in masks]:
        raise ValueError(f"unaligned DAVIS frames and masks for {name}")
    boxes = []
    for index, path in enumerate(masks):
        with Image.open(io.BytesIO(archive.read(path))) as mask:
            labels = np.asarray(mask)
        if index == 0:
            counts = np.bincount(labels.ravel(), minlength=256)
            if not counts[1:255].any():
                raise ValueError(f"no foreground in first DAVIS frame for {name}")
            object_id = counts[1:255].argmax() + 1
        y, x = np.where(labels == object_id)
        boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1) if x.size else None)
    return crop_track(archive, frames, boxes, stride, rng, frame_step)


def crop_track(archive, frames, boxes, stride, rng, frame_step):
    offsets = np.arange(FRAMES) * frame_step
    clips, centers = [], []
    for start in range(0, len(frames) - offsets[-1], stride):
        indexes = start + offsets
        window = [boxes[i] for i in indexes]
        if any(box is None for box in window):
            continue
        window = np.asarray(window)
        points = (window[:, :2] + window[:, 2:]) / 2
        side = max(64, 5 * max(window[0, 2:] - window[0, :2]))
        origin = points[0] + side * (np.array([rng.uniform(-0.1, 0.1) for _ in range(2)]) - 0.5)
        crop = (*origin, *(origin + side))
        images = []
        for i in indexes:
            with Image.open(io.BytesIO(archive.read(frames[i]))) as frame:
                image = frame.convert("RGB").transform(
                    (256, 256), Image.Transform.EXTENT, crop, Image.Resampling.BILINEAR
                )
                images.append(np.asarray(image))
        clips.append(images)
        centers.append((points - origin) * (SIZE / side))
    if not clips:
        return None
    return torch.from_numpy(np.asarray(clips)).permute(0, 1, 4, 2, 3), torch.tensor(np.asarray(centers)).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test", action="store_true", help="Prepare only the reserved official validation videos")
    parser.add_argument("--frame-step", type=int, default=FRAME_STEP)
    args = parser.parse_args()
    if args.frame_step < 1:
        parser.error("frame-step must be positive")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    if not is_zipfile(args.archive):
        download(ARCHIVE, args.archive)
    rng = random.Random(73027)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.archive) as archive:
        train_list, = [path for path in archive.namelist() if path.endswith("/ImageSets/2017/train.txt")]
        root = train_list.removesuffix("/ImageSets/2017/train.txt")
        train = sorted(archive.read(train_list).decode().split())
        test = sorted(archive.read(f"{root}/ImageSets/2017/val.txt").decode().split())
        if len(train) != 60 or len(test) != 30 or len(set(train + test)) != 90:
            raise ValueError("unexpected DAVIS official split")
        rng.shuffle(train)
        groups = (("test", test, 8),) if args.test else (
            ("train", train[:40], 4), ("probe", train[40:50], 8), ("validation", train[50:], 8)
        )
        counts = {}
        for split, group, stride in groups:
            images, centers, videos = [], [], []
            counts[split] = {}
            for name in group:
                prepared = read_video(archive, root, name, stride, rng, args.frame_step)
                if prepared is None:
                    counts[split][name] = 0
                    print(split, name, "no complete visible track", flush=True)
                    continue
                clips, points = prepared
                images.append(clips)
                centers.append(points)
                videos.extend([name] * len(clips))
                counts[split][name] = len(clips)
                print(split, name, len(clips), flush=True)
            torch.save({"images": torch.cat(images), "centers": torch.cat(centers), "videos": videos},
                       args.output / f"{split}.pt")
    (args.output / "manifest.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
