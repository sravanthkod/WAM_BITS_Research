"""Prepare SegTrack v2 holdout windows, excluding potential reused footage."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from prepare_davis import crop_track


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def thumbnail_features(archive, frames):
    thumbnails = []
    for index in np.linspace(0, len(frames) - 1, min(len(frames), 24)).astype(int):
        with Image.open(io.BytesIO(archive.read(frames[index]))) as image:
            pixels = np.asarray(image.convert("L").resize((16, 16), Image.Resampling.BILINEAR),
                                dtype=np.float32).flatten()
        centered = pixels - pixels.mean()
        thumbnails.append(centered / max(float(np.linalg.norm(centered)), 1e-6))
    return np.stack(thumbnails)


def reference_videos(vot, davis, segtrack=None):
    def image_files(names):
        return sorted(path for path in names if Path(path).suffix.lower() in IMAGE_SUFFIXES)

    reference = {}
    for path in sorted(vot.glob("*-color.zip")):
        with ZipFile(path) as archive:
            reference["VOT/" + path.stem.removesuffix("-color")] = thumbnail_features(
                archive, image_files(archive.namelist())
            )
    with ZipFile(davis) as archive:
        groups = defaultdict(list)
        for path in image_files(archive.namelist()):
            if path.startswith("DAVIS/JPEGImages/480p/"):
                groups[Path(path).parent.name].append(path)
        for name, frames in groups.items():
            reference[f"DAVIS/{name}"] = thumbnail_features(archive, frames)
    if len(reference) != 150:
        raise ValueError(f"expected all 60 VOT and 90 DAVIS source videos; found {len(reference)}")
    if segtrack is not None:
        with ZipFile(segtrack) as archive:
            groups = defaultdict(list)
            for path in image_files(archive.namelist()):
                parts = Path(path).parts
                if len(parts) >= 4 and parts[:2] == ("SegTrackv2", "JPEGImages"):
                    groups[parts[2]].append(path)
            for name, frames in groups.items():
                reference[f"SegTrack/{name}"] = thumbnail_features(archive, frames)
        if len(reference) != 164:
            raise ValueError(f"expected 14 SegTrack source videos; found {len(reference) - 150}")
    return reference


def potential_overlaps(name, signatures, reference):
    overlap = []
    for other, features in reference.items():
        matches = signatures @ features.T >= 0.985
        repeated = min(matches.any(axis=0).sum(), matches.any(axis=1).sum()) >= 3
        if name.casefold() == other.split("/")[1].casefold() or repeated:
            overlap.append(other)
    return overlap


def frame_id(path):
    return int(re.search(r"\d+$", Path(path).stem).group())


def target_boxes(archive, frames, masks):
    tracks = defaultdict(dict)
    for path in masks:
        tracks[str(Path(path).parent)][frame_id(path)] = path

    def mask_box(path):
        if path is None:
            return None, 0
        with Image.open(io.BytesIO(archive.read(path))) as image:
            red = np.asarray(image.convert("RGB"))[..., 0]
        y, x = np.where(red == 255)
        box = (x.min(), y.min(), x.max() + 1, y.max() + 1) if x.size else None
        return box, len(x)

    first = frame_id(frames[0])
    _, track = max((mask_box(masks_by_frame.get(first))[1], key) for key, masks_by_frame in tracks.items())
    return [mask_box(tracks[track].get(frame_id(frame)))[0] for frame in frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vot-source", type=Path, required=True)
    parser.add_argument("--davis-archive", type=Path, required=True)
    args = parser.parse_args()
    reference = reference_videos(args.vot_source, args.davis_archive)
    args.output.mkdir(parents=True, exist_ok=False)
    images, centers, videos, manifest = [], [], [], {}
    rng = random.Random(52403)
    with ZipFile(args.archive) as archive:
        frame_groups, mask_groups = defaultdict(list), defaultdict(list)
        for path in sorted(archive.namelist()):
            parts = Path(path).parts
            if len(parts) < 4 or parts[0] != "SegTrackv2" or Path(path).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if parts[1] == "JPEGImages":
                frame_groups[parts[2]].append(path)
            elif parts[1] == "GroundTruth":
                mask_groups[parts[2]].append(path)
        if len(frame_groups) != 14 or set(frame_groups) != set(mask_groups):
            raise ValueError("unexpected SegTrack v2 image and mask layout")
        for name, frames in frame_groups.items():
            frames.sort(key=frame_id)
            signatures = thumbnail_features(archive, frames)
            overlap = potential_overlaps(name, signatures, reference)
            if overlap:
                manifest[name] = {"clips": 0, "potential_overlap": overlap}
                print(name, "excluded: potential overlap", overlap, flush=True)
                continue
            boxes = target_boxes(archive, frames, mask_groups[name])
            prepared = crop_track(archive, frames, boxes, stride=4, rng=rng, frame_step=2)
            if prepared is None:
                manifest[name] = {"clips": 0, "reason": "no complete visible track"}
                print(name, "excluded: no complete visible track", flush=True)
                continue
            clips, points = prepared
            images.append(clips)
            centers.append(points)
            videos.extend([name] * len(clips))
            manifest[name] = {"clips": len(clips)}
            print(name, len(clips), "eligible clips", flush=True)
    torch.save({"images": torch.cat(images), "centers": torch.cat(centers), "videos": videos},
               args.output / "test.pt")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
