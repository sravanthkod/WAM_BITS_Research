"""Prepare overlap-screened color holdouts from VOT 2022."""

import argparse
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

import torch

from prepare_segtrack import potential_overlaps, reference_videos, thumbnail_features
from prepare_vot import download, fetch_archives, load_video


MANIFEST = "https://data.votchallenge.net/vot2022/rgbd/description.json"
STS_MANIFEST = "https://data.votchallenge.net/vot2022/sts/description.json"


def get_sequences(source, start=0, count=20):
    source.mkdir(parents=True, exist_ok=True)
    selected = source / "manifest.json"
    if not selected.exists():
        original = source / "description.json"
        download(MANIFEST, original)
        rows = sorted(json.loads(original.read_text())["sequences"],
                      key=lambda row: (row["channels"]["color"]["compressed"], row["name"]))
        families = {}
        for row in rows:
            if int(row["fps"]) == 30 and row["length"] >= 50:
                family = re.sub(r"\d+$", "", row["name"].split("_")[0]).removesuffix("s")
                families.setdefault(family, row)
        selected.write_text(json.dumps(list(families.values())[start:start + count], indent=2) + "\n")
    sequences = json.loads(selected.read_text())
    if len(sequences) != count:
        raise ValueError(f"expected {count} RGB-D source sequences")
    fetch_archives(source, sequences, MANIFEST)
    return sequences


def get_sts_sequences(source, vot_source):
    source.mkdir(parents=True, exist_ok=True)
    selected = source / "manifest.json"
    previous = {
        row["name"] for name in ("manifest.json", "motion_manifest.json", "level1_manifest.json")
        for row in json.loads((vot_source / name).read_text())
    }
    if not selected.exists():
        original = source / "description.json"
        download(STS_MANIFEST, original)
        rows = json.loads(original.read_text())["sequences"]
        fresh = sorted((row for row in rows if row["name"] not in previous and int(row["fps"]) == 30),
                       key=lambda row: row["name"])
        selected.write_text(json.dumps(fresh, indent=2) + "\n")
    sequences = json.loads(selected.read_text())
    if len(sequences) != 8 or previous.intersection(row["name"] for row in sequences):
        raise ValueError("expected eight previously unused VOT2022 STS sequences")
    fetch_archives(source, sequences, STS_MANIFEST)
    return sequences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--vot-source", type=Path, required=True)
    parser.add_argument("--davis-archive", type=Path, required=True)
    parser.add_argument("--segtrack-archive", type=Path, required=True)
    parser.add_argument("--prior-rgbd-source", type=Path, action="append", default=[],
                        help="Screen against an earlier RGB-D cohort")
    parser.add_argument("--prior-sts-source", type=Path, help="Screen against the earlier STS cohort")
    parser.add_argument("--next-count", type=int, default=12, help="Number of new RGB-D families after the prior cohorts")
    parser.add_argument("--stride", type=int, default=8, help="Distance between window starts in source frames")
    parser.add_argument("--sts-extra", action="store_true", help="Use the new VOT2022 short-term sequences")
    args = parser.parse_args()
    if min(args.next_count, args.stride) < 1:
        parser.error("next-count and stride must be positive")
    reference = reference_videos(args.vot_source, args.davis_archive, args.segtrack_archive)
    prior_names = set()
    for source_index, prior in enumerate(args.prior_rgbd_source):
        previous = json.loads((prior / "manifest.json").read_text())
        for sequence in previous:
            name = sequence["name"]
            if name in prior_names:
                raise ValueError(f"earlier RGB-D cohorts repeat {name}")
            prior_names.add(name)
            with ZipFile(prior / f"{name}-color.zip") as archive:
                frames = sorted(path for path in archive.namelist() if path.lower().endswith(".jpg"))
                reference[f"RGBD-prior-{source_index}/{name}"] = thumbnail_features(archive, frames)
    if args.prior_sts_source is not None:
        for sequence in json.loads((args.prior_sts_source / "manifest.json").read_text()):
            name = sequence["name"]
            with ZipFile(args.prior_sts_source / f"{name}-color.zip") as archive:
                frames = sorted(path for path in archive.namelist() if path.lower().endswith(".jpg"))
                reference[f"STS-prior/{name}"] = thumbnail_features(archive, frames)
    if args.sts_extra:
        sequences = get_sts_sequences(args.source, args.vot_source)
    elif args.prior_rgbd_source:
        if len(prior_names) not in (20, 32, 40):
            raise ValueError("expected 20, 32, or 40 earlier RGB-D source sequences")
        sequences = get_sequences(args.source, start=len(prior_names), count=args.next_count)
        if prior_names.intersection(sequence["name"] for sequence in sequences):
            raise ValueError("fresh manifest overlaps prior RGB-D cohorts")
    else:
        sequences = get_sequences(args.source)
    args.output.mkdir(parents=True, exist_ok=False)
    images, centers, videos, manifest = [], [], [], {}
    rng = random.Random(2022864)
    for sequence in sequences:
        name = sequence["name"]
        with ZipFile(args.source / f"{name}-color.zip") as archive:
            frames = sorted(path for path in archive.namelist() if path.lower().endswith(".jpg"))
            signatures = thumbnail_features(archive, frames)
        overlap = potential_overlaps(name, signatures, reference)
        if overlap:
            manifest[name] = {"clips": 0, "potential_overlap": overlap}
            print(name, "excluded: potential overlap", overlap, flush=True)
            continue
        clips, points = load_video(args.source, sequence, args.stride, rng, rgb=True, frame_step=2)
        reference[f"RGBD/{name}"] = signatures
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
