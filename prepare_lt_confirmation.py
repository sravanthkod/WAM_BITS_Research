"""Prepare the prespecified, overlap-screened VOT2022 LT confirmation holdout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
import torch

from prepare_segtrack import potential_overlaps, reference_videos, thumbnail_features
from prepare_vot import annotated_starts, download, fetch_archives, load_video, video_boxes
from train_level0 import FRAMES


def jpgs(archive):
    return sorted(path for path in archive.namelist() if path.lower().endswith(".jpg"))


def write_shard(source, output, shard, rows, state, stride, frame_step):
    rng = random.Random()
    rng.setstate(state)
    manifest = {}
    images, centers, videos = [], [], []
    for row in rows:
        name = row["name"]
        try:
            rgb, labels = load_video(source, row, stride, rng, rgb=True, frame_step=frame_step)
        except ValueError as error:
            if str(error) != f"{name} has no valid annotated windows":
                raise
            manifest[name] = {"clips": 0, "exclusion": "no valid annotated windows"}
            continue
        images.append(rgb)
        centers.append(labels)
        videos.extend([name] * len(rgb))
        manifest[name] = {"clips": len(rgb), "shard": shard}
        print(name, len(rgb), "eligible clips", flush=True)
    if videos:
        directory = output / str(shard)
        directory.mkdir()
        torch.save({"images": torch.cat(images), "centers": torch.cat(centers), "videos": videos},
                   directory / "test.pt")
    return manifest, rng.getstate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    groups = plan["sources"]
    refs = reference_videos(*(Path(groups[k]) for k in ("vot", "davis", "segtrack")))
    for dirname in groups["additional"]:
        directory = Path(dirname)
        for path in sorted(directory.glob("*-color.zip")):
            with ZipFile(path) as archive:
                name = path.stem.removesuffix("-color")
                refs[f"{directory.name}/{name}"] = thumbnail_features(archive, jpgs(archive))
    seen_names = {name.split("/", 1)[1].casefold() for name in refs}
    args.source.mkdir(parents=True, exist_ok=True)
    description = args.source / "description.json"
    if not description.exists():
        download(plan["benchmark"], description)
    rows = json.loads(description.read_text())["sequences"]
    eligible = sorted((row for row in rows if int(row["fps"]) == 30 and row["length"] >= 50
                       and row["channels"]["color"]["compressed"] <= plan["maximum_color_archive_bytes"]),
                      key=lambda row: (row["channels"]["color"]["compressed"], row["name"]))
    candidates = [row for row in eligible if row["name"].casefold() not in seen_names]
    assert len({row["name"].casefold() for row in eligible}) == len(eligible)
    (args.source / "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    archive_bytes = sum(row["channels"]["color"]["compressed"] for row in candidates)
    print(f"Fetching {len(candidates)} name-disjoint candidates ({archive_bytes / 1e9:.2f} GB)", flush=True)
    fetch_archives(args.source, candidates, plan["benchmark"])
    manifest = {row["name"]: {"clips": 0, "exclusion": "prior source name"} for row in eligible
                if row["name"].casefold() in seen_names}
    accepted = []
    for row in candidates:
        name = row["name"]
        with ZipFile(args.source / f"{name}-color.zip") as archive:
            signatures = thumbnail_features(archive, jpgs(archive))
        overlap = potential_overlaps(name, signatures, refs)
        if overlap:
            manifest[name] = {"clips": 0, "potential_overlap": overlap}
            print(name, "excluded:", overlap, flush=True)
        else:
            refs[f"VOT-LT/{name}"] = signatures
            accepted.append(row)
    print(f"{len(accepted)} videos passed the overlap screen", flush=True)

    rng = random.Random(plan["crop_seed"])
    frame_step, stride = plan["frame_step"], plan["window_stride"]
    offsets = np.arange(FRAMES) * frame_step
    args.output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(4) as pool:
        jobs = []
        for shard in range(4):
            rows = accepted[len(accepted) * shard // 4:len(accepted) * (shard + 1) // 4]
            job = pool.submit(write_shard, args.source, args.output, shard, rows, rng.getstate(), stride, frame_step)
            # Skip the two crop-jitter draws per valid window to preserve the serial crop stream.
            for row in rows:
                starts = annotated_starts(video_boxes(args.source, row["name"]), offsets, stride)
                for _ in range(2 * len(starts)):
                    rng.random()
            jobs.append((job, rng.getstate()))
        for job, expected_state in jobs:
            rows, state = job.result()
            assert state == expected_state
            manifest.update(rows)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
