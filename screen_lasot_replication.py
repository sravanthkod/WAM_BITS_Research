"""Lock the preregistered LaSOT cohort using annotations and thumbnails only."""

import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import aiohttp
import fsspec
from huggingface_hub import get_token
import numpy as np

from motion_experiment import dump
from prepare_segtrack import potential_overlaps, reference_videos, thumbnail_features
from prepare_vot import annotated_starts
from train_level0 import FRAMES


def lasot_track(archive, sequence):
    files = [name for name in archive.namelist() if sequence in PurePosixPath(name).parts]
    frames = sorted(name for name in files if name.lower().endswith(".jpg"))

    def annotation(basename):
        path, = (name for name in files if PurePosixPath(name).name == basename)
        return np.loadtxt(BytesIO(archive.read(path)), delimiter=",")

    boxes = annotation("groundtruth.txt").reshape(-1, 4)
    hidden = annotation("full_occlusion.txt").reshape(-1)
    outside = annotation("out_of_view.txt").reshape(-1)
    if not (len(boxes) == len(hidden) == len(outside) == len(frames)):
        raise ValueError(f"{sequence}: annotation and JPEG counts differ")
    if [int(PurePosixPath(name).stem) for name in frames] != list(range(1, len(frames) + 1)):
        raise ValueError(f"{sequence}: JPEG numbering differs from annotation order")
    if not (np.isin(hidden, (0, 1)).all() and np.isin(outside, (0, 1)).all()):
        raise ValueError(f"{sequence}: invalid absence flags")
    boxes[(hidden != 0) | (outside != 0) | ~np.isfinite(boxes).all(axis=1)] = 0
    return frames, boxes


def archive_filesystem():
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rate = 12 if token else 7
    next_request = 0.0
    resume = 0.0
    lock = asyncio.Lock()
    trace = aiohttp.TraceConfig()

    async def start_request(session, context, params):
        nonlocal next_request
        loop = asyncio.get_running_loop()
        async with lock:
            while (delay := max(next_request, resume) - loop.time()) > 0:
                await asyncio.sleep(delay)
            next_request = loop.time() + 1 / rate

    async def finish_request(session, context, params):
        nonlocal resume
        if params.response.status == 429:
            retry = int(params.response.headers.get("Retry-After", "60"))
            resume = max(resume, asyncio.get_running_loop().time() + retry + 1)

    trace.on_request_start.append(start_request)
    trace.on_request_end.append(finish_request)

    async def client(**kwargs):
        return aiohttp.ClientSession(trace_configs=[trace], **kwargs)

    return fsspec.filesystem("http", headers=headers, get_client=client)


def stage_category(fs, url, sequences, offsets, stride, cache):
    pending = [sequence for sequence in sequences if not (cache / f"{sequence}.npz").exists()]
    if not pending:
        return
    with fs.open(url, "rb", block_size=256 * 1024) as f, ZipFile(f) as archive:
        for sequence in pending:
            frames, boxes = lasot_track(archive, sequence)
            starts = annotated_starts(boxes, offsets, stride)
            signatures = thumbnail_features(archive, frames) if starts else np.empty((0, 256))
            dest = cache / f"{sequence}.npz"
            temp = dest.with_suffix(".partial")
            with temp.open("wb") as handle:
                np.savez(handle, clips=len(starts), signatures=signatures)
            temp.replace(dest)
    print(f"Screening inputs staged: {url.rsplit('/', 1)[-1]} ({len(pending)} videos)", flush=True)


def stage_with_retry(fs, url, sequences, offsets, stride, cache):
    for attempt in range(4):
        try:
            stage_category(fs, url, sequences, offsets, stride, cache)
            return
        except (OSError, aiohttp.ClientError) as error:
            cause = error.__cause__ or error
            status = getattr(cause, "status", 0)
            if attempt == 3 or (status not in (429, 500, 502, 503, 504)
                                and not isinstance(cause, (TimeoutError, aiohttp.ClientConnectionError))):
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    prior = json.loads(Path(plan["inference_protocol"]).read_text())
    holdout = plan["holdout"]
    with Path(holdout["ordered_candidate_manifest"]).open() as handle:
        candidates = list(csv.DictReader(handle, delimiter="\t"))
    ids = [row["sequence"] for row in candidates]
    assert ids == sorted(set(ids), key=lambda name: (sha256(f"world-equation-replication-v1:{name}".encode())
                                                    .hexdigest(), name))
    assert [int(row["rank"]) for row in candidates] == list(range(1, len(ids) + 1))
    for entry in holdout["candidates"]:
        group = sorted(row["sequence"] for row in candidates if row["repository"] == entry["archive_repository"]
                       and row["revision"] == entry["archive_revision"])
        digest = sha256(("\n".join(group) + "\n").encode()).hexdigest()
        assert len(group) == entry["sequences"] and digest == entry["sorted_ids_sha256"]

    grouped = defaultdict(list)
    for row in candidates:
        category = row["sequence"].rsplit("-", 1)[0]
        url = f"https://huggingface.co/datasets/{row['repository']}/resolve/{row['revision']}/{category}.zip"
        grouped[url].append(row["sequence"])
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "screen-inputs"
    cache.mkdir(exist_ok=True)
    offsets = np.arange(FRAMES) * prior["frame_step"]
    fs = archive_filesystem()
    with ThreadPoolExecutor(20) as pool:
        jobs = [pool.submit(stage_with_retry, fs, url, seqs, offsets, prior["window_stride"], cache)
                for url, seqs in grouped.items()]
        for job in jobs:
            job.result()

    sources = prior["sources"]
    refs = reference_videos(*(Path(sources[k]) for k in ("vot", "davis", "segtrack")))
    for dirname in [*sources["additional"], "runs/vot_lt_confirmation_source"]:
        for path in sorted(Path(dirname).glob("*-color.zip")):
            with ZipFile(path) as archive:
                frames = sorted(name for name in archive.namelist() if name.lower().endswith(".jpg"))
                refs[f"{Path(dirname).name}/{path.stem.removesuffix('-color')}"] = thumbnail_features(archive, frames)

    screened, accepted = [], []
    for row in candidates:
        sequence = row["sequence"]
        with np.load(cache / f"{sequence}.npz", allow_pickle=False) as data:
            clips, signatures = int(data["clips"]), data["signatures"]
        overlap = potential_overlaps(sequence, signatures, refs) if clips else []
        if clips and not overlap:
            refs[f"LaSOT/{sequence}"] = signatures
            accepted.append(row | {"clips": clips})
        else:
            screened.append(row | {"clips": clips, "potential_overlap": overlap})
        if len(accepted) == plan["holdout_videos"]:
            break

    result = {"locked": len(accepted) == plan["holdout_videos"], "accepted": accepted, "excluded": screened}
    dump(args.output / "holdout_manifest.json", result)
    print(f"{len(accepted)} accepted videos, {len(screened)} exclusions, "
          f"{sum(row['clips'] for row in accepted)} eligible windows; locked={result['locked']}", flush=True)


if __name__ == "__main__":
    main()
