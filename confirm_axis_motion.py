"""Merge frozen feature shards or score the prespecified confirmation criteria."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from train_level0 import CONTEXT


def merge(args):
    parts = [torch.load(path, mmap=True, weights_only=True) for path in args.shards]
    meta = {key: parts[0][key] for key in ("backbone", "revision")}
    videos = [video for part in parts for video in part["videos"]]
    manifest = json.loads(args.manifest.read_text())
    if Counter(videos) != {name: row["clips"] for name, row in manifest.items() if row["clips"]}:
        raise ValueError("feature shard videos and clip counts must match the screened manifest")
    for part in parts:
        if any(part[key] != val for key, val in meta.items()):
            raise ValueError("feature shards must share the frozen backbone and revision")
    data = {**meta, "videos": videos}
    for key in ("features", "centers"):
        data[key] = torch.cat([part[key] for part in parts])
    with args.output.open("xb") as handle:
        torch.save(data, handle)


def paired_intervals(report, plan):
    videos = report["test_videos"]
    arms = list(report["seeds"].values())
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = plan["bootstrap_draws"]
    seeds = rng.integers(len(arms), size=(draws, len(arms), 1))
    sources = rng.integers(len(videos), size=(draws, 1, len(videos)))
    index = plan["frame"] - CONTEXT - 1
    comparisons = {}
    for label, (arm, method) in zip(plan["comparisons"],
                                    (("speed_aware", "copy"), ("no_straightening", "level1"))):
        comparisons[label] = {}
        for metric in plan["endpoints"]:
            actual = np.array([[seed["speed_aware"]["forecasts"]["level1"]["per_video"][video][metric][index]
                                for video in videos] for seed in arms])
            baseline = np.array([[seed[arm]["forecasts"][method]["per_video"][video][metric][index]
                                  for video in videos] for seed in arms])
            delta = actual - baseline
            bootstrap = delta[seeds, sources].mean(axis=(1, 2))
            comparisons[label][metric] = {
                "straightened": float(actual.mean()),
                "baseline": float(baseline.mean()),
                "paired_difference": float(delta.mean()),
                "interval": np.quantile(bootstrap, plan["interval"]).tolist(),
                "videos_improved": int((delta.mean(axis=0) < 0).sum()),
            }
    return comparisons


def confirm(args):
    plan = json.loads(args.plan.read_text())
    lock_path = Path(plan["selection"])
    lock = json.loads(lock_path.read_text())
    report = json.loads(args.test_report.read_text())
    if not (lock_path.stat().st_mtime_ns <= args.plan.stat().st_mtime_ns
            < args.cache.stat().st_mtime_ns < args.test_report.stat().st_mtime_ns):
        raise ValueError("model selection and confirmation plan must precede feature extraction and scoring")
    if report["selection"] != lock["selected"] or not (report["frozen_heads"] and lock["frozen_heads"]):
        raise ValueError("the holdout must score the unchanged locked frozen pair")
    if set(report["test_videos"]) & set(lock["train_videos"] + lock["probe_videos"] + lock["validation_videos"]):
        raise ValueError("holdout videos must be disjoint from development data")
    gates = {
        "enough_videos": len(report["test_videos"]) >= plan["minimum_holdout_videos"],
        "whole_trajectory_motion": report["decoded_motion_requirement"]["met"],
        "whole_trajectory_geometry": report["velocity_requirement"]["met"],
        "routed_motion_and_geometry": report["directional_requirement"]["directional_eligible"],
    }
    comparisons = paired_intervals(report, plan)
    success = all(gates.values()) and all(metric["interval"][1] < 0 for comparator in comparisons.values()
                                         for metric in comparator.values())
    result = {"plan": str(args.plan), "test_report": str(args.test_report),
              "test_videos": len(report["test_videos"]), "test_clips": report["test_clips"],
              "gates": gates, "comparisons": comparisons, "success": success}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    combine = commands.add_parser("merge")
    combine.add_argument("manifest", type=Path)
    combine.add_argument("output", type=Path)
    combine.add_argument("shards", type=Path, nargs="+")
    combine.set_defaults(run=merge)
    score = commands.add_parser("confirm")
    score.add_argument("plan", type=Path)
    score.add_argument("cache", type=Path)
    score.add_argument("test_report", type=Path)
    score.add_argument("output", type=Path)
    score.set_defaults(run=confirm)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
