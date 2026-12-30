"""Develop a matched routed-motion anchor on the existing DAVIS split."""

import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from level1_operator import VelocityLevel1
from motion_experiment import TRAIN_MOTION_FLOOR, dump, endpoint
from run_axis_motion_replication import fit, gate_summary, state
from train_level0 import fit_probe, line_weights
from train_vjepa import DYNAMICS, apply_projection, evaluate, load_splits, train_head


def develop(args, plan, lock, seeds):
    if not 0 <= args.shard < plan["gpu_limit"]:
        raise ValueError("invalid GPU shard")
    recipe = plan["training"]
    source = Path(recipe["development_features"])
    raw = load_splits(source, source / "validation.pt")
    for split, key in (("train", "train_videos"), ("probe", "probe_videos"), ("test", "validation_videos")):
        if sorted(set(raw[split]["videos"])) != lock[key]:
            raise ValueError(f"unexpected videos for {split}")
    pca = torch.load(Path(lock["runs"][0]) / "projection.pt", weights_only=True)
    splits = apply_projection(raw, pca, "cuda")
    weights = line_weights("cuda")
    guard = None
    if recipe.get("forecast_guard", False):
        training = splits["train"]
        guard = (training["centers"], *fit_probe(training["features"], training["centers"]))
    args.output.mkdir(parents=True, exist_ok=True)
    projection = args.output / f"projection-{args.shard}.pt"
    if not projection.exists():
        torch.save(pca, projection)
    torch.testing.assert_close(torch.load(projection, weights_only=True), pca, rtol=0, atol=0)
    arms = {"matched": {"velocity": 0, "observed_only": False}, **plan["candidates"]}
    for seed in seeds[args.shard::plan["gpu_limit"]]:
        dest = args.output / str(seed)
        if dest.exists():
            if json.loads((dest / "validation.json").read_text())["seed"] != seed:
                raise ValueError(f"invalid completed seed: {dest}")
            continue
        print(f"Seed {seed}: original warm start and shared calibrated adapter", flush=True)
        warm = state(*fit(splits, weights, seed, plan, lock, 0))
        stage = lock | {"steps": recipe["shared_anchor_updates"]}
        anchor = state(*fit(splits, weights, seed, plan, stage, 0, warm))
        scores = {}
        with TemporaryDirectory(prefix=f".{seed}-", dir=args.output) as temporary:
            folder = Path(temporary)
            (folder / "projection.pt").symlink_to(f"../{projection.name}")
            torch.save(anchor, folder / "anchor.pt")
            for name, settings in arms.items():
                torch.manual_seed(seed)
                op = VelocityLevel1(DYNAMICS, lock["selected"]["rank"]).cuda()
                trend_strength = settings.get("trend_strength", 0)
                enc, dec = train_head(
                    splits["train"]["features"], weights, seed, recipe["paired_updates"], 0,
                    motion_weight=recipe["global_motion_weight"], operator=op,
                    velocity_weight=settings["velocity"], decoded_motion_floor=TRAIN_MOTION_FLOOR,
                    causal=True, directional=True, frozen_heads=anchor,
                    directional_motion_weight=recipe["routed_motion_weight_both_arms"],
                    calibrate_routed_motion=True, anchor_routed_motion=recipe["relative_anchor_weight"],
                    observed_velocity_loss=settings["observed_only"], learning_rate=recipe["paired_learning_rate"],
                    adapt_warm_operator=recipe.get("adapt_warm_operator", False),
                    forecast_guard=guard,
                    guard_step_ratio=settings.get("guard_step_ratio", 0),
                    trend_strength=trend_strength,
                    signed_teacher_velocity=settings.get("signed_teacher_velocity", False),
                    high_frequency_straightening=settings.get("high_frequency_straightening", False),
                    per_route_anchor_weight=recipe.get("per_route_anchor_weight", 0),
                )
                saved = state(enc, dec, op)
                torch.testing.assert_close(saved["decoder"], anchor["decoder"], rtol=0, atol=0)
                if not recipe.get("adapt_warm_operator", False):
                    torch.testing.assert_close(saved["operator"], anchor["operator"], rtol=0, atol=0)
                torch.save(saved, folder / f"{name}.pt")
                scores[name], _ = evaluate(splits, weights, enc, dec, operator=op, controls=True,
                                           directional=True, trend_strength=trend_strength)
                if settings.get("guard_step_ratio"):
                    scores[name]["guarded_steps_accepted"] = enc.guarded_steps_accepted
                print(seed, name, "frame-12 development", endpoint(scores[name], "level1"), flush=True)
            dump(folder / "validation.json", {"seed": seed, "scores": scores})
            folder.rename(dest)


def analyze(args, plan, lock, seeds):
    records = [json.loads((args.output / str(seed) / "validation.json").read_text()) for seed in seeds]
    assert [row["seed"] for row in records] == seeds
    baseline = [row["scores"]["matched"] for row in records]
    control = list(map(mean, zip(*(endpoint(row, "level1") for row in baseline))))
    findings = {}
    for name in plan["candidates"]:
        arm = [row["scores"][name] for row in records]
        gates = gate_summary(list(zip(arm, baseline)), lock)
        straight = list(map(mean, zip(*(endpoint(row, "level1") for row in arm))))
        copy = list(map(mean, zip(*(endpoint(row, "copy") for row in arm))))
        ratios = [a / b for a, b in zip(straight, control)]
        findings[name] = gates | {"frame12": straight, "copy_frame12": copy, "ratios_vs_matched": ratios,
                                  "eligible": gates["validation_passed"] and max(ratios) < 1}
        print(name, "gates", gates["validation_passed"], "minimum routed motion",
              gates["min_directional_motion_vs_ablation"], "frame-12", straight, "ratios", ratios, flush=True)
    eligible = [name for name, row in findings.items() if row["eligible"]]
    picked = min(eligible, key=lambda name: max(findings[name]["ratios_vs_matched"])) if eligible else None
    dump(args.output / "development_summary.json",
         {"seeds": seeds, "matched_frame12": control, "candidates": findings, "selected": picked})
    print("Matched frame-12 development:", control, "; eligible candidate:", picked, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    lock = json.loads(Path(plan["locked_recipe"]).read_text())
    seeds = list(range(plan["first_seed"], plan["last_seed_inclusive"] + 1))
    (analyze if args.shard is None else develop)(args, plan, lock, seeds)


if __name__ == "__main__":
    main()
