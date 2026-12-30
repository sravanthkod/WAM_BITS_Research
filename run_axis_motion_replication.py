"""Train or validate the preregistered paired replication on the locked DAVIS split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from statistics import mean, median

import torch

from level1_operator import VelocityLevel1
from motion_experiment import TRAIN_MOTION_FLOOR, candidate, directional_gate, dump, endpoint
from train_level0 import line_weights
from train_vjepa import DYNAMICS, apply_projection, evaluate, load_splits, train_head


def fit(splits, weights, seed, plan, lock, velocity, initial=None):
    torch.manual_seed(seed)
    device = splits["train"]["features"].device
    operator = VelocityLevel1(DYNAMICS, lock["selected"]["rank"]).to(device)
    encoder, decoder = train_head(
        splits["train"]["features"], weights, seed, lock["steps"], 0,
        motion_weight=plan["training"]["global_motion_weight"], operator=operator,
        velocity_weight=velocity, decoded_motion_floor=TRAIN_MOTION_FLOOR,
        fixed_decoder_gauge=initial is None, causal=True, directional=initial is not None,
        directional_motion_weight=plan["training"]["routed_motion_weight_both_arms"] if initial else 0,
        frozen_heads=initial,
        calibrate_routed_motion=initial is not None and plan["training"].get("calibrate_routed_motion", False),
    )
    return encoder, decoder, operator


def state(encoder, decoder, operator):
    return {name: {key: tensor.detach().cpu() for key, tensor in module.state_dict().items()}
            for name, module in (("encoder", encoder), ("decoder", decoder), ("operator", operator))}


def train(args, plan, lock, seeds):
    if not 0 <= args.shard < plan["gpu_limit"]:
        raise ValueError("invalid GPU shard")
    source = Path(plan["training"]["development_features"])
    raw = load_splits(source, source / "validation.pt")
    for name, field in (("train", "train_videos"), ("probe", "probe_videos"), ("test", "validation_videos")):
        if sorted(set(raw[name]["videos"])) != lock[field]:
            raise ValueError(f"{name} source differs from the locked recipe")
    pca = torch.load(Path(lock["runs"][0]) / "projection.pt", weights_only=True)
    for run in lock["runs"][1:]:
        torch.testing.assert_close(torch.load(Path(run) / "projection.pt", weights_only=True), pca)
    device = "cuda"
    splits = apply_projection(raw, pca, device)
    weights = line_weights(device)
    projection = args.output / f"projection-{args.shard}.pt"
    if not projection.exists():
        torch.save(pca, projection)
    torch.testing.assert_close(torch.load(projection, weights_only=True), pca, rtol=0, atol=0)
    for seed in seeds[args.shard::plan["gpu_limit"]]:
        dest = args.output / str(seed)
        if dest.exists():
            if json.loads((dest / "validation.json").read_text())["seed"] != seed:
                raise ValueError(f"invalid completed seed folder: {dest}")
            continue
        if baseline := plan.get("development_warm_starts"):
            original = Path(baseline) / str(seed)
            torch.testing.assert_close(torch.load(original / "projection.pt", weights_only=True), pca, rtol=0, atol=0)
            if json.loads((original / "validation.json").read_text())["seed"] != seed:
                raise ValueError(f"development warm start has the wrong seed: {original}")
            initial = torch.load(original / "warm_start.pt", weights_only=True)
            print(f"Seed {seed}: reused shared development warm start", flush=True)
        else:
            print(f"Seed {seed}: training shared warm start", flush=True)
            initial = state(*fit(splits, weights, seed, plan, lock, 0))
        if not all(torch.isfinite(t).all() for block in initial.values() for t in block.values()):
            raise ValueError(f"non-finite warm start for seed {seed}")
        scores = {}
        with tempfile.TemporaryDirectory(prefix=f".{seed}-", dir=args.output) as temporary:
            folder = Path(temporary)
            (folder / "projection.pt").symlink_to(f"../{projection.name}")
            torch.save(initial, folder / "warm_start.pt")
            for arm, strength in plan["training"]["straightening_weight_by_arm"].items():
                modules = fit(splits, weights, seed, plan, lock, strength, initial)
                current = state(*modules)
                for block in ("operator", "decoder"):
                    torch.testing.assert_close(current[block], initial[block], rtol=0, atol=0)
                encoder, decoder, operator = modules
                scores[arm], _ = evaluate(splits, weights, encoder, decoder, controls=True,
                                          operator=operator, directional=True)
                key = candidate(lock["selected"]["motion"], strength, lock["selected"]["rank"], True)
                torch.save(current, folder / f"{key}.pt")
                print(seed, arm, "frame-12 validation", endpoint(scores[arm], "level1"), flush=True)
            dump(folder / "validation.json", {"seed": seed, "scores": scores})
            folder.rename(dest)


def validation_pairs(root, seeds):
    rows = {seed: json.loads((root / str(seed) / "validation.json").read_text()) for seed in seeds}
    if any(seed != row["seed"] for seed, row in rows.items()):
        raise ValueError("validation records do not match the registered seed IDs")
    return [(row["scores"]["straightened"], row["scores"]["matched"]) for row in rows.values()]


def gate_summary(pairs, lock):
    routes = directional_gate(pairs)
    minimum = min(a["decoded_context_motion_fraction"] for pair in pairs for a in pair)
    velocity = [a["full_history_velocity_change"] / b["full_history_velocity_change"] for a, b in pairs]
    passed = (minimum >= lock["eval_motion_floor"] and routes["directional_eligible"]
              and mean(velocity) <= lock["max_mean_velocity_ratio"] and max(velocity) < 1)
    return {
        "matched_seed_pairs": len(pairs), "validation_passed": passed,
        "min_validation_motion_fraction": minimum,
        "mean_velocity_ratio": mean(velocity), "max_velocity_ratio": max(velocity),
        **routes,
    }


def validate(args, plan, lock, seeds):
    pairs = validation_pairs(args.output, seeds)
    result = gate_summary(pairs, lock)
    if baseline := plan.get("development_warm_starts"):
        def compare(group):
            summary = gate_summary(group, lock)
            summary["routed_motion_ratios_by_seed"] = {
                seed: a["directional_decoded_motion_fraction"] / b["directional_decoded_motion_fraction"]
                for seed, (a, b) in zip(seeds, group)
            }
            summary["routed_motion_gate_failures"] = sum(
                ratio < lock["eval_motion_floor"] for ratio in summary["routed_motion_ratios_by_seed"].values()
            )
            summary["median_straightened_routed_motion_vs_teacher"] = median(
                a["directional_decoded_motion_fraction"] for a, _ in group
            )
            for label, arms in (("straightened", [a for a, _ in group]), ("matched", [b for _, b in group])):
                summary[label + "_frame12"] = list(map(mean, zip(*(endpoint(a, "level1") for a in arms))))
            summary["copy_frame12"] = list(map(mean, zip(*(endpoint(a, "copy") for a, _ in group))))
            return summary

        former = compare(validation_pairs(Path(baseline), seeds))
        new = compare(pairs)
        eligible = (new["validation_passed"] and new["routed_motion_gate_failures"] < former["routed_motion_gate_failures"]
                    and new["median_straightened_routed_motion_vs_teacher"] >=
                    former["median_straightened_routed_motion_vs_teacher"])
        dump(args.output / "development_comparison.json", {
            "previous": former, "calibrated": new, "eligible_for_fresh_replication": eligible,
        })
        print(json.dumps({"previous_routed_gate_failures": former["routed_motion_gate_failures"],
                          "calibrated_routed_gate_failures": new["routed_motion_gate_failures"],
                          "previous_min_routed_ratio": former["min_directional_motion_vs_ablation"],
                          "calibrated_min_routed_ratio": new["min_directional_motion_vs_ablation"],
                          "calibrated_validation_passed": new["validation_passed"],
                          "eligible_for_fresh_replication": eligible}, indent=2))
        return

    dump(args.output / "validation_summary.json", result)
    if result["validation_passed"]:
        # Re-use the ordinary holdout scorer with the already-locked penalty weight.
        selection = lock | {"runs": [str((args.output / str(s)).resolve()) for s in seeds]}
        if plan["training"].get("calibrate_routed_motion"):
            selection["calibrate_routed_motion"] = True
        dump(args.output / "selection.json", selection)
    print(json.dumps(result | {"directional_velocity_ratios": "see validation_summary.json"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int, help="Train this GPU shard; omit for complete-run validation")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    lock = json.loads(Path(plan["locked_recipe"]).read_text())
    holdout = plan.get("holdout", {})
    if manifest_path := holdout.get("locked_manifest"):
        raw = Path(manifest_path).read_bytes()
        manifest = json.loads(raw)
        if (sha256(raw).hexdigest() != holdout["locked_manifest_sha256"] or not manifest["locked"]
                or len(manifest["accepted"]) != plan["holdout_videos"]
                or sum(row["clips"] for row in manifest["accepted"]) != holdout["eligible_windows"]):
            raise ValueError("holdout manifest differs from the preregistration")
    seeds = list(range(plan["first_seed"], plan["last_seed_inclusive"] + 1))
    assert len(seeds) == plan["matched_seed_pairs"]
    (validate if args.shard is None else train)(args, plan, lock, seeds)


if __name__ == "__main__":
    main()
