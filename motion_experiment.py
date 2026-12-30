"""Tune paired line-fit or Level 1 adapters on validation, then evaluate a locked pair."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from level1_operator import Level1, VelocityLevel1
from train_level0 import line_weights
from train_vjepa import (DYNAMICS, apply_projection, evaluate, load_splits, make_adapter, predictable_directions,
                         predictable_motion, project_splits, train_head)


MOTION_WEIGHTS = (1.0, 4.0)
CURVATURE_WEIGHTS = (0.1, 0.5)
VELOCITY_WEIGHTS = (0.1, 0.5, 1.0)
CAUSAL_VELOCITY_WEIGHTS = (2.0, 8.0, 24.0)
DIRECTION_VELOCITY_WEIGHTS = (*CAUSAL_VELOCITY_WEIGHTS, 48.0)
DIRECTION_MOTION_WEIGHT = 48.0
LEVEL1_RANKS = (4, 8)
SEEDS = (11, 22, 33, 44)
TRAIN_MOTION_FLOOR = 0.65
EVAL_MOTION_FLOOR = 0.5
MAX_VELOCITY_RATIO = 0.95


def candidate(motion, strength, rank=None, speed_aware=False):
    prefix = f"rank-{rank}-" if rank is not None else ""
    regularizer = "velocity" if speed_aware else "curvature"
    return f"{prefix}motion-{motion:g}-{regularizer}-{strength:g}"


def settings(level1, speed_aware=False):
    if speed_aware:
        return [(1.0, 8)]
    return [(1.0, rank) for rank in LEVEL1_RANKS] if level1 else [(motion, None) for motion in MOTION_WEIGHTS]


def dump(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def load_pair(path, device, rank, causal, velocity_initialized):
    state = torch.load(path, weights_only=True)
    encoder, decoder = make_adapter(device, causal)
    encoder.load_state_dict(state["encoder"])
    decoder.load_state_dict(state["decoder"])
    operator = None
    if rank is not None:
        operator_type = VelocityLevel1 if velocity_initialized else Level1
        operator = operator_type(DYNAMICS, rank).to(device)
        operator.load_state_dict(state["operator"])
        operator.eval()
    return encoder.eval(), decoder.eval(), operator


def tuning(args):
    if args.validation.name != "validation.pt" or args.steps < 1:
        raise ValueError("tuning requires validation.pt and a positive update count")
    device = torch.device("cuda")
    weights = line_weights(device)
    splits, pca = project_splits(args.source, device, args.validation)
    selective = getattr(args, "predictable_motion", False)
    directional = getattr(args, "predictable_directions", False)
    frozen_heads = getattr(args, "freeze_operator", False)
    directional_motion_weight = DIRECTION_MOTION_WEIGHT if getattr(args, "preserve_routed_motion", False) else 0
    if directional_motion_weight and not frozen_heads:
        raise ValueError("preserve-routed-motion requires freeze-operator")
    if frozen_heads and not directional:
        raise ValueError("freeze-operator is supported with predictable-directions")
    velocity_initialized = getattr(args, "velocity_initialized", False) or selective or directional
    causal = getattr(args, "causal_straightening", False) or velocity_initialized
    constrained = getattr(args, "constrained_velocity", False) or causal
    fixed_gauge = (getattr(args, "fix_gauge", False) or causal) and not frozen_heads
    if fixed_gauge and not constrained:
        raise ValueError("fix-gauge requires constrained-velocity")
    speed_aware = getattr(args, "speed_aware", False) or constrained
    level1 = args.level1 or speed_aware
    strengths = (DIRECTION_VELOCITY_WEIGHTS if directional else CAUSAL_VELOCITY_WEIGHTS if causal
                 else VELOCITY_WEIGHTS if speed_aware else CURVATURE_WEIGHTS)
    matched = getattr(args, "matched_run", None)
    if (selective or directional) != (matched is not None):
        raise ValueError("predictable-motion or predictable-directions requires one matched velocity-initialized run")
    if matched is not None:
        previous = json.loads((matched / "validation.json").read_text())
        if not previous.get("velocity_initialized") or previous["seed"] != args.seed or previous["steps"] != args.steps:
            raise ValueError("matched checkpoint must use identical architecture, seed, and update count")
        for split, key in (("train", "train_videos"), ("probe", "probe_videos"), ("test", "videos")):
            if sorted(set(splits[split]["videos"])) != previous[key]:
                raise ValueError(f"matched checkpoint has different {split} videos")
        for key, value in torch.load(matched / "projection.pt", weights_only=True).items():
            torch.testing.assert_close(pca[key], value)
    initial = None
    if frozen_heads:
        initial = torch.load(matched / f"{candidate(1.0, 0, 8, True)}.pt", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(pca, args.output / "projection.pt")
    scores = {}
    for motion, rank in settings(level1, speed_aware):
        for strength in (0.0, *strengths):
            key = candidate(motion, strength, rank, speed_aware)
            if matched is not None and strength == 0 and not frozen_heads:
                encoder, decoder, operator = load_pair(matched / f"{key}.pt", device, rank, causal, velocity_initialized)
            else:
                torch.manual_seed(args.seed)
                operator_type = VelocityLevel1 if velocity_initialized else Level1
                operator = operator_type(DYNAMICS, rank).to(device) if rank is not None else None
                encoder, decoder = train_head(
                    splits["train"]["features"], weights, args.seed, args.steps,
                    0 if speed_aware else strength, motion, operator, velocity_weight=strength if speed_aware else 0,
                    decoded_motion_floor=TRAIN_MOTION_FLOOR if constrained else 0,
                    fixed_decoder_gauge=fixed_gauge, causal=causal, selective=selective, directional=directional,
                    frozen_heads=initial, directional_motion_weight=directional_motion_weight,
                )
            scores[key], _ = evaluate(splits, weights, encoder, decoder, controls=True,
                                      operator=operator, selective=selective, directional=directional)
            state = {"encoder": encoder.cpu().state_dict(), "decoder": decoder.cpu().state_dict()}
            if operator is not None:
                state["operator"] = operator.cpu().state_dict()
            torch.save(state, args.output / f"{key}.pt")
            print(key, "validation", endpoint(scores[key], "level1" if level1 else "line"), flush=True)
    result = {
        "seed": args.seed, "steps": args.steps, "videos": sorted(set(splits["test"]["videos"])),
        "clips": len(splits["test"]["videos"]), "scores": scores, "level1": level1,
    }
    if speed_aware:
        result["speed_aware"] = True
        for split in ("train", "probe"):
            result[f"{split}_videos"] = sorted(set(splits[split]["videos"]))
    if constrained:
        result["decoded_motion_floor"] = TRAIN_MOTION_FLOOR
    if fixed_gauge:
        result["fixed_decoder_gauge"] = True
    if causal:
        result["causal_straightening"] = True
    if velocity_initialized:
        result["velocity_initialized"] = True
    if selective:
        train_contexts = splits["train"]["features"]
        result["selective_motion"] = True
        result["matched_run"] = str(matched.resolve())
        result["routed_training_clips"] = int(predictable_motion(train_contexts).sum())
        result["training_clips"] = len(train_contexts)
    if directional:
        _, active = predictable_directions(splits["train"]["features"])
        result["directional_motion"] = True
        result["matched_run"] = str(matched.resolve())
        result["routed_training_directions"] = int(active.sum())
        result["training_candidate_directions"] = active.numel()
    if frozen_heads:
        result["frozen_heads"] = True
    if directional_motion_weight:
        result["directional_motion_weight"] = directional_motion_weight
    dump(args.output / "validation.json", result)


def endpoint(metrics, operator):
    videos = metrics["forecasts"][operator]["per_video"].values()
    return [mean(video[key][-1] for video in videos) for key in ("feature_mae", "position_px")]


def summarize(result, forecast="line", arms=("no_curvature", "curvature")):
    summary = {}
    for arm in arms:
        for operator in (forecast, "copy"):
            pairs = [seed[arm] for seed in result["seeds"].values()]
            pooled = [[pair["forecasts"][operator][key][-1] for key in ("feature_mae", "position_px")]
                      for pair in pairs]
            macro = [endpoint(pair, operator) for pair in pairs]
            summary[f"{arm}_{operator}"] = {"pooled": list(map(mean, zip(*pooled))),
                                            "video_macro": list(map(mean, zip(*macro)))}
    return summary


def selection(args):
    runs = {root.resolve(): json.loads((root / "validation.json").read_text()) for root in args.runs}
    selective = getattr(args, "predictable_motion", False)
    directional = getattr(args, "predictable_directions", False)
    frozen_heads = getattr(args, "freeze_operator", False)
    directional_motion_weight = DIRECTION_MOTION_WEIGHT if getattr(args, "preserve_routed_motion", False) else 0
    if directional_motion_weight and not frozen_heads:
        raise ValueError("preserve-routed-motion requires freeze-operator")
    if frozen_heads and not directional:
        raise ValueError("freeze-operator is supported with predictable-directions")
    velocity_initialized = getattr(args, "velocity_initialized", False) or selective or directional
    causal = getattr(args, "causal_straightening", False) or velocity_initialized
    constrained = getattr(args, "constrained_velocity", False) or causal
    fixed_gauge = (getattr(args, "fix_gauge", False) or causal) and not frozen_heads
    if fixed_gauge and not constrained:
        raise ValueError("fix-gauge requires constrained-velocity")
    speed_aware = getattr(args, "speed_aware", False) or constrained
    level1 = args.level1 or speed_aware
    strengths = (DIRECTION_VELOCITY_WEIGHTS if directional else CAUSAL_VELOCITY_WEIGHTS if causal
                 else VELOCITY_WEIGHTS if speed_aware else CURVATURE_WEIGHTS)
    strength_key = "velocity" if speed_aware else "curvature"
    if (sorted(run["seed"] for run in runs.values()) != list(SEEDS)
            or any(run.get("level1", False) != level1 or run.get("speed_aware", False) != speed_aware
                   or run.get("decoded_motion_floor", 0) != (TRAIN_MOTION_FLOOR if constrained else 0)
                   or run.get("fixed_decoder_gauge", False) != fixed_gauge
                   or run.get("causal_straightening", False) != causal
                   or run.get("velocity_initialized", False) != velocity_initialized
                   or run.get("selective_motion", False) != selective
                   or run.get("directional_motion", False) != directional
                   or run.get("frozen_heads", False) != frozen_heads
                   or run.get("directional_motion_weight", 0) != directional_motion_weight
                   for run in runs.values())):
        raise ValueError(f"expected one validation run in the selected operator mode per seed: {SEEDS}")
    validation = {(tuple(run["videos"]), run["clips"], run["steps"]) for run in runs.values()}
    if len(validation) != 1:
        raise ValueError("validation runs must share videos, clip counts, and update counts")
    videos, clips, steps = validation.pop()
    ranked = []
    forecast = "level1" if level1 else "line"
    for motion, rank in settings(level1, speed_aware):
        for strength in strengths:
            straight = candidate(motion, strength, rank, speed_aware)
            matched = candidate(motion, 0, rank, speed_aware)
            across_seeds = []
            for run in runs.values():
                curved = run["scores"][straight]
                comparison = [endpoint(curved, "copy"), endpoint(run["scores"][matched], forecast)]
                prediction = endpoint(curved, forecast)
                across_seeds.append([result / baseline for pair in comparison
                                     for result, baseline in zip(prediction, pair)])
            ratios = list(map(mean, zip(*across_seeds)))
            ranked.append({"motion": motion, strength_key: strength, "ratios": ratios,
                           "worst_ratio": max(ratios), "mean_ratio": mean(ratios)})
            if rank is not None:
                ranked[-1]["rank"] = rank
            if constrained:
                minimum = min(run["scores"][key]["decoded_context_motion_fraction"]
                              for run in runs.values() for key in (straight, matched))
                ranked[-1]["min_validation_motion_fraction"] = minimum
                ranked[-1]["motion_eligible"] = minimum >= EVAL_MOTION_FLOOR
            if causal:
                velocity_ratios = [run["scores"][straight]["full_history_velocity_change"]
                                   / run["scores"][matched]["full_history_velocity_change"]
                                   for run in runs.values()]
                ranked[-1]["velocity_ratios"] = velocity_ratios
                ranked[-1]["velocity_eligible"] = mean(velocity_ratios) <= MAX_VELOCITY_RATIO and max(velocity_ratios) < 1
            if directional:
                ranked[-1].update(directional_gate([(run["scores"][straight], run["scores"][matched])
                                                    for run in runs.values()]))
                ranked[-1]["velocity_eligible"] &= ranked[-1]["directional_eligible"]
    ranked.sort(key=lambda row: (not row.get("motion_eligible", True) or not row.get("velocity_eligible", True),
                                 row["worst_ratio"], row["mean_ratio"]))
    if not ranked[0].get("motion_eligible", True) or not ranked[0].get("velocity_eligible", True):
        print(json.dumps(ranked, indent=2))
        raise ValueError("no candidate met the required validation motion and velocity gates")
    locked = {"selected": ranked[0], "ranking": ranked, "validation_videos": videos,
              "ratio_order": ["copy_feature", "copy_position", "no_curvature_feature", "no_curvature_position"],
              "validation_clips": clips, "steps": steps, "runs": [str(root) for root in runs]}
    if speed_aware:
        locked["ratio_order"][2:] = ["no_straightening_feature", "no_straightening_position"]
        for split in ("train", "probe"):
            groups = {tuple(run[f"{split}_videos"]) for run in runs.values()}
            if len(groups) != 1:
                raise ValueError(f"validation runs must share the same {split} videos")
            locked[f"{split}_videos"], = groups
    if constrained:
        locked["train_motion_floor"] = TRAIN_MOTION_FLOOR
        locked["eval_motion_floor"] = EVAL_MOTION_FLOOR
    if fixed_gauge:
        locked["fixed_decoder_gauge"] = True
    if causal:
        locked["causal_straightening"] = True
        locked["max_mean_velocity_ratio"] = MAX_VELOCITY_RATIO
    if velocity_initialized:
        locked["velocity_initialized"] = True
    if selective:
        locked["selective_motion"] = True
    if directional:
        locked["directional_motion"] = True
    if frozen_heads:
        locked["frozen_heads"] = True
    if directional_motion_weight:
        locked["directional_motion_weight"] = directional_motion_weight
    dump(args.output, locked)
    print(json.dumps(locked, indent=2))


def directional_gate(pairs):
    velocity = [a["directional_velocity_change"] / max(b["directional_velocity_change"], 1e-8)
                for a, b in pairs]
    motion = [a["directional_decoded_motion_fraction"] / max(b["directional_decoded_motion_fraction"], 1e-8)
              for a, b in pairs]
    active = min(a["predictable_directions"] for a, _ in pairs)
    return {"directional_velocity_ratios": velocity, "min_directional_motion_vs_ablation": min(motion),
            "directional_eligible": active > 0 and mean(velocity) <= MAX_VELOCITY_RATIO
            and max(velocity) < 1 and min(motion) >= EVAL_MOTION_FLOOR}


def testing(args):
    if args.test.name != "test.pt":
        raise ValueError("final evaluation requires test.pt")
    locked = json.loads(args.selection.read_text())
    rank = locked["selected"].get("rank")
    speed_aware = "velocity" in locked["selected"]
    causal = locked.get("causal_straightening", False)
    velocity_initialized = locked.get("velocity_initialized", False)
    selective = locked.get("selective_motion", False)
    directional = locked.get("directional_motion", False)
    if rank is not None and not speed_aware and not args.prior_test:
        raise ValueError("Level 1 testing requires the prior motion-test features for the overlap check")
    earlier_paths = args.prior_test if speed_aware else [args.source / "test.pt", *args.prior_test]
    previous = {video for path in earlier_paths
                for video in torch.load(path, weights_only=True, mmap=True)["videos"]}
    splits = load_splits(args.source, args.test)
    if speed_aware:
        for split in ("train", "probe"):
            if sorted(set(splits[split]["videos"])) != locked[f"{split}_videos"]:
                raise ValueError(f"final evaluation must reuse the locked {split} videos")
    names = set(splits["test"]["videos"])
    overlap = names & (previous | set(locked["validation_videos"]))
    if overlap:
        raise ValueError(f"final videos overlap earlier assessment data: {sorted(overlap)}")
    device = torch.device("cuda")
    weights = line_weights(device)
    forecast = "line" if rank is None else "level1"
    arms = ("no_straightening", "speed_aware") if speed_aware else ("no_curvature", "curvature")
    strength = locked["selected"]["velocity" if speed_aware else "curvature"]
    result = {"selection": locked["selected"], "test_videos": sorted(names),
              "test_clips": len(splits["test"]["videos"]), "seeds": {}}
    if velocity_initialized:
        result["velocity_initialized"] = True
    if selective:
        result["selective_motion"] = True
    if directional:
        result["directional_motion"] = True
    if locked.get("frozen_heads"):
        result["frozen_heads"] = True
    if "directional_motion_weight" in locked:
        result["directional_motion_weight"] = locked["directional_motion_weight"]
    for path in locked["runs"]:
        root = Path(path)
        seed = json.loads((root / "validation.json").read_text())["seed"]
        pca = torch.load(root / "projection.pt", weights_only=True)
        projected = apply_projection(splits, pca, device)
        scores = {}
        if "frozen" not in result:
            result["frozen"], _ = evaluate(projected, weights, controls=True, selective=selective,
                                           directional=directional)
        for name, value in zip(arms, (0, strength)):
            key = candidate(locked["selected"]["motion"], value, rank, speed_aware)
            encoder, decoder, operator = load_pair(root / f"{key}.pt", device, rank, causal, velocity_initialized)
            scores[name], _ = evaluate(projected, weights, encoder, decoder,
                                        controls=True, operator=operator, selective=selective, directional=directional)
        result["seeds"][seed] = scores
        print(seed, f"test video-macro {forecast}", endpoint(scores[arms[1]], forecast),
              "copy", endpoint(scores[arms[1]], "copy"),
              f"{arms[0]} {forecast}", endpoint(scores[arms[0]], forecast), flush=True)
    result["frame12_feature_mae_and_position_px"] = summarize(result, forecast, arms)
    if "eval_motion_floor" in locked:
        minimum = min(arm["decoded_context_motion_fraction"] for seed in result["seeds"].values()
                      for arm in seed.values())
        result["decoded_motion_requirement"] = {"minimum": locked["eval_motion_floor"],
                                                 "min_test_fraction": minimum,
                                                 "met": minimum >= locked["eval_motion_floor"]}
        print("decoded motion requirement", result["decoded_motion_requirement"], flush=True)
    if causal:
        ratios = [seed["speed_aware"]["full_history_velocity_change"]
                  / seed["no_straightening"]["full_history_velocity_change"] for seed in result["seeds"].values()]
        maximum = locked["max_mean_velocity_ratio"]
        result["velocity_requirement"] = {"maximum_mean": maximum, "ratios": ratios,
                                          "met": mean(ratios) <= maximum and max(ratios) < 1}
        print("velocity requirement", result["velocity_requirement"], flush=True)
    if directional:
        result["directional_requirement"] = directional_gate(
            [(seed["speed_aware"], seed["no_straightening"]) for seed in result["seeds"].values()]
        )
        print("directional requirement", result["directional_requirement"], flush=True)
    dump(args.output, result)
    print(json.dumps(result["frame12_feature_mae_and_position_px"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    tune = commands.add_parser("tune")
    tune.add_argument("source", type=Path)
    tune.add_argument("validation", type=Path)
    tune.add_argument("output", type=Path)
    tune.add_argument("--seed", type=int, required=True, choices=SEEDS)
    tune.add_argument("--steps", type=int, default=2500)
    tune_mode = tune.add_mutually_exclusive_group()
    tune_mode.add_argument("--level1", action="store_true", help="Train paired Level 1 dynamics at ranks 4 and 8")
    tune_mode.add_argument("--speed-aware", action="store_true", help="Tune velocity-change loss with rank-8 Level 1")
    tune_mode.add_argument("--constrained-velocity", action="store_true",
                           help="Tune scale-invariant velocity loss with a decoded-motion floor")
    tune_mode.add_argument("--causal-straightening", action="store_true",
                           help="Tune a causal adapter with minimum motion and reduced velocity change")
    tune_mode.add_argument("--velocity-initialized", action="store_true",
                           help="Tune causal straightening with a velocity-initialized Level 1 recurrence")
    tune_mode.add_argument("--predictable-motion", action="store_true", help="Straighten only observed-predictable clips")
    tune_mode.add_argument("--predictable-directions", action="store_true",
                           help="Straighten only directions with an observed-predictable trend")
    tune.add_argument("--freeze-operator", action="store_true",
                      help="Warm-start both directional arms and freeze their operator and decoder")
    tune.add_argument("--preserve-routed-motion", action="store_true",
                      help="Use the same routed decoded-motion loss in both frozen arms")
    tune.add_argument("--matched-run", type=Path,
                      help="Same-seed velocity-initialized run for the no-penalty arm or frozen warm start")
    tune.add_argument("--fix-gauge", action="store_true", help="Fix decoder scale while preserving decoded forecasts")
    tune.set_defaults(run=tuning)
    select = commands.add_parser("select")
    select.add_argument("output", type=Path)
    select.add_argument("runs", type=Path, nargs="+")
    select_mode = select.add_mutually_exclusive_group()
    select_mode.add_argument("--level1", action="store_true")
    select_mode.add_argument("--speed-aware", action="store_true")
    select_mode.add_argument("--constrained-velocity", action="store_true")
    select_mode.add_argument("--causal-straightening", action="store_true")
    select_mode.add_argument("--velocity-initialized", action="store_true")
    select_mode.add_argument("--predictable-motion", action="store_true")
    select_mode.add_argument("--predictable-directions", action="store_true")
    select.add_argument("--freeze-operator", action="store_true")
    select.add_argument("--preserve-routed-motion", action="store_true")
    select.add_argument("--fix-gauge", action="store_true")
    select.set_defaults(run=selection)
    test = commands.add_parser("test")
    test.add_argument("source", type=Path)
    test.add_argument("test", type=Path)
    test.add_argument("selection", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--prior-test", type=Path, action="append", default=[])
    test.set_defaults(run=testing)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
