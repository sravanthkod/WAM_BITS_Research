"""Evaluate the preregistered jerk pair on LaSOT, conditional on full validation."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from zipfile import ZipFile

import torch

from confirm_axis_motion import paired_intervals
from motion_experiment import dump, load_pair
from prepare_vot import crop_video
from run_axis_motion_replication import gate_summary
from screen_lasot_replication import lasot_track
from train_level0 import CONTEXT, FRAMES, fit_probe
from train_vjepa import apply_projection, directional_velocity_change, invariant_velocity_change, load_splits, predictable_directions


def open_gate(args):
    plan = json.loads(args.plan.read_text())
    seeds = list(range(plan["first_seed"], plan["last_seed_inclusive"] + 1))
    gate_path = args.run / "holdout_gate.json"
    if not gate_path.is_file():
        raise ValueError("all registered pairs must complete validation before opening LaSOT")
    gate = json.loads(gate_path.read_text())
    report = json.loads(Path(gate["validation_report"]).read_text())
    if (not gate["holdout_scoring_allowed"] or gate["registered_pairs_completed"] != len(seeds)
            or report["seeds"] != seeds or not report["candidates"]["jerk-32"]["validation_passed"]):
        raise ValueError("the preregistered validation gates did not pass")
    manifest = Path(plan["holdout"]["locked_manifest"]).read_bytes()
    rows = json.loads(manifest)["accepted"]
    if (sha256(manifest).hexdigest() != plan["holdout"]["locked_manifest_sha256"]
            or len(rows) != plan["holdout_videos"] or sum(row["clips"] for row in rows) != plan["holdout"]["eligible_windows"]):
        raise ValueError("the holdout no longer matches the preregistration")
    lock = json.loads(Path(plan["locked_recipe"]).read_text())
    return plan, lock, seeds, rows


def archive_name(row):
    return row["sequence"].rsplit("-", 1)[0] + ".zip"


def stage_archives(args, plan, lock, seeds, rows):
    from huggingface_hub import snapshot_download

    groups = defaultdict(set)
    for row in rows:
        groups[row["repository"], row["revision"]].add(archive_name(row))
    for (repo, revision), filenames in groups.items():
        snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=sorted(filenames),
                          local_dir=args.output / "archives" / repo.replace("/", "--"), max_workers=4)


@torch.inference_mode()
def cache(args, plan, lock, seeds, rows):
    from cache_vjepa import MODEL, REVISION, frame_encoder

    stage = args.output / "projected"
    stage.mkdir(parents=True, exist_ok=True)
    source = Path(plan["training"]["development_features"])
    metadata = torch.load(source / "probe.pt", mmap=True, weights_only=True)
    if (metadata["backbone"], metadata["revision"]) != (MODEL, REVISION):
        raise ValueError("holdout encoder revision differs from the development features")
    projection = torch.load(Path(lock["runs"][0]) / "projection.pt", weights_only=True)
    center, basis = (projection[key].cuda() for key in ("mean", "projection"))
    prior = json.loads(Path(plan["inference_protocol"]).read_text())
    rng = random.Random(prior["crop_seed"])
    encode, crop_size = frame_encoder()
    assert crop_size == 256
    checked = False
    for index, row in enumerate(rows):
        video = row["sequence"]
        output = stage / f"{video}.pt"
        if index % plan["gpu_limit"] != args.shard or output.exists():
            for _ in range(2 * row["clips"]):
                rng.random()
            continue
        filename = args.output / "archives" / row["repository"].replace("/", "--") / archive_name(row)
        with ZipFile(filename) as archive:
            frames, boxes = lasot_track(archive, video)
            images, targets = crop_video(archive, frames, boxes, video, prior["window_stride"],
                                         rng, rgb=True, frame_step=prior["frame_step"])
        assert len(images) == row["clips"]
        if not checked:
            torch.testing.assert_close(encode(images[0])[:CONTEXT], encode(images[0, :CONTEXT]), rtol=0.02, atol=0.02)
            checked = True
        chunks = [(encode(batch).half().float() - center) @ basis
                  for batch in images.flatten(0, 1).split(64)]
        features = torch.cat(chunks).unflatten(0, (len(images), FRAMES)).cpu()
        assert features.isfinite().all()
        partial = output.with_suffix(".partial")
        torch.save({"features": features, "centers": targets, "video": video}, partial)
        partial.replace(output)
        print(f"Cached {video}: {len(images)} clips", flush=True)


def metrics(encoder, decoder, operator, x, centers, lengths, probe, axes, routed, teacher_norm, include_copy):
    head, bias = probe
    context, future = x[:, :CONTEXT], x[:, CONTEXT:]
    z = encoder(x)
    z_context = z[:, :CONTEXT]
    anchor = context.mean(1, keepdim=True)
    z_anchor = z_context.mean(1, keepdim=True)

    def decode(latent):
        return anchor + decoder(latent - z_anchor)

    decoded_steps = decode(z_context).diff(dim=1)
    teacher_steps = context.diff(dim=1)
    delta = z.diff(dim=1)[:, encoder.history - 1:]
    scores = {
        "full_history_velocity_change": invariant_velocity_change(delta).item(),
        "predictable_directions": int(routed.sum()),
        "directional_velocity_change": directional_velocity_change(delta, axes @ decoder.weight, routed).item(),
        "directional_decoded_motion_fraction": (
            ((decoded_steps @ axes.transpose(1, 2)) * routed[:, None]).norm() / teacher_norm.clamp_min(1e-8)
        ).item(),
        "decoded_context_motion_fraction": (
            decoded_steps.square().mean().sqrt() / teacher_steps.square().mean().sqrt().clamp_min(1e-8)
        ).item(),
    }
    forecasts = {"level1": operator(z_context)}
    if include_copy:
        forecasts["copy"] = z_context[:, -1:].expand(-1, FRAMES - CONTEXT, -1)
    scores["forecasts"] = {}
    for method, latent in forecasts.items():
        features = decode(latent)
        errors = torch.stack(((features - future).abs().mean(-1),
                              (features @ head + bias - centers[:, CONTEXT:]).norm(dim=-1)), dim=-1)
        scores["forecasts"][method] = torch.segment_reduce(errors, "mean", lengths=lengths).tolist()
    return scores


@torch.inference_mode()
def score(args, plan, lock, seeds, rows):
    output = args.output / "scores"
    output.mkdir(parents=True, exist_ok=True)
    shards = [torch.load(args.output / "projected" / f"{row['sequence']}.pt", weights_only=True) for row in rows]
    for row, chunk in zip(rows, shards):
        assert row["sequence"] == chunk["video"] and row["clips"] == len(chunk["features"])
    x, centers = (torch.cat([chunk[key] for chunk in shards]).cuda() for key in ("features", "centers"))
    lengths = torch.tensor([row["clips"] for row in rows], device="cuda")
    source = Path(plan["training"]["development_features"])
    projection = torch.load(Path(lock["runs"][0]) / "projection.pt", weights_only=True)
    splits = apply_projection(load_splits(source, source / "validation.pt"), projection, "cuda")
    probe = fit_probe(splits["probe"]["features"], splits["probe"]["centers"])
    context = x[:, :CONTEXT]
    axes, routed = predictable_directions(context)
    teacher_norm = ((context.diff(dim=1) @ axes.transpose(1, 2)) * routed[:, None]).norm()
    for seed in seeds[args.shard::plan["gpu_limit"]]:
        dest = output / f"{seed}.json"
        if dest.exists():
            continue
        directory = args.run / str(seed)
        torch.testing.assert_close(torch.load(directory / "projection.pt", weights_only=True), projection, rtol=0, atol=0)
        pair = {}
        for label, arm in (("no_straightening", "matched"), ("speed_aware", "straightened")):
            checkpoint = directory / plan["arms"][arm]["checkpoint"]
            modules = load_pair(checkpoint, "cuda", lock["selected"]["rank"], True, True)
            pair[label] = metrics(*modules, x, centers, lengths, probe, axes, routed, teacher_norm,
                                  include_copy=arm == "straightened")
        partial = dest.with_suffix(".partial")
        partial.write_text(json.dumps(pair) + "\n")
        partial.replace(dest)
        print(f"Scored seed {seed} on all {len(rows)} videos", flush=True)


def confirm(args, plan, lock, seeds, rows):
    videos = [row["sequence"] for row in rows]
    scored = {seed: json.loads((args.output / "scores" / f"{seed}.json").read_text()) for seed in seeds}
    for pair in scored.values():
        for arm in pair.values():
            for name, forecasts in arm["forecasts"].items():
                assert len(forecasts) == len(videos)
                arm["forecasts"][name] = {"per_video": {
                    video: {"feature_mae": [f[0] for f in forecast], "position_px": [f[1] for f in forecast]}
                    for video, forecast in zip(videos, forecasts)
                }}
    gates = gate_summary([(pair["speed_aware"], pair["no_straightening"]) for pair in scored.values()], lock)
    report = {"test_videos": sorted(videos), "test_clips": sum(row["clips"] for row in rows), "seeds": scored}
    comparisons = paired_intervals(report, json.loads(Path(plan["inference_protocol"]).read_text()))
    result = {"test_videos": len(videos), "test_clips": report["test_clips"], "matched_seed_pairs": len(seeds),
              "holdout_gates_passed": gates.pop("validation_passed"), **gates, "comparisons": comparisons}
    result["success"] = result["holdout_gates_passed"] and all(
        metric["interval"][1] < 0 for comparison in comparisons.values() for metric in comparison.values()
    )
    dump(args.output / "holdout_confirmation.json", result)
    print(json.dumps(result | {"directional_velocity_ratios": "see holdout_confirmation.json"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "cache", "score", "confirm"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    inputs = open_gate(args)
    if args.stage in ("cache", "score") and (args.shard is None or not 0 <= args.shard < inputs[0]["gpu_limit"]):
        parser.error("cache and score require a valid GPU shard")
    args.output.mkdir(parents=True, exist_ok=True)
    {"download": stage_archives, "cache": cache, "score": score, "confirm": confirm}[args.stage](args, *inputs)


if __name__ == "__main__":
    main()
