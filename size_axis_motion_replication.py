"""Size the replication from the existing crossed seed-by-video forecasts."""

import argparse
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


def contrast_matrix(report, endpoints):
    return np.array([
        [[seed["speed_aware"]["forecasts"]["level1"]["per_video"][video][metric][-1]
          - seed[arm]["forecasts"][method]["per_video"][video][metric][-1]
          for arm, method in (("speed_aware", "copy"), ("no_straightening", "level1"))
          for metric in endpoints]
         for video in report["test_videos"]]
        for seed in report["seeds"].values()
    ])


def crossed_statistics(cells):
    seeds, videos, metrics = cells.shape
    mean = cells.mean(axis=(0, 1))
    seed_means = cells.mean(axis=1)
    video_means = cells.mean(axis=0)
    residual = (cells - seed_means[:, None] - video_means[None, :] + mean).reshape(-1, metrics)
    interaction = residual.T @ residual / ((seeds - 1) * (videos - 1))
    return mean, np.cov(seed_means, rowvar=False), np.cov(video_means, rowvar=False), interaction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    prior = json.loads(Path(plan["inference_protocol"]).read_text())
    report = json.loads(Path(plan["pilot_per_video"]).read_text())
    confirmation = json.loads(Path(plan["pilot_confirmation"]).read_text())
    opts = plan["sizing"]
    endpoints = prior["endpoints"]
    cells = contrast_matrix(report, endpoints)
    mean, seed, video, interaction = crossed_statistics(cells)
    reported = [confirmation["comparisons"][baseline][metric]["paired_difference"]
                for baseline in prior["comparisons"] for metric in endpoints]
    np.testing.assert_allclose(mean, reported, rtol=1e-10, atol=1e-10)
    cutoff = NormalDist().inv_cdf(prior["interval"][1])
    standard = np.random.default_rng(opts["simulation_seed"]).standard_normal(
        (opts["simulation_draws"], len(mean))
    )

    def power(seeds, videos, effect=1, seed_scale=1):
        interaction_mean = interaction / (seeds * videos)
        sampling = seed_scale * seed / seeds + video / videos + interaction_mean
        interval = sampling + 2 * interaction_mean
        estimated = effect * mean + standard @ np.linalg.cholesky(sampling).T
        passes = estimated + cutoff * np.sqrt(np.diag(interval)) < 0
        return {"matched_seeds": seeds, "videos": videos, "joint_power": float(passes.all(axis=1).mean()),
                "per_comparison_power": passes.mean(axis=0).tolist()}

    seeds, videos = plan["matched_seed_pairs"], plan["holdout_videos"]
    assert seeds == plan["last_seed_inclusive"] - plan["first_seed"] + 1
    assert not set(range(plan["first_seed"], plan["last_seed_inclusive"] + 1)) & set(map(int, report["seeds"]))
    chosen = power(seeds, videos)
    few_seeds = power(cells.shape[0], videos)
    half_effect = power(seeds, videos, effect=0.5)
    assert chosen["joint_power"] >= opts["joint_power_target"] > few_seeds["joint_power"]
    assert half_effect["joint_power"] < chosen["joint_power"]
    result = {
        "pilot_seeds": cells.shape[0],
        "pilot_videos": cells.shape[1],
        "contrast_order": [f"{name}: {metric}" for name in prior["comparisons"] for metric in endpoints],
        "observed_differences": mean.tolist(),
        "seed_mean_sd": np.sqrt(np.diag(seed)).tolist(),
        "video_mean_sd": np.sqrt(np.diag(video)).tolist(),
        "interaction_sd": np.sqrt(np.diag(interaction)).tolist(),
        "unconstrained_seed_variance": np.diag(seed - interaction / cells.shape[1]).tolist(),
        "unconstrained_video_variance": np.diag(video - interaction / cells.shape[0]).tolist(),
        "chosen": chosen,
        "sensitivity": {
            "four_pilot_seeds": few_seeds,
            "half_observed_effect": half_effect,
            "double_seed_covariance": power(seeds, videos, seed_scale=2),
        },
        "alternatives": [power(n, videos) for n in (64, 128, 192, 256, 288, 320)],
    }
    text = json.dumps(result, indent=2) + "\n"
    with args.output.open("x") as handle:
        handle.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
