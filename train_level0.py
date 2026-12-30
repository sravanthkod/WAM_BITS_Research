"""Train and evaluate a minimal, framewise Level-0 World Equation."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


FRAMES = 12
CONTEXT = 8
SIZE = 32


def line_weights(device):
    time = (torch.arange(FRAMES, dtype=torch.float64, device=device) - 3.5) / 3.5
    design = torch.stack((torch.ones_like(time), time), dim=1)
    weights = design[CONTEXT:] @ torch.linalg.pinv(design[:CONTEXT])
    torch.testing.assert_close(weights @ design[:CONTEXT], design[CONTEXT:])
    return weights.float()


class MovingBlobs:
    """Fresh rendered clips; center labels are used only by the evaluation probe."""

    def __init__(self, device, seed):
        self.device = device
        self.rng = torch.Generator(device=device).manual_seed(seed)
        axis = torch.arange(SIZE, device=device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.grid = torch.stack((x, y), dim=-1)
        self.time = torch.arange(FRAMES, device=device)[None, :, None] - 5.5

    def sample(self, batch):
        def uniform(*shape):
            return torch.rand(shape, device=self.device, generator=self.rng)

        def normal(*shape):
            return torch.randn(shape, device=self.device, generator=self.rng)

        start = 9 + 13 * uniform(batch, 1, 2)
        heading = 2 * torch.pi * uniform(batch, 1, 1)
        direction = torch.cat((heading.cos(), heading.sin()), dim=-1)
        velocity = (0.40 + 0.70 * uniform(batch, 1, 1)) * direction
        acceleration = 0.075 * (2 * uniform(batch, 1, 2) - 1)
        center = start + self.time * velocity + 0.5 * self.time.square() * acceleration
        radius = 1.35 + 0.65 * uniform(batch, FRAMES, 1, 1)
        distance = (self.grid - center[:, :, None, None]).square().sum(-1)
        blob = torch.exp(-0.5 * distance / radius.square())
        texture = F.interpolate(normal(batch, 1, 6, 6), size=(SIZE, SIZE), mode="bilinear")
        pixel_noise = normal(batch, FRAMES, SIZE, SIZE)
        flicker = uniform(batch, FRAMES, 1, 1)
        images = 0.3 + 0.13 * texture + 0.09 * pixel_noise + 0.12 * flicker
        images = (images + (0.55 + 0.35 * flicker) * blob).clamp(0, 1)
        return images.unsqueeze(2), center


class Encoder(nn.Module):
    def __init__(self, dynamics=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.content = nn.Linear(32, 8)
        self.dynamics = nn.Conv2d(32, dynamics // 2, 1)
        axis = torch.linspace(-4, 4, SIZE // 4)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x.flatten(), y.flatten()), dim=1))

    def forward(self, frames):
        features = self.features(frames.flatten(0, 1))
        content = self.content(features.mean(dim=(2, 3)))
        heatmaps = self.dynamics(features).flatten(2).softmax(dim=-1)
        dynamics = (heatmaps @ self.coordinates).flatten(1)
        return content.unflatten(0, frames.shape[:2]), dynamics.unflatten(0, frames.shape[:2])


def variance_covariance(state):
    state = state - state.mean(0)
    covariance = state.T @ state / (len(state) - 1)
    variance = (1 - (covariance.diagonal() + 1e-4).sqrt()).relu().mean()
    off_diagonal = covariance - covariance.diagonal().diag()
    return variance + off_diagonal.square().sum() / state.shape[1]


def objective(encoder, target, decoder, frames, weights, curvature_weight):
    content, dynamics = encoder(frames)
    with torch.no_grad():
        future_content, future_dynamics = target(frames[:, CONTEXT:])
    mean_content = content[:, :CONTEXT].mean(dim=1, keepdim=True)
    prediction = weights @ dynamics[:, :CONTEXT]
    loss = F.smooth_l1_loss(prediction, future_dynamics)
    loss = loss + F.smooth_l1_loss(mean_content.expand_as(future_content), future_content)
    loss = loss + 0.05 * (content - content.mean(dim=1, keepdim=True)).square().mean()
    centered = dynamics - dynamics.mean(dim=1, keepdim=True)
    loss = loss + variance_covariance(content.mean(dim=1))
    loss = loss + variance_covariance(centered.flatten(0, 1))
    step = dynamics.diff(dim=1)
    loss = loss + 0.1 * (0.25 - step.norm(dim=-1).mean()).relu()
    cosine = F.cosine_similarity(step[:, :-1], step[:, 1:], dim=-1)

    # A common pixel anchor makes a low-error but motion-blind latent insufficient.
    coarse = F.avg_pool2d(frames.flatten(0, 1), 4).flatten(1).unflatten(0, frames.shape[:2])
    coarse = 8 * coarse
    reconstruction = decoder(torch.cat((mean_content.expand_as(content), dynamics), dim=-1))
    centered_target = coarse - coarse[:, :CONTEXT].mean(dim=1, keepdim=True)
    centered_reconstruction = reconstruction - reconstruction[:, :CONTEXT].mean(dim=1, keepdim=True)
    loss = loss + F.mse_loss(reconstruction, coarse)
    loss = loss + 4 * F.mse_loss(centered_reconstruction, centered_target)
    return loss + curvature_weight * (1 - cosine).mean()


def train(args, device, weights, curvature_weight, dataset):
    torch.manual_seed(args.seed)
    encoder = Encoder(args.dynamics).to(device)
    target = copy.deepcopy(encoder).requires_grad_(False)
    decoder = nn.Sequential(nn.Linear(8 + args.dynamics, 128), nn.SiLU(), nn.Linear(128, 64)).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()), lr=0.001, fused=device.type == "cuda"
    )
    stream = MovingBlobs(device, args.seed)
    for step in range(1, args.steps + 1):
        if dataset is None:
            frames, _ = stream.sample(args.batch)
        else:
            indices = torch.randint(len(dataset), (args.batch,), device=device, generator=stream.rng)
            frames = dataset[indices].float() / 255
        loss = objective(encoder, target, decoder, frames, weights, curvature_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(target.parameters()), list(encoder.parameters()), 0.01)
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(f"curvature_weight={curvature_weight:g} step={step} loss={loss.item():.4f}", flush=True)
    return target.eval()


def fit_probe(features, labels):
    """Fit a single-frame ridge probe on a frozen encoder and independent clips."""
    features = features.flatten(0, 1).double()
    labels = labels.flatten(0, 1).double()
    mean, scale = features.mean(0), features.std(0).clamp_min(1e-6)
    normalized = (features - mean) / scale
    ridge = torch.eye(features.shape[-1], device=features.device, dtype=features.dtype)
    coef = torch.linalg.solve(normalized.T @ normalized + len(features) * 0.001 * ridge,
                              normalized.T @ (labels - labels.mean(0)))
    weights = coef / scale[:, None]
    return weights.float(), (labels.mean(0) - mean @ weights).float()


@torch.no_grad()
def evaluate(args, device, encoder, weights, probe_split, test_split):
    def collect(seed, split):
        stream = MovingBlobs(device, seed)
        predictions, centers = [], []
        count = args.eval_clips if split is None else len(split["images"])
        for offset in range(0, count, args.batch):
            if split is None:
                images, center = stream.sample(min(args.batch, count - offset))
            else:
                images = split["images"][offset:offset + args.batch].float() / 255
                center = split["centers"][offset:offset + args.batch]
            # Encode observed and target frames separately so the predictor cannot see the future.
            _, context = encoder(images[:, :CONTEXT])
            _, future = encoder(images[:, CONTEXT:])
            predictions.append(torch.cat((context, future), dim=1))
            centers.append(center)
        return torch.cat(predictions), torch.cat(centers)

    features, labels = collect(100_001, probe_split)
    head, bias = fit_probe(features, labels)
    dynamics, center = collect(100_002 if args.validation else args.test_seed, test_split)
    future, future_center = dynamics[:, CONTEXT:], center[:, CONTEXT:]
    context = dynamics[:, :CONTEXT]
    predicted = weights @ context
    copy_last = context[:, -1:].expand_as(predicted)
    step = dynamics.diff(dim=1)
    angle = F.cosine_similarity(step[:, :-1], step[:, 1:], dim=-1).clamp(-1, 1).acos().rad2deg()

    position_predictions = {
        "position_px": predicted @ head + bias,
        "position_copy_px": copy_last @ head + bias,
        "position_probe_px": future @ head + bias,
        "last_position_px": center[:, CONTEXT - 1:CONTEXT],
        "oracle_line_px": weights @ center[:, :CONTEXT],
    }
    errors = {name: (positions - future_center).norm(dim=-1)
              for name, positions in position_predictions.items()}
    metrics = {
        "test_clips": len(center),
        "curvature_deg": angle.mean().item(),
        "latent_mae": (predicted - future).abs().mean(dim=(0, 2)).tolist(),
        "latent_copy_mae": (copy_last - future).abs().mean(dim=(0, 2)).tolist(),
        **{name: values.mean(dim=0).tolist() for name, values in errors.items()},
    }
    if test_split is not None:
        videos = test_split["videos"]
        metrics["per_video"] = {}
        for video in sorted(set(videos)):
            indices = [index for index, name in enumerate(videos) if name == video]
            metrics["per_video"][video] = {
                "clips": len(indices),
                **{name: values[indices].mean(dim=0).tolist() for name, values in errors.items()},
            }
    return metrics, {"head": head.cpu(), "bias": bias.cpu()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--eval-clips", type=int, default=2048)
    parser.add_argument("--dynamics", type=int, default=16, help="Number of dynamic coordinates")
    parser.add_argument("--curvature-weight", type=float, default=0.5)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--test-seed", type=int, default=100_003)
    parser.add_argument("--vot", type=Path, help="Directory prepared by prepare_vot.py")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.batch // 2, args.eval_clips) < 1 or args.curvature_weight <= 0:
        parser.error("use positive steps, eval-clips, curvature-weight, and batch >= 2")
    if args.dynamics < 2 or args.dynamics % 2:
        parser.error("dynamics must be a positive even number of coordinates")
    if args.seed in {100_001, 100_002} or args.test_seed in {100_001, 100_002, args.seed}:
        parser.error("training, probe, validation, and test seeds must be distinct")
    if args.vot is not None and args.validation:
        parser.error("validation seeds apply to synthetic clips only")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    weights = line_weights(device)
    torch.set_float32_matmul_precision("high")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    results = {"config": config | {"torch": torch.__version__}}
    train_set = probe_set = test_set = None
    if args.vot is not None:
        train_set, probe_set, test_set = (
            torch.load(args.vot / f"{split}.pt", map_location=device, weights_only=True)
            for split in ("train", "probe", "test")
        )
        groups = [set(split["videos"]) for split in (train_set, probe_set, test_set)]
        assert sum(map(len, groups)) == len(set.union(*groups)), "overlapping VOT videos"
        results["split_clips"] = [len(split["images"]) for split in (train_set, probe_set, test_set)]
        train_set = train_set["images"]
    for name, weight in (("no_curvature", 0.0), ("curvature", args.curvature_weight)):
        encoder = train(args, device, weights, weight, train_set)
        results["encoder_parameters"] = sum(parameter.numel() for parameter in encoder.parameters())
        results[name], probe = evaluate(args, device, encoder, weights, probe_set, test_set)
        torch.save({"encoder": encoder.cpu().state_dict(), "probe": probe}, args.out / f"{name}.pt")
        print(json.dumps({name: results[name]}), flush=True)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
