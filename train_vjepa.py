"""Compare tiny forecasting heads on a shared, frozen V-JEPA 2 target space."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from level1_operator import VelocityLevel1
from train_level0 import CONTEXT, FRAMES, fit_probe, line_weights, variance_covariance


WIDTH = 128
DYNAMICS = 16
HORIZON = FRAMES - CONTEXT


def load_splits(source, assessment=None):
    paths = {"train": source / "train.pt", "probe": source / "probe.pt",
             "test": assessment if assessment is not None else source / "test.pt"}
    splits = {name: torch.load(path, mmap=True, weights_only=True) for name, path in paths.items()}
    metadata = {(split["backbone"], split["revision"]) for split in splits.values()}
    groups = [set(split["videos"]) for split in splits.values()]
    if len(metadata) != 1 or sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("expected one backbone and video-disjoint splits")
    return splits


def apply_projection(splits, pca, device):
    mean, projection = (pca[key].to(device) for key in ("mean", "projection"))
    return {
        name: split | {
            "features": (split["features"].to(device, torch.float32) - mean) @ projection,
            "centers": split["centers"].to(device),
        }
        for name, split in splits.items()
    }


def project_splits(source, device, assessment=None):
    splits = load_splits(source, assessment)
    torch.manual_seed(123)
    train = splits["train"]["features"].to(device, torch.float32)
    mean = train.mean(dim=(0, 1))
    motion = (train - train.mean(dim=1, keepdim=True)).flatten(0, 1)
    _, values, basis = torch.pca_lowrank(motion, q=WIDTH, niter=3, center=False)
    scale = (values / len(motion)**0.5).clamp_min(1e-6)
    pca = {"mean": mean.cpu(), "projection": (basis / scale).cpu()}
    return apply_projection(splits, pca, device), pca


def preserve_motion(decoded_steps, teacher_steps):
    matched = F.smooth_l1_loss(decoded_steps, teacher_steps)
    direction = F.cosine_similarity(decoded_steps, teacher_steps, dim=-1)
    decoded_energy = (decoded_steps.square().mean(dim=(1, 2)) + 1e-8).sqrt()
    teacher_energy = (teacher_steps.square().mean(dim=(1, 2)) + 1e-8).sqrt()
    shortfall = (0.5 - decoded_energy / teacher_energy).relu()
    return matched + (1 - direction).mean() + 2 * shortfall.square().mean()


def velocity_change(steps):
    # Detaching the scale avoids a denominator-inflation incentive but leaves a shrinking gradient.
    step_energy = steps.detach().square().mean(dim=(1, 2)).clamp_min(0.01)
    acceleration_energy = steps.diff(dim=1).square().mean(dim=(1, 2))
    return (acceleration_energy / step_energy).mean()


def invariant_velocity_change(steps, mask=None, order=1):
    magnitude = steps.abs().amax(dim=(1, 2), keepdim=True)
    moving = magnitude > 0
    scaled = steps / torch.where(moving, magnitude, 1)
    step_energy = scaled.square().mean(dim=(1, 2))
    change_energy = scaled.diff(n=order, dim=1).square().mean(dim=(1, 2))
    moving = moving.flatten()
    ratio = change_energy / torch.where(moving, step_energy, 1)
    # The order-n difference has operator norm at most 2**n before time normalization.
    stationary_penalty = 4**order * steps.shape[1] / (steps.shape[1] - order) + 1
    per_clip = torch.where(moving, ratio, stationary_penalty)
    if mask is not None:
        return (per_clip * mask).sum() / mask.sum().clamp_min(1)
    return per_clip.mean()


def predictable_motion(context):
    """Check whether an early observed trend predicts the last two observed frames."""
    smooth = context[:, :CONTEXT].unfold(1, 4, 1).mean(dim=-1)
    slope = (smooth[:, 2:3] - smooth[:, :1]) / 2
    last = smooth[:, 2:3]
    observed = smooth[:, 3:]
    horizon = torch.arange(1, 3, device=context.device, dtype=context.dtype)[None, :, None]
    copy_error = (last - observed).abs().mean(dim=(1, 2))
    trend_error = (last + horizon * slope - observed).abs().mean(dim=(1, 2))
    return (copy_error > 1e-8) & (trend_error < 0.95 * copy_error)


def predictable_directions(context):
    """Find early motion axes whose trends predict the last two observed states."""
    smooth = context[:, :CONTEXT].unfold(1, 4, 1).mean(dim=-1)
    _, strength, axes = torch.linalg.svd(smooth[:, :3].diff(dim=1), full_matrices=False)
    coordinates = smooth @ axes.transpose(1, 2)
    last = coordinates[:, 2:3]
    slope = (last - coordinates[:, :1]) / 2
    observed = coordinates[:, 3:]
    horizon = torch.arange(1, 3, device=context.device, dtype=context.dtype)[None, :, None]
    copy_error = (last - observed).abs().mean(dim=1)
    trend_error = (last + horizon * slope - observed).abs().mean(dim=1)
    return axes, (strength > 1e-6) & (copy_error > 1e-8) & (trend_error < 0.95 * copy_error)


def directional_velocity_change(steps, axes, mask, order=1):
    projected = (steps @ axes.transpose(1, 2)).transpose(1, 2).flatten(0, 1).unsqueeze(-1)
    return invariant_velocity_change(projected, mask.flatten(), order=order)


def teacher_velocity_targets(features, axes, routed):
    """Build train-only signed line targets, with separate observed and future segments."""
    smooth = features.unfold(1, 4, 1).mean(dim=-1) @ axes.transpose(1, 2)
    segments = smooth.unfold(1, 5, 4).transpose(-1, -2)
    displacement = segments[:, :, 1:] - segments[:, :, :1]
    slope = displacement[:, :, -1:] / 4
    time = torch.arange(1, 5, device=features.device, dtype=features.dtype)[None, None, :, None]
    rms = segments.diff(dim=2).square().mean(dim=2, keepdim=True).sqrt()
    copy_error = displacement.abs().mean(dim=2, keepdim=True)
    line_error = (displacement - time * slope).abs().mean(dim=2, keepdim=True)
    confidence = (1 - line_error / copy_error.clamp_min(1e-8)).clamp_min(0)
    confidence = confidence * (slope.abs() >= 0.25 * rms) * (copy_error > 1e-8) * routed[:, None, None]
    return slope, rms.clamp_min(0.05), confidence


def signed_velocity_loss(decoded_steps, axes, targets):
    slope, scale, confidence = targets
    projected = (decoded_steps @ axes.transpose(1, 2)).unflatten(1, (2, 4))
    error = (projected - slope) / scale
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(dim=2, keepdim=True)
    return (loss * confidence).sum() / confidence.sum().clamp_min(1)


def routed_latent_plane(axes, mask, decoder):
    a, b = ((axes @ decoder.weight.detach()) * mask[..., None]).unbind(dim=1)
    a = F.normalize(a, dim=-1, eps=1e-8)
    residual = b - (a * b).sum(dim=-1, keepdim=True) * a
    independent = residual.norm(dim=-1, keepdim=True) > 1e-6 * b.norm(dim=-1, keepdim=True)
    second = F.normalize(residual, dim=-1, eps=1e-8) * independent
    return torch.stack((a, second), dim=1)


def filter_routed_trend(states, plane, strength):
    acceleration = (states @ plane.transpose(1, 2)).diff(n=2, dim=1)
    # Endpoint of a four-sample line fit minus the newest observation.
    correction = (0.2 * acceleration[:, :-1] + 0.3 * acceleration[:, 1:]) @ plane
    return torch.cat((states[:, :3], states[:, 3:] - strength * correction), dim=1)


def preserve_directional_motion(decoded_steps, teacher_steps, axes, mask, calibrate=False,
                                reference=None, anchor_weight=0, per_route_anchor_weight=0):
    axes = axes.transpose(1, 2)
    decoded_norm = (decoded_steps @ axes).norm(dim=1)
    teacher_norm = (teacher_steps @ axes).norm(dim=1).clamp_min(1e-8)
    shortfall = (0.75 - decoded_norm / teacher_norm).relu()
    loss = (shortfall.square() * mask).sum() / mask.sum().clamp_min(1)
    if calibrate:
        pooled_ratio = (decoded_norm * mask).norm() / (teacher_norm * mask).norm().clamp_min(1e-8)
        loss = loss + (pooled_ratio - 0.75).square() * mask.any()
    if reference is not None:
        reference_norm = (reference * mask).norm()
        drift = ((decoded_norm * mask).norm() - reference_norm) / reference_norm.clamp_min(1e-8)
        loss = loss + anchor_weight * drift.square() * mask.any()
        if per_route_anchor_weight:
            # Pooled RMS can hide a weak route behind a stronger one.
            scale = torch.maximum(reference, 0.25 * teacher_norm)
            shortfall = ((reference - decoded_norm) / scale).relu()
            loss = loss + per_route_anchor_weight * (shortfall.square() * mask).sum() / mask.sum().clamp_min(1)
    return loss


@torch.no_grad()
def project_decoded_motion(encoder, decoder, context, minimum, encoder_only=False, trend_plane=None, trend_strength=0):
    required = minimum * context.diff(dim=1).square().mean().sqrt()
    states = encoder(context)
    if trend_strength:
        states = filter_routed_trend(states, trend_plane, trend_strength)
    decoded_rms = decoder(states.diff(dim=1)).square().mean().sqrt()
    if decoded_rms == 0:
        if required > 0:
            raise RuntimeError("Cannot enforce the decoded-motion floor on a stationary adapter")
        return
    gain = (required / decoded_rms).clamp_min(1)
    if encoder_only:
        encoder[-1].weight.mul_(gain)
        encoder[-1].bias.mul_(gain)
    else:
        decoder.weight.mul_(gain)


@torch.no_grad()
def fix_decoder_gauge(encoder, target, decoder, operator):
    scale = decoder.weight.norm() / decoder.in_features**0.5
    # Rescale the latent coordinates and affine bias together; decoded rollouts stay unchanged.
    decoder.weight.div_(scale)
    for head in (encoder[-1], target[-1]):
        head.weight.mul_(scale)
        head.bias.mul_(scale)
    operator.drift.mul_(scale)


class CausalAdapter(nn.Sequential):
    history = 4

    def __init__(self, *layers):
        super().__init__(*layers)
        self.lag_logits = nn.Parameter(torch.zeros(self.history - 1))

    def forward(self, features):
        state = super().forward(features).transpose(1, 2)
        windows = F.pad(state, (self.history - 1, 0), mode="replicate").unfold(-1, self.history, 1)
        weights = F.pad(self.lag_logits, (0, 1)).softmax(dim=0)
        return (windows @ weights).transpose(1, 2)


def make_adapter(device, causal=False):
    architecture = CausalAdapter if causal else nn.Sequential
    encoder = architecture(nn.Linear(WIDTH, 64), nn.GELU(), nn.Linear(64, DYNAMICS)).to(device)
    decoder = nn.Linear(DYNAMICS, WIDTH, bias=False).to(device)
    return encoder, decoder


def project_geometry_gradient(gradient, feature_gradient, position_gradient):
    feature_axis = F.normalize(feature_gradient, dim=0, eps=1e-12)
    position_axis = F.normalize(position_gradient, dim=0, eps=1e-12)
    position_axis = position_axis - (position_axis @ feature_axis) * feature_axis
    norm = position_axis.norm()
    position_axis = torch.where(norm > 1e-6, position_axis / norm.clamp_min(1e-6), 0)
    return gradient - (gradient @ feature_axis) * feature_axis - (gradient @ position_axis) * position_axis


def project_forecast_safe_direction(direction, feature_gradient, position_gradient):
    a = F.normalize(feature_gradient, dim=0, eps=1e-12)
    b = F.normalize(position_gradient, dim=0, eps=1e-12)
    against_feature = direction - (direction @ a).clamp_max(0) * a
    against_position = direction - (direction @ b).clamp_max(0) * b
    tangent = project_geometry_gradient(direction, feature_gradient, position_gradient)
    return torch.where(against_feature @ b >= 0, against_feature,
                       torch.where(against_position @ a >= 0, against_position, tangent))


def try_straightening_step(encoder, decoder, operator, batch, axes, mask, position_target,
                           head, bias, parameters, optimizer, radius, motion_floor):
    context = batch[:, :CONTEXT]
    anchor = context.mean(dim=1, keepdim=True)
    latent_axes = axes @ decoder.weight.detach()
    projected_axes = axes.transpose(1, 2)
    teacher_rms = context.diff(dim=1).norm()

    def measure():
        z = encoder(batch)
        z_context = z[:, :CONTEXT]
        z_anchor = z_context.mean(dim=1, keepdim=True)
        forecast = anchor + decoder(operator(z_context) - z_anchor)
        feature = F.l1_loss(forecast[:, -1], batch[:, -1])
        position = (forecast[:, -1] @ head + bias - position_target).norm(dim=-1).mean() / 32
        geometry = directional_velocity_change(z.diff(dim=1)[:, encoder.history - 1:], latent_axes, mask)
        motion = decoder(z_context.diff(dim=1))
        routed_motion = ((motion @ projected_axes) * mask[:, None]).norm()
        return torch.stack((feature, position, geometry, routed_motion, motion.norm()))

    baseline = measure()
    gradient = [
        torch.cat([g.reshape(-1) for g in torch.autograd.grad(metric, parameters, retain_graph=index < 2)])
        for index, metric in enumerate(baseline[:3])
    ]
    with torch.no_grad():
        preconditioner = torch.cat([optimizer.state[p]["exp_avg_sq"].reshape(-1) for p in parameters])
        direction = project_forecast_safe_direction(gradient[2] / preconditioner.sqrt().clamp_min(1e-6),
                                                    gradient[0], gradient[1])
        move = radius * F.normalize(direction, dim=0, eps=1e-12)
        start = [p.detach().clone() for p in parameters]
        pieces = [part.view_as(p) for p, part in zip(parameters, move.split([p.numel() for p in parameters]))]
        for fraction in (1., 0.5, 0.25):
            for p, initial, delta in zip(parameters, start, pieces):
                p.copy_(initial - fraction * delta)
            proposal = measure()
            if ((proposal[:2] <= baseline[:2] + 1e-6).all()
                    and proposal[2] < baseline[2]
                    and proposal[3] >= 0.98 * baseline[3]
                    and proposal[4] >= motion_floor * teacher_rms * (1 - 1e-6)):
                return True
        for p, initial in zip(parameters, start):
            p.copy_(initial)
    return False


def train_head(features, weights, seed, steps, curvature_weight, motion_weight=0, operator=None,
               velocity_weight=0, decoded_motion_floor=0, fixed_decoder_gauge=False, causal=False,
               selective=False, directional=False, frozen_heads=None, directional_motion_weight=0,
               calibrate_routed_motion=False, anchor_routed_motion=0, observed_velocity_loss=False,
               learning_rate=0.001, adapt_warm_operator=False, forecast_guard=None, guard_step_ratio=0,
               trend_strength=0, signed_teacher_velocity=False, high_frequency_straightening=False,
               per_route_anchor_weight=0):
    if directional_motion_weight and not (directional and frozen_heads is not None):
        raise ValueError("directional motion preservation requires directional routing and frozen heads")
    if trend_strength and not (directional and causal and frozen_heads is not None):
        raise ValueError("routed trend filtering requires a frozen decoder and causal directional routing")
    if signed_teacher_velocity and (not (directional and causal) or guard_step_ratio or observed_velocity_loss):
        raise ValueError("signed line targets require full-history causal directional training")
    if high_frequency_straightening and (not (directional and causal) or signed_teacher_velocity
                                            or guard_step_ratio or observed_velocity_loss):
        raise ValueError("high-frequency straightening requires the full causal and routed trajectory")
    torch.manual_seed(seed)
    device = features.device
    encoder, decoder = make_adapter(device, causal)
    if frozen_heads is not None:
        if fixed_decoder_gauge or operator is None:
            raise ValueError("frozen decoder and operator require an operator and no decoder rescaling")
        encoder.load_state_dict(frozen_heads["encoder"])
        decoder.load_state_dict(frozen_heads["decoder"])
        operator.load_state_dict(frozen_heads["operator"])
        decoder.requires_grad_(False)
        operator.requires_grad_(adapt_warm_operator)
    target = copy.deepcopy(encoder).requires_grad_(False)
    parameters = [*encoder.parameters(), *decoder.parameters()]
    if operator is not None:
        parameters.extend(operator.parameters())
    if anchor_routed_motion and not (directional_motion_weight and calibrate_routed_motion):
        raise ValueError("motion anchoring requires the shared calibrated directional loss")
    if per_route_anchor_weight and not anchor_routed_motion:
        raise ValueError("per-route motion anchoring requires a shared anchor")
    if forecast_guard is not None:
        centers, position_head, position_bias = forecast_guard
        encoder_parameters = list(encoder.parameters())
    if guard_step_ratio and (forecast_guard is None or not (causal and directional and operator is not None)):
        raise ValueError("a guarded straightening step needs routed causal dynamics and forecast targets")
    post_step_guard = bool(velocity_weight and guard_step_ratio)
    accepted_steps = 0
    optimizer = torch.optim.AdamW([p for p in parameters if p.requires_grad], lr=learning_rate)
    eligible = predictable_motion(features[:, :CONTEXT]) if selective else None
    if eligible is not None:
        if not eligible.any():
            raise ValueError("no predictable training clips for selective straightening")
        print(f"Selective straightening: {eligible.sum().item()}/{len(eligible)} training clips routed", flush=True)
    if directional:
        axes, eligible_axes = predictable_directions(features[:, :CONTEXT])
        if not eligible_axes.any():
            raise ValueError("no predictable training directions")
        print(f"Directional straightening: {int(eligible_axes.sum())}/{eligible_axes.numel()} axes routed", flush=True)
    trend_planes = routed_latent_plane(axes, eligible_axes, decoder) if trend_strength else None
    signed_targets = teacher_velocity_targets(features, axes, eligible_axes) if signed_teacher_velocity else None
    reference_motion = None
    if anchor_routed_motion:
        with torch.no_grad():
            reference_steps = decoder(encoder(features[:, :CONTEXT]).diff(dim=1))
            reference_motion = (reference_steps @ axes.transpose(1, 2)).norm(dim=1)
    for step in range(1, steps + 1):
        indices = torch.randint(len(features), (64,), device=device)
        batch = features[indices]
        z = encoder(batch)
        if trend_strength:
            trend_plane = trend_planes[indices]
            z = filter_routed_trend(z, trend_plane, trend_strength)
        context, z_context = batch[:, :CONTEXT], z[:, :CONTEXT]
        anchor = context.mean(dim=1, keepdim=True)
        z_anchor = z_context.mean(dim=1, keepdim=True)
        predicted = weights @ z_context if operator is None else operator(z_context)
        with torch.no_grad():
            z_target = target(batch if causal else batch[:, CONTEXT:])
            if trend_strength:
                z_target = filter_routed_trend(z_target, trend_plane, trend_strength)
            if causal:
                z_target = z_target[:, CONTEXT:]
        decoded = anchor + decoder(z - z_anchor)
        loss = F.smooth_l1_loss(decoded, batch)
        forecast = anchor + decoder(predicted - z_anchor)
        loss = loss + F.smooth_l1_loss(forecast, batch[:, CONTEXT:])
        if forecast_guard is not None:
            final_forecast = forecast[:, -1]
            feature_endpoint = F.l1_loss(final_forecast, batch[:, -1])
            position_error = final_forecast @ position_head + position_bias - centers[indices, -1]
            position_endpoint = position_error.norm(dim=-1).mean() / 32
            loss = loss + feature_endpoint + position_endpoint
        loss = loss + 0.1 * F.smooth_l1_loss(predicted, z_target)
        centered = z - z.mean(dim=1, keepdim=True)
        loss = loss + 0.1 * variance_covariance(centered.flatten(0, 1))
        steps_z = z.diff(dim=1)
        cosine = F.cosine_similarity(steps_z[:, :-1], steps_z[:, 1:], dim=-1)
        loss = loss + curvature_weight * (1 - cosine).mean()
        if velocity_weight and signed_targets is not None:
            signed_loss = signed_velocity_loss(decoded[:, encoder.history - 1:].diff(dim=1), axes[indices],
                                               tuple(value[indices] for value in signed_targets))
            loss = loss + velocity_weight * signed_loss
        elif velocity_weight and not post_step_guard:
            penalty = invariant_velocity_change if decoded_motion_floor else velocity_change
            history_start = encoder.history - 1 if causal else 0
            history_end = CONTEXT - 1 if observed_velocity_loss else None
            full_history = steps_z[:, history_start:history_end]
            if directional:
                latent_axes = axes[indices] @ decoder.weight.detach()
                if high_frequency_straightening:
                    routed_jerk = directional_velocity_change(full_history, latent_axes, eligible_axes[indices], order=2)
                    whole_jerk = invariant_velocity_change(full_history, order=2)
                    velocity_penalty = (routed_jerk + whole_jerk) / 2
                else:
                    velocity_penalty = directional_velocity_change(full_history, latent_axes, eligible_axes[indices])
            else:
                velocity_penalty = penalty(full_history) if eligible is None else penalty(full_history, eligible[indices])
            if forecast_guard is None:
                loss = loss + velocity_weight * velocity_penalty
        if motion_weight:
            loss = loss + motion_weight * preserve_motion(decoded.diff(dim=1), batch.diff(dim=1))
        if directional_motion_weight:
            loss = loss + directional_motion_weight * preserve_directional_motion(
                decoded[:, :CONTEXT].diff(dim=1), context.diff(dim=1), axes[indices], eligible_axes[indices],
                calibrate=calibrate_routed_motion,
                reference=reference_motion[indices] if reference_motion is not None else None,
                anchor_weight=anchor_routed_motion,
                per_route_anchor_weight=per_route_anchor_weight,
            )
        optimizer.zero_grad(set_to_none=True)
        if velocity_weight and forecast_guard is not None and not post_step_guard and signed_targets is None:
            gradients = [
                torch.cat([g.reshape(-1) for g in torch.autograd.grad(term, encoder_parameters, retain_graph=True)])
                for term in (velocity_weight * velocity_penalty, feature_endpoint, position_endpoint)
            ]
            projected_gradient = project_geometry_gradient(*gradients)
        loss.backward()
        if velocity_weight and forecast_guard is not None and not post_step_guard and signed_targets is None:
            sizes = [parameter.numel() for parameter in encoder_parameters]
            for parameter, correction in zip(encoder_parameters, projected_gradient.split(sizes)):
                parameter.grad.add_(correction.view_as(parameter))
        if post_step_guard:
            before_update = [p.detach().clone() for p in encoder_parameters]
        optimizer.step()
        if post_step_guard:
            with torch.no_grad():
                radius = guard_step_ratio * torch.stack([(p - previous).norm()
                                                         for p, previous in zip(encoder_parameters, before_update)]).norm()
        if decoded_motion_floor:
            project_decoded_motion(encoder, decoder, context, decoded_motion_floor, encoder_only=frozen_heads is not None,
                                   trend_plane=trend_planes[indices] if trend_strength else None,
                                   trend_strength=trend_strength)
        if fixed_decoder_gauge:
            fix_decoder_gauge(encoder, target, decoder, operator)
        if post_step_guard:
            accepted_steps += try_straightening_step(
                encoder, decoder, operator, batch, axes[indices], eligible_axes[indices], centers[indices, -1],
                position_head, position_bias, encoder_parameters, optimizer, radius, decoded_motion_floor,
            )
        with torch.no_grad():
            torch._foreach_lerp_(list(target.parameters()), list(encoder.parameters()), 0.01)
        if step == 1 or step % 500 == 0 or step == steps:
            print(f"motion_weight={motion_weight:g} curvature_weight={curvature_weight:g} "
                  f"velocity_weight={velocity_weight:g} decoded_motion_floor={decoded_motion_floor:g} "
                  f"step={step} loss={loss.item():.4f}", flush=True)
    assert torch.isfinite(loss)
    if post_step_guard:
        encoder.guarded_steps_accepted = accepted_steps
        print(f"Accepted {accepted_steps}/{steps} forecast-protected straightening steps", flush=True)
    return encoder.eval(), decoder.eval()


def forecast_context(z):
    last = z[:, -1:]
    return (z[:, -4:-1] - last).flatten(1), last


def fit_temporal_weights(train):
    """Fit one affine-invariant temporal weight matrix shared by every feature channel."""
    offsets = (train - train[:, CONTEXT - 1:CONTEXT]).transpose(1, 2).flatten(0, 1).double()
    context, target = offsets[:, :CONTEXT - 1], offsets[:, CONTEXT:]
    gram = context.T @ context
    penalty = 1e-4 * gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    learned = torch.linalg.solve(gram, context.T @ target).T.float()
    weights = torch.cat((learned, 1 - learned.sum(dim=1, keepdim=True)), dim=1)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(HORIZON, device=weights.device))
    return weights


@torch.inference_mode()
def evaluate(splits, weights, encoder=None, decoder=None, controls=False, operator=None, selective=False,
             directional=False, trend_strength=0):
    train, probe, test = (splits[name] for name in ("train", "probe", "test"))
    x = test["features"]
    context, future = x[:, :CONTEXT], x[:, CONTEXT:]
    head, bias = fit_probe(probe["features"], probe["centers"])
    z = x if encoder is None else encoder(x)
    if directional:
        axes, eligible_axes = predictable_directions(context)
    if trend_strength:
        if not directional or decoder is None:
            raise ValueError("routed trend filtering requires directional evaluation with a decoder")
        z = filter_routed_trend(z, routed_latent_plane(axes, eligible_axes, decoder), trend_strength)
    z_context, z_future = z[:, :CONTEXT], z[:, CONTEXT:]
    inputs, last = forecast_context(z_context)
    forecasts = {
        "copy": last.expand(-1, HORIZON, -1),
        "mean4": z_context[:, -4:].mean(dim=1, keepdim=True).expand(-1, HORIZON, -1),
        "line": weights @ z_context,
    }
    if operator is not None:
        forecasts["level1"] = operator(z_context)
    if isinstance(operator, VelocityLevel1):
        forecasts["level1_zero_velocity"] = operator(z_context, observed_velocity=False)
    state = {"probe": {"head": head.cpu(), "bias": bias.cpu()}}
    if encoder is not None:
        train_z = encoder(train["features"])
        if trend_strength:
            train_axes, train_mask = predictable_directions(train["features"])
            train_z = filter_routed_trend(train_z, routed_latent_plane(train_axes, train_mask, decoder), trend_strength)
        train_inputs, train_last = forecast_context(train_z[:, :CONTEXT])
        offsets = (train_z[:, CONTEXT:] - train_last).flatten(1)
        ridge, intercept = fit_probe(train_inputs[:, None], offsets[:, None])
        forecasts["ridge"] = last + (inputs @ ridge + intercept).unflatten(-1, (HORIZON, DYNAMICS))
        state["ridge"] = {"weight": ridge.cpu(), "bias": intercept.cpu()}
    if controls:
        temporal = fit_temporal_weights(train["features"] if encoder is None else train_z)
        forecasts["mean8"] = z_context.mean(dim=1, keepdim=True).expand(-1, HORIZON, -1)
        forecasts["temporal28"] = temporal @ z_context
        state["temporal28"] = temporal.cpu()
    anchor = context.mean(dim=1, keepdim=True)
    z_anchor = z_context.mean(dim=1, keepdim=True)
    delta = z.diff(dim=1)
    angles = F.cosine_similarity(delta[:, :-1], delta[:, 1:], dim=-1).clamp(-1, 1).acos().rad2deg()
    metrics = {"curvature_deg": angles.mean().item(), "forecasts": {}}
    routed = predictable_motion(context) if selective else None
    if directional:
        routed = eligible_axes.any(dim=1)
    if controls:
        decoded = x if decoder is None else anchor + decoder(z - z_anchor)
        metrics["latent_step_rms"] = delta.square().mean().sqrt().item()
        metrics["latent_velocity_change"] = velocity_change(delta).item()
        metrics["invariant_velocity_change"] = invariant_velocity_change(delta).item()
        if isinstance(encoder, CausalAdapter):
            full_history = delta[:, encoder.history - 1:]
            metrics["full_history_velocity_change"] = invariant_velocity_change(full_history).item()
            if routed is not None:
                metrics["predictable_clips"] = int(routed.sum())
                metrics["predictable_velocity_change"] = invariant_velocity_change(full_history, routed).item()
                metrics["other_velocity_change"] = invariant_velocity_change(full_history, ~routed).item()
            if directional:
                latent_axes = axes if decoder is None else axes @ decoder.weight
                metrics["predictable_directions"] = int(eligible_axes.sum())
                metrics["candidate_directions"] = eligible_axes.numel()
                metrics["directional_velocity_change"] = directional_velocity_change(
                    full_history, latent_axes, eligible_axes
                ).item()
                active = eligible_axes[:, None]
                teacher_steps = context.diff(dim=1) @ axes.transpose(1, 2)
                decoded_steps = decoded[:, :CONTEXT].diff(dim=1) @ axes.transpose(1, 2)
                teacher_norm = (teacher_steps * active).norm()
                metrics["directional_decoded_motion_fraction"] = (
                    (decoded_steps * active).norm() / teacher_norm.clamp_min(1e-8)
                ).item()
            metrics["causal_lag_weights"] = F.pad(encoder.lag_logits, (0, 1)).softmax(dim=0).tolist()
        metrics["decoded_step_rms"] = decoded.diff(dim=1).square().mean().sqrt().item()
        context_rms = context.diff(dim=1).square().mean().sqrt()
        decoded_context_rms = decoded[:, :CONTEXT].diff(dim=1).square().mean().sqrt()
        metrics["decoded_context_motion_fraction"] = (decoded_context_rms / context_rms.clamp_min(1e-8)).item()
        metrics["decoded_future_mae"] = (decoded[:, CONTEXT:] - future).abs().mean(dim=(0, 2)).tolist()
    true_centers = test["centers"][:, CONTEXT:]
    metrics["teacher_probe_px"] = (future @ head + bias - true_centers).norm(dim=-1).mean(dim=0).tolist()
    metrics["true_copy_px"] = (test["centers"][:, CONTEXT - 1:CONTEXT] - true_centers).norm(dim=-1).mean(dim=0).tolist()
    for name, latent in forecasts.items():
        predicted = latent if decoder is None else anchor + decoder(latent - z_anchor)
        position_error = (predicted @ head + bias - true_centers).norm(dim=-1)
        feature_error = (predicted - future).abs().mean(dim=-1)
        per_video = {}
        for video in sorted(set(test["videos"])):
            indices = [index for index, item in enumerate(test["videos"]) if item == video]
            per_video[video] = {
                "feature_mae": feature_error[indices].mean(dim=0).tolist(),
                "position_px": position_error[indices].mean(dim=0).tolist(),
            }
        metrics["forecasts"][name] = {
            "feature_mae": feature_error.mean(dim=0).tolist(),
            "latent_mae": (latent - z_future).abs().mean(dim=(0, 2)).tolist(),
            "position_px": position_error.mean(dim=0).tolist(),
            "per_video": per_video,
        }
        if routed is not None:
            for label, group in (("predictable", routed), ("other", ~routed)):
                if group.any():
                    metrics["forecasts"][name][label] = {
                        "clips": int(group.sum()),
                        "feature_mae": feature_error[group].mean(dim=0).tolist(),
                        "position_px": position_error[group].mean(dim=0).tolist(),
                    }
    return metrics, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=2500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    weights = line_weights(device)
    splits, pca = project_splits(args.source, device)
    result = {"seed": args.seed, "steps": args.steps, "split_clips": [len(split["features"]) for split in splits.values()],
              "backbone": splits["train"]["backbone"], "revision": splits["train"]["revision"]}
    result["frozen"], frozen = evaluate(splits, weights, controls=True)
    torch.save(frozen | {"pca": pca}, args.output / "frozen_temporal28.pt")
    for name, value in (("no_curvature", 0.0), ("curvature", 0.5)):
        encoder, decoder = train_head(splits["train"]["features"], weights, args.seed, args.steps, value)
        result[name], state = evaluate(splits, weights, encoder, decoder, controls=True)
        state |= {"encoder": encoder.cpu().state_dict(), "decoder": decoder.cpu().state_dict(), "pca": pca}
        torch.save(state, args.output / f"{name}.pt")
        print(name, {key: round(item["feature_mae"][-1], 4)
                     for key, item in result[name]["forecasts"].items()}, flush=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
