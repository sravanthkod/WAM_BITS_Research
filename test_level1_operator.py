import copy
import unittest

import torch

from level1_operator import Level1, VelocityLevel1
from train_level0 import line_weights
from train_vjepa import (directional_velocity_change, filter_routed_trend, fix_decoder_gauge,
                         invariant_velocity_change, make_adapter, predictable_directions, predictable_motion,
                         preserve_directional_motion, project_decoded_motion, project_forecast_safe_direction,
                         project_geometry_gradient, routed_latent_plane, signed_velocity_loss, teacher_velocity_targets,
                         train_head, try_straightening_step, velocity_change)


class TestLevel1(unittest.TestCase):
    def test_jerk_penalty_keeps_constant_acceleration_and_can_be_routed(self):
        velocity = torch.arange(1., 7.)
        jitter = torch.tensor([-1., 1., -1., 1., -1., 1.])
        axes = torch.eye(2)[None]
        steps = torch.stack((velocity, jitter), dim=-1)[None]
        mask = torch.tensor([[True, False]])
        torch.testing.assert_close(directional_velocity_change(steps, axes, mask, order=2), torch.tensor(0.))
        self.assertGreater(directional_velocity_change(steps, axes, mask).item(), 0.)
        self.assertGreater(invariant_velocity_change(steps, order=2).item(), 0.)
        torch.testing.assert_close(invariant_velocity_change(steps * 4, order=2),
                                   invariant_velocity_change(steps, order=2))
        self.assertGreater(invariant_velocity_change(torch.zeros_like(steps), order=2).item(), 0.)

    def test_signed_velocity_supervision_keeps_sign_and_skips_static_axes(self):
        time = torch.arange(12, dtype=torch.float32)
        features = torch.stack((2 * time, torch.ones_like(time)), dim=-1)[None]
        axes = torch.eye(2)[None]
        targets = teacher_velocity_targets(features, axes, torch.ones(1, 2, dtype=torch.bool))
        slope, _, confidence = targets
        torch.testing.assert_close(slope[0, :, 0, 0], torch.tensor([2., 2.]))
        torch.testing.assert_close(confidence[0, :, 0, 0], torch.ones(2))
        torch.testing.assert_close(confidence[0, :, 0, 1], torch.zeros(2))
        steps = torch.tensor([2., 10.]).expand(1, 8, 2)
        torch.testing.assert_close(signed_velocity_loss(steps, axes, targets), torch.tensor(0.))
        self.assertGreater(signed_velocity_loss(-steps, axes, targets).item(),
                           signed_velocity_loss(torch.zeros_like(steps), axes, targets).item())

    def test_routed_filter_preserves_lines_and_does_not_read_future_states(self):
        t = torch.arange(12, dtype=torch.float32)
        line = torch.stack((2 * t + 1, -t + 3), dim=-1)[None]
        plane = torch.tensor([[[1., 0.], [0., 0.]]])
        torch.testing.assert_close(filter_routed_trend(line, plane, 1.), line)
        noisy = line.clone()
        noisy[0, :, 0] += 0.5 * (-1)**t
        filtered = filter_routed_trend(noisy, plane, 1.)
        torch.testing.assert_close(filtered[..., 1], noisy[..., 1])
        self.assertLess((filtered - line)[:, 3:].square().sum(), (noisy - line)[:, 3:].square().sum())
        future = noisy.clone()
        future[:, 8:] *= 100
        torch.testing.assert_close(filter_routed_trend(future, plane, 1.)[:, :8], filtered[:, :8])

    def test_routed_filter_plane_handles_inactive_and_collinear_axes(self):
        decoder = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            decoder.weight.copy_(torch.tensor([[1., 2.], [2., 4.]]))
        axes = torch.eye(2).expand(2, -1, -1)
        plane = routed_latent_plane(axes, torch.tensor([[True, True], [False, True]]), decoder)
        torch.testing.assert_close(plane[0, 1], torch.zeros(2))
        torch.testing.assert_close(plane[1, 0], torch.zeros(2))
        torch.testing.assert_close(plane.norm(dim=-1), torch.tensor([[1., 0.], [0., 1.]]))

    def test_step_guard_keeps_helpful_forecast_components(self):
        a = torch.tensor([1., 0., 0.])
        b = torch.tensor([0., 1., 0.])
        direction = torch.tensor([-2., 3., 4.])
        torch.testing.assert_close(project_forecast_safe_direction(direction, a, b), torch.tensor([0., 3., 4.]))
        torch.testing.assert_close(project_forecast_safe_direction(direction, a, -a), torch.tensor([0., 3., 4.]))

    def test_rejected_straightening_step_restores_encoder_exactly(self):
        encoder, decoder = make_adapter("cpu", causal=True)
        operator = VelocityLevel1(16, 8)
        batch = torch.randn(2, 12, 128)
        parameters = list(encoder.parameters())
        optimizer = torch.optim.AdamW(parameters)
        encoder(batch).square().mean().backward()
        optimizer.step()
        before = copy.deepcopy(encoder.state_dict())
        accepted = try_straightening_step(
            encoder, decoder, operator, batch, torch.eye(128)[:2].expand(2, -1, -1),
            torch.zeros(2, 2, dtype=torch.bool), torch.zeros(2, 2), torch.eye(128)[:, :2],
            torch.zeros(2), parameters, optimizer, torch.tensor(0.01), 0.65,
        )
        self.assertFalse(accepted)
        torch.testing.assert_close(encoder.state_dict(), before, rtol=0, atol=0)

    def test_forecast_guard_removes_geometry_components_in_the_forecast_plane(self):
        geometry = torch.tensor([1., 2., 3.])
        feature = torch.tensor([3., 4., 0.])
        position = torch.tensor([1., 3., 0.])
        projected = project_geometry_gradient(geometry, feature, position)
        torch.testing.assert_close(projected, torch.tensor([0., 0., 3.]), atol=1e-6, rtol=0)
        parallel = project_geometry_gradient(geometry, feature, -2 * feature)
        torch.testing.assert_close(parallel @ feature, torch.tensor(0.), atol=1e-6, rtol=0)
        torch.testing.assert_close(project_geometry_gradient(geometry, feature * 0, position * 0), geometry)

    def test_warm_operator_can_adapt_with_decoder_still_frozen(self):
        encoder, decoder = make_adapter("cpu", causal=True)
        operator = VelocityLevel1(16, 8)
        initial = {"encoder": copy.deepcopy(encoder.state_dict()),
                   "decoder": copy.deepcopy(decoder.state_dict()),
                   "operator": copy.deepcopy(operator.state_dict())}
        features = torch.zeros(1, 12, 128)
        features[0, :, 0] = torch.arange(12)
        _, fitted_decoder = train_head(
            features, line_weights("cpu"), seed=11, steps=1, curvature_weight=0,
            operator=operator, decoded_motion_floor=0.65, causal=True, directional=True,
            frozen_heads=initial, adapt_warm_operator=True,
        )
        torch.testing.assert_close(fitted_decoder.state_dict(), initial["decoder"], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(value, initial["operator"][name])
                            for name, value in operator.state_dict().items()))

    def test_routed_motion_anchor_penalizes_relative_drift(self):
        teacher = torch.ones(2, 3, 2)
        axes = torch.eye(2).expand(2, -1, -1)
        mask = torch.tensor([[True, False], [True, False]])
        reference = (0.5 * teacher).norm(dim=1)
        decoded = (teacher * 0.75).requires_grad_()
        loss = preserve_directional_motion(decoded, teacher, axes, mask, calibrate=True,
                                           reference=reference, anchor_weight=1)
        torch.testing.assert_close(loss, torch.tensor(0.25))
        loss.backward()
        self.assertTrue((decoded.grad[..., 0] > 0).all())
        torch.testing.assert_close(decoded.grad[..., 1], torch.zeros(2, 3))
        empty = preserve_directional_motion(decoded, teacher, axes, torch.zeros_like(mask),
                                            calibrate=True, reference=reference, anchor_weight=1)
        torch.testing.assert_close(empty, torch.tensor(0.))

    def test_per_route_anchor_detects_shortfall_at_equal_pooled_rms(self):
        teacher = torch.ones(2, 3, 2)
        axes = torch.eye(2).expand(2, -1, -1)
        routed = torch.tensor([[True, False], [True, False]])
        reference = teacher.norm(dim=1)
        decoded = teacher * torch.tensor([0.5, 1.75**0.5])[:, None, None]
        decoded.requires_grad_()
        settings = dict(calibrate=True, reference=reference, anchor_weight=3)
        pooled = preserve_directional_motion(decoded, teacher, axes, routed, **settings)
        local = preserve_directional_motion(decoded, teacher, axes, routed, **settings, per_route_anchor_weight=3)
        torch.testing.assert_close(local - pooled, torch.tensor(3 * 0.5**2 / 2))
        (local - pooled).backward()
        self.assertTrue((decoded.grad[0, :, 0] < 0).all())
        torch.testing.assert_close(decoded.grad[1], torch.zeros_like(decoded.grad[1]))
        torch.testing.assert_close(decoded.grad[:, :, 1], torch.zeros_like(decoded.grad[:, :, 1]))

    def test_routed_motion_calibration_targets_pooled_rms(self):
        teacher = torch.ones(2, 3, 2)
        teacher[1] *= 2
        axes = torch.eye(2).expand(2, -1, -1)
        routed = torch.tensor([[True, False], [True, False]])
        decoded = (teacher * 1.25).requires_grad_()
        loss = preserve_directional_motion(decoded, teacher, axes, routed, calibrate=True)
        torch.testing.assert_close(loss, torch.tensor(0.25))
        loss.backward()
        self.assertTrue((decoded.grad[..., 0] > 0).all())
        torch.testing.assert_close(decoded.grad[..., 1], torch.zeros(2, 3))
        at_target = preserve_directional_motion(teacher * 0.75, teacher, axes, routed, calibrate=True)
        empty = preserve_directional_motion(decoded, teacher, axes, torch.zeros_like(routed), calibrate=True)
        torch.testing.assert_close(at_target, torch.tensor(0.))
        torch.testing.assert_close(empty, torch.tensor(0.))

    def test_routed_motion_loss_only_penalizes_shortfalls_on_selected_axes(self):
        teacher = torch.ones(1, 3, 2)
        axes = torch.eye(2)[None]
        routed = torch.tensor([[True, False]])
        decoded = (teacher * 0.25).requires_grad_()
        loss = preserve_directional_motion(decoded, teacher, axes, routed)
        torch.testing.assert_close(loss, torch.tensor(0.25))
        loss.backward()
        self.assertTrue((decoded.grad[..., 0] < 0).all())
        torch.testing.assert_close(decoded.grad[..., 1], torch.zeros(1, 3))
        torch.testing.assert_close(preserve_directional_motion(teacher, teacher, axes, routed), torch.tensor(0.))
        torch.testing.assert_close(preserve_directional_motion(decoded, teacher, axes, torch.zeros_like(routed)),
                                   torch.tensor(0.))

    def test_directional_training_keeps_operator_and_decoder_frozen(self):
        initial_encoder, initial_decoder = make_adapter("cpu", causal=True)
        operator = VelocityLevel1(16, 8)
        with torch.no_grad():
            initial_decoder.weight.mul_(0.01)
        initial = {
            "encoder": initial_encoder.state_dict(),
            "decoder": initial_decoder.state_dict(),
            "operator": copy.deepcopy(operator.state_dict()),
        }
        features = torch.zeros(1, 12, 128)
        features[0, :, 0] = torch.arange(12)
        encoder, decoder = train_head(
            features, line_weights("cpu"), seed=11, steps=1, curvature_weight=0,
            operator=operator, velocity_weight=2, decoded_motion_floor=0.65,
            causal=True, directional=True, frozen_heads=initial, directional_motion_weight=48,
        )
        torch.testing.assert_close(operator.state_dict(), initial["operator"], rtol=0, atol=0)
        torch.testing.assert_close(decoder.state_dict(), initial["decoder"], rtol=0, atol=0)
        context = features[:, :8]
        decoded_steps = decoder(encoder(context).diff(dim=1))
        ratio = decoded_steps.norm() / context.diff(dim=1).norm()
        self.assertGreaterEqual(ratio.item(), 0.65 - 1e-6)

    def test_directional_straightening_can_route_one_axis(self):
        smooth = torch.tensor([[0., 0.], [1., 2.], [2., 0.], [3., 3.], [4., -3.]])
        frames = [smooth[0]] * 4
        for j, step in enumerate(smooth.diff(dim=0)):
            frames.append(frames[j] + 4 * step)
        context = torch.stack(frames)[None]
        axes, mask = predictable_directions(context)
        active = axes[0, mask[0]].abs()
        torch.testing.assert_close(active, torch.tensor([[1., 0.]]))
        changed_future = torch.randn(1, 4, 2) * 1000
        later_axes, later_mask = predictable_directions(torch.cat((context, changed_future), dim=1))
        torch.testing.assert_close(axes, later_axes)
        torch.testing.assert_close(mask, later_mask)
        steps = torch.randn(1, 8, 2, requires_grad=True)
        directional_velocity_change(steps, axes, mask).backward()
        torch.testing.assert_close(steps.grad[..., 1], torch.zeros_like(steps.grad[..., 1]))

    def test_selective_straightening_is_observation_only(self):
        context = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7],
                                [0, 1, 2, 3, 4, 5, 3, 2],
                                [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)[:, :, None]
        routed = predictable_motion(context)
        self.assertEqual(routed.tolist(), [True, False, False])
        future = torch.randn(3, 4, 1) * 1000
        torch.testing.assert_close(predictable_motion(torch.cat((context, future), dim=1)), routed)
        steps = torch.randn(3, 8, 2, requires_grad=True)
        penalty = invariant_velocity_change(steps, routed)
        torch.testing.assert_close(penalty, invariant_velocity_change(steps[:1]))
        penalty.backward()
        torch.testing.assert_close(steps.grad[1:], torch.zeros_like(steps.grad[1:]))

    def test_velocity_rollout_starts_from_observed_slope(self):
        operator = VelocityLevel1(16, 8).double()
        with torch.no_grad():
            operator.global_log_decay.fill_(-80)
            operator.log_decay.fill_(-80)
        start = torch.randn(2, 1, 16, dtype=torch.float64)
        velocity = torch.randn_like(start)
        context = start + torch.arange(8, dtype=start.dtype)[None, :, None] * velocity
        expected = start + torch.arange(8, 12, dtype=start.dtype)[None, :, None] * velocity
        torch.testing.assert_close(operator(context), expected)
        torch.testing.assert_close(operator(context[:, -4:]), expected)
        torch.testing.assert_close(operator(context, observed_velocity=False), context[:, -1:].expand_as(expected))
        self.assertEqual(sum(p.numel() for p in operator.parameters()), 173)

    def test_causal_adapter_uses_only_the_current_and_three_previous_frames(self):
        encoder, _ = make_adapter("cpu", causal=True)
        features = torch.randn(3, 12, 128)
        raw = torch.nn.Sequential(*encoder.children())(features)
        states = encoder(features)
        torch.testing.assert_close(states[:, 0], raw[:, 0])
        torch.testing.assert_close(states[:, 7], raw[:, 4:8].mean(dim=1))
        torch.testing.assert_close(states[:, :8], encoder(features[:, :8]))

    def test_stable_affine_rollout_from_last_state(self):
        operator = Level1(16, 4).double()
        with torch.no_grad():
            operator.rotation.fill_(0.2)
            operator.drift.fill_(0.1)
        context = torch.randn(3, 8, 16, dtype=torch.float64)
        transition, bias = operator.affine()
        self.assertLessEqual(torch.linalg.matrix_norm(transition, ord=2).item(), 1.0 + 1e-10)
        affine = torch.eye(17, dtype=context.dtype)
        affine[:16, :16] = transition
        affine[:16, 16] = bias
        last = torch.cat((context[:, -1], context.new_ones(3, 1)), dim=1)
        expected = [(last @ torch.linalg.matrix_power(affine, step).T)[:, :16] for step in range(1, 5)]
        rollout = operator(context)
        torch.testing.assert_close(rollout, torch.stack(expected, dim=1))
        torch.testing.assert_close(rollout, operator(context[:, -1:]))
        rollout.square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in operator.parameters()))

    def test_velocity_loss_penalizes_speed_changes_without_turns(self):
        direction = torch.tensor([1.0, 0.0])
        constant = direction.expand(1, 3, 2)
        changing = torch.tensor([1.0, 2.0, 3.0])[None, :, None] * direction
        self.assertEqual(velocity_change(constant).item(), 0)
        self.assertGreater(velocity_change(changing).item(), 0)
        torch.testing.assert_close(velocity_change(changing), velocity_change(2 * changing))
        stationary = torch.zeros_like(constant, requires_grad=True)
        velocity_change(stationary).backward()
        self.assertTrue(stationary.grad.isfinite().all())

    def test_invariant_velocity_loss_and_hard_motion_projection(self):
        steps = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]], dtype=torch.float64)
        expected = invariant_velocity_change(steps)
        for value in (1e-6, 1.0, 1e6):
            scale = torch.tensor(value, dtype=steps.dtype, requires_grad=True)
            loss = invariant_velocity_change(scale * steps)
            loss.backward()
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(scale.grad * scale, torch.zeros_like(scale))
        self.assertGreater(invariant_velocity_change(torch.zeros_like(steps)).item(), expected.item())

        encoder = torch.nn.Identity()
        decoder = torch.nn.Linear(2, 2, bias=False, dtype=steps.dtype)
        with torch.no_grad():
            decoder.weight.copy_(0.01 * torch.eye(2, dtype=steps.dtype))
        context = steps.cumsum(dim=1)
        project_decoded_motion(encoder, decoder, context, 0.65)
        ratio = decoder(context.diff(dim=1)).norm() / context.diff(dim=1).norm()
        torch.testing.assert_close(ratio, steps.new_tensor(0.65))

    def test_decoder_gauge_keeps_affine_forecasts_and_targets(self):
        encoder, decoder = (module.double() for module in make_adapter("cpu"))
        target = copy.deepcopy(encoder)
        operator = Level1(16, 8).double()
        context = torch.randn(3, 8, 128, dtype=torch.float64)
        with torch.no_grad():
            operator.drift.fill_(0.3)
            decoder.weight.mul_(10)
            forecast = decoder(operator(encoder(context)))
            target_output = decoder(target(context))
        fix_decoder_gauge(encoder, target, decoder, operator)
        torch.testing.assert_close(decoder(operator(encoder(context))), forecast)
        torch.testing.assert_close(decoder(target(context)), target_output)
        torch.testing.assert_close(decoder.weight.norm(), context.new_tensor(4))
