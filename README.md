# World Equation Level 0 pilot

This experiment tests whether adding a straightening loss helps a tiny frame
encoder forecast the next four object positions from eight video frames.
The forecasting operator is a fixed least-squares line fit; only the encoder
is needed to predict latents. A separate linear probe reads out positions.

Both arms use the same initialization, training clips, EMA targets, content
and dynamics split, variance/covariance penalties, and coarse-image
reconstruction anchor. The only difference is the weight of `1 − cos(turn)`.
The synthetic encoder is never trained on center labels. The probe is fit on
separate labeled clips and estimates motion quality on fresh test clips.
The report includes copy-last on the same learned latents, copy-last on true
positions, and a line fit on true positions as reference baselines. The
primary endpoint is mean Euclidean center error at the fourth forecast step.
Latent MAE is directly comparable to copy-last only within the same encoder.

## Synthetic result

Four paired seeds, 5,000 updates per arm, and the same 2,048 held-out clips
for each seed. The encoder has 14,832 parameters; the line fit has zero.

| Method | k=1 (px) | k=2 (px) | k=3 (px) | k=4 (px) |
| --- | ---: | ---: | ---: | ---: |
| Learned line fit, no curvature loss | 1.58 | 1.90 | 2.28 | 2.72 |
| Learned line fit, with curvature loss | 1.25 | 1.57 | 1.96 | 2.40 |
| Copy-last, same curvature-trained encoder and probe | 1.26 | 1.84 | 2.54 | 3.28 |
| Copy-last, true position at frame 8 | 0.76 | 1.53 | 2.30 | 3.09 |
| Line fit on true positions | 0.43 | 0.72 | 1.07 | 1.47 |

Curvature fell from 115.19° to 90.37°. The frame-12 position error fell
11.83% versus the no-curvature arm, improving in three of four seeds.
The line fit beat copy-last in **position error** at frame 12 in all
four seeds, but its **latent MAE** was worse (0.348 vs. 0.293 on average).
These are controlled synthetic results for the anchored training variant,
not evidence that full-scene embeddings are accurately forecast.

A follow-up with only two dynamic coordinates (14,601 encoder parameters)
did not fix latent forecasting. On a fresh 2,048-clip test set, with four
paired seeds, the curvature-trained line fit had frame-12 latent MAE
1.112 versus 0.948 for its copy-last baseline. Position error was 5.86 px
with curvature versus 5.94 px without, and mean curvature remained
above 118° in both arms.

## Real-video check

The real-video check uses the 36 smallest sequences in the official
[VOT-ST2020 manifest](https://data.votchallenge.net/vot2020/shortterm/description.json)
by compressed color archive size. The seeded split is by source video
(24 train / 6 probe / 6 test). It uses fixed 32×32 grayscale crops initialized
from the **first observed** bounding box and then kept fixed for the whole
window. The effective frame rate is 10 Hz, so the last forecast is 0.4 seconds
ahead. Errors are in crop pixels. This is a short-horizon, object-centered
check, not the full-scene natural-video test in the paper.

Six paired seeds, 5,000 updates per arm, tested on the same 91 windows
from six held-out videos. The encoder saw 1,174 training windows, and
the position probe was trained on 118 windows from separate videos.

| Method | k=1 (px) | k=2 (px) | k=3 (px) | k=4 (px) |
| --- | ---: | ---: | ---: | ---: |
| Learned line fit, no curvature loss | 11.49 | 12.05 | 12.41 | 13.03 |
| Learned line fit, with curvature loss | 10.80 | 11.33 | 11.63 | 12.19 |
| Copy-last, same curvature-trained encoder and probe | 10.89 | 11.23 | 11.36 | 11.79 |
| Copy-last, true position at frame 8 | 2.38 | 3.68 | 4.38 | 5.20 |
| Line fit on true positions | 3.50 | 4.89 | 5.78 | 7.11 |

Curvature fell from 90.59° to 89.69°. Straightening reduced frame-12
position error versus the no-curvature arm (6.5% pooled), but the line fit
lost to same-encoder copy-last in all six seeds and also when weighting
videos equally (14.49 vs. 13.75 px). It lost on latent MAE as well
(0.285 vs. 0.218). This check does not support replacing a predictor with
the Level-0 line fit on these real clips. The fixed crops and small video
count limit generalization; 57 of 364 future center labels fell outside
their crops, and these forecasts remain in the reported metrics.

## Frozen V-JEPA 2 follow-up

The next experiment keeps the VOT clips, crop extents, centers, and
video-disjoint splits unchanged. It extracts patch features from 256×256
RGB crops with `facebook/vjepa2-vitl-fpc64-256`. Each frame is encoded
separately (the backbone duplicates the frame to form one tubelet), so
features for frames 1–8 cannot contain frames 9–12.

The patch features are pooled to a 4×4 grid. PCA is fit only on
within-clip feature differences in the training split. The same 128
whitened feature coordinates are used as prediction targets for every
method. A 9,296-parameter adapter and 2,048-parameter decoder are trained
with and without curvature loss. A separate 3,136-parameter ridge
operator learns four horizon-specific offsets from the recent latent
history; it is a compact linear baseline, not the paper's recursive
Koopman operator. Copy-last and mean-of-last-four baselines are evaluated
both with and without the adapter. No center targets enter these
training losses. Position error is measured with the same linear probe
on the separate probe videos, in the original 32×32 crop units.

The line fit still failed at frame 12 on the 91 held-out clips, averaged
over four paired training seeds:

| Input and forecast | Shared feature MAE | Position error (crop px) |
| --- | ---: | ---: |
| Frozen features, copy-last | 0.9442 | 14.28 |
| Frozen features, mean of last four | 0.8912 | 13.75 |
| Frozen features, fixed line fit | 1.2631 | 15.92 |
| Learned adapter without curvature, fixed line fit | 0.9713 | 13.70 |
| Learned adapter without curvature, mean of last four | 0.9134 | 13.51 |
| Curvature-trained adapter, fixed line fit | 0.9140 | 13.61 |
| Curvature-trained adapter, copy-last | 0.9130 | 13.59 |
| Curvature-trained adapter, latent ridge | 0.9133 | 13.60 |
| Frozen features, learned temporal weights | **0.8597** | 13.52 |

The curvature loss lowered mean turn angle from 108.59° to 106.40° but
reduced decoded frame-to-frame RMS changes from 0.322 to 0.045. The line
fit lost to its own copy-last baseline in all four seeds and performed
almost identically to averaging the eight frozen features (MAE 0.9134).

As a follow-up control, one train-only least-squares fit learned seven
free temporal weights per horizon, shared across all 128 feature
coordinates; the final weight is fixed by the sum-to-one constraint.
This 28-parameter forecaster beat frozen copy-last at all four
horizons and in five of six videos at frame 12. At that endpoint it
reduced MAE by 8.95% versus copy-last and 3.53% versus a last-four mean.
The frame-12 weights were all nonnegative, so the gain is evidence for
learned averaging in this feature space, not for straight-line
extrapolation. Its position error still exceeded 5.20 px for copying the
true last position. The frozen backbone has 303,885,312 encoder parameters;
28 counts only the forecasting operator. The native V-JEPA 2 predictor
was not benchmarked.

See `runs/vjepa_controls.json` for all horizons and per-video metrics,
and `runs/vjepa_frozen_temporal28.pt` for the fitted operator, projection,
and position probe.

## Motion-preserving adapter experiment

This experiment keeps the 24 training and six probe videos from the
pretrained follow-up. It reserves 16 additional VOT videos (ranks 37–52
by compressed archive size), split by seed 220314 into eight validation
and eight final-test videos. None is among the earlier 36. Colors, crop
rules, frame rate, feature extraction, and shared 128-dimensional
evaluation space are unchanged.

Both arms match decoded frame-to-frame displacement to the frozen
teacher using smooth L1 and cosine direction, with a penalty below half
the teacher's displacement RMS per clip. No position labels enter the
adapter losses. For each motion-loss weight (1 and 4), the same four
seeds train a no-curvature adapter and two curvature variants (0.1 and
0.5). Initialization, batches, loss terms other than curvature, and
2,500 updates are matched within each pair.

The validation criterion is the worst of four frame-12 error ratios:
the curvature line fit versus its copy-last and versus the no-curvature
line fit, on both shared feature MAE and position error. Ratios use
video-macro errors and are averaged over seeds. The mean of the four
ratios breaks ties. Validation locks one configuration before extracting
final-test features or scoring them. Success requires both comparisons
on both video-macro metrics on the final test; the report also includes
clip-pooled results.

Validation selected motion weight **1.0** and curvature weight **0.5**
on 462 clips. None of the four settings met all four validation
comparisons. The locked pair was then scored on 264 clips across eight
untouched videos:

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| No-curvature line fit | 1.0134 | 22.338 |
| No-curvature copy-last | 0.9643 | 22.070 |
| Curvature-trained line fit | 1.0047 | 22.358 |
| Curvature-trained copy-last | 0.9592 | 22.111 |

The line fit with curvature reduced feature MAE by 0.86% versus the
matched line fit and changed position error by +0.09%. It lost to its
own copy-last on both metrics in each of the eight videos after averaging
over seeds. Mean turn angle fell from 113.61° to 109.78° versus the
matched adapter. Compared on the same final clips, adding motion
preservation increased the curvature model's decoded step RMS from
0.048 to 0.407 (the frozen teacher's RMS was 0.990). Retaining more
motion did not make straight-line extrapolation beat the baselines.

The validation lock, final per-horizon scores, and replay comparison
are in `runs/motion_selection.json`, `runs/motion_test.json`, and
`runs/motion_preservation_reference.json`.

## Level 1 affine dynamics

This follow-up replaces the fixed line fit during training with one
recurrent operator, `z_next = exp(A) z + b`, applied four times from the
frame-8 state. It uses `A = Q B Qᵀ`, where `Q` is orthonormal and `B` has
a skew-symmetric part and strictly negative diagonal damping. The
unmodeled subspace has identity dynamics; `b` lies in the modeled
subspace. The step is one sampled frame at the fixed 10 Hz rate. The
forecasting operator has 78 trainable parameters at rank 4 and 172 at
rank 8; these counts exclude the adapter, projection, and frozen
backbone. The decoder still uses the mean of all eight context features.

The frozen features, shared targets, training and probe videos, four
seeds, update count, and motion-loss weight of 1.0 stay fixed. Within a
rank the initialization and batches are matched, and only curvature
weight differs. On the same 462 validation clips we compare ranks 4
and 8, each with curvature weights 0.1 and 0.5 and a matched zero-weight
arm. Selection uses the previous worst-of-four video-macro error ratio
rule, substituting the trained Level 1 rollout for the fixed line fit.
The final test is all eight VOT videos outside the original 52, with
unchanged 8-in/4-out scoring and both earlier test splits excluded.
Validation locked rank **8** and curvature weight **0.1**. The
curvature-trained recurrence scored 0.8536 feature MAE and 17.499 px at
frame 12, versus 0.8550 and 17.668 px for its copy-last baseline and
0.8529 and 17.493 px for the matched no-curvature recurrence.

The locked pair was evaluated on **694 clips from eight previously
unused videos**. These frame-12 scores give each video equal weight and
average over the four seeds:

| Forecast | Shared feature MAE | Position error (crop px) |
| --- | ---: | ---: |
| Curvature Level 1 | 0.8717 | 22.933 |
| Curvature copy-last | 0.8742 | 22.946 |
| Matched no-curvature Level 1 | 0.8709 | 22.944 |
| Matched no-curvature copy-last | 0.8738 | 22.950 |
| Frozen V-JEPA 2 copy-last | 0.8792 | 22.921 |
| Frozen V-JEPA 2 temporal28 | 0.8034 | 22.821 |

The curvature-trained recurrence improved over its own copy-last by
0.28% in feature MAE and 0.06% in position error. Relative to matched
Level 1 without curvature, its feature error was 0.09% higher and
position error was 0.05% lower. Mean turn angle barely changed
(113.97° without curvature, 113.90° with curvature). This result does
not support straightening as the source of a forecasting gain.

`runs/level1_selection.json` records the validation lock.
`runs/level1_test.json` includes per-horizon, pooled, and per-video
results. `runs/level1_curvature_seed11.pt` bundles one selected
operator with its adapter, decoder, projection, and position probe.
All eight paired checkpoints reproduced the held-out results on
replay, and the bundled model reproduced its scores on CPU.

## Speed-aware Level 1 on DAVIS 2017

This experiment uses the official [DAVIS 2017
480p](https://davischallenge.org/davis2017/code.html) archive. A seeded
shuffle (73027) assigns its 60 official training videos to 40 adapter
training, 10 position-probe, and 10 configuration-validation videos.
The 30 official validation videos are reserved for final testing.
The largest annotated foreground instance in each video's first frame
defines its tracking target. Windows use every third source frame and
are eligible when that instance has a mask in all 12 sampled frames.
Crops use the first observed box only. One training video has no eligible
window, leaving 371 training, 49 probe, and 48 configuration-validation
windows. The position metric is in 32×32-equivalent crop pixels.

The rank-8 Level 1 operator and motion-preservation weight 1.0 are
unchanged. Instead of angular curvature, the new regularizer penalizes
the squared second difference of the latent trajectory, divided by the
clip's detached mean-square first difference (floored at 0.01).
It penalizes both direction changes and speed changes along the same
direction. Four paired seeds compare weights 0.1, 0.5, and 1.0 against
the matched zero-weight arm, using 2,500 updates per arm. Projection and
adapter fitting use only training clips; position labels fit only a
linear probe on the designated probe videos.

The same worst-of-four video-macro ratio locks the velocity-loss
weight on the configuration-validation videos. The official holdout
features are extracted and scored only afterward. Success requires
the speed-aware recurrence to beat both its own copy-last and the
matched no-straightening recurrence on both frame-12 video-macro
metrics. Feature MAE is measured in the shared frozen target space.

Validation locked velocity weight **1.0**. On **140 eligible clips
covering all 30 official holdout videos**, the four-seed frame-12
video-macro results were:

| Forecast | Shared feature MAE | Position error (crop px) |
| --- | ---: | ---: |
| Matched Level 1 without straightening | 1.124163 | 4.146354 |
| Speed-aware Level 1 | 1.095558 | 4.093577 |
| Copy-last in the speed-aware space | 1.095487 | 4.094221 |
| Mean of all eight frozen context features | 1.095534 | 4.093735 |
| Frozen V-JEPA 2 temporal28 | 1.053511 | 4.044000 |

The speed-aware model beat the matched operator on both errors, but
its feature MAE was marginally worse than copy-last and both metrics
were effectively identical to averaging the eight context features.
Decoded frame-to-frame motion RMS fell from 0.5274 to 0.00334 despite
the motion-preservation loss. The detached scale has a positive
gradient along uniform step scaling; when the steps drop below the
denominator floor, shrinking them also reduces the reported
acceleration. This run reduced motion rather than establishing
predictive straightening.

See `runs/speed_selection.json` for the validation lock,
`runs/speed_test.json` for the held-out metrics, and
`runs/speed_aware_seed11.pt` for the bundled model. All eight paired
checkpoints reproduced the holdout scores at all four horizons. A
sampled perceptual-hash screen found no repeated near-matches between
the 30 DAVIS holdout videos and the 60 previously used VOT videos.

## Scale-invariant velocity loss with a decoded-motion floor

The new penalty divides mean-square latent acceleration by mean-square
latent velocity with gradients through both terms. For nonzero motion,
per-clip rescaling prevents numerical underflow without introducing an
epsilon floor into the ratio. An exactly stationary clip receives a
penalty larger than any nonzero ratio. The unit test verifies both the
invariance and the zero scaling gradient.

Both rank-8 Level 1 arms retain the original motion-preservation loss.
After each training update, the decoder is projected to at least 65% of
the frozen teacher's aggregate decoded RMS step length on the observed
training frames. Candidate selection also requires a minimum 50% RMS
ratio on observed validation frames in every paired arm and seed. Final
testing reports the same requirement and uses no per-clip calibration.

The first development run with projection alone was not viable: latent
step RMS fell below 0.00004, while amplification in the decoder met the
motion floor and yielded very poor validation forecasts. Before scoring
any final clips, both arms were retrained with the decoder Frobenius
norm fixed at 4. This rescaling compensates in the encoder, EMA target,
and affine drift, preserving the current decoded states and rollouts
exactly while removing the latent/decoder scale ambiguity.

The DAVIS development video assignment remains unchanged, with both
development and test frames now sampled every two source frames.
The revised DAVIS development split has 479 training, 63 probe, and
61 validation windows. Four seeds compare velocity weights 0.1, 0.5,
and 1.0 with a matched zero-weight arm at rank 8. For the final test,
SegTrack v2 is external to DAVIS and VOT. Its clips use the same
8-in/4-out task and crop rule, taking the largest annotated instance
in the first frame as the tracking target. The pre-scoring overlap
screen conservatively excludes matching video names and repeated
near-identical thumbnails against all 90 DAVIS and 60 VOT videos.

Validation locked velocity-loss weight **1.0**; the smallest decoded
motion ratio over the selected seeds and arms was 0.792. The final
test retained **179 clips from 11 SegTrack videos**, excluding `girl`,
`monkey`, and `soldier` on potential overlap with previously used VOT
videos. The minimum observed decoded-motion ratio across the paired
test models was 0.697, above the required 0.50. Decoder norm was 4 in
all eight models.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Matched no-straightening Level 1 | 1.051940 | 7.267217 |
| Speed-aware Level 1 with fixed decoder scale | 1.049264 | 7.127372 |
| Copy-last in the same speed-aware space | 1.056115 | 7.167857 |
| Frozen V-JEPA 2 temporal28 | 0.937751 | 6.912683 |

The speed-aware model was ahead of both requested controls on the
prespecified video-macro metrics, but its pooled feature error was
0.53% worse than the matched ablation. Paired seed-and-video resampling
intervals crossed zero for all four macro differences. The normalized
velocity-change metric did not decrease (2.788 for the ablation, 2.797
with the loss). The test rules out the previous decoded-motion
collapse, but does not establish that straightening caused a forecast
gain.

`runs/invariant_selection.json` records the projection-only diagnostic.
`runs/gauge_selection.json` records the final validation lock,
`runs/gauge_test.json` contains held-out metrics, and
`runs/gauge_seed11.pt` bundles the selected model and its projection
and probe. All eight fixed-scale checkpoints reproduced the final
scores at all four horizons.

## Straightening-gated causal Level 1

Both matched arms use a causal adapter that learns three logits for a
four-tap, unit-sum filter over the current and past latent states.
The rank-8 recurrence, shared frozen targets, motion-preservation
loss, and decoder-scale constraint remain unchanged. The normalized
velocity-change metric and penalty use only states with a fully
populated four-frame history (frames 4–12). The EMA target sees
the same causal history during training.

Four paired seeds train velocity weights 2, 8, and 24 and a zero-weight
ablation on the same video-disjoint DAVIS development split. To be
eligible, a setting must retain at least 50% of teacher decoded-motion
RMS in every validation arm and seed, and reduce normalized velocity
change in every seed and by at least 5% on average. Then the same
worst-of-four frame-12 validation forecast ratio selects the setting.
Weight **8** passed with a mean velocity-change ratio of **0.421**
and minimum decoded-motion ratio **0.827**. Neither test metrics nor
test feature extraction entered that decision.

The external holdout uses only the color channel of
[VOT-RGBD 2022](https://votchallenge.net/vot2022/dataset.html).
The 20 source candidates are the smallest eligible archives (30 fps,
at least 50 frames), with one per normalized sequence-name family.
The thumbnail overlap screen compares these with all prior VOT,
DAVIS, and SegTrack source videos and previously accepted RGB-D
videos. It excluded one possible within-holdout overlap. The
remaining 19 source videos supply 439 windows, again sampled at
every second source frame. The geometry and motion gates are
reported on the holdout separately from both forecasting metrics.

Both gates passed again on the fresh holdout. The mean paired
velocity-change ratio was **0.420**, a **58.0% reduction**, and the
lowest decoded-motion fraction across all arms and seeds was
**0.656**. Mean turn angle fell from 80.29° to 47.48°.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Causal Level 1 with straightening | 0.930487 | 4.871995 |
| Copy-last in the same straightened space | 0.918927 | 4.867175 |
| Matched causal Level 1 without straightening | 0.934164 | 4.903140 |
| Frozen V-JEPA 2 copy-last | 0.762336 | 4.465570 |

The straightened rollout was slightly better than the matched
rollout on both macro and pooled measures, but worse than its own
copy-last on both. Paired seed-and-video resampling intervals
crossed zero for all four macro differences. The experiment
demonstrates reduced velocity change under a motion-preservation
gate, not a reliable forecasting gain from that straightening.

`runs/causal_selection.json` records the validation lock,
`runs/causal_rgbd_test.json` contains final results, and
`runs/causal_straight_seed11.pt` bundles the selected adapter,
operator, decoder, projection, and probe. All eight checkpoint
replays matched every held-out horizon; the seed-11 bundle also
reproduced its errors on CPU.

## Velocity-initialized Level 1

The recurrence now starts from the frame-8 latent and the least-squares
slope of the last four observed latents. It updates velocity via a
damped low-rank affine transition and integrates it into position:
`v_next = sigmoid(-d) exp(A) v + b`, `z_next = z + v_next`.
This is affine in the lifted state `(z, v)` and adds one damping
parameter, for **173 operator parameters** at rank 8. The learned
causal adapter, frozen backbone, probe, feature target space,
training batches, and motion-preservation and decoder-scale
constraints are unchanged. A diagnostic also runs the same
checkpoint with the initial velocity set to zero.

Four paired seeds tune the same velocity-loss weights (2, 8, 24)
on the same 61 video-disjoint DAVIS validation clips. The gates
are unchanged: at least 50% observed decoded motion for every
arm and seed, and reduced full-history normalized velocity
change in every seed and by at least 5% on average. Among
eligible settings, the worst of the four forecast-error ratios
selects the configuration before feature extraction on the
new clips.

The fresh test cohort takes the **next 12** eligible VOT-RGBD
families in archive-size order, excluding the first 20 candidates
from the earlier test. The overlap screen checks those earlier
RGB-D videos as well as previously used VOT, DAVIS, and SegTrack
videos. All 12 candidates passed the overlap screen, yielding 699
eligible clips. Both the velocity-initialized pair and the previously
locked last-state pair are scored on this same cohort. The
zero-velocity diagnostic isolates the effect of providing
observed velocity to the new recurrence without retraining.

Validation locked velocity-loss weight **2**. The selected pair
reduced normalized velocity change by **46.8%** while its minimum
decoded-motion fraction was **0.768**. At frame 12, the
velocity-initialized straightened model scored 1.2385 shared-feature
MAE and 6.230 px position error on validation, versus 1.2573 and
6.266 px for its copy-last and 1.2681 and 6.401 px for the
matched ablation.

On the locked holdout of **699 clips from 12 new videos**, every
velocity-initialized seed and arm retained at least **73.5%** of
the frozen teacher's observed decoded motion. Straightening lowered
paired normalized velocity change by **48.6%**.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Velocity-initialized Level 1 with straightening | 1.065885 | 6.765141 |
| Same checkpoint with zero initial velocity | 1.083125 | 6.805905 |
| Copy-last in the same straightened representation | 1.082637 | 6.804987 |
| Matched velocity-initialized Level 1 without straightening | 1.034611 | 6.807901 |
| Previously locked last-state Level 1 with straightening | 1.114511 | 7.091107 |

Observed velocity improved both forecasts versus the identical
checkpoint with zero initial velocity; paired seed-and-video
resampling intervals for both differences excluded zero. The
straightened velocity recurrence also beat its own copy-last and
the previously locked last-state recurrence in both metrics.
However, relative to the matched velocity-initialized ablation,
straightening raised feature MAE by 3.02% and lowered position
error by 0.63%; both intervals crossed zero. The result supports
giving the recurrence observed velocity, not the hypothesis that
straightening improves both forecast metrics.

`runs/velocity_init_selection.json` records the validation lock.
`runs/velocity_init_test.json` and
`runs/velocity_holdout_last_state.json` hold the two test reports.
`runs/velocity_init_seed11.pt` bundles the replacement recurrence,
adapter, decoder, projection, and probe. All 16 paired checkpoints
reproduced their new holdout scores.

## Observed-context selective straightening

The velocity-initialized recurrence, adapter architecture, decoded
motion loss, and training geometry are unchanged. Routing uses
only the eight observed frozen feature vectors, not the learned
adapter or forecast targets. A causal four-frame average yields
states at frames 4–8. The trend estimated from frames 4–6 is
extrapolated to observed frames 7–8. A clip is routed if that
trend beats copying the frame-6 smoothed state by at least 5% in
shared feature MAE. Only those clips contribute to the normalized
latent velocity-change penalty. All clips still contribute to
the other losses and to final scoring.

This routed 95 of 479 training clips and 9 of 61 validation clips
under the fixed train-only projection. The three regularizer
weights are 2, 8, and 24. The exact same-seed zero-weight model
from the prior velocity-initialized experiment is reused,
verifying the projection, training, probe, and validation splits
before reuse. The original validation gates still apply **across
all clips**: at least 50% decoded motion in every arm and seed,
and a decrease in normalized velocity change in every seed and
by at least 5% on average. Validation ranking among eligible
weights uses the same worst frame-12 forecast-error ratio.

The new holdout is the eight RGB sequences of
[VOT2022 STS](https://votchallenge.net/vot2022/dataset.html)
whose names were absent from the previously used VOT2020 cohort.
The pre-scoring overlap audit, including both RGB-D cohorts,
excluded `tennis` because it also occurs in DAVIS. This leaves
127 windows from seven previously unused videos. The locked
selective model, exact matched ablation, own copy-last, and
prior globally straightened velocity model are scored on the
same clips. Routed and unrouted subsets are reported as
diagnostics; neither is discarded at evaluation.

Validation locked weight **24**, with a 48.5% reduction in
whole-trajectory normalized velocity change and a minimum 66.1%
decoded-motion fraction. On the fresh holdout, the two gates passed
again: velocity change dropped **50.0%** and the minimum decoded-motion
fraction was **79.3%**.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Selectively straightened Level 1 | 1.3192 | 8.2162 |
| Copy-last in the same selective representation | 1.3422 | 8.2741 |
| Exact matched Level 1 without straightening | 1.3023 | 8.2573 |
| Previously locked globally straightened Level 1 | 1.2707 | 8.2832 |

Selective straightening beat its copy-last on both metrics in all
seven videos. It did not beat the matched ablation on feature MAE,
and the position difference was inconclusive. Clip-pooled metrics were
worse than the ablation on both measures. The observed-context routing
test flagged 33 of 127 held-out clips; even in that subset, pooled
errors were worse than the matched ablation (1.4523 vs. 1.4369
feature MAE; 9.167 vs. 8.649 px). Restricting the penalty did not
establish a forecasting benefit from straightening.

`runs/selective_selection.json` records the validation lock.
`runs/selective_sts_test.json` and `runs/selective_sts_global_control.json`
hold the final reports. `runs/selective_velocity_seed11.pt` bundles one
selected model and reproduces its holdout scores on CPU.

## Straightening only context-predictable directions

The velocity-initialized recurrence is unchanged. A four-frame
causal average of frozen features yields observed states at frames
4–8. Two candidate axes are the right singular vectors of the two
displacements from frames 4–6. In each axis separately, a trend
estimated from frames 4–6 must beat copying the frame-6 value by
5% on observed frames 7–8. The router never reads targets at
frames 9–12 or learned latent states.

Only passing axes contribute to the velocity-change loss. A
teacher-space axis maps into a latent direction through the
transpose of the decoder; that mapping is detached within the
penalty. The scale-invariant loss is applied to latent steps
projected onto that covector. The router found **301 of 958**
candidate directions in the 479 training clips and **38 of 122**
in the 61 validation clips. The normalized-velocity weights are
2, 8, 24, and 48. The primary comparison warm-starts both arms
from the same velocity-initialized checkpoint for each seed.
Both arms train the adapter for the same 2,500 updates with the
recurrence and decoder frozen. The motion floor is enforced by
scaling the adapter's final layer rather than the fixed decoder.
In the jointly trained comparison the operator architecture is
unchanged but its weights can adapt; that comparison reuses the
original same-seed zero-penalty checkpoints.

The unchanged whole-trajectory geometry and decoded-motion
gates apply in validation. In addition, the chosen axes must
show at least 5% lower normalized velocity change on average,
with a decrease in every seed, and retain at least half the
matched ablation's decoded motion in those directions in every
seed. Forecast errors rank the eligible settings by the same
worst-ratio rule.

The new test candidates are RGB-D families 33–40 in the published
archive-size selection. The overlap screen compares with all
previous VOT, DAVIS, SegTrack, RGB-D, and STS sources. Clips use
the same two-frame sampling step and a 16-source-frame window
stride to reduce overlap. All eligible clips are scored; the
direction router is not used to discard forecasts. The overlap
screen excluded three candidates, leaving 281 clips across five
videos.

**Fixed recurrence and decoder.** No candidate passed the
directional motion gate on validation. The worst-seed fraction of
routed motion retained relative to the matched ablation was 27.7%,
33.7%, 21.2%, and 35.3% at weights 2, 8, 24, and 48 respectively
(50% required). All four weights reduced routed velocity change on
average. The recurrence and decoder tensors matched the warm-start
checkpoint exactly in all 20 arms. No frozen configuration was
locked or scored on the holdout.

**Jointly trained comparison.** Validation locked weight **48**:
whole-trajectory velocity change dropped 53.2%, routed-axis
velocity change dropped 41.1%, and minimum decoded motion was
71.5% of the teacher overall and 77.1% of the ablation along
routed axes. On the holdout the geometry reductions were
**53.2% overall and 50.9% along routed axes**, and the minimum
motion fractions were **73.0% of the teacher overall** and
**103.2% of the ablation along routed axes**. Absolute motion
along the routed axes was 18.3–26.7% of the teacher in this arm.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Predictable-direction Level 1 | 0.8027 | 5.8694 |
| Copy-last in the same directional representation | 0.8129 | 5.9160 |
| Matched Level 1 without straightening | 0.7918 | 5.8201 |

The directional model beat its copy-last baseline on both metrics
in all five videos. Both errors were higher than the matched
ablation, with paired 95% bootstrap intervals crossing zero:
feature MAE +0.0110 [−0.0192, +0.0401], position +0.0493 px
[−0.1057, +0.2569]. The pooled errors also rose on the 144 clips
with at least one routed axis (162 of 562 candidate axes passed).
The experiment does not establish a forecasting benefit from
straightening.

`runs/direction_selection.json` contains the validation lock,
`runs/direction_rgbd_test.json` contains the held-out metrics, and
`runs/direction_velocity_seed11.pt` reproduces the seed-11 scores
on CPU. Replay verified the metrics for all eight checkpoint arms,
and all nine operator tests passed.

## Shared routed-motion loss with a frozen recurrence and decoder

Both adapters start from the same no-penalty velocity-initialized
checkpoint per seed and train for the same 2,500 updates. The recurrence
and decoder stay frozen. On each axis chosen by the existing observed-only
router, both arms get a squared shortfall loss when the RMS decoded
displacement in the eight observed frames is below 75% of the teacher's.
The loss is averaged over routed axes and weighted by 48 in both arms.
Only the experimental arm adds the directional velocity-change penalty.
Its candidate weights are 2, 8, 24, and 48. Validation uses the same
video-disjoint split, motion and geometry gates, and worst-ratio forecast
ranking as the preceding experiment.

The new holdout candidates are RGB-D families 41–49 in the same
archive-size ordering. The overlap reference includes all three earlier
RGB-D cohorts, and the sampling stride stays at 16 source frames. The
overlap screen excluded `trendNetBag_outside_1`, leaving **552 clips
across eight fresh videos**. The setting must be locked before extracting
the new holdout features.

Validation locked the straightening weight at **8**. It reduced normalized
velocity change by **59.7% overall** and **55.7% along routed axes**.
The lowest routed-motion fraction was **58.6%** relative to the matched
ablation, up from 33.7% at weight 8 in the previous frozen experiment and
above the 50% gate. Overall decoded motion was at least 114.9% of the
teacher's in all paired validation arms.

On the fresh holdout, normalized velocity change fell **61.3% overall**
and **57.3% along routed axes**. The weakest arm preserved **94.5%** of
the teacher's overall decoded motion, and the weakest straightened seed
retained **56.8%** of the matched ablation's routed motion. Both motion
gates passed. Absolute routed motion was 21.4–34.1% of the teacher's in
the straightened arm; the 75% training target is a soft penalty.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Frozen Level 1 with directional straightening | 1.0080 | 6.9505 |
| Copy-last in the same representation | 1.0239 | 7.0152 |
| Frozen Level 1 with the shared motion loss only | 1.0243 | 7.0350 |

The straightened model beat copy-last on both metrics in all eight videos.
It also had lower mean error than the matched ablation on both metrics
(1.59% lower feature MAE and 1.20% lower position error), with gains on
five of eight videos for feature MAE and seven of eight for position.
Paired 95% bootstrap intervals over videos and seeds crossed zero for
both ablation comparisons: feature MAE −0.0162 [−0.0640, +0.0217],
position −0.0845 px [−0.2718, +0.0723]. This is directional evidence for
the hypothesis on this holdout, with uncertainty about whether either
gain generalizes.

`runs/axis_motion_selection.json` records the validation lock and
`runs/axis_motion_rgbd_test.json` records the holdout results. All 20
training checkpoints kept the operator and decoder bitwise identical to
their warm starts. Replay reproduced all four horizons for the eight
held-out checkpoint arms; `runs/axis_motion_velocity_seed11.pt` also
reproduced its per-video forecasts on CPU. All ten unit tests passed.

## Independent VOT2022 Long-Term confirmation

The confirmation reuses the four locked weight-8 checkpoint pairs,
including the motion-loss-only ablation. It uses the same frozen
V-JEPA 2 encoder, train-only projection, position probe, 16-frame window
stride, two-frame sampling step, and crop rule. It scores every eligible
window and gives each video equal weight. There is no additional training
or selection on this benchmark.

`runs/axis_motion_confirmation_plan.json` specifies the cohort and
success criteria before feature extraction. The candidate cohort is every
30 FPS VOT2022 Long-Term sequence of at least 50 frames with a color
archive at most 1 GB. Names and thumbnails are screened against all
previous sources; accepted videos are also screened against one another.
Confirmation requires at least 24 screened videos, all locked geometry and
motion gates, and a paired 95% interval entirely below zero for each of the
two frame-12 errors against each of the two comparators. The paired
bootstrap resamples videos and seeds, with shared draws across all four
comparisons.

**The confirmation did not meet its success criteria.** All 31
name-disjoint candidates passed visual overlap screening, yielding **4,761
clips from 31 videos**. All geometry and motion gates passed: normalized
velocity change dropped **61.5% overall** and **56.5% along routed axes**,
and the straightened arm retained at least **64.8%** of the ablation's
routed motion. The weakest paired arm decoded 141.2% of the teacher's
overall motion RMS; the motion gate sets a lower bound.

| Frame-12 forecast | Shared feature MAE (video macro) | Position error (crop px, video macro) |
| --- | ---: | ---: |
| Frozen Level 1 with directional straightening | 1.2607 | 8.1409 |
| Copy-last in the same representation | 1.2843 | 8.2492 |
| Frozen Level 1 with the shared motion loss only | 1.2695 | 8.1886 |

The straightened model beat copy-last on both metrics in all 31 videos,
with both paired intervals below zero. Relative to the matched ablation,
mean feature MAE was **0.69% lower** and mean position error was **0.58%
lower**. The paired 95% intervals crossed zero for feature MAE
(−0.0087 [−0.0352, +0.0177]) and position (−0.0477 px [−0.2700, +0.1422]).
The larger test therefore did not establish a reliable forecast gain
from straightening.

`runs/axis_motion_lt_test.json` contains the per-video scores and geometry
metrics; `runs/axis_motion_confirmation.json` records the four intervals
and success decision. All 14 preregistered input checksums matched, and the
existing seed-11 bundle reproduced both metrics at all four horizons for
all 31 videos on CPU.

## Preregistered replication with more seeds and videos

The next replication fixes **384 new matched seed pairs** (10001–10384)
and **384 new holdout videos**. Each pair uses one fresh warm start and
two final frozen-operator adapter fits. The settings, losses, validation
and holdout gates, frame-12 metrics, and two comparators are unchanged.
No previous seed or holdout result enters the replication analysis.

The sizing pilot is the completed 4-seed × 31-video VOT LT confirmation.
For the matched ablation comparison, the observed effect and variability
in the paired seed and video means were:

| Endpoint | Straightened minus ablation | SD across seed means | SD across video means |
| --- | ---: | ---: | ---: |
| Feature MAE | −0.00871 | 0.02566 | 0.03255 |
| Position error (px) | −0.04769 | 0.21642 | 0.20814 |

The crossed simulation retains both sources of covariance and the
seed-by-video residual. The direct video variance component was negative
for both matched contrasts, so sizing uses the raw marginal covariances
rather than treating videos as variance-free. With 384 videos, 288 pairs
barely cleared the 80% target (80.5%); the fixed design of 384 pairs
gives **86.5% estimated joint power** for all four intervals at the
observed differences. With four seeds and 384 videos it gives only
**5.4%**. At the chosen size the estimate falls to **69.8%** if seed
covariance doubles, and **26.1%** if the effects halve. These estimates
are conditional on passing the unchanged gates and on the pilot being
informative about a different dataset; four seeds do not establish
either assumption.

The ordered queue has **430** official 30 FPS LaSOT test/extension IDs
at pinned revisions. Before extracting any features, screen it against
all prior sources and within the new cohort, then lock the first 384
eligible videos. The 46 extra IDs cover only the specified exclusions.
Stop before holdout scoring if the sample count or validation gates
fail; do not remove failed seeds to pass a gate.

See `runs/axis_motion_replication_plan.json` for the local preregistration,
`runs/axis_motion_replication_candidates.tsv` for the locked candidate
order, and `runs/axis_motion_replication_sizing.json` for the calculation.

**Execution.** The registered replication failed its per-seed validation
motion gate. Seed **10003** retained **49.47%** of the matched ablation's
routed motion on the locked 61-clip validation split (50% required). An
independent CPU replay reproduced the ratio from the saved checkpoints.
The plan requires all seeds to clear this gate, so additional pairs
cannot make this replication eligible for holdout scoring. This is a
validation failure, without a new answer about forecasting accuracy.
The remaining registered training and overlap screening are separate
from holdout scoring. The verified failure is in
`runs/axis-motion-replication/verified_validation_failure.json`.

The original training job was interrupted after 114 committed pairs.
The resumed run uses the archived `train_vjepa.py` with its original
preregistration checksum. It skipped the 114 finished pairs and recovered
four saved warm starts and one already-finished ablation arm. Their
checkpoint tensors matched bit for bit after recovery, with 118 pairs
committed at the recovery audit. See
`runs/axis-motion-replication/verified_resume.json`. The resumed workers
received SIGTERM again; **126 of 384** pairs were committed. Among the
saved pairs, **eight** fell below the 50% routed-motion floor. CPU replay
reproduced the worst ratio, **39.98%** for seed 10023, and its forecast
metrics. All saved arms preserved their frozen heads. This incomplete
run cannot authorize LaSOT scoring. See
`runs/axis-motion-replication/verified_interrupted_validation.json`.

## Development: calibrating pooled routed motion

The matched development comparison reused the first 32 warm starts, the
same minibatch streams, and the same frozen decoders and recurrences.
Both new arms kept the per-axis shortfall and added the squared error
between the minibatch's pooled routed decoded-to-teacher RMS ratio and
0.75, at the same weight 48. Only the straightened arm used the velocity
penalty. No LaSOT features or forecasts informed the change.

| Development diagnostic | Previous motion loss | With pooled calibration |
| --- | ---: | ---: |
| Pairs below the 50% routed-motion gate | 3 / 32 | **0 / 32** |
| Weakest seed's routed motion relative to the ablation | 39.98% | **57.84%** |
| Median straightened routed motion relative to the teacher | 24.78% | **29.42%** |

All original validation gates passed with calibration. Routed velocity
change dropped 56.1%, and CPU replay reproduced the weakest seed's
motion ratio. But development forecast errors were higher than the
matched ablation's on both frame-12 endpoints: **1.4123 vs. 1.3749**
feature MAE and **6.9457 vs. 6.7356 px** position error. Same-representation
copy-last scored 1.4405 and 7.0719 px. The change improved motion
preservation across the tested seeds without demonstrating a forecasting
gain over the ablation.

`runs/axis_motion_calibration_replication_plan.json` is a new local
preregistration for 384 **fresh** seeds (20001–20384) and the previously
screened but unscored LaSOT manifest (384 videos, 53,390 windows).
Its original motion/geometry gates and four paired forecast intervals
remain mandatory. There is no holdout feature extraction or scoring
before the new seeds pass validation. The sample size is a fixed budget,
and the earlier power estimate is not claimed for the calibrated model.
The paired development evidence is in
`runs/axis-motion-calibration-dev/development_comparison.json`.

**Fresh-seed execution.** The calibrated replication failed its
mandatory routed-motion validation gate. All **384** pairs completed;
**four** fell below the **50%** routed-motion threshold. Seed **20008**
was lowest at **37.42%** of the matched ablation's routed motion.
An independent CPU replay reproduced that ratio and both development
forecast metrics. All pairs passed the geometry and overall-motion gates
and kept their decoder and recurrence bitwise frozen. Frame-12 validation
feature MAE was **1.4152 vs. 1.4030** and position error **7.2069 vs.
7.1786 px**, straightened versus matched. No LaSOT features or forecasts
were authorized. See
`runs/axis-motion-calibration-replication/verified_final_validation.json`.

## Development: anchoring routed motion to a shared adapter

The calibrated replication's failing seed kept just 37.42% of its
matched ablation's routed motion. The new development procedure starts
every arm from the same adapted checkpoint and penalizes relative drift
in pooled routed RMS from that checkpoint on the training contexts.
The motion-only arm receives exactly the same anchor. We compared two
full-history strengths and an observed-history-only penalty on 16 new
seeds, with the decoder and recurrence frozen.

| Straightening candidate | Minimum routed motion vs. ablation | Overall / routed velocity-change reduction | Frame-12 feature MAE / position error |
| --- | ---: | ---: | ---: |
| Full history, weight 2 | 97.09% | 0.81% / 1.72% | 1.4079 / 7.0856 px |
| Full history, weight 8 | 90.55% | 3.02% / 3.78% | 1.4296 / 7.1931 px |
| Observed history, weight 8 | 77.43% | 1.97% / 3.88% | 1.4206 / 7.0949 px |
| Matched motion-only ablation | — | — | **1.3907 / 7.0236 px** |

The new anchor cleared the routed-motion floor in every pair, but none
of the frozen-operator candidates cleared the geometry gates or improved
either forecasting metric. See
`runs/axis-motion-anchored-dev/development_summary.json`.

The follow-up used 16 more fresh seeds and let the recurrence adapt in
both arms while keeping their decoder and motion anchor fixed. At weight
24, it passed all development gates: the weakest pair retained **64.14%**
of the matched ablation's routed motion and routed velocity change fell
**11.34%**. Forecast errors were still higher than the matched ablation's:
**1.4399 vs. 1.4048** feature MAE and **7.4655 vs. 7.4563 px** position
error. The weight-8 candidate did not clear the geometry gates and also
raised both errors. Independent CPU replay reproduced the development
scores and routed motion, and all 48 final adaptive-operator arms kept
their decoders bitwise frozen. See
`runs/axis-motion-anchored-joint-dev/development_summary.json`.

Neither development comparison yielded a candidate satisfying both the
motion/geometry gates and the prespecified improvement on both forecast
metrics. Neither was advanced to a LaSOT preregistration, and the locked
LaSOT videos remain unscored.

## Development: forecast-guarded straightening

Both arms added the same frame-12 feature and position losses to the
anchored adaptive-recurrence recipe. The auxiliary position head used
training clips only; evaluation retained the separate locked probe.
The straightened arm removed the component of its geometry gradient
along the two minibatch forecast gradients before adding it to the
encoder gradient. This preserves first-order orthogonality before
AdamW rather than constraining the realized update.

| Candidate on 16 fresh seeds | Frame-12 feature MAE | Position error | Worst routed motion vs. ablation | Worst routed velocity-change ratio |
| --- | ---: | ---: | ---: | ---: |
| Matched forecast-aware ablation | **1.3914** | 7.2822 px | — | — |
| Guarded straightening, weight 24 | 1.4257 | 7.0602 px | 81.67% | 1.0041 |
| Guarded straightening, weight 48 | 1.3958 | **6.9926 px** | 62.98% | 1.0076 |

Both candidates preserved the required motion and reduced mean velocity
change. Each missed the routed geometry gate in one seed, since the
per-seed ratio must be strictly below 1. Weight 48 improved position
error by **3.98%** but increased feature MAE by **0.31%** relative to the
matched ablation. Its same-representation copy-last scored 1.4279
feature MAE and 7.1542 px. No candidate qualified for a LaSOT
preregistration. Replay reproduced the saved development forecasts and
routed motion on CPU for seed 30201. All 48 final arms used bitwise
identical same-seed decoder tensors.

`runs/axis_motion_forecast_guard_dev_plan.json` records the fixed
development test and `runs/axis-motion-forecast-guard-dev/development_summary.json`
records the result. The locked LaSOT manifest did not change.

## Development: forecast checks on the actual straightening step

Both arms took the same forecast-aware AdamW update. Only the
straightened arm then proposed an encoder step, using the geometry
gradient with conflicting forecast directions removed. A proposed
step was kept only if it reduced routed velocity change on the
minibatch, kept both forecast losses within the fixed numerical
tolerance, and retained routed and overall motion. Rejected trials
restored the encoder exactly and did not change AdamW moments.

| Candidate on 16 fresh seeds | Mean accepted steps (of 1,500) | Worst routed motion vs. ablation | Mean routed velocity-change reduction | Frame-12 feature MAE / position error |
| --- | ---: | ---: | ---: | ---: |
| Step cap 0.75× | 857 | 94.85% | 0.37% | 1.3877 / 7.3206 px |
| Step cap 1.5× | 419 | 93.88% | 0.36% | 1.3874 / 7.3308 px |
| Matched forecast-aware ablation | — | — | — | **1.3857 / 7.2901 px** |

Both candidates retained routed motion. Neither reached the 5% mean
geometry threshold, and both raised the two development forecast
errors versus the matched ablation. The minibatch acceptance guard
did not produce a held-out development benefit. CPU replay reproduced
both forecast metrics and the motion/geometry metrics, and all 48 final
arms kept their same-seed decoder tensors bitwise identical. See
`runs/axis_motion_accepted_step_dev_plan.json` and
`runs/axis-motion-accepted-step-dev/development_summary.json`. No
candidate qualified for LaSOT preregistration.

## Development: a causal line-fit filter in the routed latent plane

The matched arms used the same anchored training recipe, adaptive
recurrence and frozen decoder. Instead of adding a geometry loss, the
straightened arm blended routed latent coordinates with the endpoint of
a four-sample line fit. This preserves constant velocity and does not
change coordinates orthogonal to the routed plane. The plane was derived
from the first eight observed features only.

| Candidate on 16 fresh seeds | Worst routed motion vs. ablation | Overall / routed velocity-change reduction | Frame-12 feature MAE / position error |
| --- | ---: | ---: | ---: |
| Half-strength filter | 91.58% | 0.55% / 14.75% | 1.4639 / 7.2863 px |
| Full-strength filter | 86.95% | 2.41% / 36.11% | 1.5165 / 7.5100 px |
| Matched filter-off ablation | — | — | **1.3934 / 7.0402 px** |

Both candidates passed the motion gates and reduced routed velocity
change in every seed, but neither reached the 5% mean whole-trajectory
reduction required by the geometry gate. Both raised both forecast
errors versus the ablation. CPU replay reproduced the saved scores
and confirmed that changing future features did not change the filtered
forecast context. All 48 arms retained bitwise identical same-seed
decoders. The plan and results are in
`runs/axis_motion_trend_filter_dev_plan.json` and
`runs/axis-motion-trend-filter-dev/development_summary.json`. The locked
LaSOT holdout remains unscored, and neither candidate was preregistered
for it.

## Development: signed teacher-velocity targets

The matched arms kept the forecast-aware losses and anchored motion
calibration. Only the straightened arm also regressed decoded velocities
to signed teacher endpoint velocities on the routed axes. The training
target allowed one velocity for frames 4–8 and another for frames 8–12,
weighted by how well each line described the smoothed training teacher
trajectory. It excluded static or nearly reversing targets. Forecasting
and evaluation used the unchanged causal inference path.

| Candidate on 16 fresh seeds | Worst routed motion vs. ablation | Overall / routed velocity-change reduction | Frame-12 feature MAE / position error |
| --- | ---: | ---: | ---: |
| Signed targets, weight 8 | 81.43% | 1.67% / 3.89% | 1.3746 / **7.0489 px** |
| Signed targets, weight 24 | 77.06% | 3.12% / 7.20% | 1.3765 / 7.0843 px |
| Matched ablation | — | — | **1.3725** / 7.0755 px |

Both weights passed the motion gates and beat same-representation
copy-last. Neither passed the geometry gates or improved both forecast
errors over the ablation. CPU replay reproduced the saved development
forecasts and geometry/motion statistics, and the decoder stayed frozen
in every final arm. See `runs/axis_motion_signed_target_dev_plan.json`
and `runs/axis-motion-signed-target-dev/development_summary.json`.
Neither candidate qualified for LaSOT preregistration or scoring.

## Development: high-frequency straightening

The treatment penalizes **changes in latent acceleration** rather than
acceleration itself, so smooth acceleration is not penalized merely for
being nonzero. It averages the velocity-normalized penalty over the whole
latent trajectory and the observed-context routed covectors. Both arms
retain the same calibrated motion anchor, forecast-aware losses, adaptive
recurrence and frozen decoder. The evaluation gates still measure the
original acceleration-based geometry and decoded motion.

On the first 16 fresh development pairs, weight 24 improved frame-12
feature MAE from **1.3732 to 1.3270** and position error from **7.6180 to
7.3660 px**. Both geometry gates passed, but seed 30607 retained **47.38%**
of the ablation's routed motion, below the 50% floor. Weight 8 also failed
eligibility. These results are in `runs/axis-motion-jerk-dev/development_summary.json`.

The follow-up tested weights 16 and 20 on a separate 16-seed development
cohort. Both cleared every motion and geometry gate. Neither lowered
both forecast errors:

| Frame-12 development forecast | Feature MAE | Position error | Worst routed motion vs. ablation |
| --- | ---: | ---: | ---: |
| High-frequency straightening, weight 16 | 1.3926 | 6.7499 px | 54.83% |
| High-frequency straightening, weight 20 | **1.3712** | 6.6965 px | 54.08% |
| Matched ablation | 1.3810 | **6.6250 px** | — |

Weight 20 reduced whole and routed velocity change by **33.10%** and
**29.26%**, respectively. It lowered feature MAE by **0.70%** but
raised position error by **1.08%**. CPU replay reproduced the saved
motion, geometry and forecast metrics. See
`runs/axis_motion_jerk_intermediate_dev_plan.json` and
`runs/axis-motion-jerk-intermediate-dev/development_summary.json`.
No candidate qualified for a LaSOT preregistration, and no holdout
features or scores were produced.

## Development: stronger routed-motion anchor for high-frequency straightening

Both arms tripled the shared penalty on relative routed-motion drift from
their same-seed anchor (effective coefficient **48 → 144** for that term).
Nothing else changed in the shared training stages. On seeds 30801–30816,
both high-frequency settings cleared all original motion and geometry
gates.

| Frame-12 development forecast | Feature MAE | Position error | Worst routed motion vs. ablation |
| --- | ---: | ---: | ---: |
| Stronger anchor, weight 24 | 1.3861 | 7.3592 px | 64.03% |
| Stronger anchor, weight 32 | **1.3659** | **7.2273 px** | 61.17% |
| Matched stronger-anchor ablation | 1.3828 | 7.4007 px | — |

Weight 32 lowered feature MAE by **1.22%** and position error by **2.34%**
versus the matched ablation. It reduced whole-trajectory velocity change
by **30.68%** and routed velocity change by **30.76%**. CPU replay
reproduced the motion, geometry and forecast metrics for its weakest
routed-motion seed (30811). All 48 final arms kept their decoder frozen.
The development result is in
`runs/axis-motion-jerk-strong-anchor-dev/development_summary.json`.

`runs/axis_motion_jerk_strong_anchor_lasot_plan.json` locally preregisters
only weight 32 against its stronger-anchor ablation, on seeds
40001–40384 and the untouched **384-video LaSOT manifest**. The fresh
384-pair validation run must pass all unchanged gates before holdout
feature extraction. The independent holdout repeats the gates and the
four paired forecast intervals. No prospective seeds or LaSOT forecasts
were run as part of this development comparison.

The prospective run writes its per-seed validation checkpoints to
`runs/axis-motion-jerk-strong-anchor-replication`. All **384** pairs
completed. Both geometry gates and the overall decoded-motion gate held,
but **four pairs** fell below the 50% routed-motion floor. Seed 40188 was
lowest at **36.90%** of its matched ablation's routed motion; independent
CPU replay reproduced its forecasts and gate metrics. Every final
checkpoint kept the same-seed decoder bitwise frozen.

Frame-12 validation feature MAE was **1.3719 vs. 1.3851** and position
error **6.9794 vs. 7.0213 px**, straightened versus matched. These are
validation results only. The final `holdout_gate.json` denied LaSOT
access, and the queued scorer exited before downloading or extracting
holdout features. The locked manifest is unchanged.
`runs/axis-motion-jerk-strong-anchor-replication/verified_final_validation.json`
records the independent audit.

## Development: preserving motion on each routed axis

In the four failed weight-32 replication pairs, pooled training routed
motion retained 91–97% of the matched ablation's RMS, while 41–49% of
individual training routes fell below half their shared anchor's RMS.
The next comparison kept the shared pooled penalty and added the same
per-route RMS shortfall penalty to both arms. Only the treatment used
the weight-32 jerk penalty. The plan is
`runs/axis_motion_jerk_per_route_dev_plan.json`.

| Frame-12 DAVIS validation, 32 fresh seed pairs | Feature MAE | Position error |
| --- | ---: | ---: |
| Weight 32 with per-route motion preservation | 1.5113 | 7.6323 px |
| Matched ablation | 1.4101 | 7.3731 px |
| Same-representation copy-last | 1.5598 | 7.9302 px |

All pairs passed the motion gates (minimum routed motion **71.69%**).
Mean whole and routed velocity change decreased **27.24%** and **27.01%**,
but seed 30927 increased routed velocity change by **0.69%**, failing its
geometry gate. Both forecast errors increased against the matched
ablation. CPU replay reproduced all four horizons and the gate metrics
for the weakest motion and geometry seeds. See
`runs/axis-motion-jerk-per-route-dev/verified_development.json`.
No candidate qualified for LaSOT preregistration; the manifest remains
unchanged. The preceding replication's original trainer and runner are
preserved as `locked_*.py` in its run directory.

On 32 fresh seeds (31001–31032), reducing the shared per-route anchor
weight from 3 to 1 while leaving the pooled anchor unchanged cleared
every motion and geometry gate. The weakest pair retained **62.39%**
of the ablation's routed motion; mean whole and routed velocity change
fell **30.67%** and **31.12%**. Frame-12 feature MAE was **1.4349 vs.
1.3816** and position error **7.4920 vs. 7.4493 px**, straightened versus
matched. Both errors increased, so this recipe did not qualify for
LaSOT. CPU replay reproduced all four forecast horizons and gate
metrics for seeds 31016 and 31022. See
`runs/axis-motion-jerk-weaker-per-route-dev/verified_development.json`.

Reducing the shared per-route weight again to **0.25** on 32 fresh
pairs (31101–31132) cleared both geometry gates and the overall-motion
gate, but seed **31128** retained only **47.64%** of its matched
ablation's routed motion (50% required). Frame-12 feature MAE was
**1.4012 vs. 1.3878** and position error **7.0370 vs. 7.0015 px**,
straightened versus matched. CPU replay confirmed the failing seed's
motion ratio and both errors at all four horizons. The candidate did
not qualify for LaSOT. See
`runs/axis-motion-jerk-per-route-025-dev/verified_development.json`.

Weight-24 straightening with the shared per-route weight fixed at **1**
passed all motion and geometry gates on 32 fresh pairs (31201–31232).
The weakest pair retained **53.49%** of the ablation's routed motion;
mean whole and routed velocity change fell **25.57%** and **27.02%**.
Frame-12 feature MAE was **1.4602 vs. 1.3913** and position error
**7.0844 vs. 6.7779 px**, straightened versus matched. Both errors
increased, so this candidate did not qualify for LaSOT. CPU replay
reproduced all four forecast horizons and the gate metrics for the
weakest motion and geometry pairs. See
`runs/axis-motion-jerk24-per-route-dev/verified_development.json`.

Weight-16 straightening with the same shared per-route weight of **1**
passed the motion gates on 32 fresh pairs (31301–31332), retaining at
least **70.55%** of the ablation's routed motion. Mean routed velocity
change fell **16.52%**, but two seeds (31303 and 31320) increased it
and failed their per-seed geometry gate. Frame-12 feature MAE was
**1.4792 vs. 1.3839** and position error **7.4526 vs. 7.0003 px**,
straightened versus matched. CPU replay reproduced both failures and
the weakest motion pair's scores at all four horizons. No new LaSOT
preregistration was made. See
`runs/axis-motion-jerk16-per-route-dev/verified_development.json`.

Weight-32 straightening with a shared per-route weight of **0.5**
cleared all motion and geometry gates on 32 fresh pairs (31401–31432).
The weakest pair retained **53.35%** of the ablation's routed motion,
and mean whole and routed velocity change fell **34.21%** and **31.75%**.
Frame-12 feature MAE was **1.3980 vs. 1.3832** and position error
**7.1030 vs. 7.0519 px**, straightened versus matched. Neither forecast
error improved, so the candidate did not qualify for LaSOT. CPU replay
reproduced all four forecast horizons and gate metrics for the weakest
motion and geometry pairs. See
`runs/axis-motion-jerk-per-route-05-dev/verified_development.json`.

## Run

From this directory with CUDA-enabled PyTorch:

```bash
for seed in 11 22 33 44; do
    python train_level0.py --seed "$seed" --steps 5000 --out "runs/synthetic-$seed"
done
```

The two-coordinate synthetic follow-up uses the same four training seeds
and a fresh 2,048-clip test set. Add `--dynamics 2 --test-seed 100004`
and use output directories `runs/synthetic-2d-$seed`.

For the VOT check, also install NumPy and Pillow and have `curl` on `PATH`:

```bash
python prepare_vot.py runs/vot_source runs/vot
for seed in 11 22 33 44 55 66; do
    python train_level0.py --seed "$seed" --steps 5000 --vot runs/vot --out "runs/vot-$seed"
done
```

Each run writes `metrics.json` and two checkpoints containing encoder weights
and their fitted position probes. Use new output directories for reruns.

For the pretrained follow-up, additionally install Transformers with
V-JEPA 2 support. The extractor downloads the pinned backbone once:

```bash
python prepare_vot.py runs/vot_source runs/vot_rgb --rgb
python cache_vjepa.py runs/vot_rgb runs/vot_vjepa
for seed in 11 22 33 44; do
    python train_vjepa.py runs/vot_vjepa "runs/vjepa-$seed" --seed "$seed"
done
```

For the motion-preserving follow-up, build the new split after the
pretrained feature cache exists:

```bash
python prepare_vot.py runs/vot_source runs/vot_motion_rgb --rgb --motion-holdout
python cache_vjepa.py runs/vot_motion_rgb runs/vot_motion_validation --split validation
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/vot_vjepa runs/vot_motion_validation/validation.pt \
        "runs/motion-$seed" --seed "$seed"
done
python motion_experiment.py select runs/motion_selection.json runs/motion-{11,22,33,44}
python cache_vjepa.py runs/vot_motion_rgb runs/vot_motion_test --split test
python motion_experiment.py test runs/vot_vjepa runs/vot_motion_test/test.pt \
    runs/motion_selection.json runs/motion_test.json
```

For Level 1, keep the existing validation cache and reserve the last
eight source videos for the final test:

```bash
python prepare_vot.py runs/vot_source runs/vot_level1_rgb --rgb --level1-holdout
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/vot_vjepa runs/vot_motion_validation/validation.pt \
        "runs/level1-$seed" --seed "$seed" --level1
done
python motion_experiment.py select runs/level1_selection.json runs/level1-{11,22,33,44} --level1
python cache_vjepa.py runs/vot_level1_rgb runs/vot_level1_test --split test
python motion_experiment.py test runs/vot_vjepa runs/vot_level1_test/test.pt \
    runs/level1_selection.json runs/level1_test.json --prior-test runs/vot_motion_test/test.pt
```

For the speed-aware DAVIS experiment:

```bash
python prepare_davis.py runs/davis2017_480p.zip runs/davis_dev_rgb
python cache_vjepa.py runs/davis_dev_rgb runs/davis_dev_vjepa --split train --split probe --split validation
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis_dev_vjepa runs/davis_dev_vjepa/validation.pt \
        "runs/speed-$seed" --seed "$seed" --speed-aware
done
python motion_experiment.py select runs/speed_selection.json runs/speed-{11,22,33,44} --speed-aware
python prepare_davis.py runs/davis2017_480p.zip runs/davis_test_rgb --test
python cache_vjepa.py runs/davis_test_rgb runs/davis_test_vjepa --split test
python motion_experiment.py test runs/davis_dev_vjepa runs/davis_test_vjepa/test.pt \
    runs/speed_selection.json runs/speed_test.json
```

For the scale-invariant experiment, download the official
[SegTrack v2 archive](https://web.engr.oregonstate.edu/~lif/SegTrack2/SegTrackv2.zip)
as `runs/segtrackv2.zip`, then run:

```bash
python prepare_davis.py runs/davis2017_480p.zip runs/davis2_dev_rgb --frame-step 2
python cache_vjepa.py runs/davis2_dev_rgb runs/davis2_dev_vjepa --split train --split probe --split validation
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/gauge-$seed" --seed "$seed" --constrained-velocity --fix-gauge
done
python motion_experiment.py select runs/gauge_selection.json runs/gauge-{11,22,33,44} --constrained-velocity --fix-gauge
python prepare_segtrack.py runs/segtrackv2.zip runs/segtrack_test_rgb \
    --vot-source runs/vot_source --davis-archive runs/davis2017_480p.zip
python cache_vjepa.py runs/segtrack_test_rgb runs/segtrack_test_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/segtrack_test_vjepa/test.pt \
    runs/gauge_selection.json runs/gauge_test.json
```

For the causal straightening gate and RGB-D holdout:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/causal-$seed" --seed "$seed" --causal-straightening
done
python motion_experiment.py select runs/causal_selection.json runs/causal-{11,22,33,44} --causal-straightening
python prepare_rgbd.py runs/vot_rgbd_source runs/rgbd_test_rgb --vot-source runs/vot_source \
    --davis-archive runs/davis2017_480p.zip --segtrack-archive runs/segtrackv2.zip
python cache_vjepa.py runs/rgbd_test_rgb runs/rgbd_test_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/rgbd_test_vjepa/test.pt \
    runs/causal_selection.json runs/causal_rgbd_test.json --prior-test runs/vot_vjepa/test.pt \
    --prior-test runs/vot_motion_test/test.pt --prior-test runs/vot_level1_test/test.pt \
    --prior-test runs/davis_test_vjepa/test.pt --prior-test runs/segtrack_test_vjepa/test.pt
```

For the velocity-initialized recurrence and second RGB-D cohort:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/velocity-init-$seed" --seed "$seed" --velocity-initialized
done
python motion_experiment.py select runs/velocity_init_selection.json \
    runs/velocity-init-{11,22,33,44} --velocity-initialized
python prepare_rgbd.py runs/vot_rgbd_velocity_source runs/rgbd_velocity_rgb --vot-source runs/vot_source \
    --davis-archive runs/davis2017_480p.zip --segtrack-archive runs/segtrackv2.zip \
    --prior-rgbd-source runs/vot_rgbd_source
python cache_vjepa.py runs/rgbd_velocity_rgb runs/rgbd_velocity_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/rgbd_velocity_vjepa/test.pt \
    runs/velocity_init_selection.json runs/velocity_init_test.json --prior-test runs/rgbd_test_vjepa/test.pt
python motion_experiment.py test runs/davis2_dev_vjepa runs/rgbd_velocity_vjepa/test.pt \
    runs/causal_selection.json runs/velocity_holdout_last_state.json --prior-test runs/rgbd_test_vjepa/test.pt
```

For observed-context selective straightening:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/selective-$seed" --seed "$seed" --predictable-motion --matched-run "runs/velocity-init-$seed"
done
python motion_experiment.py select runs/selective_selection.json runs/selective-{11,22,33,44} --predictable-motion
python prepare_rgbd.py runs/vot_sts_fresh_source runs/sts_selective_rgb \
    --vot-source runs/vot_source --davis-archive runs/davis2017_480p.zip \
    --segtrack-archive runs/segtrackv2.zip --prior-rgbd-source runs/vot_rgbd_source \
    --prior-rgbd-source runs/vot_rgbd_velocity_source --sts-extra
python cache_vjepa.py runs/sts_selective_rgb runs/sts_selective_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/sts_selective_vjepa/test.pt \
    runs/selective_selection.json runs/selective_sts_test.json
python motion_experiment.py test runs/davis2_dev_vjepa runs/sts_selective_vjepa/test.pt \
    runs/velocity_init_selection.json runs/selective_sts_global_control.json
```

For the fixed-operator and decoder validation experiment:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/direction-frozen-$seed" --seed "$seed" --predictable-directions \
        --freeze-operator --matched-run "runs/velocity-init-$seed"
done
python motion_experiment.py select runs/direction_frozen_selection.json \
    runs/direction-frozen-{11,22,33,44} --predictable-directions --freeze-operator
```

For the jointly trained comparison and held-out evaluation:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/direction-$seed" --seed "$seed" --predictable-directions --matched-run "runs/velocity-init-$seed"
done
python motion_experiment.py select runs/direction_selection.json runs/direction-{11,22,33,44} --predictable-directions
python prepare_rgbd.py runs/vot_rgbd_direction_source runs/rgbd_direction_rgb --vot-source runs/vot_source \
    --davis-archive runs/davis2017_480p.zip --segtrack-archive runs/segtrackv2.zip \
    --prior-rgbd-source runs/vot_rgbd_source --prior-rgbd-source runs/vot_rgbd_velocity_source \
    --prior-sts-source runs/vot_sts_fresh_source --next-count 8 --stride 16
python cache_vjepa.py runs/rgbd_direction_rgb runs/rgbd_direction_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/rgbd_direction_vjepa/test.pt \
    runs/direction_selection.json runs/direction_rgbd_test.json \
    --prior-test runs/davis_test_vjepa/test.pt --prior-test runs/segtrack_test_vjepa/test.pt \
    --prior-test runs/vot_vjepa/test.pt --prior-test runs/vot_motion_test/test.pt \
    --prior-test runs/vot_level1_test/test.pt \
    --prior-test runs/rgbd_test_vjepa/test.pt --prior-test runs/rgbd_velocity_vjepa/test.pt \
    --prior-test runs/sts_selective_vjepa/test.pt
```

For the frozen comparison with a shared routed-motion loss:

```bash
for seed in 11 22 33 44; do
    python motion_experiment.py tune runs/davis2_dev_vjepa runs/davis2_dev_vjepa/validation.pt \
        "runs/axis-motion-$seed" --seed "$seed" --predictable-directions --freeze-operator \
        --preserve-routed-motion --matched-run "runs/velocity-init-$seed"
done
python motion_experiment.py select runs/axis_motion_selection.json runs/axis-motion-{11,22,33,44} \
    --predictable-directions --freeze-operator --preserve-routed-motion
python prepare_rgbd.py runs/vot_rgbd_axis_motion_source runs/rgbd_axis_motion_rgb \
    --vot-source runs/vot_source --davis-archive runs/davis2017_480p.zip --segtrack-archive runs/segtrackv2.zip \
    --prior-rgbd-source runs/vot_rgbd_source --prior-rgbd-source runs/vot_rgbd_velocity_source \
    --prior-rgbd-source runs/vot_rgbd_direction_source --prior-sts-source runs/vot_sts_fresh_source \
    --next-count 9 --stride 16
python cache_vjepa.py runs/rgbd_axis_motion_rgb runs/rgbd_axis_motion_vjepa --split test
python motion_experiment.py test runs/davis2_dev_vjepa runs/rgbd_axis_motion_vjepa/test.pt \
    runs/axis_motion_selection.json runs/axis_motion_rgbd_test.json \
    --prior-test runs/davis_test_vjepa/test.pt --prior-test runs/segtrack_test_vjepa/test.pt \
    --prior-test runs/vot_vjepa/test.pt --prior-test runs/vot_motion_test/test.pt --prior-test runs/vot_level1_test/test.pt \
    --prior-test runs/rgbd_test_vjepa/test.pt --prior-test runs/rgbd_velocity_vjepa/test.pt \
    --prior-test runs/sts_selective_vjepa/test.pt --prior-test runs/rgbd_direction_vjepa/test.pt
```

For the independent confirmation, using up to four GPUs for feature extraction:

```bash
plan=runs/axis_motion_confirmation_plan.json
rgb=runs/vot_lt_confirmation_rgb
cache=runs/vot_lt_confirmation_vjepa
python prepare_lt_confirmation.py "$plan" runs/vot_lt_confirmation_source "$rgb"
mkdir -p "$cache"
pids=()
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$shard" python cache_vjepa.py "$rgb/$shard" "$cache/$shard" --split test &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || exit; done
python confirm_axis_motion.py merge "$rgb/manifest.json" "$cache/test.pt" "$cache"/{0,1,2,3}/test.pt
prior=()
for cohort in davis_test_vjepa segtrack_test_vjepa vot_vjepa vot_motion_test vot_level1_test \
    rgbd_test_vjepa rgbd_velocity_vjepa sts_selective_vjepa rgbd_direction_vjepa rgbd_axis_motion_vjepa; do
    prior+=(--prior-test "runs/$cohort/test.pt")
done
python motion_experiment.py test runs/davis2_dev_vjepa "$cache/test.pt" \
    runs/axis_motion_selection.json runs/axis_motion_lt_test.json "${prior[@]}"
python confirm_axis_motion.py confirm "$plan" "$cache/test.pt" \
    runs/axis_motion_lt_test.json runs/axis_motion_confirmation.json
```

To reproduce the replication sizing calculation from the existing VOT LT report:

```bash
python size_axis_motion_replication.py runs/axis_motion_replication_plan.json /path/to/new-sizing.json
```

For the preregistered training and holdout screening:

```bash
plan=runs/axis_motion_replication_plan.json
out=runs/axis-motion-replication
mkdir -p "$out"
sha256sum -c runs/axis_motion_replication_inputs.sha256
pids=()
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$shard" python run_axis_motion_replication.py "$plan" "$out" --shard "$shard" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || exit; done
python run_axis_motion_replication.py "$plan" "$out"
```

The screening command can run independently. It reads annotations and
thumbnail frames from the pinned archives and saves the ordered cohort
only after comparing against prior sources and earlier accepted videos.

```bash
python screen_lasot_replication.py "$plan" "$out"
```
