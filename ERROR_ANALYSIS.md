# Error analysis

All scores come from the single test run saved in `backend/results/`. The tables are written by `python report.py`.
The reasons given below are my reading of the frames, not proven causes.

<!-- errors:start -->
### False positives: real videos called fake

Bold = wrong. The last column is the lowest and highest single-frame score from `both`.

| Video | `rgb` (threshold 0.31) | `srm` (threshold 0.25) | `both` (threshold 0.30) | `both` frame range |
|---|---|---|---|---|
| `id39_0008` | **0.855** | **0.363** | **0.947** | 0.54 to 1.00 |
| `id48_0009` | 0.015 | 0.032 | **0.503** | 0.00 to 0.99 |
| `id39_0006` | **0.373** | **0.453** | 0.283 | 0.00 to 0.99 |
| `id39_0007` | **0.370** | 0.161 | 0.148 | 0.00 to 0.94 |
| `id39_0005` | 0.037 | **0.335** | 0.016 | 0.00 to 0.26 |

### False negatives: fakes that were missed

Bold = wrong. The last column is the lowest and highest single-frame score from `both`.

| Video | `rgb` (threshold 0.31) | `srm` (threshold 0.25) | `both` (threshold 0.30) | `both` frame range |
|---|---|---|---|---|
| `id48_id39_0007` | 0.362 | **0.117** | 0.330 | 0.00 to 1.00 |
| `id43_id41_0004` | **0.154** | 0.842 | 0.372 | 0.00 to 0.99 |
| `id47_id42_0007` | **0.278** | **0.239** | 0.401 | 0.00 to 0.98 |
| `id46_id45_0005` | 0.366 | **0.167** | 0.435 | 0.02 to 1.00 |
| `id46_id48_0000` | 0.610 | **0.100** | 0.497 | 0.01 to 1.00 |
| `id46_id43_0000` | 0.505 | **0.056** | 0.598 | 0.00 to 0.99 |
| `id43_id39_0009` | 0.316 | **0.116** | 0.685 | 0.01 to 1.00 |
| `id41_id42_0006` | 0.844 | **0.036** | 0.955 | 0.46 to 1.00 |

### Where the errors cluster

| Mode | False positives from person id39 | Missed fakes built on id46 clips |
|---|---|---|
| `rgb` | 3 of 3 (id39 has 9 real test videos) | 0 of 2 (there are 11 such fakes) |
| `srm` | 3 of 3 (id39 has 9 real test videos) | 3 of 7 (there are 11 such fakes) |
| `both` | 1 of 2 (id39 has 9 real test videos) | 0 of 0 (there are 11 such fakes) |
<!-- errors:end -->

## Worst false positives

- **`id39_0008` is the worst error.** It is a real clip, and all three modes call it fake. `both` is confident on nearly every frame, so averaging frames cannot rescue it. The face is evenly lit, with smooth, made-up skin, which may resemble the smooth skin of a swapped face.
- **`id48_0009` is a borderline error.** Only `both` gets it wrong. Its frame scores swing across almost the whole range within one clip, and the average lands just above the threshold.
- **One person causes most false positives.** Person id39 accounts for every false positive of `rgb` and `srm`, and one of the two from `both`. With only 10 people in the test set, one person can move the results noticeably.
- **`id39_0005` includes bad input.** Its sampled crops include a flower arrangement and a washed-out transition frame, not only a face. Only `srm` gets it wrong.

## Worst false negatives

- **`both` misses no fakes, but only just.** `id48_id39_0007` scores barely above the threshold. "0 missed" should not be read as "catches every fake".
- **`srm` misses the most.** Three of its misses are fakes built on id46 clips. Two of those are unusually bright and high-contrast, and `srm` scores most of their frames near zero. `rgb` and `both` still catch all three.
- **`id47_id42_0007` changes with the shot.** Some of its frames score near 1 and others near 0. `rgb` and `srm` miss it.
- **`id43_id41_0004` is missed only by `rgb`.** Here the noise stream helps: `srm` is confident that it is fake.

## Does SRM help?

**Not measurably.** Adding the SRM stream to RGB leaves the test AUC essentially unchanged, and the 95% interval of the difference includes zero. `srm` alone has the lowest AUC and misses the most fakes.

`both` makes fewer errors than `rgb` at the chosen thresholds. That is a handful of videos from one training seed, so it is not evidence of a real advantage. It also costs about twice the compute.

## Weak spots in the setup

- **Thresholds are low.** All three sit near 0.3 or below, because some validation fakes score under 0.5. They may not transfer to other data.
- **Some crops are not faces.** The extraction kept the largest detected box, which is sometimes a wall, artwork or an arm. In a few videos the "fake" crops are identical to the real ones.
