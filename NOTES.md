# Work log (branch `honest-eval`)

## Phase 1 - inspect
- Local `main` matched `origin/main` (0 ahead, 0 behind) plus uncommitted local changes, which were kept.
- Environment: `backend/venv`, Python 3.10, torch 2.7.1+cu118, CUDA available, RTX 2050, 4.0 GiB VRAM.
- `python backend/audit.py` -> `backend/results/audit.json`. 500 real / 500 fake videos, 9977 / 9991 frames.
  No corrupt images and no empty folders. All crops are 224x224 with the same JPEG quantisation tables.
- 7 videos have fewer than 20 frames. `id27_0005` (real, train) has only 1.
- Shortcut check: single-feature AUCs per video (file size, sharpness, brightness, contrast, source
  resolution, bitrate, fps, length) are all 0.43-0.52, so none separates the classes alone.
- Confirmed: all 100 `new_test_data` videos are also in `processed`.
- **Bad crops:** the old extraction kept MTCNN's largest box, which is sometimes a wall, artwork or an arm.
  Where the background was cropped, a "fake" crop can be pixel-identical to the real one: 37 groups of
  identical frames across videos (e.g. `id52_0000` / `id52_id53_0000`, `id49_0002` / `id49_id57_0002`,
  `id39_0004` / its fakes). Nothing was removed. This is label noise and a limitation.
- No identical or near-identical (cosine > 0.995 at 32x32) frame crosses splits.

## Phase 2 - split by person (`backend/splits.csv`)
| split | real | fake | frames |
|---|---|---|---|
| train | 333 | 373 | 14089 |
| val (id49-id58) | 91 | 59 | 2999 |
| test (id39-id48) | 76 | 68 | 2880 |

- No fake crosses splits, so none was dropped (`splits_dropped.csv` is empty).

## Phase 3 - code
- `data.py`, `model.py`, `train.py`, `evaluate.py`, `inference.py`; old files are in `backend/archive/`.
- Backbone is torchvision's EfficientNet-B0 (ImageNet weights) instead of the unmaintained
  `efficientnet-pytorch`. Same architecture family, and the same 3 SRM kernels as before.
- `evaluate.py` refuses to run until all three modes are trained, and refuses to run on test twice.
- Demo cropping vs saved crops: 152 of 164 sampled crops pixel-identical; the rest differ by a mean of
  at most 4.6/255 (small MTCNN box differences).
- Smoke test (40 videos per class, 2 epochs, validation only) ran end to end for all modes.
  Its scores are a plumbing check, not results.
- Batch size 24 for all modes: `both` reserves 2992 MB, versus 3948 MB at 32.
- 18 pytest tests pass.

## Phase 4a - training (2026-12-30)
Same split and settings for all modes: seed 42, batch 24, AdamW lr 1e-4, weight decay 1e-4, max 12 epochs, patience 4.

| mode | best epoch | epochs run | val video AUC | val frame AUC at that epoch |
|---|---|---|---|---|
| rgb | 10 | 12 (hit the cap) | 0.9870 | 0.9635 |
| srm | 7 | 11 (early stop) | 0.9875 | 0.9546 |
| both | 7 | 11 (early stop) | 0.9925 | 0.9670 |

- Source: `backend/results/history_*.csv`. These are validation scores used to pick the epoch, so they are optimistic. Not test results.
- The gaps between modes are smaller than the epoch-to-epoch swings, on 150 videos and one seed. No conclusion about SRM yet.
- `both` is above 0.99 on validation. If test is too, check for leakage and shortcuts before accepting it.
- The test set has NOT been evaluated.

## Phase 4b - single test run (2026-12-30)
`backend/results/results.json`: 144 test videos (76 real, 68 fake), 2000 bootstrap resamples over videos, thresholds from validation.

| mode | video AUC (95% CI) | accuracy (95% CI) | FP | FN |
|---|---|---|---|---|
| rgb | 0.9928 (0.9807-1.0000) | 0.9653 (0.9306-0.9931) | 3 | 2 |
| srm | 0.9834 (0.9667-0.9952) | 0.9306 (0.8889-0.9722) | 3 | 7 |
| both | 0.9932 (0.9800-1.0000) | 0.9861 (0.9653-1.0000) | 2 | 0 |

- AUC difference both - rgb: +0.0004 (95% CI -0.0040 to +0.0056). No measurable AUC gain from adding SRM.
- Metrics recomputed independently from the saved CSVs: they match.
- rgb and both are above 0.99, so leakage/shortcut checks are required before accepting. Done so far:
  - split tests pass, and the scored videos are exactly the test split;
  - simple features on the test split have AUC 0.458-0.511;
  - in 55 of 55 pairs, each mode scores the fake above the real clip it was made from (same scene),
    so scene or camera alone does not explain the ranking.
- Still open: whether different person IDs are truly different people, and where the models look
  (face vs background). The bootstrap treats videos as independent although test has only 10 people,
  so the intervals are probably too narrow.

## Phase 4c - leakage checks, plots, error analysis (2026-12-30)
- People (`check_people.json`): 59 IDs compared by face embedding, no suspect pair. The facenet-pytorch vggface2 weights were downloaded with the owner's OK.
- Focus by masking (`check_focus.json`): inconclusive. Hiding the background also breaks the models, so masked images are out of distribution.
- Focus by swapping (`check_swap.json`): the score follows the face in 55/55 (rgb), 54/55 (srm) and 55/55 (both) matched pairs.
- Conclusion: no leakage or shortcut found; the test result is accepted with the limits listed in the README. These diagnostics reused test images but changed no checkpoint, threshold or score.
- `plots.py` draws all figures from saved files. `ERROR_ANALYSIS.md` covers the errors.

## Phase 5 - README and install
- `report.py` writes every results table; `tests/test_report.py` fails if a document drifts from `results/`.
- Removed the 99.2% badge and the B4 / TensorFlow / 30-filter claims from the README and banner.
- `requirements.txt` lists only what the code imports. `grad-cam`, `albumentations`, `efficientnet-pytorch`, `torchaudio` and `tqdm` are no longer used.
- First clean install FAILED with `--index-url` (PyTorch's index lacks `flit_core`). README now uses `--extra-index-url`.
- Old plots moved to `backend/archive/plots`.
- Second attempt also FAILED: pip 23.0.1 ran out of memory reading the cached PyTorch file. README now upgrades pip first.
- Third attempt passed in a new environment: `pip check` clean, CUDA available, 14 passed / 6 skipped without the dataset, 20 passed with it, and the same `both` scores as the original environment on two training clips.
- Face-containing files under `backend/archive` are git-ignored and stay local.

## Phase 6 - demo (local only so far)
- `backend/app.py`: Gradio, `both` model, tested on torch 2.8.0 (CPU). 15 validation videos match the saved scores within 0.001.
- Free hosting (checked 2026-12-30): Hugging Face CPU Gradio Spaces need PRO; ZeroGPU is free for up to 2 Spaces
  (verified email, account older than 30 days, torch >= 2.8). Render's free plan has 512 MB; the demo peaks near 1360 MB, so it does not fit.
- Celeb-DF terms (request form): non-commercial research only; items 3 and 4 forbid distributing "any derived data".
  Whether trained weights count is not stated. Weights are not published until the owner decides.
- The owner chose Render, with the model kept private. `demo/` is a PyTorch-free version (ONNX Runtime + NumPy) of the same `both` model:
  scores within about 0.001 of the saved results; face boxes identical to MTCNN on 65 sampled frames.
  Peak memory 282 MB on a normal clip and 409 MB on a 1080p clip (Windows), against Render's 512 MB.
- `demo/models/` is git-ignored in the public repo. The private deployment copy is outside this repo.
- Live on Render's free plan: https://deepfake-face-swap-detector.onrender.com, deployed from a private repo.
  Tested live with a public-domain portrait, never dataset files: a 5-second 480p video took 94 s with the same result as locally,
  a broken file gave the clear message, a photo worked, and the model file cannot be downloaded from the site.
