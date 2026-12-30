# Two-Stream Deepfake Analyzer

![Python](https://img.shields.io/badge/Python-3.10-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Celeb--DF%20v2-blue?style=for-the-badge)

A face-swap detector trained on Celeb-DF v2. It scores face crops from a video with two EfficientNet-B0 networks: one sees the RGB image, the other sees noise left by three fixed SRM filters. It is tested only on **people it never saw in training**.

> Research demo trained on Celeb-DF v2. It can be wrong and must not be used as proof.

**Live demo:** https://deepfake-face-swap-detector.onrender.com

The demo runs on a free server. The first visit can take about a minute to wake it, and a video can take a few minutes (a 5-second test clip took about 95 seconds). Uploads are deleted after scoring.

## Results

`rgb` and `srm` use one stream each, and `both` uses the two together. The test set was scored once, after all three models were final.

<!-- results:start -->
| Mode | Video AUC (95% CI) | Accuracy (95% CI) | Balanced acc. | Precision | Recall | F1 | Real called fake | Fakes missed | Frame AUC |
|---|---|---|---|---|---|---|---|---|---|
| `rgb` | 0.993 (0.981 to 1.000) | 96.5% (93.1% to 99.3%) | 96.6% | 0.957 | 0.971 | 0.964 | 3 of 76 | 2 of 68 | 0.980 |
| `srm` | 0.983 (0.967 to 0.995) | 93.1% (88.9% to 97.2%) | 92.9% | 0.953 | 0.897 | 0.924 | 3 of 76 | 7 of 68 | 0.953 |
| `both` | 0.993 (0.980 to 1.000) | 98.6% (96.5% to 100.0%) | 98.7% | 0.971 | 1.000 | 0.986 | 2 of 76 | 0 of 68 | 0.978 |

Test set: 144 videos (76 real, 68 fake), 2880 frames. Intervals: 2000 bootstrap resamples over videos.

AUC of `both` minus `rgb`: +0.0004 (95% CI -0.0040 to +0.0056).
<!-- results:end -->

**The SRM noise stream does not measurably improve AUC over RGB alone.** `both` makes fewer mistakes than `rgb`, but the gap is only a few videos.

![Test AUC with 95% intervals](backend/plots/test_auc.png)
![Fake probability of every test video](backend/plots/score_spread.png)

More figures are in [`backend/plots`](backend/plots). The mistakes are covered in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md).

## What went wrong the first time

The first version of this README claimed **99.2% accuracy. That number was invalid.**

- **The test videos were training videos.** All 100 videos in the "new" test folder were also in the training folder.
- **Validation leaked too.** The 98.7% validation score came from a random split by frame, so frames of one video were in both training and validation.
- **The description was wrong.** It named EfficientNet-B4, TensorFlow and 30 SRM filters. The code used EfficientNet-B0, PyTorch and 3 filters.
- **One plot was hard-coded.** Its last loss value was a single batch, not the epoch average.

I split the data again by person, retrained from ImageNet weights and tested once. The corrected results are in the table above. They are still high, but they answer a different question: how well the model does on new people, scored per video, with intervals. The old number only measured videos the model had already seen.

Because two AUCs are above 0.99, I looked for leaks before accepting them:

<!-- checks:start -->
| Check | Result |
|---|---|
| Same person under two IDs? | 59 IDs compared by face embedding. Closest pair of different IDs: 0.60. Same person: median 0.89, 5th percentile 0.75. No suspect pair. |
| `rgb`: face or scene? | Fake face in the real scene scores 0.81; real face in the fake scene scores 0.05. The score follows the face in 55 of 55 pairs. |
| `srm`: face or scene? | Fake face in the real scene scores 0.53; real face in the fake scene scores 0.08. The score follows the face in 54 of 55 pairs. |
| `both`: face or scene? | Fake face in the real scene scores 0.86; real face in the fake scene scores 0.05. The score follows the face in 55 of 55 pairs. |
<!-- checks:end -->

For the face-or-scene check, I took the same frame from a fake and from its original clip, and swapped only the face area. No identical or nearly identical frame appears in two splits, and simple features such as sharpness, brightness and bitrate do not separate the classes. An earlier check that greyed out the face or background was inconclusive, because it broke the models either way.

The old notebook is kept in [`backend/archive`](backend/archive) with a warning.

## How it works

![Architecture](deepfake_banner.svg)

1. Take up to 20 evenly spaced frames from the video.
2. Find the largest face in each frame with MTCNN and crop it to 224 x 224.
3. **RGB stream:** EfficientNet-B0 on the normalised crop (1280 features).
4. **SRM stream:** the same normalised crop through three fixed 3 x 3 high-pass filters, then a second EfficientNet-B0 (1280 features).
5. Join the features, then Linear 512, ReLU, dropout 0.5 and Linear 1, giving one logit.
6. Average the frame probabilities to get the video's score.

Training uses `BCEWithLogitsLoss` weighted from the training data, AdamW, mixed precision and mild augmentation (flip, JPEG compression, blur, brightness). The saved epoch is the one with the best validation video AUC. The decision threshold is also chosen on validation.

## Dataset and split

[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics) has 590 real and 5,639 fake celebrity videos. This project uses 500 of each, with about 20 face crops per video. The dataset is not included here; request it from its authors.

<!-- splits:start -->
| Split | People | Real videos | Fake videos |
|---|---|---|---|
| train | all others | 333 | 373 |
| val | id49 to id58 | 91 | 59 |
| test | id39 to id48 | 76 | 68 |
<!-- splits:end -->

Each fake involves two people, and both must belong to the same split. The tests in `backend/tests` check that no video, person or identical image appears in two splits.

## Limitations

- **One dataset.** Nothing here shows how it does on other deepfake methods, phone video or heavy compression.
- **Only 10 people in the test set.** The intervals resample videos as if they were independent, so the real uncertainty is probably larger.
- **One training seed.** Small gaps between modes may be chance.
- **Face swaps only.** It is not built for lip-sync, face editing or fully generated faces.
- **Some training crops are not faces**, because the extraction kept the largest detected box.

## Setup

You need Python 3.10. Training needs an NVIDIA GPU; `both` used about 3 GB of GPU memory at batch size 24.

```bash
git clone https://github.com/lukkydiwan/two-stream-deepfake-analyzer.git
cd two-stream-deepfake-analyzer/backend
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip

# NVIDIA GPU only:
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

Put the face crops in `backend/processed/Celeb-real/<video>/*.jpg` and `backend/processed/Celeb-fake/<video>/*.jpg`.

## Run it

Run these from `backend`:

```bash
python data.py                    # write splits.csv
python -m pytest tests            # check the split and the scoring
python train.py --mode rgb
python train.py --mode srm
python train.py --mode both
python evaluate.py                # one test run; refuses to run if results.json exists
python leakage_checks.py people   # downloads face-recognition weights (112 MB)
python leakage_checks.py focus
python leakage_checks.py swap     # needs the original videos in raw_videos/
python plots.py
python report.py                  # fill the tables in this README
```

Score one video or image with a model you trained (weights are not in this repo):

```bash
python inference.py --checkpoint checkpoints/both.pt --input clip.mp4
```

### Run the demo on your PC

Use a separate environment. From the repository root, after training `both`:

```bash
pip install -r backend/requirements.txt onnx
python demo/export_model.py       # writes demo/models (not in this repo)
pip install -r demo/requirements.txt
python demo/app.py                # opens on http://127.0.0.1:7860
```

The demo uses ONNX Runtime instead of PyTorch so that it fits a small server. `backend/tests/test_demo.py` checks that it gives the same scores.

## Files

| Path | Purpose |
|---|---|
| `backend/data.py` | Person split, preprocessing, augmentation, dataset |
| `backend/model.py` | The network, with `rgb`, `srm` and `both` modes |
| `backend/train.py` | Training and epoch selection |
| `backend/evaluate.py` | Thresholds, the single test run, bootstrap intervals |
| `backend/inference.py` | Face cropping, scoring and Grad-CAM |
| `backend/audit.py`, `backend/leakage_checks.py` | Data audit and leakage checks |
| `backend/plots.py`, `backend/report.py` | Figures and tables from saved files |
| `demo/` | The web demo and the ONNX export script |
| `backend/results/` | Saved metrics, predictions and training history |

## References

- Li et al., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020
- Fridrich and Kodovsky, *Rich Models for Steganalysis of Digital Images*, IEEE TIFS 2012
- Tan and Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019
- Zhou et al., *Two-Stream Neural Networks for Tampered Face Detection*, CVPR Workshops 2017

## Author

**Lakshya Singh** · [LinkedIn](https://linkedin.com/in/lakshya-singh-243510302) · [GitHub](https://github.com/lukkydiwan)
