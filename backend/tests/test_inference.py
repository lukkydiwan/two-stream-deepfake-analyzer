"""The demo must crop and score exactly like the training/evaluation path."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
import inference
import train
from model import MODES, DeepfakeNet

VIDEOS = [("id0_0000", 0), ("id1_id0_0002", 1), ("id49_0002", 0)]
needs_data = pytest.mark.skipif(not (data.ROOT / "raw_videos").exists() or not data.PROCESSED.exists(),
                                reason="dataset not present")


@needs_data
def test_cropper_reproduces_saved_crops():
    cropper = inference.FaceCropper("cuda" if torch.cuda.is_available() else "cpu")
    diffs = []
    for video, label in VIDEOS:
        saved = data.frame_paths(video, label)
        if not saved:
            continue
        cls = "Celeb-fake" if label else "Celeb-real"
        frames = inference.sample_video(data.ROOT / "raw_videos" / cls / f"{video}.mp4")
        for path in saved[:5]:
            crop, _, _ = cropper(frames[int(path.stem.split("_")[1])])
            a = np.asarray(crop, dtype=int)
            b = np.asarray(Image.open(path).convert("RGB"), dtype=int)
            diffs.append(np.abs(a - b).mean())
    # Most crops are pixel-identical. MTCNN box coordinates can differ by a pixel or so between
    # runs of different library versions, which shifts the remaining crops slightly.
    assert len(diffs) >= 10
    assert np.mean(np.array(diffs) == 0) >= 0.8, diffs
    assert max(diffs) < 8, diffs


@needs_data
@pytest.mark.parametrize("mode", MODES)
def test_inference_and_evaluate_give_the_same_score(mode):
    torch.manual_seed(0)
    model = DeepfakeNet(mode, pretrained=False).eval()
    ds = data.FrameDataset([("id0_0000", 0)])
    loader = torch.utils.data.DataLoader(ds, batch_size=8)
    eval_probs, _ = train.predict(model, loader, "cpu")
    crops = [Image.open(p).convert("RGB") for p, _, _ in ds.items]
    np.testing.assert_allclose(inference.score_crops(model, crops), eval_probs, atol=1e-5)
