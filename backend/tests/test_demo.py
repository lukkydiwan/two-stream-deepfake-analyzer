"""The PyTorch-free demo must match backend/inference.py, and give clear messages for bad input."""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gradio")
pytest.importorskip("onnxruntime")
BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND.parent / "demo")]
import data
import inference
from model import load_checkpoint

CHECKPOINT = data.ROOT / "checkpoints" / "both.pt"
if not CHECKPOINT.exists() or not (BACKEND.parent / "demo" / "models" / "detector.onnx").exists():
    pytest.skip("trained weights not present", allow_module_level=True)
import app
import detector

RAW = data.ROOT / "raw_videos"
needs_data = pytest.mark.skipif(not RAW.exists(), reason="dataset not present")


def make_video(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()
    return str(path)


def message(path, is_video):
    text, faces, heat = app.handle(str(path), is_video)
    assert faces == [] and heat == []
    return text


CLIPS = [("id0_0000", 0), ("id0_id1_0002", 1), ("id49_0002", 0), ("id50_id52_0008", 1)]


def raw(video, label):
    return RAW / ("Celeb-fake" if label else "Celeb-real") / f"{video}.mp4"


@needs_data
@pytest.mark.parametrize("video,label", [c for c in CLIPS if raw(*c).exists()])
def test_demo_matches_pytorch_pipeline(video, label):
    torch = pytest.importorskip("torch")
    model, _ = load_checkpoint(CHECKPOINT)
    cropper = inference.FaceCropper("cpu")
    frames = list(detector.video_frames(raw(video, label)))
    expected_frames = inference.sample_video(raw(video, label))
    assert len(frames) == len(expected_frames)
    for a, b in list(zip(frames, expected_frames))[::5]:
        assert (a == b).all()
        crop, n, conf = detector.crop_face(a)
        ref, n_ref, conf_ref = cropper(b)
        assert n == n_ref and abs(conf - conf_ref) < 1e-3
        if ref is None:
            continue
        assert np.abs(crop.astype(int) - np.asarray(ref).astype(int)).mean() < 0.5
        p, cam = detector.score(np.asarray(ref))
        assert abs(p - inference.score_crops(model, [ref])[0]) < 1e-3
        cam_ref = inference.grad_cam(model, data.to_tensor(ref)[None])["rgb"][0]
        assert np.abs(cam - cam_ref).mean() < 0.02


@needs_data
def test_upload_is_deleted(tmp_path):
    upload = tmp_path / "clip.mp4"
    shutil.copy(raw("id0_id1_0002", 1), upload)
    text, faces, heat = app.handle(str(upload), True)
    assert "Looks fake" in text and len(faces) == len(heat) == 20
    assert not upload.exists()


@needs_data
def test_several_faces_are_reported(tmp_path):
    a, b = (inference.sample_video(RAW / "Celeb-real" / f"{v}.mp4")[0] for v in ("id0_0000", "id1_0000"))
    h = min(a.shape[0], b.shape[0])
    path = tmp_path / "two.png"
    Image.fromarray(np.hstack([a[:h], b[:h]])).save(path)
    text, faces, _ = app.handle(str(path), False)
    assert "faces were found" in text and len(faces) == 1


def test_no_face(tmp_path):
    noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    for name, arr in (("noise", noise), ("blank", np.full((480, 640, 3), 128, np.uint8))):
        Image.fromarray(arr).save(tmp_path / f"{name}.png")
        assert "No face was found" in message(tmp_path / f"{name}.png", False), name
    assert "No face was found" in message(make_video(tmp_path / "v.mp4", [noise] * 20), True)


def test_tiny_image(tmp_path):
    Image.new("RGB", (8, 8)).save(tmp_path / "tiny.png")
    assert "too small" in message(tmp_path / "tiny.png", False)


def test_long_video(tmp_path):
    path = make_video(tmp_path / "long.mp4", [np.zeros((64, 64, 3), np.uint8)] * 70, fps=1)
    assert "70 seconds long" in message(path, True)


def test_video_above_1080p(tmp_path):
    path = make_video(tmp_path / "big.mp4", [np.zeros((1440, 2560, 3), np.uint8)] * 3)
    assert "larger than 1080p" in message(path, True)


def test_bad_files(tmp_path):
    for name, is_video, expected in (("a.jpg", False, "could not be opened"), ("a.mp4", True, "could not be read")):
        for content in (b"", b"not a real file" * 100):
            (tmp_path / name).write_bytes(content)
            assert expected in message(tmp_path / name, is_video)


def test_missing_and_oversized(tmp_path, monkeypatch):
    assert "add a file first" in message("", True)
    assert "add a file first" in message(tmp_path / "gone.mp4", True)
    monkeypatch.setattr(app, "MAX_MB", 0)
    (tmp_path / "big.mp4").write_bytes(b"x")
    assert "larger than" in message(tmp_path / "big.mp4", True)


def test_header_uses_saved_results():
    assert app.NOTE in app.header()
    saved = json.loads((data.ROOT / "results" / "results.json").read_text())["modes"]["both"]
    assert app.INFO["test_auc"] == saved["video"]["auc"] and app.INFO["threshold"] == saved["threshold"]
    assert f"{app.INFO['test_auc']:.3f}" in app.header()
