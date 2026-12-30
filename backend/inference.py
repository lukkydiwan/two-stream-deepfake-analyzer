"""Scoring shared by evaluate.py and the demo, plus face cropping identical to the training crops.

    python inference.py --checkpoint checkpoints/both.pt --input clip.mp4
"""
import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from data import IMAGE_SIZE, to_tensor
from model import load_checkpoint

MARGIN = 20
FRAMES_PER_VIDEO = 20
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@torch.no_grad()
def score_batch(model, x):
    """Fake probability per image for a normalised batch. Full precision, so scores are repeatable."""
    return torch.sigmoid(model(x).float()).cpu().numpy()


def score_crops(model, crops, device="cpu"):
    """Fake probability per RGB PIL face crop."""
    return score_batch(model, torch.stack([to_tensor(c) for c in crops]).to(device))


def video_score(frame_probs):
    """A video's score is the mean of its frame probabilities."""
    return float(np.mean(frame_probs))


def grad_cam(model, x):
    """Grad-CAM of the fake logit. Returns {stream: (N, H, W) array in 0..1}, one map per stream."""
    streams = {n: getattr(model, n + "_net") for n in ("rgb", "srm") if getattr(model, n + "_net") is not None}
    acts, hooks = {}, []
    for name, net in streams.items():
        hooks.append(net.register_forward_hook(lambda _m, _i, out, name=name: acts.__setitem__(name, out)))
    try:
        with torch.enable_grad():
            logits = model(x.detach().requires_grad_(True))
            grads = torch.autograd.grad(logits.sum(), [acts[n] for n in streams])
    finally:
        for h in hooks:
            h.remove()
    maps = {}
    for name, g in zip(streams, grads):
        cam = torch.relu((g.mean(dim=(2, 3), keepdim=True) * acts[name]).sum(1, keepdim=True)).detach()
        cam = torch.nn.functional.interpolate(cam, x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
        maps[name] = (cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)).cpu().numpy()
    return maps


class FaceCropper:
    """Same MTCNN settings as the dataset crops: largest face, 224 px, margin 20, JPEG round trip."""

    def __init__(self, device="cpu"):
        from facenet_pytorch import MTCNN
        self.mtcnn = MTCNN(image_size=IMAGE_SIZE, margin=MARGIN, device=device)

    def __call__(self, rgb):
        """RGB uint8 array -> (PIL crop or None, number of faces, detector confidence for the crop)."""
        from facenet_pytorch.models.utils.detect_face import extract_face
        boxes, probs = self.mtcnn.detect(rgb)
        if boxes is None or len(boxes) == 0:
            return None, 0, 0.0
        face = extract_face(rgb, boxes[0], IMAGE_SIZE, MARGIN)  # boxes are sorted largest first
        face = face.permute(1, 2, 0).numpy().astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Could not encode the face crop")
        return Image.open(io.BytesIO(buf.tobytes())).convert("RGB"), len(boxes), float(probs[0])


def sample_video(path, num_frames=FRAMES_PER_VIDEO):
    """Evenly spaced RGB frames, using the sampling rule of the dataset extraction."""
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total <= 0:
            raise ValueError("Could not read this video")
        interval, frames, i = max(1, total // num_frames), [], 0
        while len(frames) < num_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i % interval == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
        return frames
    finally:
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="image or video; use --crop for an already cropped face")
    ap.add_argument("--crop", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(args.checkpoint, device)
    path = Path(args.input)
    if args.crop:
        crops = [Image.open(path).convert("RGB")]
    else:
        frames = sample_video(path) if path.suffix.lower() in VIDEO_EXTS else [np.asarray(Image.open(path).convert("RGB"))]
        cropper = FaceCropper(device)
        crops = [c for c, _, _ in map(cropper, frames) if c is not None]
        if not crops:
            raise SystemExit("No face found.")
    probs = score_crops(model, crops, device)
    print(f"mode={ckpt['mode']} faces={len(crops)} fake_probability={video_score(probs):.4f}")


if __name__ == "__main__":
    main()
