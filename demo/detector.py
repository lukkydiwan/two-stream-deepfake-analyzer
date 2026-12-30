"""Face cropping, scoring and Grad-CAM with ONNX Runtime and NumPy.

Reproduces backend/inference.py without PyTorch; backend/tests/test_demo.py checks that the two agree.
The face detection steps follow facenet-pytorch's MTCNN (MIT licence).
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent / "models"
SIZE, MARGIN, FRAMES_PER_VIDEO = 224, 20, 20
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _session(name):
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    o.enable_cpu_mem_arena = False  # keeps memory low on small servers
    s = ort.InferenceSession(str(MODELS / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])
    return lambda x: s.run(None, {"x": x.astype(np.float32)})


DETECTOR, PNET, RNET, ONET = map(_session, ("detector", "pnet", "rnet", "onet"))


# ---------- face detection ----------
def _area_resize(img, h, w):
    """Average pooling to (h, w), the same as torch interpolate(mode='area'). HWC in, HWC out."""
    H, W = img.shape[:2]
    y0, y1 = np.arange(h) * H // h, -(-(np.arange(1, h + 1) * H) // h)
    x0, x1 = np.arange(w) * W // w, -(-(np.arange(1, w + 1) * W) // w)
    s = np.zeros((H + 1, W + 1, 3), np.float64)
    s[1:, 1:] = img.cumsum(0, dtype=np.float64).cumsum(1)
    total = s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]
    return (total / ((y1 - y0)[:, None, None] * (x1 - x0)[None, :, None])).astype(np.float32)


def _nms(boxes, scores, threshold, plus_one=False):
    """Greedy NMS. plus_one uses MTCNN's 'Min' overlap (inclusive pixels, divided by the smaller box)."""
    p = 1.0 if plus_one else 0.0
    x1, y1, x2, y2 = boxes[:, :4].T
    area = (x2 - x1 + p) * (y2 - y1 + p)
    order, keep = np.argsort(-scores, kind="stable"), []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        inter = (np.maximum(0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + p) *
                 np.maximum(0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + p))
        base = np.minimum(area[i], area[rest]) if plus_one else area[i] + area[rest] - inter
        order = rest[inter / base <= threshold]
    return np.array(keep, int)


def _square(b):
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    side = np.maximum(w, h)
    x, y = b[:, 0] + w * 0.5 - side * 0.5, b[:, 1] + h * 0.5 - side * 0.5
    return np.stack([x, y, x + side, y + side, b[:, 4]], 1)


def _refine(b, reg):
    w, h = b[:, 2] - b[:, 0] + 1, b[:, 3] - b[:, 1] + 1
    return np.concatenate([b[:, :4] + reg * np.stack([w, h, w, h], 1), b[:, 4:]], 1)


def _patches(img, b, size):
    H, W = img.shape[:2]
    out, ok = [], []
    for x, y, ex, ey in np.trunc(b[:, :4]).astype(int):
        x, y, ex, ey = max(x, 1), max(y, 1), min(ex, W), min(ey, H)
        ok.append(ey > y - 1 and ex > x - 1)
        if ok[-1]:
            out.append(_area_resize(img[y - 1:ey, x - 1:ex], size, size))
    ok = np.array(ok, bool)
    return (((np.stack(out) - 127.5) * 0.0078125).transpose(0, 3, 1, 2) if out else None), b[ok]


def find_faces(img):
    """RGB uint8 image -> (N, 5) array of x1, y1, x2, y2, confidence, largest box first."""
    none = np.zeros((0, 5))
    H, W = img.shape[:2]
    scale, found = 12 / 20, []
    side = min(H, W) * scale
    while side >= 12:
        x = (_area_resize(img, int(H * scale + 1), int(W * scale + 1)) - 127.5) * 0.0078125
        reg, prob = PNET(x.transpose(2, 0, 1)[None])
        r, c = np.nonzero(prob[0, 1] >= 0.6)
        if r.size:
            r, c = r.astype(np.float32), c.astype(np.float32)  # MTCNN rounds in 32-bit
            b = np.stack([np.floor((2 * c + 1) / scale), np.floor((2 * r + 1) / scale),
                          np.floor((2 * c + 12) / scale), np.floor((2 * r + 12) / scale), prob[0, 1][prob[0, 1] >= 0.6]], 1)
            b = np.concatenate([b, reg[0][:, prob[0, 1] >= 0.6].T], 1)
            found.append(b[_nms(b, b[:, 4], 0.5)])
        scale *= 0.709
        side *= 0.709
    if not found:
        return none
    b = np.concatenate(found)
    b = b[_nms(b, b[:, 4], 0.7)]
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    b = _square(np.concatenate([b[:, :4] + b[:, 5:9] * np.stack([w, h, w, h], 1), b[:, 4:5]], 1))

    x, b = _patches(img, b, 24)
    if x is None:
        return none
    reg, prob = RNET(x)
    ok = prob[:, 1] > 0.7
    b, reg = np.concatenate([b[ok, :4], prob[ok, 1:2]], 1), reg[ok]
    keep = _nms(b, b[:, 4], 0.7)
    b = _square(_refine(b[keep], reg[keep]))

    x, b = _patches(img, b, 48)
    if x is None:
        return none
    reg, _, prob = ONET(x)
    ok = prob[:, 1] > 0.7
    b = _refine(np.concatenate([b[ok, :4], prob[ok, 1:2]], 1), reg[ok])
    b = b[_nms(b, b[:, 4], 0.7, plus_one=True)]
    return b[np.argsort((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[::-1]]


def crop_face(img):
    """-> (224x224 RGB crop or None, faces found, confidence). Same crop as the training data, JPEG step included."""
    b = find_faces(img)
    if not len(b):
        return None, 0, 0.0
    x1, y1, x2, y2, confidence = b[0]
    mx, my = MARGIN * (x2 - x1) / (SIZE - MARGIN) / 2, MARGIN * (y2 - y1) / (SIZE - MARGIN) / 2
    x1, y1 = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
    x2, y2 = int(min(x2 + mx, img.shape[1])), int(min(y2 + my, img.shape[0]))
    face = cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    _, jpg = cv2.imencode(".jpg", cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
    return cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), len(b), float(confidence)


# ---------- scoring ----------
def score(crop):
    """RGB crop -> (fake probability, Grad-CAM map of the RGB stream in 0..1)."""
    x = ((crop.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    logit, maps, features, w1, b1, w2 = DETECTOR(x)
    # The classifier is Linear-ReLU-Linear, so its gradient has a closed form.
    active = (features[0] @ w1.T + b1) > 0
    grad = (w2[0] * active) @ w1
    cam = np.maximum(np.tensordot(grad[:maps.shape[1]], maps[0], 1), 0)
    cam = cv2.resize(cam.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return float(1 / (1 + np.exp(-np.float64(logit[0])))), cam / max(float(cam.max()), 1e-12)


def video_frames(path):
    """Up to 20 evenly spaced RGB frames, one at a time, with the sampling rule used for training."""
    cap = cv2.VideoCapture(str(path))
    try:
        interval, given, i = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // FRAMES_PER_VIDEO), 0, 0
        while given < FRAMES_PER_VIDEO and cap.grab():
            if i % interval == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                given += 1
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            i += 1
    finally:
        cap.release()
