"""Diagnostics run after the final test evaluation. They never change checkpoints, thresholds or results.json.

    python leakage_checks.py people   # are different person IDs different people?
    python leakage_checks.py focus    # hide face or background (inconclusive: masks are unfamiliar input)
    python leakage_checks.py swap     # swap only the face between a fake and its own source clip
"""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import ROOT, FrameDataset, frame_paths, load_split, person_ids, split_of_person
from inference import grad_cam, score_batch
from model import MODES, load_checkpoint
from train import video_means

RES = ROOT / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def people(frames_per_video=4, min_face_prob=0.98):
    """Face embeddings of real videos: compare same-ID and different-ID similarity."""
    from facenet_pytorch import MTCNN, InceptionResnetV1
    detector = MTCNN(device=DEVICE)
    net = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    by_id, sample = defaultdict(list), {}
    for split in ("train", "val", "test"):
        for video, label in load_split(split):
            if label:
                continue
            paths = frame_paths(video, 0)
            crops = [Image.open(p).convert("RGB") for p in paths[::max(1, len(paths) // frames_per_video)][:frames_per_video]]
            _, probs = detector.detect(crops)
            good = [c for c, p in zip(crops, probs) if p[0] is not None and p[0] >= min_face_prob]
            if not good:
                continue
            x = np.stack([np.asarray(c.resize((160, 160), Image.BILINEAR), np.float32) for c in good])
            with torch.no_grad():
                e = net(torch.from_numpy((x - 127.5) / 128).permute(0, 3, 1, 2).to(DEVICE)).mean(0).cpu().numpy()
            pid = person_ids(video)[0]
            by_id[pid].append(e / np.linalg.norm(e))
            sample.setdefault(pid, good[0])
    unit = lambda v: v / np.linalg.norm(v)
    ids = sorted(by_id)
    # same person: each video against the mean of the ID's other videos
    same = [float(v @ unit(np.mean(vs[:i] + vs[i + 1:], axis=0)))
            for vs in by_id.values() if len(vs) > 1 for i, v in enumerate(vs)]
    # different ID: each video against the other ID's mean
    centre = {i: unit(np.mean(by_id[i], axis=0)) for i in ids}
    pairs = []
    for n, a in enumerate(ids):
        for b in ids[n + 1:]:
            s = np.mean([v @ centre[b] for v in by_id[a]] + [v @ centre[a] for v in by_id[b]])
            pairs.append((float(s), a, b, split_of_person(a) != split_of_person(b)))
    pairs.sort(reverse=True)
    limit = float(np.percentile(same, 5))
    row = lambda p: {"ids": [f"id{p[1]}", f"id{p[2]}"], "similarity": round(p[0], 4), "crosses_splits": p[3]}
    top = pairs[:8]
    sheet = Image.new("RGB", (160 * len(top), 320))
    for k, (_, a, b, _) in enumerate(top):
        sheet.paste(sample[a].resize((160, 160)), (160 * k, 0))
        sheet.paste(sample[b].resize((160, 160)), (160 * k, 160))
    (ROOT / "smoke").mkdir(exist_ok=True)
    sheet.save(ROOT / "smoke" / "closest_ids.jpg")  # face images: local only, git-ignored
    return {
        "ids_compared": len(ids), "videos_used": sum(map(len, by_id.values())),
        "same_id_similarity": {"p5": limit, "median": float(np.median(same)), "min": min(same)},
        "different_id_similarity": {"median": float(np.median([p[0] for p in pairs])), "max": pairs[0][0]},
        "suspect_pairs_above_same_id_p5": [row(p) for p in pairs if p[0] >= limit],
        "closest_pairs": [row(p) for p in top],
    }


def face_mask(size=224):
    """Centred ellipse with a soft edge: 1 on the face, 0 on hair, neck and background."""
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (size // 2, size // 2), (int(size * 0.38), int(size * 0.46)), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), 6)


def focus():
    """Test AUC with the face hidden or the surroundings hidden, plus where Grad-CAM puts its weight."""
    videos = load_split("test")
    y = np.array([lab for _, lab in videos])
    ds = FrameDataset(videos)
    loader = DataLoader(ds, 64, num_workers=2)
    mask_np = face_mask()
    mask = torch.from_numpy(mask_np).to(DEVICE)
    out = {"mask_area_fraction": float(mask_np.mean()), "fill": "ImageNet mean colour", "modes": {}}
    models = {m: load_checkpoint(ROOT / "checkpoints" / f"{m}.pt", DEVICE)[0] for m in MODES}
    variants = {"original": lambda x: x, "face_only": lambda x: x * mask, "background_only": lambda x: x * (1 - mask)}
    probs = {(m, v): [] for m in MODES for v in variants}
    cam_share, vids = defaultdict(list), []
    for x, lab, vid in loader:
        x = x.to(DEVICE)
        vids.append(vid.numpy())
        for m, model in models.items():
            for v, fn in variants.items():
                probs[m, v].append(score_batch(model, fn(x)))
            for stream, cam in grad_cam(model, x[::8]).items():
                total = cam.sum((1, 2))
                share = (cam * mask_np).sum((1, 2))[total > 0] / total[total > 0]
                cam_share[m, stream].extend(share.tolist())
    vids = np.concatenate(vids)
    for m in MODES:
        out["modes"][m] = {
            "video_auc": {v: float(roc_auc_score(y, video_means(np.concatenate(probs[m, v]), vids, len(y)))) for v in variants},
            "gradcam_share_on_face": {s: float(np.mean(v)) for (mm, s), v in cam_share.items() if mm == m},
        }
    return out


def _read_pair(real, fake, n=6):
    """The same n frames from a real clip and a fake made from it."""
    out = []
    for cls, v in (("Celeb-real", real), ("Celeb-fake", fake)):
        cap = cv2.VideoCapture(str(ROOT / "raw_videos" / cls / f"{v}.mp4"))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not out:
            wanted = [k * max(1, total // n) for k in range(n)]
        frames = {}
        for i in range(wanted[-1] + 1):
            if not cap.grab():
                break
            if i in wanted:
                frames[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
        cap.release()
        out.append(frames)
    return [(out[0][i], out[1][i]) for i in wanted if i in out[0] and i in out[1]]


def swap(max_background_diff=6.0):
    """Four images per frame, cut with one shared box: real, fake, real scene + fake face, fake scene + real face."""
    import re
    from concurrent.futures import ThreadPoolExecutor

    from facenet_pytorch.models.utils.detect_face import extract_face

    from inference import MARGIN, FaceCropper, score_crops
    names = {v for v, _ in load_split("test")}
    pairs = [(r, f) for f in sorted(names) if f.count("_") == 2
             for r in [re.sub(r"_id\d+_", "_", f)] if r in names]
    detector = FaceCropper(DEVICE).mtcnn
    mask = face_mask()[..., None]
    models = {m: load_checkpoint(ROOT / "checkpoints" / f"{m}.pt", DEVICE)[0] for m in MODES}
    kinds = ("real", "fake", "real_scene_fake_face", "fake_scene_real_face")
    scores, frames_used, skipped = defaultdict(list), 0, 0

    def jpeg(a):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        return Image.fromarray(cv2.cvtColor(cv2.imdecode(buf, 1), cv2.COLOR_BGR2RGB))

    with ThreadPoolExecutor(6) as pool:
        for frames in pool.map(lambda p: _read_pair(*p), pairs):
            crops = []
            for real, fake in frames:
                if real.shape != fake.shape:
                    skipped += 1
                    continue
                boxes, probs = detector.detect(real)
                if boxes is None or probs[0] < 0.98:
                    skipped += 1
                    continue
                r, f = (extract_face(a, boxes[0], 224, MARGIN).permute(1, 2, 0).numpy() for a in (real, fake))
                # outside the face the two frames must match, otherwise they are not the same moment
                if (np.abs(r - f) * (1 - mask)).sum() / (3 * (1 - mask).sum()) > max_background_diff:
                    skipped += 1
                    continue
                crops += [jpeg(r), jpeg(f), jpeg(r * (1 - mask) + f * mask), jpeg(f * (1 - mask) + r * mask)]
            if not crops:
                continue
            frames_used += len(crops) // 4
            for m, model in models.items():
                p = score_crops(model, crops, DEVICE).reshape(-1, 4).mean(0)
                for k, q in zip(kinds, p):
                    scores[m, k].append(float(q))
    n = len(scores["rgb", "real"])
    return {"pairs_found": len(pairs), "pairs_used": n, "frames_used": frames_used, "frames_skipped": skipped,
            "modes": {m: {"mean_fake_probability": {k: float(np.mean(scores[m, k])) for k in kinds},
                          "score_follows_face": int(sum(a > b for a, b in zip(
                              scores[m, "real_scene_fake_face"], scores[m, "fake_scene_real_face"])))}
                      for m in MODES}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=("people", "focus", "swap"))
    name = ap.parse_args().check
    result = {"people": people, "focus": focus, "swap": swap}[name]()
    (RES / f"check_{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))
