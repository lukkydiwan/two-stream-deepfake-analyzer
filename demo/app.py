"""Small Gradio demo. Uses only the exported model: no PyTorch, no dataset files.

    python demo/app.py
"""
import json
import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from detector import FRAMES_PER_VIDEO, crop_face, score, video_frames

INFO = json.loads((Path(__file__).resolve().parent / "model_info.json").read_text())
MIN_FACE_CONFIDENCE = 0.95  # at least one frame must clearly show a face
MAX_MB, MAX_SECONDS, MIN_SIDE, MAX_SIDE, MAX_PIXELS = 25, 60, 64, 1280, 25_000_000
NOTE = "Research demo trained on Celeb-DF v2. It can be wrong and must not be used as proof."


class UserError(Exception):
    """A problem the visitor can fix; the message is shown to them."""


def shrink(img):
    """Very large frames are reduced so a small server can handle them. Dataset-sized video is untouched."""
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise UserError(f"This file is too small. Each side must be at least {MIN_SIDE} pixels.")
    k = MAX_SIDE / max(h, w)
    return img if k >= 1 else cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)


def read_image(path):
    try:
        with Image.open(path) as im:
            if im.width * im.height > MAX_PIXELS:
                raise UserError("This image is too large. Please use one under 25 megapixels.")
            return [np.asarray(ImageOps.exif_transpose(im).convert("RGB"))]
    except UserError:
        raise
    except Exception:
        raise UserError("This image could not be opened. Please try a JPG, PNG or WebP file.")


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    ok, n, fps = cap.isOpened(), cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    side = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not ok or n <= 0 or fps <= 0:
        raise UserError("This video could not be read. Please try an MP4 file.")
    if n / fps > MAX_SECONDS:
        raise UserError(f"This video is {n / fps:.0f} seconds long. Please trim it to {MAX_SECONDS} seconds or less.")
    if side > 1920:
        raise UserError("This video is larger than 1080p. Please use a 1080p or smaller version.")
    return video_frames(path)


def overlay(crop, cam):
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (crop * 0.6 + heat * 0.4).astype(np.uint8)


def percent(p):
    return "over 99%" if p > 0.99 else "under 1%" if p < 0.01 else f"{p:.0%}"


def analyse(path, is_video, progress):
    """-> (summary markdown, face crops, heatmaps)."""
    if not path or not Path(path).exists():
        raise UserError("Please add a file first. Files are deleted after each check.")
    if Path(path).stat().st_size > MAX_MB * 2**20:
        raise UserError(f"This file is larger than {MAX_MB} MB.")
    frames = 0
    faces, probs, cams, most_faces, best = [], [], [], 0, 0.0
    for frame in (read_video(path) if is_video else read_image(path)):
        frames += 1
        progress((frames, FRAMES_PER_VIDEO if is_video else 1), desc="Checking frames")
        crop, n, confidence = crop_face(shrink(frame))
        most_faces, best = max(most_faces, n), max(best, confidence)
        if crop is not None:
            p, cam = score(crop)
            faces.append(crop)
            probs.append(p)
            cams.append(cam)
    if not frames:
        raise UserError("This video could not be read. Please try an MP4 file.")
    if not faces or best < MIN_FACE_CONFIDENCE:
        raise UserError("No face was found. Please try a clearer, front-facing shot.")
    mean = float(np.mean(probs))
    lines = [f"## {'Looks fake' if mean >= INFO['threshold'] else 'Looks real'}", f"**Fake probability: {percent(mean)}**",
             f"The model calls a clip fake at {INFO['threshold']:.0%} or higher, a cut-off chosen on validation videos."]
    if is_video:
        lines.append(f"Average of {len(faces)} face crops from {frames} frames.")
    else:
        lines.append("Based on one image. The model was tested on videos, so a single image is less reliable.")
    if most_faces > 1:
        lines.append(f"**Up to {most_faces} faces were found in one frame.** Only the largest face in each frame was scored.")
    labels = [f"{percent(p)} fake" for p in probs]
    return "\n\n".join(lines), list(zip(faces, labels)), [(overlay(f, c), t) for f, c, t in zip(faces, cams, labels)]


def handle(path, is_video, progress=lambda *a, **k: None):
    try:
        return analyse(path, is_video, progress)
    except UserError as e:
        return f"### {e}", [], []
    except Exception as e:
        print(f"analysis failed: {type(e).__name__}: {e}", flush=True)
        return "### Something went wrong with this file. Please try another one.", [], []
    finally:
        if path:
            Path(path).unlink(missing_ok=True)  # uploads are not kept


def on_video(path, progress=gr.Progress()):
    return *handle(path, True, progress), None  # None clears the input, because the file is gone


def on_image(path, progress=gr.Progress()):
    return *handle(path, False, progress), None


def header():
    lo, hi = INFO["test_auc_ci95"]
    return (f"# Deepfake face-swap detector\n\n**{NOTE}**\n\n"
            f"Test AUC: **{INFO['test_auc']:.3f}** (95% interval {lo:.3f} to {hi:.3f}) on {INFO['n_test_videos']} Celeb-DF v2 "
            f"videos of people not seen in training. Expect worse results on other videos and other kinds of deepfake.")


with gr.Blocks(title="Deepfake face-swap detector", delete_cache=(600, 600)) as demo:
    gr.Markdown(header())
    with gr.Tabs():
        with gr.Tab("Video"):
            video = gr.File(label=f"Short video, up to {MAX_SECONDS} seconds and {MAX_MB} MB", type="filepath",
                            file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm"])
            video_btn = gr.Button("Check video", variant="primary")
        with gr.Tab("Image"):
            image = gr.File(label=f"Photo with a face, up to {MAX_MB} MB", type="filepath",
                            file_types=[".jpg", ".jpeg", ".png", ".webp"])
            image_btn = gr.Button("Check image", variant="primary")
    gr.Markdown("On the free server a video can take a few minutes.")
    summary = gr.Markdown()
    faces = gr.Gallery(label="Face crops used", columns=5, height="auto", format="jpeg")
    heat = gr.Gallery(label="Grad-CAM heatmap: red areas pushed the RGB stream towards fake", columns=5, height="auto", format="jpeg")
    gr.Markdown("Uploads are deleted after scoring. Result images are temporary and cleared within about 20 minutes.")
    video_btn.click(on_video, video, [summary, faces, heat, video], api_name=False)
    image_btn.click(on_image, image, [summary, faces, heat, image], api_name=False)

demo.queue(max_size=5, default_concurrency_limit=1)

if __name__ == "__main__":
    on_server = "PORT" in os.environ  # hosts such as Render set PORT
    demo.launch(server_name="0.0.0.0" if on_server else "127.0.0.1", server_port=int(os.environ.get("PORT", 7860)),
                max_file_size=f"{MAX_MB}mb")
