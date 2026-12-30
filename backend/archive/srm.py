import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt


class SRMLayer(nn.Module):
    def __init__(self):
        super(SRMLayer, self).__init__()

        srm_kernel = np.array([
            [[-1,  2, -1], [ 2, -4,  2], [-1,  2, -1]],
            [[-1, -1, -1], [-1,  8, -1], [-1, -1, -1]],
            [[ 0, -1,  0], [-1,  4, -1], [ 0, -1,  0]]
        ], dtype=np.float32) / 4.0

        kernel = torch.tensor(srm_kernel).view(3, 1, 3, 3)
        kernel = kernel.repeat(1, 3, 1, 1)

        self.kernel = nn.Parameter(kernel, requires_grad=False)

    def forward(self, x):
        return F.conv2d(x, self.kernel, stride=1, padding=1)
    


# Initialize SRM
srm = SRMLayer().eval()

def process_video(video_path, max_frames=10):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR → RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Normalize + tensor
        img = frame_rgb.astype(np.float32) / 255.0
        tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)

        # Apply SRM
        with torch.no_grad():
            srm_out = srm(tensor)

        # Convert SRM output → image
        srm_img = srm_out.squeeze().mean(0).numpy()

        # Normalize for visualization
        srm_img = (srm_img - srm_img.min()) / (srm_img.max() - srm_img.min() + 1e-8)

        # Plot side-by-side
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.imshow(frame_rgb)
        plt.title("Original")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(srm_img, cmap='gray')
        plt.title("SRM Filter")
        plt.axis("off")

        plt.savefig("image2.1.png")
        plt.show()
        frame_count += 1

    cap.release()

process_video("../Celeb-real/raw_videos/id1_0002.mp4", max_frames=1)