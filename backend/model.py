"""EfficientNet-B0 detector with an RGB stream, an SRM noise stream, or both."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MODES = ("rgb", "srm", "both")
FEATURES = 1280


class SRMLayer(nn.Module):
    """3 fixed high-pass filters, each summed over R, G and B (same kernels as the first version)."""

    def __init__(self):
        super().__init__()
        k = torch.tensor([
            [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
            [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
            [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
        ], dtype=torch.float32) / 4.0
        self.register_buffer("kernel", k.unsqueeze(1).repeat(1, 3, 1, 1))

    def forward(self, x):
        return F.conv2d(x, self.kernel, padding=1)


def _backbone(pretrained):
    return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None).features


class DeepfakeNet(nn.Module):
    """Returns one raw logit per image (apply sigmoid for the fake probability)."""

    def __init__(self, mode="both", pretrained=True):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.rgb_net = _backbone(pretrained) if mode in ("rgb", "both") else None
        self.srm = SRMLayer() if mode in ("srm", "both") else None
        self.srm_net = _backbone(pretrained) if mode in ("srm", "both") else None
        n_streams = 2 if mode == "both" else 1
        self.classifier = nn.Sequential(
            nn.Linear(FEATURES * n_streams, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, 1))

    def forward(self, x):
        feats = []
        if self.rgb_net is not None:
            feats.append(self.rgb_net(x).mean(dim=(2, 3)))
        if self.srm_net is not None:
            feats.append(self.srm_net(self.srm(x)).mean(dim=(2, 3)))
        return self.classifier(torch.cat(feats, dim=1)).squeeze(1)


def load_checkpoint(path, device="cpu"):
    """Rebuild a trained model. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = DeepfakeNet(ckpt["mode"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
