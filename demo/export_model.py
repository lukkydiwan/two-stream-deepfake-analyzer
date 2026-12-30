"""Convert the trained model and the MTCNN face detector to ONNX, so the demo runs without PyTorch.

    pip install onnx
    python demo/export_model.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
from facenet_pytorch import MTCNN
from model import load_checkpoint

MODE = "both"  # highest validation AUC


class Exported(torch.nn.Module):
    """Also returns what Grad-CAM needs: the last RGB feature maps and the pooled features."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = self.model
        rgb = m.rgb_net(x)
        features = torch.cat([rgb.mean((2, 3)), m.srm_net(m.srm(x)).mean((2, 3))], 1)
        return m.classifier(features).squeeze(1), rgb, features, m.classifier[0].weight, m.classifier[0].bias, m.classifier[3].weight


def export(net, shape, name, outputs=None, axes=None):
    torch.onnx.export(net.eval(), torch.zeros(*shape), str(HERE / "models" / f"{name}.onnx"), input_names=["x"],
                      output_names=outputs, dynamic_axes=axes or {"x": {0: "n"}}, opset_version=17, dynamo=False)


if __name__ == "__main__":
    (HERE / "models").mkdir(exist_ok=True)
    model, _ = load_checkpoint(HERE.parent / "backend" / "checkpoints" / f"{MODE}.pt")
    export(Exported(model), (2, 3, 224, 224), "detector", ["logit", "rgb_map", "features", "w1", "b1", "w2"],
           {k: {0: "n"} for k in ("x", "logit", "rgb_map", "features")})
    mtcnn = MTCNN()
    export(mtcnn.pnet, (1, 3, 64, 64), "pnet", axes={"x": {2: "h", 3: "w"}})
    export(mtcnn.rnet, (2, 3, 24, 24), "rnet")
    export(mtcnn.onet, (2, 3, 48, 48), "onet")
    results = json.loads((HERE.parent / "backend" / "results" / "results.json").read_text())
    r = results["modes"][MODE]
    (HERE / "model_info.json").write_text(json.dumps({
        "mode": MODE, "threshold": r["threshold"], "test_auc": r["video"]["auc"],
        "test_auc_ci95": r["video_ci95"]["auc"], "n_test_videos": results["n_videos"]}, indent=2))
