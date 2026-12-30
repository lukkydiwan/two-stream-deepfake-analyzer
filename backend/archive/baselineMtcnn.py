import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from tqdm import tqdm
from facenet_pytorch import MTCNN

class SpatialBaseline(nn.Module):
    def __init__(self):
        super(SpatialBaseline, self).__init__()
        # Standard B0 - no SRM stream here
        self.base = models.efficientnet_b0(pretrained=False)
        self.base.classifier[1] = nn.Linear(self.base.classifier[1].in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.base(x))

def run_preprocessed_baseline(data_dir="../processed"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚙️ Running Spatial-Only Baseline on {device}...")
    
    model = SpatialBaseline().to(device)
    # model.load_state_dict(torch.load("../models/spatial_baseline.pth")) 
    model.eval()

    # Pre-calculate frames from your MTCNN-processed folders
    all_test_samples = []
    for category in ['Celeb-fake', 'Celeb-real']:
        folder_path = os.path.join(data_dir, category)
        label = 1 if 'fake' in category.lower() else 0
        
        for video_dir in os.listdir(folder_path):
            full_video_dir = os.path.join(folder_path, video_dir)
            if os.path.isdir(full_video_dir):
                for frame in os.listdir(full_video_dir):
                    all_test_samples.append((os.path.join(full_video_dir, frame), label))

    correct = 0
    total = len(all_test_samples)
    
    # Transformation must match your TwoStreamNet training
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    with tqdm(total=total, desc="Inference", unit="img") as pbar:
        for img_path, label in all_test_samples:
            try:
                img = Image.open(img_path).convert('RGB')
                img_t = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(img_t)
                    # Using 0.5 threshold as per standard binary classification
                    pred = 1 if output.item() > 0.5 else 0
                    if pred == label:
                        correct += 1
                
                pbar.set_postfix({"Current Acc": f"{(correct/(pbar.n+1))*100:.2f}%"})
                pbar.update(1)
            except Exception:
                continue

    print(f"\n✅ MTCNN-Aligned Baseline Accuracy: {(correct/total)*100:.2f}%")

if __name__ == "__main__":
    run_preprocessed_baseline()