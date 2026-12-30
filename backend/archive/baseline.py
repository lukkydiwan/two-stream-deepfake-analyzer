import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
from tqdm import tqdm  # This is the magic for the progress bar

class BaselineNet(nn.Module):
    def __init__(self):
        super(BaselineNet, self).__init__()
        # Using weights=None to ensure we test your trained baseline
        self.base = models.efficientnet_b0(weights=None)
        self.base.classifier[1] = nn.Linear(self.base.classifier[1].in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.base(x))

def run_baseline_test(data_dir="../processed"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Baseline Test on {device}...")
    
    model = BaselineNet().to(device)
    # model.load_state_dict(torch.load("../models/baseline_efficientnet.pth")) 
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # Pre-calculate total frames to set up the progress bar
    all_frames = []
    for label_name in ['Celeb-fake', 'Celeb-real']:
        path = os.path.join(data_dir, label_name)
        if not os.path.exists(path): continue
        for video_folder in os.listdir(path):
            video_path = os.path.join(path, video_folder)
            if os.path.isdir(video_path):
                for frame in os.listdir(video_path):
                    all_frames.append((os.path.join(video_path, frame), 1 if 'fake' in label_name.lower() else 0))

    correct = 0
    total = len(all_frames)
    
    print(f"📊 Found {total} frames. Starting inference...")

    # tqdm creates the progress bar
    with tqdm(total=total, desc="Testing Baseline", unit="frame") as pbar:
        for img_path, label in all_frames:
            try:
                img = Image.open(img_path).convert('RGB')
                img_t = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(img_t)
                    pred = 1 if output.item() > 0.5 else 0
                    if pred == label:
                        correct += 1
                
                # Update progress bar and show current accuracy in the description
                pbar.set_postfix({"Acc": f"{(correct/(pbar.n+1))*100:.2f}%"})
                pbar.update(1)
                
            except Exception as e:
                print(f"\n⚠️ Error processing {img_path}: {e}")
                continue

    final_acc = (correct / total) * 100
    print(f"\n✨ Test Complete!")
    print(f"✅ Final Baseline Accuracy: {final_acc:.2f}%")

if __name__ == "__main__":
    run_baseline_test()


    # accuracy=50.04%