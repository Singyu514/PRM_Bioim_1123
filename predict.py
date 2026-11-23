import os
import sys
import csv
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms

from src.model import DRReferralModel
from src.quality import check_image_quality

# ImageNet normalization standard parameters
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

def get_inference_transform(img_size=256):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
    ])

def main():
    if len(sys.argv) < 4:
        print("Usage: python predict.py <images folder> <metadata.csv> <predictions.csv>")
        sys.exit(1)
        
    images_dir = sys.argv[1]
    metadata_csv = sys.argv[2]
    output_csv = sys.argv[3]
    
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"Metadata file not found: {metadata_csv}")
        
    df_meta = pd.read_csv(metadata_csv)
    if 'image' not in df_meta.columns:
        raise ValueError(f"Metadata file {metadata_csv} must contain an 'image' column")
        
    # Auto-detect device (works on GPU if available, fully compatible on CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load trained model checkpoint - strictly enforce checkpoint existence (NO UNSAFE FALLBACK)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'model.pt')
    if not os.path.exists(model_path):
        # Also check current working directory
        if os.path.exists('models/model.pt'):
            model_path = 'models/model.pt'
        else:
            raise FileNotFoundError(
                f"Trained model checkpoint not found at '{model_path}'. "
                "The pipeline strictly requires the trained model checkpoint to make clinical referral decisions. "
                "Run 'uv run python train.py --epochs 10' to train the model first."
            )
            
    try:
        checkpoint = torch.load(model_path, map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load model checkpoint at '{model_path}': {e}")
        
    dropout = checkpoint.get('hyperparameters', {}).get('dropout', 0.383)
    threshold = checkpoint.get('threshold', 0.555)
    
    model = DRReferralModel(backbone='resnet18', pretrained=False, dropout=dropout)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    
    transform = get_inference_transform(img_size=256)
    results = []
    
    for idx, row in df_meta.iterrows():
        img_rel = str(row['image']).strip()
        img_full_path = os.path.join(images_dir, img_rel)
        
        # 1. Quality Gate (Pre-inference automated quality assessment)
        is_bad, reason = check_image_quality(img_full_path)
        if is_bad:
            results.append({
                'image': img_rel,
                'decision': 'ungradable',
                'p_refer': ''
            })
            continue
            
        # 2. Deep Learning Referral Inference
        try:
            with Image.open(img_full_path) as img:
                img_rgb = img.convert('RGB')
                tensor = transform(img_rgb).unsqueeze(0).to(device)
                
            with torch.no_grad():
                logit = model(tensor)
                prob = torch.sigmoid(logit).item()
                
            decision = 'refer' if prob >= threshold else 'no_refer'
            p_refer_str = f"{prob:.4f}"
            
            results.append({
                'image': img_rel,
                'decision': decision,
                'p_refer': p_refer_str
            })
        except Exception:
            # If image file is corrupt or unreadable during tensor loading, safely route to ungradable
            results.append({
                'image': img_rel,
                'decision': 'ungradable',
                'p_refer': ''
            })
            
    # Write output predictions CSV
    out_dir = os.path.dirname(os.path.abspath(output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'decision', 'p_refer'])
        writer.writeheader()
        writer.writerows(results)
        
    print(f"Predictions written to {output_csv} ({len(results)} images answered)")

if __name__ == '__main__':
    main()
