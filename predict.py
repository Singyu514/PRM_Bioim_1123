import os
import sys
import argparse
import csv
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms

from src.model import DRReferralModel
from src.quality import check_image_quality

# ImageNet normalization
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
    
    # Read batch metadata
    df_meta = pd.read_csv(metadata_csv)
    if 'image' not in df_meta.columns:
        raise ValueError("metadata.csv must contain an 'image' column")
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model checkpoint
    model_path = 'models/model.pt'
    threshold = 0.5
    dropout = 0.2
    
    model = DRReferralModel(backbone='resnet18', pretrained=False, dropout=dropout)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        threshold = checkpoint.get('threshold', 0.5)
    else:
        # Fallback to pretrained weights if checkpoint missing
        model = DRReferralModel(backbone='resnet18', pretrained=True, dropout=dropout)
        
    model.to(device)
    model.eval()
    
    transform = get_inference_transform(img_size=256)
    
    results = []
    
    for idx, row in df_meta.iterrows():
        img_rel = str(row['image']).strip()
        img_full_path = os.path.join(images_dir, img_rel)
        
        # 1. Quality Gate
        is_bad, reason = check_image_quality(img_full_path)
        if is_bad:
            results.append({
                'image': img_rel,
                'decision': 'ungradable',
                'p_refer': ''
            })
            continue
            
        # 2. Model Inference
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
            results.append({
                'image': img_rel,
                'decision': 'ungradable',
                'p_refer': ''
            })
            
    # Write output CSV
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'decision', 'p_refer'])
        writer.writeheader()
        writer.writerows(results)
        
    print(f"Predictions written to {output_csv} ({len(results)} images answered)")

if __name__ == '__main__':
    main()
