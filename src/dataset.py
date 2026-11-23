import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# ImageNet normalization
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

def get_transforms(is_train=True, img_size=256):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)
        ])

class RetinalDataset(Dataset):
    def __init__(self, data_table_path, images_dir, part='train', img_size=256):
        self.images_dir = images_dir
        self.part = part
        self.transform = get_transforms(is_train=(part == 'train'), img_size=img_size)
        
        df = pd.read_csv(data_table_path)
        # Filter for the split and valid labels
        if part is not None:
            df = df[df['part'] == part].copy()
        else:
            df = df[df['part'].isin(['train', 'val', 'test'])].copy()
            
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        df = df[df['label'].notna()].copy()
        
        # Referable if DR grade >= 2
        df['is_referable'] = (df['label'] >= 2).astype(int)
        
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_rel_path = row['image']
        img_full_path = os.path.join(self.images_dir, img_rel_path)
        
        try:
            image = Image.open(img_full_path).convert('RGB')
        except Exception:
            # Fallback to black image if unreadable
            image = Image.new('RGB', (256, 256), (0, 0, 0))
            
        tensor_img = self.transform(image)
        label = torch.tensor(row['is_referable'], dtype=torch.float32)
        
        return tensor_img, label, img_rel_path
