import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import RetinalDataset
from src.model import DRReferralModel

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for images, targets, _ in loader:
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(targets)
    return total_loss / len(loader.dataset)

def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += loss.item() * len(targets)
            
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())
            
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    auc = roc_auc_score(all_targets, all_probs)
    avg_loss = total_loss / len(all_targets)
    return avg_loss, auc, all_targets, all_probs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_table', type=str, default='data_table.csv')
    parser.add_argument('--images_dir', type=str, default='/data/export/images')
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    # Load HPO parameters if available
    hpo_file = 'hpo/best_params.json'
    if os.path.exists(hpo_file):
        with open(hpo_file, 'r') as f:
            best_params = json.load(f)
        lr = best_params.get('lr', 2e-4)
        weight_decay = best_params.get('weight_decay', 1e-4)
        dropout = best_params.get('dropout', 0.2)
        batch_size = best_params.get('batch_size', 32)
        threshold = best_params.get('threshold', 0.5)
        print(f"Loaded HPO parameters: lr={lr:.2e}, weight_decay={weight_decay:.2e}, dropout={dropout:.2f}, batch_size={batch_size}, threshold={threshold:.3f}")
    else:
        lr = 2e-4
        weight_decay = 1e-4
        dropout = 0.2
        batch_size = 32
        threshold = 0.5
        print(f"Using default parameters: lr={lr}, weight_decay={weight_decay}, dropout={dropout}")
        
    train_dataset = RetinalDataset(args.data_table, args.images_dir, part='train', img_size=256)
    val_dataset = RetinalDataset(args.data_table, args.images_dir, part='val', img_size=256)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    model = DRReferralModel(backbone='resnet18', pretrained=True, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    train_losses = []
    val_losses = []
    val_aucs = []
    best_val_auc = 0.0
    best_model_path = 'models/model.pt'
    
    print(f"\nStarting training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_auc, targets, probs = evaluate_model(model, val_loader, criterion, device)
        scheduler.step()
        
        train_losses.append(tr_loss)
        val_losses.append(v_loss)
        val_aucs.append(v_auc)
        
        print(f"Epoch {epoch:2d}/{args.epochs:2d} | Train Loss: {tr_loss:.4f} | Val Loss: {v_loss:.4f} | Val AUC: {v_auc:.4f}")
        
        if v_auc > best_val_auc:
            best_val_auc = v_auc
            torch.save({
                'model_state': model.state_dict(),
                'threshold': threshold,
                'val_auc': v_auc,
                'epoch': epoch,
                'hyperparameters': {
                    'lr': lr, 'weight_decay': weight_decay, 'dropout': dropout,
                    'batch_size': batch_size, 'threshold': threshold
                }
            }, best_model_path)
            
    print(f"\nModel training finished! Best Val AUC: {best_val_auc:.4f} saved to {best_model_path}")
    
    # Save training curves plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r--', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (BCE)')
    ax1.set_title('Training & Validation Loss')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.plot(epochs, val_aucs, 'g-', label='Val AUC')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('AUROC')
    ax2.set_title(f'Validation AUROC (Peak: {best_val_auc:.4f})')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    plt.tight_layout()
    plt.savefig('figures/training_curves.png', dpi=150)
    plt.close()
    
    # Plot ROC Curve for best checkpoint
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    _, _, val_targets, val_probs = evaluate_model(model, val_loader, criterion, device)
    
    fpr, tpr, _ = roc_curve(val_targets, val_probs)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='#2563eb', lw=2, label=f'Val ROC (AUC = {best_val_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='#9ca3af', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('Validation ROC Curve - Retinal Screening')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/roc_curve.png', dpi=150)
    plt.close()
    print("Saved figures/training_curves.png and figures/roc_curve.png")

if __name__ == '__main__':
    main()
