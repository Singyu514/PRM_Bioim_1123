import os
import argparse
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
import optuna
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import RetinalDataset
from src.model import DRReferralModel

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_targets = []
    all_probs = []
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()
    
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
    preds = (all_probs >= threshold).astype(int)
    
    auc = roc_auc_score(all_targets, all_probs) if len(np.unique(all_targets)) > 1 else 0.5
    f1 = f1_score(all_targets, preds, zero_division=0)
    bacc = balanced_accuracy_score(all_targets, preds)
    avg_loss = total_loss / len(all_targets)
    
    return avg_loss, auc, f1, bacc

def train_epoch(model, loader, optimizer, criterion, device):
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

def run_hpo(n_trials=10, seed=0, data_table='data_table.csv', images_dir='/data/export/images'):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running HPO on device: {device}")
    
    os.makedirs('hpo', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    train_dataset = RetinalDataset(data_table, images_dir, part='train', img_size=256)
    val_dataset = RetinalDataset(data_table, images_dir, part='val', img_size=256)
    
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    trials_records = []
    
    def objective(trial):
        # 4 Hyperparameters to tune
        lr = trial.suggest_float('lr', 5e-5, 1e-3, log=True)
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-2, log=True)
        dropout = trial.suggest_float('dropout', 0.1, 0.4)
        threshold = trial.suggest_float('threshold', 0.35, 0.65)
        batch_size = trial.suggest_categorical('batch_size', [16, 32])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        
        model = DRReferralModel(backbone='resnet18', pretrained=True, dropout=dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.BCEWithLogitsLoss()
        
        # 3 fast epochs per trial for quick exploration
        for epoch in range(3):
            train_epoch(model, loader=train_loader, optimizer=optimizer, criterion=criterion, device=device)
            
        val_loss, val_auc, val_f1, val_bacc = evaluate(model, val_loader, device, threshold=threshold)
        
        record = {
            'trial': trial.number,
            'lr': lr,
            'weight_decay': weight_decay,
            'dropout': dropout,
            'threshold': threshold,
            'batch_size': batch_size,
            'val_loss': round(val_loss, 4),
            'val_auc': round(val_auc, 4),
            'val_f1': round(val_f1, 4),
            'val_bacc': round(val_bacc, 4),
            'score': round(val_bacc, 4)
        }
        trials_records.append(record)
        
        # Save progress after every trial
        df_trials = pd.DataFrame(trials_records)
        df_trials.to_csv('hpo/trials.csv', index=False)
        
        return val_bacc

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials)
    
    print("\n=== HPO COMPLETE ===")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best validation balanced accuracy: {study.best_value:.4f}")
    print(f"Best parameters: {study.best_params}")
    
    # Save best parameters
    with open('hpo/best_params.json', 'w') as f:
        json.dump(study.best_params, f, indent=2)
        
    # Generate HPO history figure
    df_trials = pd.DataFrame(trials_records)
    plt.figure(figsize=(9, 5))
    plt.plot(df_trials['trial'], df_trials['val_bacc'], marker='o', color='#2563eb', label='Validation Balanced Acc')
    plt.plot(df_trials['trial'], df_trials['val_auc'], marker='s', color='#16a34a', label='Validation AUC')
    plt.axhline(df_trials['val_bacc'].max(), color='#dc2626', linestyle='--', label=f'Best BAcc: {df_trials["val_bacc"].max():.4f}')
    plt.xlabel('Trial Number')
    plt.ylabel('Metric')
    plt.title('Hyperparameter Optimization History (Optuna TPE)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/hpo_history.png', dpi=150)
    plt.close()
    print("Saved figures/hpo_history.png")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducibility')
    parser.add_argument('--trials', type=int, default=12, help='Number of HPO trials')
    args = parser.parse_args()
    run_hpo(n_trials=args.trials, seed=args.seed)
