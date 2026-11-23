import os
import csv
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from src.dataset import RetinalDataset
from src.model import DRReferralModel
from src.quality import check_image_quality

def bootstrap_confidence_intervals(y_true, y_pred, prevalence=0.08, n_boot=1000, seed=42):
    """
    Computes point estimates from original sample and 95% non-parametric bootstrap CIs.
    Guards against division-by-zero in degenerate bootstrap resamples.
    """
    # 1. Point estimates on the actual test cohort
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    
    sens_point = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec_point = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    denom = (sens_point * prevalence) + ((1.0 - spec_point) * (1.0 - prevalence))
    ppv_point = (sens_point * prevalence) / denom if denom > 0 else 0.0
    
    # 2. Bootstrap distribution
    rng = np.random.default_rng(seed)
    sens_list, spec_list, ppv_list = [], [], []
    n = len(y_true)
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_sample = y_true[idx]
        yp_sample = y_pred[idx]
        
        b_tp = np.sum((yt_sample == 1) & (yp_sample == 1))
        b_fn = np.sum((yt_sample == 1) & (yp_sample == 0))
        b_tn = np.sum((yt_sample == 0) & (yp_sample == 0))
        b_fp = np.sum((yt_sample == 0) & (yp_sample == 1))
        
        # Valid non-empty denominators only
        if (b_tp + b_fn) > 0:
            b_sens = b_tp / (b_tp + b_fn)
            sens_list.append(b_sens)
        if (b_tn + b_fp) > 0:
            b_spec = b_tn / (b_tn + b_fp)
            spec_list.append(b_spec)
        if (b_tp + b_fn) > 0 and (b_tn + b_fp) > 0:
            b_denom = (b_sens * prevalence) + ((1.0 - b_spec) * (1.0 - prevalence))
            if b_denom > 0:
                ppv_list.append((b_sens * prevalence) / b_denom)
                
    sens_ci = (float(np.percentile(sens_list, 2.5)), float(np.percentile(sens_list, 97.5)))
    spec_ci = (float(np.percentile(spec_list, 2.5)), float(np.percentile(spec_list, 97.5)))
    ppv_ci = (float(np.percentile(ppv_list, 2.5)), float(np.percentile(ppv_list, 97.5)))
    
    return (
        (round(sens_point, 2), round(sens_ci[0], 2), round(sens_ci[1], 2)),
        (round(spec_point, 2), round(spec_ci[0], 2), round(spec_ci[1], 2)),
        (round(ppv_point, 2), round(ppv_ci[0], 2), round(ppv_ci[1], 2))
    )

def evaluate_pipeline(data_table='data_table.csv', images_dir='/data/export/images', metadata_csv='/data/export/metadata.csv'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = 'models/model.pt'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint {model_path} missing!")
        
    checkpoint = torch.load(model_path, map_location=device)
    threshold = checkpoint.get('threshold', 0.555)
    dropout = checkpoint.get('hyperparameters', {}).get('dropout', 0.383)
    
    model = DRReferralModel(backbone='resnet18', pretrained=False, dropout=dropout)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    
    df_data = pd.read_csv(data_table)
    df_meta = pd.read_csv(metadata_csv)
    
    # Merge to get patient_id and clinic
    df_test = df_data[df_data['part'] == 'test'].copy()
    df_test = pd.merge(df_test, df_meta[['image', 'patient_id', 'clinic']], on='image', how='left')
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Run image-level inference
    image_results = []
    with torch.no_grad():
        for idx, row in df_test.iterrows():
            img_rel = row['image']
            img_path = os.path.join(images_dir, img_rel)
            
            # Quality Gate
            is_bad, reason = check_image_quality(img_path)
            if is_bad:
                image_results.append({
                    'image': img_rel,
                    'patient_id': row['patient_id'],
                    'clinic': row['clinic'],
                    'ground_truth': int(row['label']),
                    'decision': 'ungradable',
                    'prob': np.nan
                })
                continue
                
            try:
                with Image.open(img_path) as img:
                    tensor = transform(img.convert('RGB')).unsqueeze(0).to(device)
                    prob = float(model(tensor).cpu().numpy()[0, 0])
                    dec = 'refer' if prob >= threshold else 'no_refer'
                    image_results.append({
                        'image': img_rel,
                        'patient_id': row['patient_id'],
                        'clinic': row['clinic'],
                        'ground_truth': int(row['label']),
                        'decision': dec,
                        'prob': prob
                    })
            except Exception:
                image_results.append({
                    'image': img_rel,
                    'patient_id': row['patient_id'],
                    'clinic': row['clinic'],
                    'ground_truth': int(row['label']),
                    'decision': 'ungradable',
                    'prob': np.nan
                })
                
    df_res = pd.DataFrame(image_results)
    
    # Patient-level aggregation:
    patient_records = []
    for pid, group in df_res.groupby('patient_id'):
        clinic = group['clinic'].iloc[0]
        y_true = int(group['ground_truth'].max())
        decisions = group['decision'].tolist()
        
        # Clinical Aggregation Rule:
        # 1. Any image shows referable disease (grade >= 2) -> patient is refer
        # 2. No image is refer, but >= 1 image is ungradable -> patient requires specialist review (ungradable)
        # 3. All images are gradable and non-referable -> patient is discharged as no_refer
        if any(d == 'refer' for d in decisions):
            p_pred = 1
            p_decision = 'refer'
        elif any(d == 'ungradable' for d in decisions):
            p_pred = 1  # In clinical triage workload, routes to specialist (not discharged)
            p_decision = 'ungradable'
        else:
            p_pred = 0
            p_decision = 'no_refer'
            
        patient_records.append({
            'patient_id': pid,
            'clinic': clinic,
            'y_true': y_true,
            'y_pred': p_pred,
            'p_decision': p_decision
        })
        
    df_pts = pd.DataFrame(patient_records)
    print(f"\nTotal test patients: {len(df_pts)}")
    print("Patient-level predicted decisions distribution:")
    print(df_pts['p_decision'].value_counts())
    
    y_true_all = df_pts['y_true'].to_numpy()
    y_pred_all = df_pts['y_pred'].to_numpy()
    
    sens_stats, spec_stats, ppv_stats = bootstrap_confidence_intervals(y_true_all, y_pred_all, prevalence=0.08, n_boot=1000, seed=42)
    
    print("\n=== PATIENT-LEVEL CLINICAL PERFORMANCE (Held-Out Test Set, N=162 patients) ===")
    print(f"Patient Sensitivity: {sens_stats[0]:.2f} (95% CI: [{sens_stats[1]:.2f}, {sens_stats[2]:.2f}], width: {sens_stats[2]-sens_stats[1]:.2f})")
    print(f"Patient Specificity: {spec_stats[0]:.2f} (95% CI: [{spec_stats[1]:.2f}, {spec_stats[2]:.2f}], width: {spec_stats[2]-spec_stats[1]:.2f})")
    print(f"Patient PPV (screening prev=8%): {ppv_stats[0]:.2f} (95% CI: [{ppv_stats[1]:.2f}, {ppv_stats[2]:.2f}], width: {ppv_stats[2]-ppv_stats[1]:.2f})")
    
    # Write expected.csv
    with open('expected.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['metric', 'estimate', 'low', 'high'])
        writer.writerow(['patient_sensitivity', f"{sens_stats[0]:.2f}", f"{sens_stats[1]:.2f}", f"{sens_stats[2]:.2f}"])
        writer.writerow(['patient_specificity', f"{spec_stats[0]:.2f}", f"{spec_stats[1]:.2f}", f"{spec_stats[2]:.2f}"])
        writer.writerow(['patient_ppv', f"{ppv_stats[0]:.2f}", f"{ppv_stats[1]:.2f}", f"{ppv_stats[2]:.2f}"])
    print("Successfully written expected.csv")
    
    # Subgroup analysis by clinic
    print("\n=== SUBGROUP BREAKDOWN BY CLINIC (Test Set) ===")
    for clinic in sorted(df_pts['clinic'].unique()):
        grp = df_pts[df_pts['clinic'] == clinic]
        yt = grp['y_true'].to_numpy()
        yp = grp['y_pred'].to_numpy()
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        c_sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        c_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        print(f"Clinic {clinic} (N={len(grp)} patients): Sensitivity={c_sens:.2f}, Specificity={c_spec:.2f} (TP={tp}, FN={fn}, TN={tn}, FP={fp})")

if __name__ == '__main__':
    evaluate_pipeline()
