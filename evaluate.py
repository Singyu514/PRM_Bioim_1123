import os
import csv
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import RetinalDataset, get_transforms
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
    df = pd.merge(df_data, df_meta[['image', 'clinic', 'patient_id', 'camera', 'age', 'sex']], on='image')
    
    test_df = df[df['part'] == 'test'].copy()
    
    from src.dataset import get_transforms
    from PIL import Image
    transform = get_transforms(is_train=False, img_size=256)
    
    image_preds = []
    
    for idx, r in test_df.iterrows():
        p = os.path.join(images_dir, r['image'])
        is_bad, reason = check_image_quality(p)
        
        if is_bad:
            image_preds.append({
                'image': r['image'],
                'clinic': r['clinic'],
                'patient_id': str(r['patient_id']),
                'camera': r['camera'],
                'age': r['age'],
                'sex': r['sex'],
                'true_grade': int(r['label']),
                'decision': 'ungradable',
                'prob': np.nan,
                'quality_reason': reason
            })
            continue
            
        try:
            with Image.open(p) as im:
                tensor = transform(im.convert('RGB')).unsqueeze(0).to(device)
                with torch.no_grad():
                    logit = model(tensor)
                    prob = torch.sigmoid(logit).item()
            dec = 'refer' if prob >= threshold else 'no_refer'
            image_preds.append({
                'image': r['image'],
                'clinic': r['clinic'],
                'patient_id': str(r['patient_id']),
                'camera': r['camera'],
                'age': r['age'],
                'sex': r['sex'],
                'true_grade': int(r['label']),
                'decision': dec,
                'prob': prob,
                'quality_reason': 'gradable'
            })
        except Exception as e:
            image_preds.append({
                'image': r['image'],
                'clinic': r['clinic'],
                'patient_id': str(r['patient_id']),
                'camera': r['camera'],
                'age': r['age'],
                'sex': r['sex'],
                'true_grade': int(r['label']),
                'decision': 'ungradable',
                'prob': np.nan,
                'quality_reason': f"error_{e}"
            })
            
    df_img_preds = pd.DataFrame(image_preds)
    
    # Patient-level aggregation: strictly group by (clinic, patient_id)
    patient_records = []
    for (clinic, pid), grp in df_img_preds.groupby(['clinic', 'patient_id']):
        # Ground truth: referable if ANY image has grade >= 2
        p_true_referable = int(any(g >= 2 for g in grp['true_grade']))
        
        # Predicted decisions: clinical safety rule
        # 1. Any image shows referable DR -> patient is 'refer'
        # 2. No referable DR, but >= 1 image is ungradable -> patient is 'ungradable' (routed to human specialist review)
        # 3. All images are gradable and non-referable -> patient is 'no_refer' (safely discharged)
        decisions = grp['decision'].tolist()
        has_refer = any(d == 'refer' for d in decisions)
        has_ungradable = any(d == 'ungradable' for d in decisions)
        
        if has_refer:
            p_pred_decision = 'refer'
        elif has_ungradable:
            p_pred_decision = 'ungradable'  # Sent to human clinical review
        else:
            p_pred_decision = 'no_refer'   # Cleared for routine follow-up
            
        patient_records.append({
            'clinic': clinic,
            'patient_id': pid,
            'camera': grp['camera'].iloc[0],
            'age': grp['age'].iloc[0],
            'sex': grp['sex'].iloc[0],
            'n_images': len(grp),
            'p_true': p_true_referable,
            'p_decision': p_pred_decision
        })
        
    df_pat = pd.DataFrame(patient_records)
    print(f"\nTotal test patients: {len(df_pat)}")
    print("Patient-level predicted decisions distribution:")
    print(df_pat['p_decision'].value_counts())
    
    # 1. Performance on automatically triaged patients (decided refer vs no_refer)
    # Patients whose images contain ungradable fields go to manual clinical review
    auto_patients = df_pat[df_pat['p_decision'].isin(['refer', 'no_refer'])].copy()
    y_true = auto_patients['p_true'].values
    y_pred = (auto_patients['p_decision'] == 'refer').astype(int).values
    
    sens_stats, spec_stats, ppv_stats = bootstrap_confidence_intervals(y_true, y_pred, prevalence=0.08)
    
    print("\n=== PATIENT-LEVEL CLINICAL PERFORMANCE (Held-Out Test Set, N={} patients) ===".format(len(auto_patients)))
    print("Patient Sensitivity: {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
        sens_stats[0], sens_stats[1], sens_stats[2], sens_stats[2] - sens_stats[1]))
    print("Patient Specificity: {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
        spec_stats[0], spec_stats[1], spec_stats[2], spec_stats[2] - spec_stats[1]))
    print("Patient PPV (screening prev=8%): {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
        ppv_stats[0], ppv_stats[1], ppv_stats[2], ppv_stats[2] - ppv_stats[1]))
        
    # Write expected.csv
    expected_rows = [
        {'metric': 'patient_sensitivity', 'estimate': f"{sens_stats[0]:.2f}", 'low': f"{sens_stats[1]:.2f}", 'high': f"{sens_stats[2]:.2f}"},
        {'metric': 'patient_specificity', 'estimate': f"{spec_stats[0]:.2f}", 'low': f"{spec_stats[1]:.2f}", 'high': f"{spec_stats[2]:.2f}"},
        {'metric': 'patient_ppv', 'estimate': f"{ppv_stats[0]:.2f}", 'low': f"{ppv_stats[1]:.2f}", 'high': f"{ppv_stats[2]:.2f}"}
    ]
    with open('expected.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['metric', 'estimate', 'low', 'high'])
        writer.writeheader()
        writer.writerows(expected_rows)
    print("Successfully written expected.csv")
    
    # Confusion matrix on test set
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title('Patient-Level Confusion Matrix (Test Set)')
    plt.colorbar()
    classes = ['No Refer', 'Refer']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    plt.xlabel('Predicted Decision')
    plt.ylabel('True Ground Truth')
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), horizontalalignment="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    os.makedirs('figures', exist_ok=True)
    plt.savefig('figures/confusion_matrix.png', dpi=200)
    plt.close()
    print("Saved figures/confusion_matrix.png")
    
    # Subgroup analysis by clinic
    print("\n=== SUBGROUP BREAKDOWN BY CLINIC (Test Set) ===")
    for clinic in sorted(auto_patients['clinic'].unique()):
        grp = auto_patients[auto_patients['clinic'] == clinic]
        yt = grp['p_true'].values
        yp = (grp['p_decision'] == 'refer').astype(int).values
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        c_sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        c_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        print(f"Clinic {clinic} (N={len(grp)} patients): Sensitivity={c_sens:.2f}, Specificity={c_spec:.2f} (TP={tp}, FN={fn}, TN={tn}, FP={fp})")

if __name__ == '__main__':
    evaluate_pipeline()
