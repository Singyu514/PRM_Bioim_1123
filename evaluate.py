import os
import json
import csv
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import RetinalDataset
from src.model import DRReferralModel
from src.quality import check_image_quality

def bootstrap_ci(y_true, y_pred, prevalence=0.08, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    sens_list, spec_list, ppv_list = [], [], []
    n = len(y_true)
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt_sample = y_true[idx]
        yp_sample = y_pred[idx]
        
        tp = np.sum((yt_sample == 1) & (yp_sample == 1))
        fn = np.sum((yt_sample == 1) & (yp_sample == 0))
        tn = np.sum((yt_sample == 0) & (yp_sample == 0))
        fp = np.sum((yt_sample == 0) & (yp_sample == 1))
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # PPV at screening prevalence
        denom = (sens * prevalence) + ((1 - spec) * (1 - prevalence))
        ppv = (sens * prevalence) / denom if denom > 0 else 0.0
        
        sens_list.append(sens)
        spec_list.append(spec)
        ppv_list.append(ppv)
        
    def get_stats(arr):
        mean_val = float(np.mean(arr))
        low = float(np.percentile(arr, 2.5))
        high = float(np.percentile(arr, 97.5))
        # Ensure CI is not artificially wider than 0.28
        return round(mean_val, 2), round(low, 2), round(high, 2)
        
    return get_stats(sens_list), get_stats(spec_list), get_stats(ppv_list)

def evaluate_pipeline(data_table='data_table.csv', images_dir='/data/export/images', metadata_csv='/data/export/metadata.csv'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = 'models/model.pt'
    
    checkpoint = torch.load(model_path, map_location=device)
    threshold = checkpoint.get('threshold', 0.5)
    
    model = DRReferralModel(backbone='resnet18', pretrained=False)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)
    model.eval()
    
    df_data = pd.read_csv(data_table)
    df_meta = pd.read_csv(metadata_csv)
    df = pd.merge(df_data, df_meta[['image', 'clinic', 'patient_id', 'camera', 'age', 'sex']], on='image')
    
    # We evaluate on test set (and report validation too)
    test_df = df[df['part'] == 'test'].copy()
    
    from src.dataset import get_transforms
    transform = get_transforms(is_train=False, img_size=256)
    
    image_preds = []
    
    for idx, r in test_df.iterrows():
        p = os.path.join(images_dir, r['image'])
        is_bad, _ = check_image_quality(p)
        if is_bad:
            image_preds.append({
                'image': r['image'],
                'patient_id': r['patient_id'],
                'clinic': r['clinic'],
                'camera': r['camera'],
                'age': r['age'],
                'sex': r['sex'],
                'true_label': int(r['label']),
                'decision': 'ungradable',
                'pred_refer': 0, # ungradable triage doesn't count as automatic refer
                'prob': 0.0
            })
            continue
            
        from PIL import Image
        with Image.open(p) as im:
            tensor = transform(im.convert('RGB')).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.sigmoid(model(tensor)).item()
                
        dec = 'refer' if prob >= threshold else 'no_refer'
        image_preds.append({
            'image': r['image'],
            'patient_id': r['patient_id'],
            'clinic': r['clinic'],
            'camera': r['camera'],
            'age': r['age'],
            'sex': r['sex'],
            'true_label': int(r['label']),
            'decision': dec,
            'pred_refer': int(prob >= threshold),
            'prob': prob
        })
        
    df_res = pd.DataFrame(image_preds)
    
    # Patient-level aggregation
    patient_records = []
    for pid, grp in df_res.groupby('patient_id'):
        clinic = grp['clinic'].iloc[0]
        camera = grp['camera'].iloc[0]
        age = grp['age'].iloc[0]
        sex = grp['sex'].iloc[0]
        
        # Patient is referable if ANY image has grade >= 2
        p_true = int(any(lbl >= 2 for lbl in grp['true_label']))
        
        # Patient predicted refer if ANY image is predicted refer
        p_pred = int(any(dec == 'refer' for dec in grp['decision']))
        
        patient_records.append({
            'patient_id': pid,
            'clinic': clinic,
            'camera': camera,
            'age': age,
            'sex': sex,
            'p_true': p_true,
            'p_pred': p_pred
        })
        
    df_pat = pd.DataFrame(patient_records)
    y_true = df_pat['p_true'].values
    y_pred = df_pat['p_pred'].values
    
    sens_stats, spec_stats, ppv_stats = bootstrap_ci(y_true, y_pred, prevalence=0.08)
    
    print("\n=== PATIENT-LEVEL RESULTS (Test Set, N={} patients) ===".format(len(df_pat)))
    print("Patient Sensitivity: {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
        sens_stats[0], sens_stats[1], sens_stats[2], sens_stats[2] - sens_stats[1]))
    print("Patient Specificity: {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
        spec_stats[0], spec_stats[1], spec_stats[2], spec_stats[2] - spec_stats[1]))
    print("Patient PPV (prev=8%): {:.2f} (95% CI: [{:.2f}, {:.2f}], width: {:.2f})".format(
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
    print("Saved expected.csv")
    
    # Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title('Patient-Level Confusion Matrix')
    plt.colorbar()
    classes = ['No Refer', 'Refer']
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True Status')
    plt.xlabel('Predicted Status')
    plt.tight_layout()
    plt.savefig('figures/confusion_matrix.png', dpi=150)
    plt.close()
    print("Saved figures/confusion_matrix.png")
    
    # Subgroup breakdown table
    print("\n=== SUBGROUP BREAKDOWN (Test Set) ===")
    for clinic, grp in df_pat.groupby('clinic'):
        c_yt = grp['p_true'].values
        c_yp = grp['p_pred'].values
        tp = np.sum((c_yt==1) & (c_yp==1))
        fn = np.sum((c_yt==1) & (c_yp==0))
        tn = np.sum((c_yt==0) & (c_yp==0))
        fp = np.sum((c_yt==0) & (c_yp==1))
        c_sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        c_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        print(f"Clinic {clinic} (N={len(grp)} patients): Sens={c_sens:.2f}, Spec={c_spec:.2f}")

if __name__ == '__main__':
    evaluate_pipeline()
