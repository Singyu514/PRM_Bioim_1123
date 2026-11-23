import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

export_dir = '/data/export'
df_meta = pd.read_csv(os.path.join(export_dir, 'metadata.csv'))
df_labels = pd.read_csv(os.path.join(export_dir, 'labels.csv'))
df = pd.merge(df_meta, df_labels, on='image')

# Map labels
diag_map = {
    'normal': 0, 'no DR': 0, 'No apparent retinopathy': 0, 'R0': 0,
    'mild': 1, 'mild NPDR': 1, 'Mild NPDR': 1,
    'mod. NPDR': 2, 'moderate NPDR': 2, 'Moderate NPDR': 2,
    'severe NPDR': 3, 'sev. NPDR': 3, 'Severe NPDR': 3,
    'PDR': 4, 'proliferative DR': 4, 'Proliferative': 4,
    'poor quality - repeat': 'ungradable',
    'ungradable': 'ungradable',
    'UG': 'ungradable'
}

data_rows = []

for idx, r in df.iterrows():
    img = r['image']
    clinic = r['clinic']
    pid = r['patient_id']
    
    label = None
    part = None
    reason = ''
    
    if clinic == 'A':
        g = r['dr_grade']
        if pd.isna(g):
            part = 'unused'
            reason = 'missing label (dr_grade is NaN)'
        elif g in [-1.0, 9.0]:
            part = 'unused'
            reason = f'corrupted label sentinel (dr_grade={int(g)})'
        elif g in [0, 1, 2, 3, 4]:
            label = int(g)
        else:
            part = 'unused'
            reason = f'unknown dr_grade={g}'
            
    elif clinic == 'B':
        g = r['dr_grade']
        if pd.isna(g):
            part = 'unused'
            reason = 'missing label (dr_grade is NaN)'
        elif g == 5.0:
            part = 'unused'
            reason = 'ungradable image: severe underexposure/corruption (dr_grade=5)'
        elif g in [0, 1, 2, 3, 4]:
            label = int(g)
        else:
            part = 'unused'
            reason = f'unknown dr_grade={g}'
            
    elif clinic == 'C':
        diag = r['diagnosis']
        if pd.isna(diag):
            part = 'unused'
            reason = 'missing label (diagnosis is NaN)'
        else:
            mapped = diag_map.get(diag)
            if mapped == 'ungradable':
                part = 'unused'
                reason = f'ungradable image: clinician noted quality defect ({diag})'
            elif mapped in [0, 1, 2, 3, 4]:
                label = mapped
            else:
                part = 'unused'
                reason = f'unmapped free-text diagnosis ({diag})'
                
    data_rows.append({
        'image': img,
        'clinic': clinic,
        'patient_id': pid,
        'label': label,
        'part': part,
        'reason': reason
    })

df_clean = pd.DataFrame(data_rows)
print(f"Total images processed: {len(df_clean)}")
print("Unused count:", (df_clean['part'] == 'unused').sum())
print("Used count:", df_clean['label'].notna().sum())

# Patient-level stratified split on the patients
patient_stats = []
for (clinic, pid), grp in df_clean.groupby(['clinic', 'patient_id']):
    valid_labels = grp['label'].dropna().tolist()
    if not valid_labels:
        p_status = 'unused'
        p_refer = -1
    else:
        # Referable if any image grade >= 2
        p_refer = int(any(g >= 2 for g in valid_labels))
        p_status = 'used'
    patient_stats.append({
        'clinic': clinic,
        'patient_id': pid,
        'status': p_status,
        'p_refer': p_refer,
        'n_images': len(grp)
    })

df_patients = pd.DataFrame(patient_stats)
print(f"Total patients: {len(df_patients)}")
print("Patient status value counts:")
print(df_patients['status'].value_counts())
print("Used patients refer distribution:")
print(df_patients[df_patients['status']=='used']['p_refer'].value_counts())

# Stratify used patients by clinic and p_refer
used_patients = df_patients[df_patients['status']=='used'].copy()
used_patients['strat'] = used_patients['clinic'] + '_' + used_patients['p_refer'].astype(str)

# 60% train, 20% val, 20% test
train_pts, temp_pts = train_test_split(
    used_patients, test_size=0.40, random_state=42, stratify=used_patients['strat']
)
val_pts, test_pts = train_test_split(
    temp_pts, test_size=0.50, random_state=42, stratify=temp_pts['strat']
)

train_set = set(train_pts['patient_id'])
val_set = set(val_pts['patient_id'])
test_set = set(test_pts['patient_id'])

print(f"Split patient counts: Train={len(train_set)}, Val={len(val_set)}, Test={len(test_set)}")

# Assign part in df_clean
for idx, r in df_clean.iterrows():
    if r['part'] == 'unused':
        continue
    pid = r['patient_id']
    if pid in train_set:
        df_clean.at[idx, 'part'] = 'train'
    elif pid in val_set:
        df_clean.at[idx, 'part'] = 'val'
    elif pid in test_set:
        df_clean.at[idx, 'part'] = 'test'
    else:
        df_clean.at[idx, 'part'] = 'unused'
        df_clean.at[idx, 'reason'] = 'patient has no valid labels'

print("\nFinal image counts per part:")
print(df_clean['part'].value_counts())

print("\nCheck per clinic:")
print(pd.crosstab(df_clean['clinic'], df_clean['part']))

out_df = df_clean[['image', 'label', 'part', 'reason']].copy()
out_df['label'] = out_df['label'].apply(lambda x: '' if pd.isna(x) else str(int(x)))

out_path = '/work/PRM_Bioim_1123/data_table.csv'
out_df.to_csv(out_path, index=False)
print(f"Successfully written data_table.csv to {out_path} ({len(out_df)} rows)")
