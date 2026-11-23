import os
import hashlib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

export_dir = '/data/export'
df_meta = pd.read_csv(os.path.join(export_dir, 'metadata.csv'))
df_labels = pd.read_csv(os.path.join(export_dir, 'labels.csv'))
df = pd.merge(df_meta, df_labels, on='image')

# Map Clinic C text labels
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

# 1. Compute MD5 hash for all images to detect duplicates
image_hashes = {}
for idx, r in df.iterrows():
    p = os.path.join(export_dir, 'images', r['image'])
    with open(p, 'rb') as f:
        h = hashlib.md5(f.read()).hexdigest()
    if h not in image_hashes:
        image_hashes[h] = []
    image_hashes[h].append(r['image'])

# Identify duplicate groups
dup_groups = {h: imgs for h, imgs in image_hashes.items() if len(imgs) > 1}
print(f"Found {len(dup_groups)} duplicate image hash groups:")
for h, imgs in dup_groups.items():
    print(f"  Hash {h[:8]}: {imgs}")

# Specific duplicate handling policies:
# Pair 1: IDRiD_021 (grade 1) vs IDRiD_391 (grade 2) -> opposite referral decision (conflict)
# Pair 2: IDRiD_028 (grade 4) vs IDRiD_327 (grade 3) -> conflicting severity grade (conflict)
# Pair 3: IDRiD_045 (grade 2) vs IDRiD_333 (grade 2) -> concordant, keep IDRiD_045, drop IDRiD_333
# Pair 4: IDRiD_073 (grade 2) vs IDRiD_375 (grade 2) -> concordant, keep IDRiD_073, drop IDRiD_375
# Pair 5: IDRiD_118 (grade 0) vs IDRiD_064 (grade 3) -> opposite referral decision across batches (conflict)

conflicting_duplicates = {
    'clinic_a/batch_1/IDRiD_021.jpg': 'exact duplicate image with conflicting referral decision (grade 1 vs grade 2 with IDRiD_391.jpg)',
    'clinic_a/batch_1/IDRiD_391.jpg': 'exact duplicate image with conflicting referral decision (grade 2 vs grade 1 with IDRiD_021.jpg)',
    'clinic_a/batch_1/IDRiD_028.jpg': 'exact duplicate image with conflicting grade (grade 4 vs grade 3 with IDRiD_327.jpg)',
    'clinic_a/batch_1/IDRiD_327.jpg': 'exact duplicate image with conflicting grade (grade 3 vs grade 4 with IDRiD_028.jpg)',
    'clinic_a/batch_1/IDRiD_118.jpg': 'exact duplicate image with conflicting referral decision across batches (grade 0 vs grade 3 with IDRiD_064.jpg)',
    'clinic_a/batch_2/IDRiD_064.jpg': 'exact duplicate image with conflicting referral decision across batches (grade 3 vs grade 0 with IDRiD_118.jpg)',
}

redundant_concordant_duplicates = {
    'clinic_a/batch_1/IDRiD_333.jpg': 'exact duplicate image of IDRiD_045.jpg (concordant grade 2, removed for deduplication)',
    'clinic_a/batch_1/IDRiD_375.jpg': 'exact duplicate image of IDRiD_073.jpg (concordant grade 2, removed for deduplication)',
}

data_rows = []

for idx, r in df.iterrows():
    img = r['image']
    clinic = r['clinic']
    pid = r['patient_id']
    
    label = None
    part = None
    reason = ''
    
    # Check duplicate exclusions first
    if img in conflicting_duplicates:
        part = 'unused'
        reason = conflicting_duplicates[img]
    elif img in redundant_concordant_duplicates:
        part = 'unused'
        reason = redundant_concordant_duplicates[img]
    elif clinic == 'A':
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
            reason = 'ungradable image: severe quality defect (dr_grade=5: underexposure, blur, or flash artifact)'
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

# Patient-level stratified split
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
