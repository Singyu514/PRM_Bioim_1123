from pathlib import Path
from collections import defaultdict
import hashlib
import pandas as pd
from PIL import Image, ImageStat

ROOT = Path("/data/export/images")
meta = pd.read_csv("/data/export/metadata.csv")

rows = []
hash_groups = defaultdict(list)

for _, row in meta.iterrows():
    path = ROOT / row["image"]
    record = {
        "image": row["image"],
        "clinic": row["clinic"],
        "patient_id": row["patient_id"],
        "width": None,
        "height": None,
        "mean_brightness": None,
        "sha256": None,
        "status": "ok",
    }

    try:
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        record["sha256"] = file_hash
        hash_groups[file_hash].append(row["image"])

        with Image.open(path) as img:
            img = img.convert("RGB")
            record["width"], record["height"] = img.size
            record["mean_brightness"] = round(
                sum(ImageStat.Stat(img).mean) / 3, 2
            )

    except Exception as e:
        record["status"] = f"error: {e}"

    rows.append(record)

audit = pd.DataFrame(rows)

print("\n=== IMAGE INTEGRITY ===")
print(audit["status"].value_counts().to_string())

print("\n=== IMAGE DIMENSIONS BY CLINIC ===")
print(
    audit.groupby(["clinic", "width", "height"], dropna=False)
    .size()
    .sort_values(ascending=False)
    .head(25)
    .to_string()
)

print("\n=== EXACT DUPLICATE GROUPS ===")
duplicates = [v for v in hash_groups.values() if len(v) > 1]
print("Duplicate groups:", len(duplicates))
print("Images in duplicate groups:", sum(map(len, duplicates)))

for group in duplicates[:20]:
    print(group)

print("\n=== BRIGHTNESS BY CLINIC ===")
print(audit.groupby("clinic")["mean_brightness"].describe())

audit.to_csv("audit_images_bioim.csv", index=False)
print("\nSaved: audit_images_bioim.csv")
