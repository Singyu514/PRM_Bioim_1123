# Data Audit Findings — Team Bioim

## Dataset
- Total images: 1,826
- Clinic A: 351 images
- Clinic B: 1,260 images
- Clinic C: 215 images
- All 1,826 image files could be opened successfully.

## Label harmonization
- Clinic A: numeric DR grades 0–4.
- Clinic A: three invalid or missing grades (-1, 9, NaN).
- Clinic B: 25 images with undocumented DR grade 5.
- Clinic C: free-text diagnoses requiring mapping to grades 0–4.
- Clinic C: 15 explicitly ungradable images.
- Clinic C: six missing diagnoses.

## Exact duplicate detection
- SHA-256 analysis found five groups of identical files (10 images).
- Three groups have conflicting DR grades.
- Two groups have conflicting referral decisions.
- One additional group has inconsistent DME grades.

## Split audit
- No patient was observed in multiple splits within a clinic.
- No exact duplicate hash was observed across train/val/test.
- No invalid labels were found in active splits.
- Conflicting duplicates remain inside the current splits.

## Imaging differences
- Clinic A: 4288x2848 pixels.
- Clinic B: mainly 1736x1824 or 1976x1984 pixels.
- Clinic C: 1280x960 pixels, handheld camera.
- Mean RGB brightness: A=65.56, B=65.80, C=75.42.
- Whole-image brightness is not a validated image-quality metric.

## Outstanding actions
- Resolve duplicate label conflicts in the data-generation pipeline.
- Document or verify the meaning of Clinic B grade 5.
- Verify quality-code meaning before using it as ground truth.
- Recheck the final patient-level split after any data changes.
- Integrate findings and handling decisions into report.md.
