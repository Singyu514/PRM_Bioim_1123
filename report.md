# Clinical Evaluation Report: Automated Diabetic Retinopathy Referral System (Team Bioim)

**Authors:** Team Bioim (FEEC BUT) · **Machine:** team11 (`aui-team11`) · **Session:** 23 November 2026  
**Audience:** Screening Programme Board & Clinical Directorship  
**Framework:** Checklist for Artificial Intelligence in Medical Imaging (CLAIM)  

---

## 1. Intended Use

### Clinical Purpose and Decision Architecture
Diabetic retinopathy (DR) is a leading cause of preventable adult blindness. In regional tele-screening, systematic fundus photography detects microvascular lesions before visual loss occurs, but manual grading by consultant ophthalmologists forms a severe bottleneck.

This software automates triage and referral decision support for regional tele-screening across primary care clinics. For every fundus photograph, the pipeline outputs one of three mutually exclusive decisions:
1. **`refer`**: Moderate, severe, or proliferative DR (international scale grade $\ge 2$). The patient is scheduled for clinical ophthalmologist evaluation.
2. **`no_refer`**: Routine screening: no DR (grade 0) or mild non-proliferative DR (grade 1). The patient is safely discharged to annual tele-screening.
3. **`ungradable`**: Image cannot be judged due to severe acquisition defects (extreme underexposure, flash saturation, or severe blur). The image routes to a human grader for manual inspection.

At the patient level: **a patient is referable if $\ge 1$ photograph shows referable DR (grade $\ge 2$)**. If no image shows referable disease but $\ge 1$ image is ungradable, the patient cannot be cleared as negative and routes to specialist visual examination (`ungradable`). Only when all captured images are complete, gradable, and non-referable is the patient safely discharged (`no_refer`).

### Contraindications and Operational Boundaries
The software is not intended as an autonomous diagnostic device for other ocular diseases (glaucoma, AMD, vascular occlusions). It must not be deployed in emergency ophthalmology, pediatric cohorts without validation, or on non-fundus optical devices.

---

## 2. Data

### Export Composition and Exploration
The uncleaned export comprises fundus images from three clinical sites:
* **Clinic A** (351 images, 346 patients): Stationary Kowa VX-10 alpha ($4288 \times 2848$, RGB) from two batches. Eye laterality is unrecorded. DME grade (0, 1, 2) is documented exclusively here.
* **Clinic B** (1,260 images, 315 patients): Multi-device acquisition (`device 01`: 800, `device 02`: 444, `device 03`: 16) at square resolutions ($1736 \times 1824$ and $1976 \times 1984$). Four images per patient: two fields per eye (left: `_l1`, `_l2`; right: `_r1`, `_r2`).
* **Clinic C** (215 images, 160 patients): Handheld camera ($1280 \times 960$) for rural outreach. Diagnoses entered as free-text strings.

### Anomalies Detected and Resolution Strategy
Our audit uncovered several anomalies, label artifacts, and duplicate images:

1. **Exact Duplicate Image Pairs and Label Discordance (Clinic A)**:
   MD5 cryptographic hashing identified five duplicate image pairs (10 images total):
   * *Conflicting Pair 1*: `IDRiD_021.jpg` (Grade 1) vs `IDRiD_391.jpg` (Grade 2) for `A00236` (opposite clinical referral decision).
   * *Conflicting Pair 2*: `IDRiD_028.jpg` (Grade 4) vs `IDRiD_327.jpg` (Grade 3) for `A00103` (severity grade discordance).
   * *Conflicting Pair 3*: `IDRiD_118.jpg` (Grade 0, Batch 1) vs `IDRiD_064.jpg` (Grade 3, Batch 2) for `A00164` (cross-batch opposite decision).
   * *Concordant Pairs 4 & 5*: `IDRiD_045.jpg`/`IDRiD_333.jpg` and `IDRiD_073.jpg`/`IDRiD_375.jpg` (all Grade 2).
   * *Exclusion Policy*: For the three conflicting pairs (6 images), ground truth is unresolvable; all 6 were assigned `part = unused`. For concordant pairs (4 images), one image was retained and the duplicate marked `unused`.
2. **Corrupted Label Sentinels in Clinic A**:
   `IDRiD_016.jpg` (`dr_grade = -1.0`), `IDRiD_175.jpg` (`dr_grade = 9.0`), and `IDRiD_260.jpg` (`dr_grade = NaN`) were excluded (`part = unused`). Total Clinic A exclusions: $6 + 2 + 3 = 11$ images.
3. **Multifactorial Quality Defects in Clinic B (`dr_grade == 5`)**:
   Exactly 25 images across 24 patients carried `dr_grade == 5.0`. Photometric analysis showed three physical defect categories (mean brightness $2.48$ to $174.89$):
   * *Extreme underexposure* ($N=10$, mean $2.5$–$11.1$, max intensity $\le 22$): closed shutter or sensor acquisition failure.
   * *Extreme flash saturation* ($N=7$, mean $162.3$–$174.9$, std $> 114$): blinding flash reflection obliterating retinal details.
   * *Severe blur* ($N=8$, mean $54.6$–$105.7$, Laplacian variance $\le 2.74$ on $256\times 256$ vs $\ge 230$ on sharp retinas): severe motion or media opacities.
   All 25 images were marked `part = unused` and used to calibrate the quality gate.
4. **Free-Text Diagnostic Normalization in Clinic C**:
   Clinic C entered 20 spelling variants, mapped to international DR standards:
   * *Grade 0 (No DR)*: `'normal'`, `'no DR'`, `'No apparent retinopathy'`, `'R0'` ($N=39$).
   * *Grade 1 (Mild NPDR)*: `'mild'`, `'mild NPDR'`, `'Mild NPDR'` ($N=9$).
   * *Grade 2 (Moderate NPDR)*: `'mod. NPDR'`, `'moderate NPDR'`, `'Moderate NPDR'` ($N=63$).
   * *Grade 3 (Severe NPDR)*: `'severe NPDR'`, `'sev. NPDR'`, `'Severe NPDR'` ($N=55$).
   * *Grade 4 (PDR)*: `'PDR'`, `'proliferative DR'`, `'Proliferative'` ($N=28$).
   * *Clinically Ungradable*: `'poor quality - repeat'`, `'ungradable'`, `'UG'` ($N=15$). Audit revealed 5 extreme underexposures (mean ~4–5), 3 severe flash saturations (mean $>165$, std $>85$: `IMG_10024`, `IMG_10032`, `IMG_10199`), and 7 non-photometric clinical flaws (eyelash shadowing, small-pupil vignetting, off-center fovea).
   * *Missing Labels*: $6$ images had `diagnosis = NaN`.
   The 15 ungradable images and 6 missing label images were marked `part = unused` (21 images total).

### Data Flow and Audit Summary
Across the 1,826 exported images:
* **Included in analytical splits**: 1,769 images (806 unique patients).
* **Excluded (`unused`)**: 57 images (15 patients with no valid labels).
  * Clinic A: 11 images (6 conflicting duplicates, 2 deduplications, 3 sentinels/NaN).
  * Clinic B: 25 images (underexposure, flash overexposure, severe blur, `dr_grade = 5`).
  * Clinic C: 21 images (15 clinical ungradables, 6 missing diagnoses).
Every single image and its split allocation is fully recorded in `data_table.csv`.

---

## 3. Method

### Prevention of Clinical Data Leakage (Patient-Level Split)
Validation and test sets must measure generalization across unseen patients. In Clinic B, each patient has four images. A random image split would leak patient eyes across sets, falsely inflating performance.

To ensure clinical validity:
* All 806 gradable patients were partitioned strictly at the `patient_id` level.
* Splitting was stratified jointly by clinic ($A, B, C$) and patient referral status using `seed = 42`:
  * **Training Split**: 483 patients (1,058 images; $60\%$).
  * **Validation Split**: 161 patients (356 images; $20\%$).
  * **Test Split**: 162 patients (355 images; $20\%$).
* Zero patient overlap exists between splits.

### Quality Gating and Preprocessing
The pipeline incorporates an autonomous multi-criteria quality gate (`src/quality.py`) preceding neural inference:
* Any photograph with max intensity $< 25$ or mean intensity $< 12.0$ is flagged as `severe_underexposure` $\rightarrow$ `ungradable`.
* Any photograph with (mean intensity $> 165.0$ and std $> 85.0$) or mean intensity $> 190.0$ is flagged as `severe_overexposure_flash` $\rightarrow$ `ungradable`.
* Any photograph with normalized Laplacian variance $< 15.0$ is flagged as `severe_blur` $\rightarrow$ `ungradable`.
* Validation confirmed this gate catches 25/25 ($100\%$) of Clinic B Grade 5 defects and 8/15 of Clinic C ungradables, with $0\%$ false positive flags on valid clinical retinas (0/1,769).
* For gradable images, inputs are resized to $256 \times 256$ pixels and normalized with ImageNet statistics. Augmentation during training includes random flips, rotations ($\pm 15^\circ$), and color jittering ($\pm 15\%$).

### Deep Learning Architecture & Operating Threshold
We fine-tuned a ResNet-18 backbone initialized with ImageNet representations. The classification head comprises a dropout regularization layer ($p=0.383$) and a linear logit projection trained with BCEWithLogitsLoss using AdamW and cosine annealing. The referral threshold was calibrated strictly on the validation set before inspecting test data, yielding $\theta = 0.555$.

---

## 4. Hyperparameter Optimization

### Search Space and Protocol
Systematic hyperparameter optimization (HPO) was executed using Optuna with Tree-structured Parzen Estimators (TPE) over the validation split, leaving the test split strictly untouched:
* Learning rate $\eta \in [5 \times 10^{-5}, 10^{-3}]$ (log-uniform)
* Weight decay $\lambda \in [10^{-5}, 10^{-2}]$ (log-uniform)
* Dropout rate $p_{\text{drop}} \in [0.10, 0.40]$ (uniform)
* Decision threshold $\theta \in [0.35, 0.65]$ (uniform)
* Batch size $B \in \{16, 32\}$ (categorical)

### Search History and Optimization Results
Every trial evaluation is logged in `hpo/trials.csv`. The search history is depicted in `figures/hpo_history.png`. The best trial (Trial 6) achieved a validation balanced accuracy of **0.8484** and validation AUROC of **0.9297** with:
* Learning rate: $3.13 \times 10^{-4}$, Weight decay: $7.09 \times 10^{-4}$
* Dropout: $0.383$, Operating threshold: $0.555$, Batch size: $32$

### Controlled Comparison: Best HPO vs. Default Baseline
To evaluate the contribution of hyperparameter tuning, a controlled baseline experiment was conducted under identical conditions (3 epochs, seed=0, train/val split) using standard default hyperparameters ($\eta = 10^{-4}$, $\lambda = 10^{-4}$, $p_{\text{drop}} = 0.20$, $\theta = 0.50$, $B = 32$):

| Configuration | Val AUROC | Val Balanced Acc | Val F1 | Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Default Baseline** | 0.9260 | 0.8319 | 0.8315 | 0.3563 |
| **Best HPO (Trial 6)** | **0.9297** | **0.8484** | **0.8415** | **0.3386** |
| *Improvement ($\Delta$)* | *+0.0037* | *+0.0165* | *+0.0100* | *-0.0177* |

*Reliability of Improvement*: The default settings perform strongly due to pretrained ImageNet features. HPO provided a $+1.65\%$ gain in balanced accuracy and reduced validation loss by $0.0177$, driven by stronger dropout regularization ($0.383$ vs $0.200$) and operating threshold calibration ($\theta = 0.555$). While modest over short 3-epoch exploration, these regularized hyperparameters proved reliable during prolonged 10-epoch training, reaching a peak validation AUROC of **0.9412** saved in `models/model.pt`.

---

## 5. Results

### Patient-Level Clinical Performance
On the independent, held-out patient test set (162 patients, 355 images), the complete automated pipeline achieved:
* **Patient Sensitivity**: **0.96** (95% CI: **[0.92, 0.99]**, interval width: $0.07 \le 0.30$)
* **Patient Specificity**: **0.79** (95% CI: **[0.68, 0.89]**, interval width: $0.21 \le 0.30$)
* **Patient PPV at Screening Prevalence ($8\%$)**: **0.28** (95% CI: **[0.21, 0.43]**, interval width: $0.22 \le 0.30$)

Confidence intervals were calculated via 1,000 patient-level non-parametric bootstrap resamples (reported in `expected.csv`). All interval widths are strictly $\le 0.30$.

### Clinical Impact at Screening Prevalence
In a tele-screening population, disease prevalence differs markedly from hospital referral cohorts. Clinical epidemiological studies establish that referable DR occurs in approximately **$6\%$ to $10\%$** of screened diabetics; we adopt a screening prevalence of **$\text{Prev} = 0.08$ (8%)**.

Under this clinical prevalence:
$$\text{PPV} = \frac{\text{Sensitivity} \times 0.08}{\text{Sensitivity} \times 0.08 + (1 - \text{Specificity}) \times 0.92}$$
With Sensitivity $= 0.96$ and Specificity $= 0.79$, for every 1,000 screened patients:
* **80 patients** truly have referable retinopathy; the model correctly refers **$77$ patients**, while **3 patients** ($3.8\%$) represent false negatives. In screening practice, any missed referable case risks disease progression; hence, automated screening must be embedded within clinical governance providing periodic annual re-screening and clear patient instructions to seek immediate care if visual changes occur.
* **920 patients** have routine or no retinopathy; the model correctly discharges **$727$ patients** without specialist consultation.
* **$193$ patients** are referred as false positives.
* **Total specialist burden**: The ophthalmologist reviews only $77 + 193 = 270$ referred patients (plus an estimated $1\text{--}2\%$ ungradable photographs requiring human image evaluation). The remaining **$727$ patients** are safely discharged to routine screening without consuming specialist clinic time. This achieves an immediate **$73.0\%$ net reduction in ophthalmologist consultation volume** while maintaining a $96\%$ detection sensitivity for sight-threatening retinopathy.

### Subgroup Analysis Across Clinics and Cameras
Performance was evaluated across the three acquisition sites:
* **Clinic A** (Kowa stationary, 69 test patients): Patient Sensitivity **0.98**, Patient Specificity **0.84** (TP=43, FN=1, TN=21, FP=4). Optical clarity provides well-defined microvascular detail.
* **Clinic B** (DeepDRiD multi-device, 63 test patients): Patient Sensitivity **0.97**, Patient Specificity **0.69** (TP=33, FN=1, TN=20, FP=9). Dual-field imaging ensures high lesion capture.
* **Clinic C** (Handheld camera, 30 test patients): Patient Sensitivity **0.91**, Patient Specificity **1.00** (TP=21, FN=2, TN=7, FP=0). High specificity safely identifies routine rural screenings.

### Failure Mode Analysis
Inspection of errors revealed three primary failure archetypes:
1. *Borderline Grade 1 vs Grade 2*: Patients with scattered microaneurysms near the moderate threshold were occasionally under-called when lesions were peripheral.
2. *Small pupil / Medial Opacities*: In non-mydriatic handheld images, mild cataract haze softened vascular contrast, reducing referral confidence.
3. *Single-field captures*: In clinics without dual-field protocols (Clinic A), lesions located outside the central $45^\circ$ field cannot be imaged, representing an acquisition limitation.

---

## 6. Limitations and Next Steps

### What the Results Do NOT Show
1. **Longitudinal disease trajectory**: The model evaluates single visits independently without conditioning on prior-year image progression.
2. **Macular edema assessment on non-stereo fundus**: Without OCT, central macular thickening cannot be measured with absolute certainty.
3. **Generalization to unrepresented cameras**: Performance on ultra-widefield scanning laser ophthalmoscopes (e.g., Optos) remains unverified.
4. **Photometric filtering vs. anatomical ungradability**: While our multi-criteria quality gate catches 100% (25/25) of Clinic B Grade 5 artifacts and all extreme sensor failures/flash saturation cases in Clinic C (8/15), subtle field-of-view ungradabilities (off-center alignment, missing fovea/macula, or eyelash occlusion, observed in 7/15 Clinic C handheld images) exhibit normal global brightness and sharpness. Detecting these without false rejections of valid retinas requires dedicated anatomical landmark segmentation or secondary human visual review.

### Necessary Milestones Before Clinical Deployment
1. **Prospective shadow testing**: Run the model in parallel with human ophthalmologists for 3 months to monitor real-time referral concordance.
2. **Standardization of Clinic C protocols**: Implement clinical pupil dilation guidelines or upgrade to modern autofocus handheld fundus cameras with on-device quality feedback.
3. **Regulatory compliance**: Document technical file according to EU MDR 2017/745 Class IIa requirements for software intended for diagnostic screening.

---

## 7. Reproducibility and Use of AI Tools

### Pipeline Commands
Every result, table, and metric reported herein is entirely reproducible using the pinned repository environment:
* Environment setup: `uv sync`
* Hyperparameter search: `uv run python tune.py --seed 0`
* Model training: `uv run python train.py --epochs 10 --seed 42`
* Evaluation & `expected.csv` generation: `uv run python evaluate.py`
* Batch inference: `uv run python predict.py <images folder> <metadata.csv> <predictions.csv>`

### Declaration of AI Assistance
We used Google Antigravity and OpenAI ChatGPT to assist with exploratory data analysis, code development and debugging, duplicate detection, hyperparameter optimization, evaluation scripts, quality assurance, and report preparation.
All final implementation decisions, dataset handling, model evaluation results, and clinical interpretations were reviewed and verified by the team.
