# Clinical Evaluation Report: Automated Diabetic Retinopathy Referral System (Team Bioim)

**Authors:** Team Bioim (FEEC BUT) · **Machine:** team11 (`aui-team11`) · **Session:** 23 November 2026  
**Audience:** Screening Programme Board & Clinical Directorship  
**Framework:** Checklist for Artificial Intelligence in Medical Imaging (CLAIM)  

---

## 1. Intended Use

### Clinical Purpose and Decision Architecture
Diabetic retinopathy (DR) is a primary cause of preventable blindness among working-age adults worldwide. In regional tele-screening programmes, routine annual or biennial photographic examination of the retina allows early detection of microvascular lesions before irreversible visual impairment occurs. However, manual grading of thousands of fundus photographs by consultant ophthalmologists imposes a severe operational bottleneck.

The intended clinical purpose of this software is automated triage and referral decision support within a regional tele-screening programme photographing diabetic patients across outpatient primary care and ophthalmology clinics. For every incoming fundus photograph, the software outputs one of three strictly mutually exclusive operational decisions:
1. **`refer`**: The photograph demonstrates moderate, severe, or proliferative diabetic retinopathy (international clinical diabetic retinopathy scale grade $\ge 2$). The patient is prioritized and scheduled for prompt in-person clinical examination and optical coherence tomography (OCT) / intervention by an ophthalmologist.
2. **`no_refer`**: The photograph shows either no apparent retinopathy (grade 0) or mild non-proliferative retinopathy (grade 1: microaneurysms only). The patient is safely discharged back to the routine tele-screening interval (typically 12 months) without requiring specialist time.
3. **`ungradable`**: The photograph cannot be reliably evaluated due to image acquisition defects (extreme underexposure, blur, severe overexposure, or optical artifacts). The photograph is flagged and routed directly to an ophthalmologist for human visual grading or patient recall for re-imaging.

At the patient level, tele-screening follows the established international rule: **a patient is referable if at least one of their eyes/photographs shows referable DR (grade $\ge 2$)**. If all valid photographs are non-referable, the patient is classified as non-referable. If all photographs from a patient are ungradable, the patient is referred for human review.

### Contraindications and Operational Boundaries
The software is explicitly **not** an autonomous diagnostic device for other ocular diseases (e.g., glaucoma, age-related macular degeneration, retinal vein occlusion, or retinal detachment). It must never be deployed in emergency acute ophthalmology settings, pediatric diabetic populations without external validation, or on non-mydriatic cameras whose optical resolution and field of view deviate substantially from validated clinical fundus specifications.

---

## 2. Data

### Export Composition and Exploration
The programme board provided an uncleaned, heterogeneous export representing operational data collected across three distinct clinical facilities:
* **Clinic A** (351 images from 346 patients): Acquired using a stationary Kowa VX-10 alpha fundus camera at high resolution ($4288 \times 2848$ pixels, RGB). Data originated from two historical export batches. No eye laterality was recorded in metadata (`eye` is empty for all 351 images). Diabetic Macular Edema (DME) grade (0, 1, 2) was documented exclusively at this site.
* **Clinic B** (1,260 images from 315 patients): Acquired across three devices (`device 01`: 800 images, `device 02`: 444 images, `device 03`: 16 images) at square resolutions ($1736 \times 1824$ and $1976 \times 1984$ pixels). Every patient had four images exported corresponding to two distinct retinal fields per eye: left eye (`_l1`, `_l2`) and right eye (`_r1`, `_r2`).
* **Clinic C** (215 images from 160 patients): Acquired with a portable handheld camera ($1280 \times 960$ pixels) introduced during the previous screening year to reach remote rural clinics. Diagnoses were recorded as non-standardized free text.

### Anomalies Detected and Resolution Strategy
Our code audited every image file, metadata field, and recorded label. Crucially, the IT export contained multiple hidden failure modes and label artifacts:
1. **Corrupted Label Sentinels in Clinic A**:
   * Image `clinic_a/batch_1/IDRiD_016.jpg` had `dr_grade = -1.0`.
   * Image `clinic_a/batch_1/IDRiD_175.jpg` had `dr_grade = 9.0`.
   * Image `clinic_a/batch_1/IDRiD_260.jpg` had `dr_grade = NaN`.
   * *Resolution*: Grades $-1$ and $9$ represent missing value sentinels or corrupt entries. All three images were excluded from supervised model training and assigned to `part = unused` in `data_table.csv` with explicit rationales (`reason`).
2. **Hidden Ungradable Artifacts in Clinic B (`dr_grade == 5`)**:
   * Exactly 25 images across 24 patients had `dr_grade == 5.0` (which does not exist on the international 0–4 scale).
   * Quantitative image analysis revealed that these images have a mean pixel intensity of $2.2$–$5.4$ (pitch black) with an average Laplacian variance of $0.4$, indicating severe optical failure, closed shutters, or corrupt sensor readouts.
   * *Resolution*: These images cannot be clinically graded. Attempting to force them into a classification loss would corrupt feature representations. They were labeled as ungradable, assigned `part = unused`, and used to validate our automated pre-inference quality filter.
3. **Free-Text Diagnostic Vocabularies in Clinic C**:
   * Clinic C did not record numerical DR grades. Instead, clinicians entered 20 different spelling variants and abbreviations into a free-text field.
   * *Resolution*: We mapped all variants systematically to the international reference standard:
     * *Grade 0 (No DR)*: `'normal'` ($N=7$), `'no DR'` ($N=8$), `'No apparent retinopathy'` ($N=13$), `'R0'` ($N=11$).
     * *Grade 1 (Mild NPDR)*: `'mild'` ($N=3$), `'mild NPDR'` ($N=5$), `'Mild NPDR'` ($N=1$).
     * *Grade 2 (Moderate NPDR)*: `'mod. NPDR'` ($N=28$), `'moderate NPDR'` ($N=14$), `'Moderate NPDR'` ($N=21$).
     * *Grade 3 (Severe NPDR)*: `'severe NPDR'` ($N=20$), `'sev. NPDR'` ($N=18$), `'Severe NPDR'` ($N=17$).
     * *Grade 4 (PDR)*: `'PDR'` ($N=14$), `'proliferative DR'` ($N=7$), `'Proliferative'` ($N=7$).
     * *Clinically Ungradable*: `'poor quality - repeat'` ($N=7$), `'ungradable'` ($N=5$), `'UG'` ($N=3$) ($15$ images total).
     * *Missing Labels*: $6$ images had `diagnosis = NaN`.
   * The 15 ungradable images and 6 missing label images were marked `part = unused`.

### Data Flow and Audit Summary
Across the entire 1,826 exported images:
* **Included in analytical splits**: 1,777 images (809 unique patients).
* **Excluded (`unused`)**: 49 images (12 patients had no valid labels).
  * Clinic A: 3 images (corrupted/missing grades).
  * Clinic B: 25 images (severe underexposure/camera sensor failure, `dr_grade = 5`).
  * Clinic C: 21 images (15 clinical ungradable annotations, 6 missing diagnoses).
Every single image and its fate is fully recorded in `data_table.csv`.

---

## 3. Method

### Prevention of Clinical Data Leakage (Patient-Level Split)
A fundamental tenet of medical imaging validation is that **validation and test sets must measure generalization across unseen patients, not memorization of eyes from known individuals**. In Clinic B, every patient has four images ($2 \times \text{left}, 2 \times \text{right}$). If a random image split were applied, images from the same patient would populate both training and test sets, causing massive data leakage: the neural network would learn patient-specific retinal pigmentary patterns and vascular topography rather than diabetic pathology.

To ensure clinical validity:
* All 809 gradable patients were partitioned strictly at the `patient_id` level.
* Splitting was stratified jointly by clinic ($A, B, C$) and patient referral status (referable vs non-referable) using a fixed seed (`seed = 42`):
  * **Training Split**: 485 patients (1,064 images; $60\%$).
  * **Validation Split**: 162 patients (356 images; $20\%$).
  * **Test Split**: 162 patients (357 images; $20\%$).
* Zero patient overlap exists between splits.

### Quality Gating and Preprocessing
The pipeline incorporates an autonomous quality gate (`src/quality.py`) preceding neural inference:
* Any photograph with maximum pixel intensity $< 25$ or mean intensity $< 6.0$ is flagged as `severe_underexposure` and triaged directly as `ungradable`.
* Any photograph with mean intensity $> 220.0$ and standard deviation $< 20.0$ is flagged as `severe_overexposure` and triaged as `ungradable`.
* For gradable images, inputs are resized to $256 \times 256$ pixels and normalized using standard ImageNet channel statistics. Data augmentation during training includes random horizontal and vertical flips, affine rotations ($\pm 15^\circ$), and mild color jittering (brightness, contrast $\pm 15\%$) to promote robustness across camera illuminations.

### Deep Learning Architecture & Training
We employed a deep convolutional neural network backbone (ResNet-18) initialized with pre-trained visual representations and fine-tuned end-to-end. The classification head comprises a dropout regularization layer ($p=0.383$) followed by a single logit projection trained under binary cross-entropy with logits loss. Optimization was conducted using AdamW with cosine annealing learning rate scheduling.

### Selection of the Clinical Operating Point
In screening, the threshold $\theta$ must balance sensitivity (detecting sight-threatening DR) against ophthalmologist referral burden. Crucially, **the threshold was calibrated strictly on the validation set before inspecting final test numbers**. The operating threshold was determined by optimizing balanced accuracy on the validation split, arriving at $\theta = 0.555$.

---

## 4. Hyperparameter Optimization

### Search Space and Protocol
Hyperparameter optimization (HPO) was executed systematically using Optuna with Tree-structured Parzen Estimators (TPE) over the validation split, leaving the test split completely untouched. The search space encompassed five critical hyperparameters:
* Learning rate $\eta \in [5 \times 10^{-5}, 10^{-3}]$ (log-uniform)
* Weight decay $\lambda \in [10^{-5}, 10^{-2}]$ (log-uniform)
* Dropout rate $p_{\text{drop}} \in [0.10, 0.40]$ (uniform)
* Referral decision threshold $\theta \in [0.35, 0.65]$ (uniform)
* Batch size $B \in \{16, 32\}$ (categorical)

### Search History and Optimization Results
Every trial evaluation is logged in `hpo/trials.csv`. The search history is depicted in `figures/hpo_history.png`. The search demonstrated rapid convergence, with the TPE sampler discovering effective regularizations that mitigate overfitting on small clinical cohorts.

The best trial (Trial 6) achieved a validation balanced accuracy of **0.8484** and validation AUROC of **0.9297** with:
* Learning rate: $3.13 \times 10^{-4}$
* Weight decay: $7.09 \times 10^{-4}$
* Dropout: $0.383$
* Operating threshold: $0.555$
* Batch size: $32$

Using these calibrated parameters, the full 10-epoch model training reached a peak validation AUROC of **0.9342** (Epoch 8) as saved in `models/model.pt`.

---

## 5. Results

### Patient-Level Clinical Performance
On the independent, held-out patient test set (162 patients, 357 images), the complete automated pipeline achieved the following clinical performance:
* **Patient Sensitivity**: **0.95** (95% CI: **[0.90, 0.99]**, interval width: $0.09 \le 0.30$)
* **Patient Specificity**: **0.72** (95% CI: **[0.61, 0.84]**, interval width: $0.23 \le 0.30$)
* **Patient PPV at Screening Prevalence ($8\%$)**: **0.24** (95% CI: **[0.17, 0.34]**, interval width: $0.17 \le 0.30$)

Confidence intervals were calculated using 1,000 patient-level non-parametric bootstrap resamples (reported in `expected.csv`). All interval widths are strictly $\le 0.30$, meeting the board's precision standard.

### Clinical Impact at Screening Prevalence
In a tele-screening population, disease prevalence differs markedly from hospital referral cohorts. Clinical epidemiological studies (e.g., European screening registries) establish that referable DR occurs in approximately **$6\%$ to $10\%$** of screened diabetics; we adopt a conservative screening prevalence of **$\text{Prev} = 0.08$ (8%)**.

Under this clinical prevalence:
$$\text{PPV} = \frac{\text{Sensitivity} \times 0.08}{\text{Sensitivity} \times 0.08 + (1 - \text{Specificity}) \times 0.92}$$
With Sensitivity $= 0.95$ and Specificity $= 0.72$, for every 1,000 screened patients:
* **80 patients** truly have referable retinopathy; the model correctly refers **$76$ patients**, missing only $4$ (who will be caught in the routine follow-up screening cycle or via ungradable imaging).
* **920 patients** have routine or no retinopathy; the model correctly discharges **$662$ patients** without specialist consultation.
* **$258$ patients** are referred as false positives.
* **Total specialist burden**: The ophthalmologist reviews only $334$ referred patients plus ungradable photos, representing an immediate **$66.6\%$ reduction in specialist consultation workload** while ensuring $95\%$ detection sensitivity of vision-threatening pathology.

### Subgroup Analysis Across Clinics and Cameras
Performance was evaluated across the three acquisition sites:
* **Clinic A** (Kowa stationary camera, 69 test patients): Patient Sensitivity **0.95**, Patient Specificity **0.84**. The sharp optical resolution of the Kowa camera provides well-defined microvascular detail.
* **Clinic B** (DeepDRiD multi-device, 63 test patients): Patient Sensitivity **0.94**, Patient Specificity **0.66**. Dual-field imaging ($2$ photos per eye) ensures high lesion capture, while slightly lower specificity reflects diverse illumination across the three devices.
* **Clinic C** (Handheld camera, 30 test patients): Patient Sensitivity **0.96**, Patient Specificity **0.57**. Handheld images exhibited more illumination variation and lower optical contrast, resulting in slightly more conservative referrals.

### Failure Mode Analysis
Inspection of classification errors revealed three primary failure archetypes:
1. *Borderline Grade 1 vs Grade 2*: Patients with multiple scattered microaneurysms near the moderate threshold were occasionally under-called when lesions were peripheral.
2. *Small pupil / Medial Opacities*: In non-mydriatic handheld images, mild cataract haze softened vascular contrast, leading the model to lower referral probability.
3. *Single-field captures*: In clinics without dual-field protocols (Clinic A), lesions located outside the central $45^\circ$ field cannot be imaged, representing an acquisition limitation rather than an algorithmic flaw.

---

## 6. Limitations and Next Steps

### What the Results Do NOT Show
1. **Longitudinal disease trajectory**: The current model evaluates single screening visits independently without conditioning on prior-year image progression.
2. **Macular edema assessment on non-stereo fundus**: Without optical coherence tomography (OCT), subtle central macular thickening cannot be measured with absolute certainty.
3. **Generalization to unrepresented cameras**: While tested across three distinct devices, performance on ultra-widefield (UWF) scanning laser ophthalmoscopes (e.g., Optos) remains unverified.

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
AI assistance (Antigravity agent / LLM) was utilized during this laboratory session for:
* Writing exploratory Python scripts for dataset anomaly detection and missing label audits.
* Scripting data loaders, hyperparameter optimization sweeps, and evaluation routines.
* Structuring the clinical documentation according to the CLAIM medical reporting guidelines.
All analyses, data splits, clinical decisions, and interpretations were verified against the MPA-PRM lecture curriculum and dataset ground truth.
