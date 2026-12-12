# Automated Pneumonia Classification on Chest X-Ray Data (Pneumonia CAD v2)

> **RESEARCH PROTOTYPE ONLY — NOT FOR CLINICAL DIAGNOSIS OR TREATMENT DECISIONS.**

Upgraded, reproducible research implementation of the B.Tech Major Project (*Automated Pneumonia Classification Using Multi-Model Transfer Learning Approaches on Chest X-Ray Data*, MLR Institute of Technology, 2024–2025). Systematically resolves **13 methodological, engineering, interpretability, external-validation, and clinical-safety gaps** while preserving the unaltered original thesis baseline side-by-side.

![Original Thesis vs Upgraded v2 Benchmark](results/original_vs_v2_benchmark.png)

## Benchmark Summary: Original Thesis vs. Leakage-Free v2 vs. External RSNA

| Track | Model | Test N | Accuracy (95% Wilson CI) | Macro F1 | ROC-AUC | Binary Pneumonia Sensitivity | Key Finding / vs. ResNet50 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Original Thesis (2025) | MobileNet (Fig. 7.2) | 150 | 93.33% [88.16%, 96.34%] | 0.9330 | Not Reported | 99.00% | Unchecked split; 90.0% (9/10) Bact↔Viral errors |
| Original Thesis (2025) | Hybrid MobileNet+LSTM (Fig. 7.4) | 150 | 92.00% [86.54%, 95.36%] | 0.9193 | Not Reported | 98.00% | Unchecked split; 83.3% (10/12) Bact↔Viral errors |
| Original Thesis (2025) | EfficientNet-V2 (Fig. 7.6) | 150 | 51.33% [43.40%, 59.20%] | 0.5069 | Not Reported | 88.00% | Bugged `[0,1]` scaling; Table 7.13 claimed 80% |
| **Upgraded v2 (Kaggle GPU)** | **DenseNet121 (Best)** | **1,766** | **78.82% [76.86%, 80.66%]** | **0.7660** | **0.9079 (OvR)** | **91.81%** (99.78% @ 0.10) | **Best ECE (0.0306); McNemar `p = 0.00048` (sig.)** |
| Upgraded v2 (Kaggle GPU) | EfficientNetV2-S (Fixed) | 1,766 | 77.01% [74.99%, 78.91%] | 0.7627 | 0.9050 (OvR) | 93.36% (99.85% @ 0.27) | **+25.68 pp** recovery; best Viral F1 (0.6228); `p = 0.219` |
| Upgraded v2 (Kaggle GPU) | ResNet50 (Added Baseline) | 1,766 | 75.71% [73.65%, 77.65%] | 0.7443 | 0.8982 (OvR) | 89.65% (99.33% @ 0.10) | Verified baseline; ECE 0.0532 |
| Upgraded v2 (Kaggle GPU) | MobileNetV2 (v2) | 1,766 | 73.90% [71.80%, 75.89%] | 0.7275 | 0.8884 (OvR) | 91.12% (99.33% @ 0.11) | Lightweight reference; `p = 0.077` (n.s.) |
| **External Validation (RSNA Adult)** | **DenseNet121 (`thr = 0.50`)** | **2,000** | 46.90% [44.72%, 49.09%] | N/A (Binary) | **0.7618 (Binary)** | **93.57%** (Spec 33.31%) | **$\Delta\text{AUC} = -0.2292$** vs. 0.9910 internal pediatric AUC |
| External Validation (RSNA Adult) | DenseNet121 (`thr = 0.10`) | 2,000 | 29.15% [27.20%, 31.18%] | N/A (Binary) | 0.7618 (Binary) | 99.33% (Spec 8.72%) | Demonstrates mandatory site-specific threshold recalibration |

See [`RESULTS_COMPARISON.md`](RESULTS_COMPARISON.md) for the complete statistical breakdown, confusion matrices, and domain-shift discussion.

## All 13 Research Problem Statements Addressed

1. **Full Performance Metrics (`src/metrics.py`):** Accuracy with 95% Wilson CIs, per-class & macro Precision/Recall/F1 (1,000-sample bootstrap 95% CIs), One-vs-Rest ROC-AUC, ECE calibration, and binary pneumonia sensitivity/specificity.
2. **Statistically Reliable Test Set (`src/data_split.py`):** Expanded held-out evaluation nearly **12×** from $N = 150$ to **$N = 1{,}766$** (471 Normal, 856 Bacterial, 439 Viral), tightening 95% CIs to ~±1.9 pp.
3. **Zero Patient Data Leakage (`src/data_split.py`):** Canonical patient-ID extraction (`personXXXX`, `IM-XXXX`) and `patient_grouped_stratified_split()` with `assert_no_patient_leakage()` guaranteeing **0 patient overlap** across splits.
4. **Class Imbalance Handling (`src/data_split.py`, `configs/experiment.yaml`):** Inverse-frequency balanced class weights on the training split plus label smoothing (`0.05`).
5. **EfficientNetV2 Root-Cause Fix (`src/models.py`, `app.py`):** Preserves `[0, 255]` input range inside each model, applies two-stage fine-tuning (top 30% layers at `lr=1e-5` with frozen BatchNorm), and removes the original `app.py` untrained `Dense(1024)` bug — lifting EfficientNetV2 from **51.33%** to **77.01% (+25.68 pp)**.
6. **Verified ResNet50 Baseline (`src/models.py`, `src/metrics.py`):** Trained ResNet50 under identical splits and ran paired McNemar tests; **DenseNet121** is the only model that significantly outperforms ResNet50 (**`p = 0.00048`**).
7. **Bacterial vs. Viral Error Analysis (`src/error_analysis.py`):** Quantifies Bacterial↔Viral confusions (**66.0%–70.4%** of all errors across v2 models) and exports top recurring high-confidence failure cases.
8. **Visual Interpretability (`src/gradcam.py`):** Live **Grad-CAM++** lung attention overlays with toggle and opacity controls in the web dashboard.
9. **External Validation (`src/external_validation.py`, `notebooks/external_validation_rsna_kaggle.ipynb`):** Zero-shot evaluation of DenseNet121 on **2,000 unique adult patients** from the RSNA Pneumonia Detection Challenge (**0.7618 ROC-AUC**, $\Delta\text{AUC} = -0.2292$).
10. **Reproducibility (`configs/experiment.yaml`, `src/reproducibility.py`, `tests/test_suite.py`):** Fixed `seed = 42`, 12-char SHA-256 config fingerprinting, Kaggle/Colab notebooks, and **8/8 passing unit tests**.
11. **Clinical-Safety Framing (`src/safety.py`):** Non-diagnostic prototype banner, validation-selected recall-prioritized thresholds ($\ge 80\%$ specificity floor), and explicit clinical limitations.
12. **Constrained Application Layer (`src/email_notifier.py`, `app.py`):** Removed unconstrained chatbot/medical suggestions; opt-in research summary emails require explicit safety acknowledgment and pass an automated unsafe-advice regex filter.
13. **Side-by-Side Presentation (`RESULTS_COMPARISON.md`, `/api/comparison`):** Original unaltered 2025 thesis metrics displayed directly next to upgraded v2 and external RSNA results.

## Repository Structure

```text
pneumonia-cad-v2/
├── api/index.py                                 # Vercel serverless WSGI entrypoint
├── app.py                                       # Hardened Flask API & web dashboard
├── configs/experiment.yaml                      # Reproducible training & safety config
├── notebooks/
│   ├── train_and_evaluate_colab_kaggle.ipynb    # Full 4-model Kaggle/Colab GPU benchmark
│   └── external_validation_rsna_kaggle.ipynb    # RSNA adult cohort external validation
├── results/
│   ├── upgraded_metrics.json                    # Verified Kaggle GPU test metrics (N=1,766)
│   ├── external_validation_rsna.json            # Verified RSNA adult metrics (N=2,000)
│   └── original_vs_v2_benchmark.png             # Publication comparison figure
├── src/                                         # Modular data, model, metrics, Grad-CAM++, safety code
├── static/ & templates/                         # Clinical research web dashboard UI
├── tests/test_suite.py                          # 8 automated unit tests
├── requirements.txt                             # Lightweight web dependencies (Vercel-ready)
├── requirements-ml.txt                          # Full local ML + TensorFlow dependencies
└── vercel.json                                  # One-click Vercel deployment config
```

## Local Setup (Full Live Inference with `.keras` Weights)

```bash
git clone https://github.com/<your-username>/pneumonia-cad-v2.git
cd pneumonia-cad-v2
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements-ml.txt

# Place trained weights (e.g. densenet121_best.keras) in saved_models/
mkdir -p saved_models
python app.py
```

Run automated tests:

```bash
python -m unittest tests/test_suite.py -v
```

## Live Deployment on Vercel

Import this GitHub repository in [Vercel](https://vercel.com/new) and click **Deploy** (zero build configuration required — `vercel.json` and `api/index.py` are pre-configured).

> **Note on Serverless Size Limits:** Vercel serverless functions have a 250 MB bundle limit, so `requirements.txt` installs the lightweight web runtime (`Flask`, `NumPy`, `Pillow`, `PyYAML`). The live Vercel deployment serves the full interactive **Research Dashboard**, **Original vs. Upgraded vs. RSNA Comparison**, **Grad-CAM++ Demo Preview**, and **Safety-Constrained Email Dry-Run**. For live `.keras` TensorFlow inference on uploaded radiographs, run locally with `requirements-ml.txt` (or deploy via Docker on Hugging Face Spaces / Render).
