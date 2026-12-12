# Original Thesis (2025, Unaltered) vs. Upgraded System (v2)

This document preserves the exact results from the original B.Tech thesis (*MLR Institute of Technology, 2024–2025*) without altering it, alongside the verified upgraded v2 GPU benchmark results (Problem Statement #13).

## 1. Original Thesis Baseline (Reconstructed from Figures 7.2, 7.4, 7.6; N = 150)

| Model (Original Thesis) | Reported Acc (Table 7.13) | Actual Matrix Acc (95% Wilson CI) | Macro F1 | Normal F1 | Bacterial F1 | Viral F1 | Binary Pneumonia Sensitivity | Bacterial <-> Viral Error Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNet (Fig. 7.2) | 0.93 | 93.33% [88.2%, 96.3%] | 0.9330 | 0.9901 | 0.9109 | 0.8980 | 99.0% [94.6%, 99.8%] | 9 / 10 (90.0%) |
| Hybrid MobileNet+LSTM (Fig. 7.4) | 0.92 | 92.00% [86.5%, 95.4%] | 0.9193 | 0.9804 | 0.8932 | 0.8842 | 98.0% [93.0%, 99.5%] | 10 / 12 (83.3%) |
| EfficientNet-V2 (Fig. 7.6) | 0.80* | **51.33%** [43.4%, 59.2%] | 0.5069 | 0.6667 | 0.5246 | 0.3294 | 88.0% [80.2%, 93.0%] | 42 / 73 (57.5%) |

*Note: Table 7.13 and `app.py` reported 0.80 for EfficientNet-V2, whereas Figure 7.6's confusion matrix diagonal sums to 77/150 (51.33%), matching Figure 7.5's validation accuracy curve (~0.50–0.53).*

## 2. Upgraded System (v2) — Patient-Grouped Split (N = 1,766, Zero Patient Leakage)

| Model (Upgraded v2) | Patient-Grouped Test Acc (95% CI) | Macro F1 (Bootstrap 95% CI) | Macro OvR ROC-AUC | ECE (Calibration) | Binary Pneumonia Sensitivity | McNemar p vs. ResNet50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet50 (Added Baseline) | 75.71% [73.7%, 77.6%] | 0.7443 [0.724, 0.764] | 0.8982 | 0.0532 | 89.6% (argmax) / 99.33% @ thr=0.10 | — (Baseline) |
| MobileNetV2 (v2) | 73.90% [71.8%, 75.9%] | 0.7275 [0.706, 0.748] | 0.8884 | 0.0411 | 91.1% (argmax) / 99.33% @ thr=0.11 | p=0.07733 (n.s.) |
| EfficientNetV2-S (Fixed) | 77.01% [75.0%, 78.9%] | 0.7627 [0.743, 0.781] | 0.9050 | 0.0506 | 93.4% (argmax) / 99.85% @ thr=0.27 | p=0.21948 (n.s.) |
| **DenseNet121 (v2 Best)** | 78.82% [76.9%, 80.7%] | 0.7660 [0.745, 0.786] | 0.9079 | 0.0306 | 91.8% (argmax) / 99.78% @ thr=0.10 | p=0.00048 (Sig.) |

## 3. Key Research Findings for Your Report & Defense

1. **Statistical Proof Over ResNet50 (Problem #6):** **DenseNet121** achieves **78.82% accuracy** (Macro F1 **0.7660**, Macro OvR AUC **0.9079**, best ECE **0.0306**) and significantly outperforms ResNet50 on the exact same 1,766-image patient-grouped test set (**McNemar $p = 0.00048$**).
2. **EfficientNetV2 Root-Cause Resolution (Problem #5):** Fixing `[0, 255]` internal rescaling and top-30% two-stage fine-tuning lifted EfficientNetV2 from **51.33%** (original thesis) to **77.01%** (Macro F1 **0.7627**, Macro OvR AUC **0.9050**, best Viral F1 **0.6228**).
3. **Quantifying Leakage Inflation (Problems #2 & #3):** Expanding the test set from $N=150$ to $N=1,766$ with strict zero-patient overlap tightened 95% confidence intervals to $\pm 1.9\%$ and showed MobileNetV2 drops from 93.33% to 73.90% (trailing ResNet50, $p=0.077$), confirming earlier leakage inflation.
4. **Bacterial vs. Viral Error Dominance (Problem #7):** **66.0%–70.4%** of all misclassifications across all 4 models are Bacterial $\leftrightarrow$ Viral confusions, with identical high-confidence error radiographs (e.g., `person1453_bacteria_3771.jpeg`, `person1145_virus_1902.jpeg`) recurring across architectures.
5. **Recall-Focused Clinical Screening (Problem #11):** Selecting a recall-prioritized screening threshold on the validation split achieves **99.78% Pneumonia Sensitivity** at **87.02% Specificity** for DenseNet121 (threshold `0.10`) and **99.85% Sensitivity** at **80.21% Specificity** for EfficientNetV2-S (threshold `0.27`).


## External Validation & Domain-Shift Analysis (RSNA Adult Cohort)

To address **Problem Statement #9 (Out-of-Distribution Generalization)**, the best internal model (**DenseNet121**, trained purely on pediatric Guangzhou chest X-rays) was evaluated with zero fine-tuning on **2,000 unique adult patients** (451 Pneumonia, 1,549 Normal/No-Opacity; `seed=42`) from the **RSNA Pneumonia Detection Challenge** (`results/external_validation_rsna.json`).

| Operating Point | Cohort N | Binary ROC-AUC | Accuracy (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Internal Pediatric Test (Guangzhou) | 1,766 | 0.9910 | 78.82% (3-class) | 91.81% [90.19%, 93.19%] | 97.88% [96.14%, 98.84%] |
| External Adult RSNA (`threshold = 0.50`) | 2,000 | **0.7618** | 46.90% [44.72%, 49.09%] | **93.57%** [90.92%, 95.49%] | 33.31% [31.01%, 35.70%] |
| External Adult RSNA (`val threshold = 0.10`) | 2,000 | **0.7618** | 29.15% [27.20%, 31.18%] | **99.33%** [98.06%, 99.77%] | 8.72% [7.41%, 10.22%] |

### Domain-Shift Interpretation
- **Quantified AUC drop (`Delta AUC = -0.2292`):** Demonstrates that high internal pediatric discrimination (`0.9910`) does not transfer unchanged to an external adult hospital population (`0.7618`).
- **Why specificity drops (`-0.6457` at `0.50`) while sensitivity remains high (`93.57%`–`99.33%`):** RSNA's `Target = 0` class includes non-pneumonia adult lung abnormalities (*"No Lung Opacity / Not Normal"*, e.g., effusion, cardiomegaly, atelectasis), whereas Guangzhou's `Normal` class contains strictly healthy pediatric lungs.
- **Clinical safety implication:** Any real-world clinical deployment requires **site-specific threshold recalibration** and external-cohort validation prior to use.
