# Zero-Shot Lymphoma Segmentation Across Multi-Modal Medical Imaging

### Evaluating Foundation Models (SAM & MedSAM) on PET, CT, and Fused Representations

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research-orange.svg)]()

This repository contains the official code for the study **"Zero-Shot Lymphoma Segmentation Across Multi-Modal Medical Imaging: Evaluating Foundation Models on PET, CT, and Fused Representations."** The project benchmarks promptable foundation models (SAM and MedSAM) against established supervised architectures (U-Net and Swin-UNETR) for automated lymphoma lesion segmentation on FDG-PET/CT imaging.

---

## 📖 Overview

Lymphoma lesion segmentation on PET/CT is still largely manual, time-consuming, and operator-dependent, with reported inter-observer variability in metabolic tumor volume (MTV) of 15–40%. This work provides the **first comprehensive evaluation** of promptable foundation models for lymphoma segmentation across four imaging representations under both **zero-shot** and **fine-tuning** paradigms, with rigorous statistical validation.

We evaluate **six models** across **four modalities**:

| Models | Modalities (inputs) |
|--------|---------------------|
| SAM (zero-shot) | CT-only |
| SAM (fine-tuned) | PET-only |
| MedSAM (zero-shot) | SUV-only |
| MedSAM (fine-tuned) | CT + SUV fusion |
| U-Net (supervised baseline) | |
| Swin-UNETR (supervised baseline) | |

---

## 🔑 Key Findings

- **Fine-tuned MedSAM on CT+SUV fusion** achieved the best overall performance — **Dice 0.891 ± 0.036**, **HD95 4.7 ± 1.8 mm** — reaching clinical-grade accuracy (Dice ≥ 0.85) in **92% of patients**.
- **Modality hierarchy:** CT+SUV fusion (0.848 ± 0.076) > SUV-only (0.815 ± 0.071) > PET-only (0.802 ± 0.079) > CT-only (0.707 ± 0.121). Fusion gains were statistically significant over all single modalities (*p* < 0.001).
- **Best zero-shot model:** MedSAM on SUV-only (Dice 0.738 ± 0.065) — a 14.3% improvement over CT-only, but still insufficient for clinical deployment.
- **Foundation models converged 45–51% faster** than supervised architectures, with MedSAM-FT performing equivalently to Swin-UNETR (0.891 vs. 0.887, *p* = 0.615).
- **Fine-tuning gains:** mean Dice improvements of 19.3% (MedSAM) and 26.9% (SAM), all *p* < 0.001.

---

## 🗂️ Repository Structure

The pipeline is organized as a numbered, end-to-end workflow. Run the scripts/notebooks in order.

```
.
├── 01_setup_and_data_split.ipynb   # Environment setup; 5-fold CV split + 12-patient held-out test set
├── 02_data_pipeline.ipynb          # Preprocessing & loading: CT, PET, SUV, CT+SUV fusion representations
├── 03_training_loop.ipynb          # Training/fine-tuning loop (SAM, MedSAM, U-Net, Swin-UNETR)
├── 04_foundation_model.py          # SAM / MedSAM model definitions, prompting, and zero-shot inference
├── 05_final_evaluation.py          # Metrics (Dice, IoU, HD95, sensitivity, specificity) + statistical tests
├── 06_visualization.py             # Figures, qualitative overlays, and result plots
├── cache_patient.py                # Patient-level caching utility for faster data loading
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── README.md
```

---

## 🧪 Dataset

We use the publicly available **FDG-PET-CT-Lesions (autoPET)** dataset.

- **68 patients** with confirmed lymphoma were analyzed.
- **5-fold cross-validation** for model development and an **independent 12-patient held-out test set** for final evaluation.

> ⚠️ The dataset is **not** included in this repository due to size and licensing. Please download it from the official source (The Cancer Imaging Archive / autoPET) and update the data paths in `01_setup_and_data_split.ipynb`.

---

## ⚙️ Methods

**Imaging representations.** CT-only, PET-only, SUV-only, and CT+SUV fusion, each evaluated independently.

**Prompting.** Promptable foundation models are evaluated using simple whole-image bounding-box prompts for zero-shot inference.

**Evaluation metrics.** Dice similarity coefficient (DSC), intersection over union (IoU), 95th-percentile Hausdorff distance (HD95), sensitivity, and specificity.

**Statistical analysis.** Friedman tests followed by post-hoc Wilcoxon signed-rank tests with Bonferroni correction.

---

## 📊 Results Summary (modality-wise mean Dice)

| Modality        | Mean Dice (± SD)   |
|-----------------|--------------------|
| CT + SUV fusion | **0.848 ± 0.076**  |
| SUV-only        | 0.815 ± 0.071      |
| PET-only        | 0.802 ± 0.079      |
| CT-only         | 0.707 ± 0.121      |

**Best model overall:** Fine-tuned MedSAM on CT+SUV → Dice **0.891 ± 0.036**, HD95 **4.7 ± 1.8 mm**.

---

## 🚀 Installation

```bash
# 1. Clone the repository
git clone https://github.com/MASOUD-AJUMS/Zero-Shot-Lymphoma-Segmentation-.git
cd Zero-Shot-Lymphoma-Segmentation-

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** SAM and MedSAM require pretrained checkpoints. Download the official SAM/MedSAM weights and place them in a `checkpoints/` folder, then update the paths in `04_foundation_model.py`.

---

## ▶️ Usage

Run the pipeline in numerical order:

```bash
# Notebooks (open in Jupyter)
jupyter notebook 01_setup_and_data_split.ipynb
jupyter notebook 02_data_pipeline.ipynb
jupyter notebook 03_training_loop.ipynb

# Python scripts
python 04_foundation_model.py
python 05_final_evaluation.py
python 06_visualization.py
```

---

## 📚 Citation

If you use this code in your research, please cite (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{lymphoma_foundation_seg,
  title   = {Zero-Shot Lymphoma Segmentation Across Multi-Modal Medical Imaging:
             Evaluating Foundation Models on PET, CT, and Fused Representations},
  author  = {[Author names]},
  journal = {[Journal name]},
  year    = {2026}
}
```

---

## 📄 License

This project is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 📬 Contact

For questions or collaboration, please open an [issue](https://github.com/MASOUD-AJUMS/Zero-Shot-Lymphoma-Segmentation-/issues) or contact the repository owner via GitHub: [@MASOUD-AJUMS](https://github.com/MASOUD-AJUMS).
