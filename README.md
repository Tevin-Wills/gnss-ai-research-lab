# PROJECT RESEARCH LAB
## AI-Assisted Reliability Assessment of GNSS in Degraded Environments

> **An interactive research dashboard demonstrating a complete end-to-end AI pipeline applied to GNSS reliability prediction in urban environments.**

---

## Overview

This dashboard is the interactive deliverable for the **MASTA Final Project** in *Artificial Intelligence and Advanced Large Models* (Spring 2026) at **Beihang University (BUAA) / RCSSTEAP**. It presents three interconnected research experiments as live, working labs — not static slides.

The central research problem: smartphone GNSS positioning in dense urban environments degrades severely due to multipath, NLOS signals, and hardware constraints. This project applies an AI pipeline — RAG literature synthesis, dataset analysis, and physics-informed neural network training — to predict unreliable epochs and reduce median positioning error by **17.5%** on real California driving data.

---

## Research Team

| Name | Admission No. | Role |
|------|--------------|-------|
| Granny Tlou Molokomme | LS2525256 | Co-researcher |
| Letsoalo Maile | LS2525231 | Co-researcher |
| Lemalasia Tevin Muchera | LS2525229 | Co-researcher |

**Group 14 · Spring 2026**

---

## Dashboard Navigation

The dashboard has **5 pages**, accessible from the left sidebar:

### 🏠 Home
The animated cover page. Contains:
- Lab identity, university logos, course and team information
- **6 headline KPIs** (685,524 raw signals, 13 papers, 24,636 ML epochs, 4 confirmed claims, ROC-AUC 0.742, −17.5% error reduction)
- **End-to-end pipeline flow** — an interactive flowchart of all 12 pipeline steps across 3 parts with the Physics Bridge connector
- **4 Research Questions** that frame the entire project

### 📚 Lab 1 — RAG Literature Synthesis
Demonstrates Session 8 (Retrieval-Augmented Generation) in action:
- **Pipeline tab**: 8-step RAG execution walkthrough (how NotebookLM was prompted and queried)
- **Papers (13) tab**: Full paper repository with tier/method/role filters and per-paper claim expanders
- **Stage Outputs tab**: Live viewer of the actual NotebookLM synthesis files (stage1–stage6) produced during research
- **Confirmed Claims tab**: 4 cross-paper verified claims with support bar charts

### 📊 Lab 2 — Dataset Analysis
Live exploration of the SDC2023 GNSS dataset:
- **Data Explorer**: Raw CSV samples + variable guide for all key fields
- **Positioning Errors**: Interactive histogram (adjustable cap + bin width) of 20,886 epoch errors — median, p95, max annotated
- **C/N0 vs Elevation**: Scatter plot of signal quality vs elevation angle, with live NLOS zone threshold and constellation filters
- **Pseudorange + Physics Bridge**: Elevation-band box plots + live `physics_risk` calculator (input satellite counts, get risk score)
- **Error vs Features**: Dual scatter panel (error vs C/N0, error vs satellite count) with live correlation metrics

### 🧠 Lab 3 — ML Experiment
Full ML experiment demonstration:
- **Feature Engineering**: 11-feature table + interactive distribution explorer (histogram by label) + feature correlation heatmap
- **Model Architecture**: MLP and PINN architecture cards + actual Python code + LaTeX loss formula
- **Training & Results**: Classification metrics bar chart, confusion matrices (MLP + PINN), training curve images
- **Positioning Analysis**: Published results KPIs + interactive physics_risk threshold explorer with before/after error histograms

### 🔗 Connections
The integration layer:
- **End-to-end pipeline flow**: Rich visual diagram (12 nodes across 3 parts, animated flow arrows, Physics Bridge highlight, Key Outcomes grid)
- **Course Concept Mapping**: Session-by-session mapping of AI concepts to where they appear in the project
- **Research Question Answers**: Evidence-backed answers to all 4 RQs from data across all three labs
- **Central Finding**: The project's core conclusion

---

## Three-Part Research Pipeline

```
PART 1 — RAG Literature Synthesis  (Session 8)
  13 Papers → Stage Queries → 4 Confirmed Claims → Research Framework

PART 2 — Dataset Analysis  (SDC2023)
  685,524 Raw Signals → 20,886 Error Epochs → 11 ML Features → Physics Quantification
                              ↓
             ⚡ PHYSICS BRIDGE
             Elevation-band uncertainty ratios → PINN loss weights
             (<15°=4.0 · 15–45°=2.0 · >45°=1.0)
                              ↓
PART 3 — ML Experiment  (Session 3)
  24,636 Epochs → MLP (AUC 0.732) → PINN (AUC 0.742) → −17.5% Error Reduction
```

---

## Key Results (Verified)

| Metric | MLP | PINN |
|--------|-----|------|
| Accuracy | 67.09% | 67.06% |
| F1 Score | 0.6674 | 0.6614 |
| Precision | 0.6744 | 0.6802 |
| Recall | 0.6606 | 0.6437 |
| **ROC-AUC** | **0.7316** | **0.7421** |

| Positioning Metric | Baseline | MLP Retained | PINN Retained |
|--------------------|----------|-------------|---------------|
| Median error | 3.18 m | 2.63 m (−17.5%) | 2.64 m (−17.0%) |
| p95 error | 8.11 m | 5.73 m (−29%) | 5.72 m (−29%) |

**Dataset:** 24,636 labelled epochs from 15 SDC2023 sessions · 75/25 stratified split · 6,159 test epochs

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Dashboard framework | Streamlit |
| Interactive charts | Plotly |
| Data manipulation | Pandas, NumPy |
| ML (baseline) | scikit-learn MLPClassifier |
| ML (PINN) | PyTorch |
| Literature synthesis | Google NotebookLM (RAG) |
| Dataset | Smartphone Decimeter Challenge 2023 (SDC2023) |
| UI styling | Custom CSS (Space Grotesk, Orbitron, animations) |

---

## Running Locally

### Prerequisites
- Python 3.9+
- Anaconda or pip

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/gnss-ai-research-lab.git
cd gnss-ai-research-lab

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run presentation/dashboard.py
```

The dashboard will open at `http://localhost:8501`.

### Data files
All required data files are included in `outputs/dataset_analysis/`. No additional downloads needed.

---

## Project File Structure

```
.
├── presentation/
│   └── dashboard.py              # Main Streamlit dashboard (this app)
├── outputs/
│   ├── dataset_analysis/
│   │   ├── data_errors.csv       # 20,886 epoch positioning errors (12 sessions)
│   │   ├── data_cn0_elev.csv     # C/N0 vs elevation (10,000 sampled points)
│   │   ├── data_pu_bands.csv     # Pseudorange uncertainty by elevation band
│   │   ├── data_cn0_const.csv    # C/N0 by constellation (685,524 observations)
│   │   ├── data_error_vs_cn0.csv # Per-epoch error vs C/N0 and satellite count
│   │   ├── ml_epoch_data.csv     # 24,636 labelled ML epochs (15 sessions)
│   │   └── ml_experiment.py      # Authoritative ML training code
│   ├── literature_synthesis/
│   │   ├── stage1_anchor_synthesis.txt
│   │   ├── stage2_paper_role_map.txt
│   │   ├── stage5_second_tier_synthesis.txt
│   │   ├── stage6_writing_control_sheet.txt
│   │   └── stage7_slide_outline.txt
│   ├── figures/
│   │   ├── fig_01_positioning_error_distribution.png
│   │   ├── fig_02_cn0_vs_elevation.png
│   │   ├── fig_03_pseudorange_uncertainty_by_elevation.png
│   │   ├── fig_04_cn0_distribution_by_constellation.png
│   │   ├── fig_05_error_vs_cn0_and_svcount.png
│   │   ├── fig_06_mlp_confusion_matrix.png
│   │   ├── fig_07_pinn_training_and_confusion.png
│   │   └── fig_08_before_after_positioning_error.png
│   └── evaluation/
│       └── ml_results.txt        # Authoritative ML results (verified)
├── .streamlit/
│   └── config.toml               # Theme configuration
├── requirements.txt
└── README.md
```

---

## Dataset: SDC2023

The **Smartphone Decimeter Challenge 2023** is a Google-sponsored open dataset of Android smartphone GNSS measurements with centimetre-level ground truth from a professional survey receiver mounted on the same vehicle.

- **Scope used:** 12 characterisation sessions (685,524 raw signal observations) for dataset analysis; 15 sessions (24,636 labelled epochs) for ML training
- **Devices:** 20 smartphones including Google Pixel, Samsung Galaxy, Xiaomi Mi 8
- **Location:** California, USA — urban and highway driving
- **Constellations:** GPS 44%, Galileo 36%, GLONASS 21%
- **Ground truth:** WGS-84 LLH coordinates from survey-grade GNSS receiver

---

## 4 Confirmed RAG Claims

These claims were verified by the NotebookLM RAG pipeline as cross-paper consensus across ≥ 2 independent anchor papers:

1. **C/N0-only is fundamentally inadequate in urban canyons** — modern buildings reflect signals with high C/N0; multi-feature fusion required *(Sun 2020, Sun 2021, Lyu & Gao 2020, CNN-VMD)*

2. **Excluding NLOS signals can degrade geometry and reduce accuracy** — PDOP spikes destabilise the position matrix; down-weighting is superior *(Sun 2020, Sun 2021, Li 2024)*

3. **ML consistently outperforms traditional statistical filters for non-Gaussian GNSS errors** — GBDT/CNN/SVM outperform Kalman filter and RAIM *(Systematic Review, Huang 2025, Sun 2021, Gupta & Gao 2024)*

4. **Smartphone GNSS has distinct, more severe hardware degradation** — linear polarisation, duty-cycling, ~10 dB-Hz lower C/N0 than geodetic receivers *(Huang 2025, CNN-VMD Anchor 7)*

---

## Deploying on Streamlit Community Cloud

1. Fork or clone this repository to your GitHub account
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repository
5. Set **Main file path** to: `presentation/dashboard.py`
6. Click **Deploy**

The `.streamlit/config.toml` theme is already configured for the dark GNSS aesthetic.

---

## Course Context

| Course session | AI concept | Applied as |
|---------------|-----------|------------|
| Session 3 | Neural Networks (MLP) | MLP binary classifier — 3-layer feedforward (64→32→16) |
| Session 3 | Physics-Informed Neural Networks | PINN with elevation-risk loss constraint |
| Session 8 | Retrieval-Augmented Generation | NotebookLM systematic synthesis of 13 GNSS papers |
| Session 9 | AI Pipelines | 7-stage reproducible research pipeline (literature → data → model → paper) |

---

## Acknowledgements

- **Dataset:** Google / Kaggle Smartphone Decimeter Challenge 2023
- **RAG Platform:** Google NotebookLM (Notebook ID: `8b4a2508-193f-4ac4-874c-bf6b7182972b`)
- **Institution:** Beihang University (BUAA) · RCSSTEAP · MASTA Programme
- **Course:** Artificial Intelligence and Advanced Large Models · Spring 2026

---

*PROJECT RESEARCH LAB · Group 14 · Spring 2026*
