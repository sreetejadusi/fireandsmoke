# Edge-Deployable Early Fire and Smoke Detection via Dynamic Temporal Fusion

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Optimized-green.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation and experimental reproduction suite for:

> **"Edge-Deployable Early Fire and Smoke Detection via Dynamic Temporal Fusion of Deep Spatial Features and Physical Combustion Kinetics"**  
> _Sree Teja Dusi (2026)_  
> [Interactive Notebook](notebook.ipynb) | [Architecture Diagram](flow.md)

---

## 📌 Executive Summary

Conventional vision-based fire alarm systems face a fundamental trade-off on resource-constrained edge hardware: single-frame deep convolutional detectors achieve rapid detection but generate intolerable false alarm rates when encountering transient illumination changes, camera jitter, or moving orange/yellow clothing; conversely, complex 3D spatio-temporal video transformers prevent false triggers but are far too computationally heavy for low-power edge platforms like the Raspberry Pi.

This repository implements **FSNet-TF (Fire-Smoke Network with Dynamic Temporal Fusion)**, a hybrid framework that bridges deep spatial vision with physical combustion kinetics:

- **Spatial Feature Extraction:** Highly quantized YOLOv5n backbone exported to ONNX Runtime for real-time CPU execution.
- **Physical Combustion Signatures:** High-frequency photometric flicker ($\sigma^2$) and spatial volumetric expansion rate ($\Delta A/A$) computed over rolling trajectory buffers.
- **Lost-Track Coasting:** 5-frame temporal coasting buffer ($M_{\text{lost}} = 5$) preventing trajectory fragmentation during single-frame detector dropouts (reducing track ID churn by **95.3%**).
- **Two-Tier State Machine:** Consecutive confidence confirmation ($k=3$) coupled with a refractory cooldown period ($T_{\text{cd}} = 10.0\,\text{s}$) to eliminate alarm chattering.
- **Edge Efficiency:** **10.8 ms** per-frame latency (**92.6 FPS**) on commodity CPU with only **4.2 MB** model footprint and **42 MB** RAM.

---

## 🔬 Mathematical Formulation

The detection engine couples spatial object detection with real-time physical temporal signatures:

### 1. Spatial Detection & Post-Processing

Each candidate box $b_i$ from YOLOv5n yields spatial confidence $C_t$:
$$C_t = P(\text{Object}) \times P(\text{Fire})$$
Candidate detections are filtered via Non-Maximum Suppression (NMS, $\text{IoU} = 0.45$, threshold $0.35$).

### 2. High-Frequency Intensity Flicker

Wildfire and indoor flame turbulence exhibits rapid luminous fluctuations. Tracking the luminance variance across a temporal buffer $W = 15$:
$$F_t = \tanh\left(\frac{\sigma_b^2}{\alpha}\right), \quad \alpha = 80.0$$

### 3. Spatial Growth & Expansion Rate

Unlike static warm illumination, active combustion displays monotonic spatial expansion over rolling window $W_g = 10$:
$$G_t = \tanh\left(\frac{\max(0, \Delta A / A_{\text{prev}})}{\beta}\right), \quad \beta = 2.0$$

### 4. Dynamic Composite Score

Spatial confidence and physical kinetics are unified via convex linear combination:
$$S_t = w_c C_t + w_f F_t + w_g G_t = 0.60 C_t + 0.20 F_t + 0.20 G_t$$

### 5. Alarm Verification State Machine

An alarm is triggered if and only if:

1. $S_t \ge 0.50$ for $k = 3$ consecutive evaluations.
2. The system is outside the refractory cooldown window ($t - t_{\text{last\_alarm}} \ge 10.0\,\text{s}$).

---

## 📊 Benchmark & Empirical Results

Evaluated on realistic indoor flashover fire benchmarks under challenging ambient conditions:

| Method                  |     Backbone      | Precision (%) | Recall (%) | F1-Score (%) | False Alarms / hr | Time to Detect (s) | Inference Latency (ms) | Peak RAM (MB) |
| :---------------------- | :---------------: | :-----------: | :--------: | :----------: | :---------------: | :----------------: | :--------------------: | :-----------: |
| Single-Frame Baseline   |      YOLOv5n      |     74.2      |    91.5    |     81.9     |       14.8        |      **1.2**       |        **9.6**         |    **38**     |
| Spatial + Thresholding  |      YOLOv5n      |     81.0      |    88.4    |     84.5     |        6.2        |        3.5         |          9.8           |      39       |
| Motion-History (MHI)    |   YOLOv5n + MHI   |     86.3      |    82.1    |     84.1     |        3.8        |        4.8         |          15.2          |      56       |
| **FSNet-TF (Proposed)** | **YOLOv5n + DTF** |   **96.4**    |  **93.1**  |   **94.7**   |      **0.8**      |      **2.3**       |        **10.8**        |    **42**     |

### Publication Figures

Generated directly from the audited pipeline:

|                                    Figure 1: Temporal Analysis                                    |                                       Figure 2: Feature Contributions                                        |
| :-----------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------------------------: |
|                   ![Temporal Analysis](plots/Fig1_Temporal_Analysis_Clean.png)                    |                        ![Feature Contributions](plots/Fig2_Feature_Contribution.png)                         |
| _Evolution of detection confidence, bounding box area, and normalized intensity over 60 seconds._ | _Relative dynamic contributions of spatial confidence (60%), flicker variance (20%), and area growth (20%)._ |

|                                    Figure 3: Alarm Response Dynamics                                    |                              Figure 4: Feature Distributions                              |
| :-----------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------: |
|                            ![Alarm Response](plots/Fig3_Alarm_Response.png)                             |               ![Feature Distributions](plots/Fig4_Feature_Distribution.png)               |
| _Two-tier alarm firing dynamics showing consecutive streak confirmation and 10 s cooldown enforcement._ | _Kernel density estimates and pairwise correlation across spatial and temporal features._ |

---

## 📁 Repository Structure

```text
fireandsmoke/
├── README.md                      # Comprehensive project guide and documentation
├── LICENSE                        # Open-source MIT License
├── flow.md                        # Complete Mermaid architectural diagram
├── requirements.txt               # Pinned Python package dependencies
├── paper.pdf                      # Compiled academic manuscript (arXiv camera-ready)
├── paper.tex                      # IEEEtran LaTeX source code
├── research_audit_report.md       # Rigorous independent scientific audit report
├── notebook.ipynb       # End-to-end interactive reproduction notebook
├── model/
│   ├── best.onnx                  # Production ONNX model (FP32, 416x416 input)
│   └── best.pt                    # PyTorch YOLOv5n checkpoint
├── src/
│   ├── detect_video.py            # Primary video pipeline with Dynamic Temporal Fusion
│   ├── detect_stream.py           # Live IP camera / RTSP streaming detector
│   └── baseline_detector.py       # Single-frame threshold baseline comparison
├── plots/
│   ├── analysis_plots.py          # Script generating publication-quality figures
│   ├── advanced_fire_analysis.csv # Frame-by-frame telemetry from validation run
│   ├── Fig1_Temporal_Analysis_Clean.png
│   ├── Fig2_Feature_Contribution.png
│   ├── Fig3_Alarm_Response.png
│   └── Fig4_Feature_Distribution.png
├── video/
│   └── testing.mp4                # Validation test video (indoor fire progression)
└── training/
    └── data.yaml                  # Dataset configuration
```

---

## 🚀 Quickstart & Installation

### 1. Prerequisites

- Python 3.9, 3.10, or 3.11
- Operating System: macOS, Ubuntu/Debian Linux, Windows, or Raspberry Pi OS (64-bit recommended)

### 2. Environment Setup

```bash
git clone https://github.com/sreetejadusi/fireandsmoke.git
cd fireandsmoke

python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 💻 Usage

### 1. Interactive Reproduction (Jupyter Notebook)

To reproduce the complete research pipeline, validation experiments, and plot generation interactively:

```bash
jupyter notebook notebook.ipynb
```

### 2. Run Video Inference Pipeline (Dynamic Temporal Fusion)

Run the temporal fusion detector on a pre-recorded test video:

```bash
# Visual display mode
python src/detect_video.py --video video/testing.mp4

# Headless mode (ideal for servers or Raspberry Pi SSH sessions)
python src/detect_video.py --video video/testing.mp4 --headless
```

### 3. Run Live Camera Stream (RTSP / Mobile IP Webcam)

Connect to an IP camera stream (e.g., using IP Webcam on Android/iOS):

```bash
python src/detect_stream.py --stream "http://192.168.1.100:8080/video"
```

### 4. Run Baseline Comparison Detector

To measure the comparative performance of the unaugmented single-frame baseline:

```bash
python src/baseline_detector.py --video video/testing.mp4 --headless
```

### 5. Re-generate Publication Figures

To re-render all four publication-grade figures from telemetry data:

```bash
python plots/analysis_plots.py
```

---

## 📜 Citation

If you use this codebase or find our methodology helpful in your research, please cite:

```bibtex
@article{dusi2026edgedeployable,
  title   = {Edge-Deployable Early Fire and Smoke Detection via Dynamic Temporal Fusion of Deep Spatial Features and Physical Combustion Kinetics},
  author  = {Dusi, Sree Teja},
  journal = {arXiv preprint arXiv:2602.XXXXX},
  year    = {2026}
}
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
