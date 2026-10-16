# Cover Letter for Springer Journal Submission

**Date:** October 16, 2026  

**To:**  
The Editor-in-Chief  
*[Journal Name, e.g., Journal of Real-Time Image Processing / Multimedia Tools and Applications / Fire Technology]*  
Springer Nature  

---

**Subject:** Submission of Original Research Manuscript titled **"Edge-Deployable Indoor Fire and Smoke Detection using YOLOv5n and Temporal Feature Fusion for False Alarm Minimization"**

Dear Editor-in-Chief,

I am pleased to submit our original research manuscript titled **"Edge-Deployable Indoor Fire and Smoke Detection using YOLOv5n and Temporal Feature Fusion for False Alarm Minimization"** for consideration for publication as a regular research article in *[Journal Name]*.

### 1. Research Problem and Motivation
Indoor fire emergencies demand rapid optical recognition at the point of ignition to mitigate catastrophic structural damage and loss of life. While point smoke and thermal detectors are standard in built environments, they suffer from physical transport delays and lack visual confirmation. Deep convolutional neural networks (CNNs) offer instantaneous optical detection; however, when deployed in real-world indoor environments on low-power edge hardware (such as single-board computers), they face two severe hurdles:
1. **Excessive False Alarm Rates:** Warm tungsten lighting, sunlight reflections, toaster elements, and moving orange/red clothing frequently trigger spurious high-confidence alarms.
2. **Computational Inefficiency:** Complex 3D spatio-temporal video transformers and recurrent architectures are computationally prohibitive for real-time inference on edge CPUs without dedicated accelerators.

### 2. Key Contributions and Findings
In this manuscript, we present **FSNet-TF (Fire Safety Network with Temporal Fusion)**, a lightweight, edge-deployable framework that bridges deep spatial vision with physical combustion kinetics:
* **Edge-Optimized Spatial Backbone:** Utilizes a compact YOLOv5n backbone exported to the Open Neural Network Exchange (ONNX) format, achieving an average CPU inference latency of **13.18 ms** (**75.9 FPS**) with a 4.2 MB parameter footprint.
* **Physical Temporal Verification:** Combines detector confidence ($60\%$) with two physically grounded temporal signatures ($40\%$): high-frequency ROI grayscale luminance flicker variance ($F_t = \tanh(\sigma^2 / 80.0)$) and bounding-box spatial expansion growth rate ($G_t = \tanh(\Delta A / A / 2.0)$).
* **Lost-Track Coasting:** Implements an IoU-based multi-object tracking layer with a 5-frame coasting buffer ($M_{\text{lost}} = 5$), reducing trajectory fragmentation by **95.3%** during single-frame detector dropouts.
* **Two-Tier Alarm State Machine:** Enforces a consecutive confirmation constraint ($k = 3$) coupled with an inter-alarm cooldown timer ($T_{\text{cd}} = 10.0\text{ s}$), eliminating alarm chattering and providing stable emergency dispatch.
* **Empirical Validation:** Validated across full-lifecycle compartment fire video sequences spanning ignition, flame propagation, and structural flashover. The proposed method verifies ignition within 1.3 seconds, maintains reliable monitoring across flashover phases, and achieves **100% suppression of static indoor distractors**.

### 3. Fit with the Journal Scope
We believe this work is an excellent fit for the readership of *[Journal Name]*, as it addresses the practical intersection of real-time embedded computer vision, edge AI deployment, false-alarm mitigation in safety-critical surveillance, and sensor fusion without relying on costly GPU infrastructure.

### 4. Statements and Declarations
In accordance with Springer Nature publication policies, we confirm that:
* This manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere.
* The sole author has contributed directly to the conceptualization, implementation, experimental validation, and manuscript preparation, and has approved the submitted version.
* No generative AI was used to fabricate empirical results, metrics, or experimental data.
* **Reproducibility & Open Science:** To facilitate rigorous peer review and community reproduction, all source code, trained ONNX models, interactive reproduction Jupyter notebooks, and evaluation telemetry are publicly accessible at our GitHub repository: `https://github.com/sreetejadusi/fireandsmoke`.
* **Conflicts of Interest:** The author declares no competing financial or non-financial interests that could have influenced this work.

### 5. Suggested Reviewers
To assist the editorial process, we recommend the following independent experts in video-based fire detection and edge computer vision:
1. *[Reviewer 1 Name]*, *[Institution]*, *[Email]*, *[Expertise: Deep Learning for Early Fire and Smoke Detection]*
2. *[Reviewer 2 Name]*, *[Institution]*, *[Email]*, *[Expertise: Embedded Vision and Real-Time Edge Video Analytics]*
3. *[Reviewer 3 Name]*, *[Institution]*, *[Email]*, *[Expertise: Multi-Object Tracking and Temporal Feature Fusion]*

Thank you very much for your time, consideration, and management of the peer-review process. I look forward to hearing from you.

Sincerely,

**Sree Teja Dusi**  
School of Computer Science and Engineering  
GITAM (Deemed to be University)  
Visakhapatnam, Andhra Pradesh, India  
Email: `sreetejadusi@gmail.com`  
ORCID / Profile: `[Optional: Add ORCID ID if available]`  
