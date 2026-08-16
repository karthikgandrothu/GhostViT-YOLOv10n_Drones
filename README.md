# GhostViT-YOLOv10n

## Lightweight Edge AI Hardware-Oriented Photovoltaic Fault Detection Using Generative Augmentation with Potential Drone-Based Inspection Applications

This repository contains the implementation, trained models, evaluation results, and edge-deployment resources for **GhostViT-YOLOv10n**, a lightweight photovoltaic (PV) defect detection framework designed for resource-constrained edge devices.

The proposed framework is based on a modified **YOLOv10n** architecture and integrates lightweight feature extraction, contextual learning, attention refinement, and generative augmentation for photovoltaic electroluminescence (EL) defect detection.

The model was evaluated on the **PVEL-AD** and **PV Multi Defect** datasets and deployed on a **Raspberry Pi 5 using ONNX Runtime under CPU-only conditions**.

---

## Authors

**Gandrothu Karthik**  
**Namburi Rupesh**  
**Joel John**  
**Rayappa David Amar Raj**  
**Claudio Tomazzoli**  
**Cristian Randieri**

---

## Paper

### Lightweight Edge AI Hardware-Oriented Photovoltaic Fault Detection Using Generative Augmentation with Potential Drone-Based Inspection Applications

**Journal:** Drones  
**Year:** 2026  
**Volume:** 10  
**Article:** 422  

**Paper:** https://doi.org/10.3390/drones10060422

**DOI:** 10.3390/drones10060422

---

## Highlights

- Lightweight **GhostViT-YOLOv10n** architecture
- Modified YOLOv10n architecture for photovoltaic defect detection
- GhostConv and GhostC2f for reducing computational redundancy
- MobileViT for contextual and long-range feature representation
- SimAM attention for fine-grained feature refinement
- SPPF and C2f-based multi-scale feature extraction
- DCGAN-based generative augmentation for rare defect representation
- Evaluation on PVEL-AD and PV Multi Defect datasets
- Cross-dataset validation for generalization analysis
- ONNX-based edge deployment
- Raspberry Pi 5 CPU-only inference
- Real-time edge inference at approximately **23 FPS**
- Potential application to UAV/drone-assisted photovoltaic inspection

---

# Novelty and Research Contributions

The novelty of this work does not rely on introducing GhostConv, MobileViT, SimAM, or DCGAN as individually new techniques. Instead, the main contribution lies in their **task-specific integration and optimization within a lightweight YOLOv10n-based framework for photovoltaic electroluminescence defect detection and resource-constrained edge deployment**.

The proposed work addresses the combined challenges of:

- Fine-grained photovoltaic defect detection
- Small and irregular defect patterns
- Long-tail defect distributions
- Limited representation of rare defect categories
- Computational constraints of edge hardware
- CPU-only deployment requirements
- Potential UAV-assisted photovoltaic inspection

### 1. Lightweight GhostViT-YOLOv10n Architecture

A task-specific modification of YOLOv10n is developed by integrating lightweight Ghost-based operations with contextual and attention-based feature refinement.

The framework combines:

- GhostConv
- GhostC2f
- C2f
- SCDown
- MobileViT
- SimAM
- SPPF
- PSA

This combination is designed to reduce redundant computation while maintaining strong representation capability for fine-grained photovoltaic defects.

---

### 2. Generative Augmentation for Rare PV Defects

A **DCGAN-based generative augmentation strategy** is integrated into the training pipeline to improve the representation of underrepresented photovoltaic defect categories.

The approach generates EL defect-like samples and combines them with structured geometric and photometric transformations.

The purpose is to:

- Improve rare defect representation
- Mitigate class imbalance
- Increase intra-class variability
- Reduce overfitting
- Improve generalization
- Improve robustness to irregular defect patterns

Synthetic samples are used only during training and are excluded from validation and testing.

---

### 3. Accuracy–Complexity Optimization

The proposed framework focuses on maintaining a balance between detection accuracy and computational complexity.

On the PVEL-AD dataset, the proposed model achieves:

- **93.6% mAP@0.5**
- **2.19 M parameters**
- **6.6 GFLOPs**
- **2.6 ms inference time**

Compared with the YOLOv10n baseline:

- Parameters are reduced from **2.70 M to 2.19 M**
- GFLOPs are reduced from **8.4 to 6.6**
- mAP@0.5 improves from **71.6% to 93.6%**

---

### 4. Practical CPU-Only Edge Deployment

The optimized model is converted to ONNX and deployed on a **Raspberry Pi 5 using ONNX Runtime** without GPU acceleration.

The deployment achieves:

- **43.05 ms inference latency**
- **23.23 FPS**
- **7.75% CPU usage**
- **46.6 °C CPU temperature**
- **1.97 GB RAM usage**
- **6.85 MB deployment model size**

This demonstrates the practical feasibility of the lightweight framework for resource-constrained edge devices.

---

### 5. Cross-Dataset Generalization

The framework is additionally evaluated under cross-dataset conditions to examine its ability to generalize across different photovoltaic imaging characteristics and defect distributions.

The proposed model achieves:

**75.5% mAP@0.5**

under cross-dataset validation.

---

### 6. Potential UAV-Assisted Inspection

The lightweight architecture and real-time CPU-only inference capability provide a foundation for potential UAV-assisted photovoltaic inspection.

However, the current work should be interpreted as a **potential UAV deployment validation**, rather than a complete real-world UAV flight evaluation.

Real UAV-acquired photovoltaic imagery is identified as an important direction for future validation.

---

# Architecture

GhostViT-YOLOv10n is a **task-specific modified version of YOLOv10n**, designed specifically for lightweight photovoltaic electroluminescence defect detection.

The proposed architecture integrates lightweight convolutional operations, contextual learning, attention refinement, and efficient multi-scale feature extraction.

### Main Architectural Components

| Component | Function |
|---|---|
| **GhostConv** | Lightweight convolution for reducing redundant feature computation |
| **GhostC2f** | Efficient feature extraction and feature reuse |
| **C2f** | Multi-scale feature extraction and feature fusion |
| **SCDown** | Efficient spatial and channel downsampling |
| **MobileViT** | Local and global contextual feature representation |
| **SimAM** | Fine-grained feature refinement and defect localization |
| **SPPF** | Spatial pyramid feature aggregation |
| **PSA** | Feature refinement and contextual feature aggregation |
| **YOLOv10 Detection Head** | Final photovoltaic defect detection and localization |

### Architecture Workflow

```text
                         Input Image
                              |
                              v
                   +---------------------+
                   | Initial Convolution |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |    C2f Feature      |
                   |     Extraction      |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |       SCDown        |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |      MobileViT      |
                   | Contextual Learning |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |   SimAM Attention   |
                   | Feature Refinement  |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   |      SPPF + PSA     |
                   | Multi-scale Features|
                   +----------+----------+
                              |
                              v
                +----------------------------+
                | Ghost-Based Feature Fusion |
                +-------------+--------------+
                              |
                              v
                   +---------------------+
                   |     GhostC2f        |
                   | Lightweight Feature |
                   |      Extraction     |
                   +----------+----------+
                              |
                              v
                   +---------------------+
                   | YOLOv10 Detection   |
                   |        Head         |
                   +----------+----------+
                              |
                              v
                Photovoltaic Defect Detection
