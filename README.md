# GhostViT-YOLOv10n

## Lightweight Edge AI Hardware-Oriented Photovoltaic Fault Detection Using Generative Augmentation with Potential Drone-Based Inspection Applications

This repository contains the implementation, trained models, evaluation results, and edge-deployment resources for **GhostViT-YOLOv10n**, a lightweight photovoltaic (PV) defect detection framework designed for resource-constrained edge devices.

The proposed framework is based on a modified **YOLOv10n** architecture and integrates lightweight feature extraction, contextual learning, attention refinement, and generative augmentation for photovoltaic electroluminescence (EL) defect detection.

The model was evaluated on the **PVEL-AD** and **PV Multi Defect** datasets and deployed on a **Raspberry Pi 5 using ONNX Runtime under CPU-only conditions**.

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
- ONNX-based edge deployment
- Raspberry Pi 5 CPU-only inference
- Real-time edge inference at approximately **23 FPS**
- Potential application to UAV/drone-assisted photovoltaic inspection

---

## Architecture

GhostViT-YOLOv10n is a **task-specific modified version of YOLOv10n**, rather than an entirely independent object-detection architecture.

The architecture integrates:

- **GhostConv**
- **GhostC2f**
- **C2f**
- **SCDown**
- **MobileViT**
- **SimAM**
- **SPPF**
- **PSA**
- YOLOv10 detection head

The main architectural objective is to reduce computational complexity while preserving the ability to detect small, irregular, and fine-grained photovoltaic defects.

### Main architectural strategy

```text
Input Image
     |
     v
Initial Convolution
     |
     v
C2f Feature Extraction
     |
     v
SCDown
     |
     v
MobileViT
     |
     v
SimAM Attention
     |
     v
SPPF + PSA
     |
     v
Ghost-Based Multi-Scale Feature Fusion
     |
     v
GhostC2f
     |
     v
YOLOv10 Detection Head
     |
     v
Photovoltaic Defect Detection
