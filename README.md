# Software Augmentation of Thermal Video Stream Utilized in Person Detection

A hybrid computer vision pipeline for **UAV-based Search and Rescue (SAR)** that maximizes the probability of detecting people in low-resolution infrared (thermal) imagery. The system combines state-of-the-art object detectors (**YOLO26**, **RT-DETR**) with adaptive pre-processing strategies — **Slicing Aided Hyper Inference (SAHI)** and deep-learning **Super-Resolution** — and deploys across three hardware tiers: desktop GPU, NVIDIA Jetson AGX Orin, and Raspberry Pi 5.

> **Master's Thesis** — University of Science and Technology POLITEHNICA Bucharest  
> Faculty of Electronics, Telecommunications and Information Technology  
> Advanced Computing in Embedded Systems, 2025–2026

---

## Table of Contents

- [Motivation](#motivation)
- [Key Findings](#key-findings)
- [Pipeline Architecture](#pipeline-architecture)
  - [Desktop Pipeline](#desktop-pipeline-desktop_thermal_sar_pipeline)
  - [Jetson AGX Orin Pipeline](#jetson-agx-orin-pipeline-jetson_pipeline)
  - [Raspberry Pi 5 Pipeline](#raspberry-pi-5-pipeline-rpi_pipeline)
- [Training Methodology](#training-methodology)
  - [Datasets](#datasets)
  - [Training Runs Summary](#training-runs-summary)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Hardware Tested](#hardware-tested)
- [License](#license)
- [AI Usage](#ai-usage)

---

## Motivation

Thermal sensors on civil UAVs typically operate at **640×512 pixels** — orders of magnitude below modern RGB sensors. At operational altitudes of 50–100 m, a human target may occupy as few as **10–30 pixels**, making standard deep-learning detectors ineffective. This project investigates two competing strategies to overcome this **Small Object Detection (SOD)** problem:

| Strategy | Approach | Pros | Cons |
|---|---|---|---|
| **Super-Resolution** (SwinIR, Real-ESRGAN) | Hallucinate high-frequency detail before detection | Sharper images | High latency; risk of GAN-induced false positives |
| **Slicing (SAHI)** | Partition the frame into overlapping crops at native resolution | Preserves ground truth; no hallucination | Linear increase in inference passes |

The research demonstrates that **SAHI paired with YOLO26** provides the optimal balance of recall and real-time throughput for aerial SAR, while Super-Resolution is relegated to an optional offline visual inspection tool.

---

## Key Findings

1. **SAHI outperforms Super-Resolution** for real-time thermal SAR: +12% AP_small vs. +2–5% for SR, at roughly half the latency.
2. **YOLO26's NMS-free architecture** eliminates the Non-Maximum Suppression bottleneck, providing deterministic latency critical for edge deployment.
3. **Bicubic interpolation matches SwinIR** in downstream detection accuracy (mAP@50 boost of ~+0.077 for both), making complex SR models unjustified on edge hardware.
4. **Custom MicroSlicer** achieves 4.5–6.3× FPS improvement over the standard SAHI library with negligible accuracy difference.
5. **INT8 quantization** is viable for CNN models (YOLO26) but degrades transformer models (RT-DETR).
6. **Best pipeline result**: RT-DETR-L on AGX Orin achieved **0.606 mAP@50** and **0.837 Recall@50** at 4.5 FPS under 30W power mode.

---

## Pipeline Architecture

The system uses an **adaptive 3-stage escalation** strategy that balances processing speed with detection accuracy:

```
┌─────────────────┐     Detections      ┌──────────────────┐     Small targets     ┌───────────────────┐
│  Stage 1:       │  ──────────────────► │  Stage 2:        │  ──────────────────►  │  Stage 3:         │
│  Full-frame     │  bbox > threshold    │  Adaptive SAHI / │  bbox < critical     │  Super-Resolution │
│  Detection      │                      │  MicroSlicer     │  threshold           │  + Re-slice       │
└─────────────────┘                      └──────────────────┘                       └───────────────────┘
```

### Desktop Pipeline (`desktop_thermal_sar_pipeline/`)

The unconstrained, fully-featured pipeline for ground station analysis with dedicated GPU (tested on RTX 5070, 12 GB VRAM).

| Module | Description |
|---|---|
| `pipeline.py` | Central orchestrator managing the 3-stage escalation logic |
| `sahi_processor.py` | Full SAHI integration with Non-Maximum Merging (NMM) |
| `micro_slicer.py` | Custom zero-copy slicer — **4.5–6.3× faster than SAHI** |
| `enhancer.py` | On-demand SR using Real-ESRGAN x2 or SwinIR-Light x2 |
| `autonomy.py` | Autonomous trigger logic for escalation decisions |
| `config.py` | Centralized thresholds, device selection, visualization parameters |
| `detector.py` | Detection result dataclasses and spatial analysis |
| `metrics.py` | Performance tracking with rolling FPS and CUDA-event timers |

### Jetson AGX Orin Pipeline (`jetson_pipeline/`)

Hardware-optimized edge pipeline for onboard UAV processing under strict power constraints (15W–50W).

- **TensorRT `.engine` files** (FP16/INT8) replace PyTorch for inference
- **EnhancerLite** replaces Real-ESRGAN with lightweight ESPCN via OpenCV DNN, falling back to bicubic interpolation at thermal limits
- **MicroSlicer** replaces the heavy SAHI Python dependency with zero-copy array slicing
- Benchmarked under both **30W** and **MAX_N** (~60W) power modes

### Raspberry Pi 5 Pipeline (`rpi_pipeline/`)

Minimalist CPU-only pipeline for micro-UAV payloads (4 GB RAM).

- Models compiled to **NCNN** framework (optimized for ARM)
- **2-stage escalation** only (standard → SAHI); SR is entirely disabled
- Achieved **14 FPS** standard / **3.3 FPS** adaptive at 87–89% CPU utilization
- mAP@50 improved from 46.8% (standard) to **54.4%** (adaptive SAHI)

---

## Training Methodology

### Datasets

Training uses three thermal/IR datasets, each addressing specific SAR challenges:

| Dataset | Purpose | Split (Train/Val/Test) | Altitude Range |
|---|---|---|---|
| [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) | High-fidelity aerial thermal baseline | Custom sequence-aware split (prevents data leakage) | 60–130 m |
| [WiSARD](https://ieeexplore.ieee.org/document/9981146) | Wilderness domain adaptation | Standard split | 20-120 m |
| [RGBT-Drone-Person](https://nnnnerd.github.io/RGBTDronePerson/) | Multi-modal diversity (thermal only) | Thermal subset after sanitization | 20–80 m |

> **Data leakage discovery**: The default HIT-UAV split placed sequential video frames in both train and validation sets, inflating metrics. A custom sequence-aware partitioning was implemented to obtain true performance floors.

> **RGBT sanitization**: The RGBT-Drone-Person dataset required extensive cleaning — removal of degenerate boxes (0-width/height), elimination of "crowd" label stacking, and exclusion of rider annotations that confused single-person detection models.

### Training Runs Summary

Over **15+ training runs** were conducted across RT-DETR-L and YOLO26 (Small and Nano variants):

#### RT-DETR-L Runs (Transformer)

| Run | Objective | Key Change | Result |
|---|---|---|---|
| `rtdetr_l_thermal_sar` | Baseline | Default params (cls=10.0) | Recall collapsed (~0.60) due to over-selective classification |
| `rtdetr_l_thermal_sar2` | Localization focus | box=15.0, cls=2.5 | Recall 0.62, but overfitting onset |
| `rtdetr_l_thermal_sar3` | Regularized | lr halved, dropout=0.1, freeze=10 | **Best RT-DETR**: Precision 0.78, Recall 0.61, mAP50 0.66 |
| `rtdetr_l_thermal_sar4` | High-res (800px) | imgsz=800 | Underperformed 640px — interpolation noise degraded results |

#### YOLO26 Runs (CNN)

| Run | Variant | Objective | Result |
|---|---|---|---|
| `yolo26s_hit_uav_person2` | Small | Vanilla baseline | mAP50 ~0.93 — **false positive due to data leakage** |
| `yolo26s_thermal_sar3` | Small | Clean dataset + IR augmentations | Recall 0.53, mAP50 0.49 |
| `yolo26n_thermal_sar` | Nano | Lightweight baseline | Precision 0.67, Recall 0.53, mAP50 0.58 |
| `yolo26n_thermal_highres_1024` | Nano | 1024px training resolution | **Best Nano**: mAP50 0.60, Recall 0.56 |
| `yolo26s_thermal_sar_3datasets2` | Small | Triple dataset training | Catastrophic collapse at epoch 41 due to RGBT noise |
| `yolo26n_thermal_sliced-3` | Nano | Trained on pre-sliced images | Peak at epoch 17, rapid overfitting thereafter |

#### Progressive Training Methodology

Training was conducted in five phases:

1. **Dataset audit** — Identification and resolution of data leakage in default HIT-UAV splits
2. **Domain adaptation** — Introduction of WiSARD; disabling IR-invalid augmentations (HSV color, destructive erasing)
3. **Recall engineering** — Backbone freezing for RT-DETR; high classification pressure for YOLO26
4. **Label sanitization** — Strict person-only class mapping; removal of crowd/uncertain annotations from RGBT
5. **Deep sanitization** — Removal of rider labels and all images containing crowd/rider annotations

---

## Project Structure

```
sof-aug-thermal/
├── desktop_thermal_sar_pipeline/    # Full-featured desktop pipeline (PyTorch + TensorRT)
│   ├── pipeline.py                  # 3-stage adaptive escalation orchestrator
│   ├── sahi_processor.py            # SAHI integration with NMM
│   ├── micro_slicer.py              # Custom high-performance slicer
│   ├── enhancer.py                  # Real-ESRGAN / SwinIR super-resolution
│   ├── autonomy.py                  # Autonomous escalation trigger logic
│   ├── config.py                    # Pipeline configuration
│   ├── detector.py                  # Detection dataclasses
│   └── metrics.py                   # Performance monitoring
│
├── jetson_pipeline/                 # Edge-optimized pipeline for AGX Orin
│   ├── pipeline_lite.py             # Streamlined 3-stage pipeline
│   ├── enhancer_lite.py             # ESPCN / bicubic enhancer
│   ├── slicer.py                    # MicroSlicer (zero-copy)
│   ├── evaluate_engine.py           # TensorRT engine benchmarking
│   ├── swinir_arch.py               # SwinIR architecture definition
│   └── run_complete_benchmark.py    # Full benchmark automation
│
├── rpi_pipeline/                    # CPU-only pipeline for Raspberry Pi 5
│   ├── pipeline.py                  # 2-stage adaptive pipeline (no SR)
│   ├── slicer.py                    # ARM-optimized slicer
│   ├── config.py                    # RPi-specific configuration
│   └── core.py                      # NCNN inference core
│
├── training_scripts/                # All training configurations
│   ├── train_rtdetr.py              # RT-DETR-L training runs
│   ├── train_26small.py             # YOLO26-Small training
│   ├── train_26nano.py              # YOLO26-Nano training
│   ├── train_nano_highres.py        # 1024px high-res Nano training
│   ├── train_26nano_sliced.py       # Pre-sliced image training
│   ├── train_thermal_swinir.py      # SwinIR fine-tuning on thermal data
│   └── train_thermal_esrgan.py      # Real-ESRGAN thermal training
│
├── training_yaml_files/             # Dataset YAML configs for Ultralytics
├── prepare_datasets_folders/        # Dataset preparation and splitting scripts
├── runs/                            # Ultralytics training outputs (metrics, weights)
│
├── evaluate_pipeline.py             # Pipeline evaluation script
├── evaluate_desktop_engines.py      # TensorRT engine evaluation
├── evaluate_top_desktop_pipelines.py# Top pipeline configuration comparison
├── pipeline_benchmark.py            # Comprehensive benchmarking
├── run_all_benchmarks.py            # Batch benchmark runner
├── export_desktop_engines.py        # TensorRT export (FP16/INT8)
├── export_jetson.py                 # Jetson-specific TensorRT export
├── export_swinir_engine.py          # SwinIR → TensorRT conversion
├── main.py                          # Primary demonstration script
│
├── LICENSE.md                       # AGPL-3.0 + third-party licenses
├── requirements.txt                 # Desktop dependencies
├── requirements-agx-orin.txt        # Jetson AGX Orin dependencies
└── requirements-pi.txt              # Raspberry Pi dependencies
```

---

---

## Hardware Tested

| Platform | GPU / Accelerator | Power Envelope | Best FPS (Pipeline) |
|---|---|---|---|
| Desktop (RTX 5070) | 12 GB VRAM | Unrestricted | 43–47 FPS (MicroSlicer) |
| Desktop (RTX 4060 Mobile) | 8 GB VRAM | Unrestricted | ~7.5 FPS (SAHI) |
| NVIDIA Jetson AGX Orin | 32 GB (Ampere) | 30W / MAX_N (~60W) | 4.5–16.2 FPS |
| Raspberry Pi 5 | ARM CPU only | 4 GB RAM | 3.3–14.0 FPS |

---

## License

This project is licensed under **AGPL-3.0** (due to Ultralytics dependency). See [LICENSE.md](LICENSE.md) for full details including third-party framework and dataset licenses. 

## AI Usage
This readme file was generated using AI based on the written paper of my dissertation thesis.
