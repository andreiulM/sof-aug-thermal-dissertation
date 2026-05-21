# Software augmentation of thermal video stream utilized in person detection

This repository contains a specialized computer vision pipeline designed for search and rescue (SAR) operations using UAVs. The system focuses on the detection of human targets in long-wave infrared (thermal) imagery, specifically addressing the challenges associated with small target detection at high altitudes.

## Inference Strategy

The pipeline utilizes an adaptive escalation strategy to balance processing speed with detection accuracy. Rather than applying a single uniform model to all inputs, the system analyzes detection results in real-time and escalates the processing depth when targets are either absent or too small for reliable identification.

*   **Standard Inference**: Initial full-frame detection using a YOLOv26 model. This stage provides the highest frame rate and is suitable for targets at lower altitudes or with high thermal contrast.
*   **Sliced Aided Hyper Inference (SAHI)**: If targets are smaller than a predefined threshold (default: 40 pixels), the system partitions the frame into overlapping tiles. Each tile is processed independently, preserving the original resolution for minute details that might otherwise be lost in full-frame resizing.
*   **Super-Resolution Escalation**: In scenarios where targets remain below a critical identification threshold (default: 20 pixels), the system can apply **SwinIR-Light x2** super-resolution to the frame before performing a sliced inference pass. The SR backend is selectable at runtime (`--enhancer swinir|dnn|bicubic`).
*   **Non-Maximum Merging (NMM)**: To consolidate detections from overlapping slices, the pipeline implements NMM. This approach merges overlapping bounding boxes rather than suppressing them, which is essential for maintaining high recall in dense or marginalized target scenarios.

## System Features

*   **Adaptive Architecture**: Automated switching between inference modes based on object size metrics rather than fixed telemetry data.
*   **Optimized Thermal Detection**: Fine-tuned support for the HIT-UAV dataset, specifically optimized for the \"Person\" class.
*   **VRAM Efficiency**: Late-loading of heavy models such as SwinIR to minimize GPU memory consumption during standard operations.
*   **Deterministic Performance Monitoring**: Implementation of CUDA-event timers for high-precision latency measurement on NVIDIA hardware.
*   **Operational Control**: Keyboard-driven manual triggers for frame-specific enhancement and data logging during flight analysis.

## Project Organization

*   `pipeline.py`: The central orchestrator managing the three-stage escalation logic and data flow.
*   `sahi_processor.py`: Implementation of sliced inference and result merging using the NMM algorithm.
*   `enhancer.py`: Interface for on-demand super-resolution using the SwinIR-Light x2 architecture.
*   `config.py`: Centralized configuration management for detection thresholds, device selection, and visualization parameters.
*   `detector.py`: Dataclass definitions for detection results and spatial analysis.
*   `metrics.py`: Performance tracking and rolling FPS calculations.


### Installation
The system requires a Python 3.12+ environment with CUDA-capable hardware.
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Jetson AGX Orin Setup (Python 3.8 + L4T PyTorch)
```bash
# Install Orin dependencies (L4T PyTorch must already be installed manually)
pip install -r requirements-agx-orin.txt

# Download SwinIR-Light x2 pretrained weights (~12 MB)
wget -P weights/ \
  "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-S_x2_GAN.pth"

# Rename to the expected filename
mv weights/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-S_x2_GAN.pth \
   weights/swinir_realsr_x2.pth
```



### Execution
The primary demonstration script supports both synthetic data and recorded video files.
```bash
# Standard demonstration using synthetic IR frames
python main.py

# Inference on recorded IR media
python main.py --source path/to_video.mp4
```

### Useful keys
*   `q`: Terminate the application.
*   `e`: Manual super-resolution enhancement of the current frame.
*   `s`: Export the annotated frame to disk.
*   `SPACE`: Toggle processing pause state.

## Dataset and Training

The HIT-UAV Infrared Thermal Dataset is utilized for model verification and fine-tuning.

1.  **Format Preparation**: `prepare_dataset.py` processes the source dataset by filtering specifically for human targets and structuring it for YOLO training.
2.  **Dataset Configuration**: `hit_uav.yaml` must be updated with the local path to the processed images (relative paths are supported).
`python main.py --source [YOUR_PATH_TO_VIDEO]\HIT-UAV-Infrared-Thermal-Dataset\video_sample\60m-30_1.mov`
3.  **Model Training**: `train.py` executes the fine-tuning process for the YOLOv26-Small backbone.

Trained on RTX 5070 Desktop. Benchmarked on RTX 4060 mobile:
──────────────────────────────────────────────────
  PERFORMANCE REPORT
──────────────────────────────────────────────────
  Total Frames    : 300
  Rolling FPS     : 7.5
  Rolling Latency : 133.9 ms
  Window Modes    : SAHI: 30
  Latest Frame    : [Frame 000300] Mode=SAHI          Latency= 136.2ms  FPS=  7.3  Dets=5
──────────────────────────────────────────────────

## Hardware Specifications

Performance metrics have been validated on the following configurations:
*   **Development**: NVIDIA RTX (4060 mobile and 5070 desktop) (Minimum 4GB VRAM required for Real-ESRGAN operations, tested on 8GB and 12GB).


