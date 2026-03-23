# Evaluation Guide: Thermal SAR Pipeline

This document is for personal use and has been auto-generated. It has been uploaded to remote branch to facilitate working on multiple devices.

This document outlines the evaluation methodology for the Software Augmentation of Thermal Video Stream (SATVS) pipeline. The evaluation is designed to benchmark standard object detection implementations against hybrid augmentations utilizing Slicing Aided Hyper Inference (SAHI) and Super-Resolution (Real-ESRGAN).

The evaluation is split into two primary components: Baseline Evaluation and Augmented Pipeline Evaluation.

---

## 1. Baseline Evaluation (Standard Inference)

The baseline model relies entirely on unmodified architecture (e.g., YOLO variants) acting on downscaled source imagery without software-level pre-processing augmentations. This provides the control metrics for comparison.

**Requirements:**
The standard target dataset must be configured in YOLO format with corresponding `.yaml` descriptions (e.g., `wisard.yaml` or `hit_uav.yaml`).

**Execution:**
Execute the baseline evaluation using the native evaluation script:

```bash
python evaluate_model.py
```

This script invokes the native `model.val()` logic built into the detection framework, calculating precision, recall, and mean Average Precision (mAP). Furthermore, it logs hardware framework latency (Preprocess, Inference, and NMS post-process).

---

## 2. Augmented Pipeline Evaluation (SAHI & ESRGAN)

To benchmark the performance of the proposed image-processing pipeline, the target dataset must be evaluated iteratively to calculate dynamic processing times, slicing latency, and enhanced small-target recall. 

The custom evaluation script (`evaluate_pipeline.py`) bypasses the native framework validation. Instead, it pushes testing imagery iteratively through the `ThermalSARPipeline` engine, reconstructing COCO-compliant JSON metric schemas internally.

**Execution:**

You can specify the execution mode via the `--mode` argument to enable specific augmentations autonomously.

### Automatic Adaptive Slicing (SAHI)
In this mode, the pipeline dynamically activates Slicing Aided Hyper Inference (SAHI) exclusively if the native boundary boxes detected in the standard inference pass fall beneath the configured target threshold (simulating high-altitude scale variations).

```bash
python evaluate_pipeline.py --dataset wisard_dataset --mode adaptive
```

### Full Hybrid Orchestration (SAHI + Real-ESRGAN)
In this mode, the pipeline evaluates the absolute limits of software augmentation. If SAHI detections remain critically small, the pipeline automatically intercepts the original frame, executes mathematically intensive Super-Resolution (Real-ESRGAN) upscaling, and projects new SAHI slices mapping back to the established coordinate plane.

```bash
python evaluate_pipeline.py --dataset wisard_dataset --mode adaptive_esrgan
```

### Fast Prototyping
To run a statistically isolated test without executing an evaluation on the complete dataset continuum, utilize the `--limit` parameter:

```bash
python evaluate_pipeline.py --dataset wisard_dataset --mode adaptive_esrgan --limit 500
```

---

## 3. Metrics Extraction

The pipeline logs its metrics per frame automatically.

### COCO Small Object Metrics ($AP_S$ / $AR_S$)
The `evaluate_pipeline.py` script automatically outputs small object metrics derived directly from `pycocotools`. Pay specific attention to the calculated:
*   **$AR_s$**: Average Recall for Small Objects (area < $32^2$ pixels).
*   **$AP_s$**: Average Precision for Small Objects.

### Performance Logging (search_rescue_metrics.csv)
When processing video streams or executing pipeline runs, a local `search_rescue_metrics.csv` is maintained tracking:
*   **Latency (ms)** per frame
*   **Transitions** between detection states (Standard -> SAHI -> ESRGAN)
*   **Detection Yields** across respective states

*Note: Extract and rename this `.csv` file upon completing milestone testing, as repeated runtime evaluations overwrite the generic log.*
