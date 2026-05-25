# Evaluation Methodology: COCO Average Recall (AR@100) vs. Standard Academic Recall (Recall@0.50)

This report details the two distinct performance measurement frameworks used to evaluate object detection models in the Software Augmentation of Thermal Video Stream (SATVS) pipeline. It provides a formal comparison between the strict COCO evaluation standard used in our pipeline benchmark logs and the standard Recall metric typically reported in peer-reviewed academic literature (e.g., *PLOS One 2025*, *Sensors 2025*).

---

## 1. The Two Measurement Paradigms

When benchmarking a model's ability to find human targets in thermal imagery, "Recall" can be calculated using two completely different mathematical definitions:

```mermaid
graph TD
    A["Recall Measurement Paradigms"] --> B["1. COCO Average Recall (AR@100)"]
    A --> C["2. Standard Recall (Recall@0.50)"]
    
    B --> B1["Averages Recall across 10 IoU steps: 0.50 to 0.95"]
    B --> B2["Severely penalizes minor bounding box shifts"]
    B --> B3["Standard for COCO Challenge Benchmark logs"]
    
    C --> C1["Single IoU overlap threshold: >= 0.50"]
    C --> C2["Focuses entirely on object discovery (True Positives)"]
    C --> C3["Standard for Academic Literature & YOLO validation"]
```

### Paradigm 1: COCO Average Recall (AR@100)
In our current pipeline evaluation script (evaluate_pipeline.py), the reported recall is mapped to the standard COCO metric `stats[8]` (Average Recall @ maxDets=100).

*   **Mathematical Formula**:
    $$AR = \frac{1}{10} \sum_{IoU \in \{0.50, 0.55, \dots, 0.95\}} \text{Recall}(IoU)$$
*   **Mechanics**: For a target to be counted as a True Positive at $IoU = 0.90$, the predicted bounding box must overlap the ground truth by at least 90%. 
*   **The Small Object Trap**: In low-resolution thermal imagery, small targets (e.g., $15 \times 15$ pixels) are extremely sensitive to minor edge misalignments. A mere **2-pixel shift** in prediction coordinates drops the IoU below 75%, making the target score a $0$ recall for all thresholds from $0.75$ to $0.95$. 
*   **Result**: Even if the model successfully locates every single person on the frame (100% discovery rate), the strict averaging across high IoUs pulls the reported Average Recall (AR) down into the **30% to 40%** range.

### Paradigm 2: Standard Academic Recall (Recall@0.50)
This is the standard metric reported by peer-reviewed deep learning studies, including standard YOLO validation runs (`model.val()`).

*   **Mathematical Formula**:
    $$\text{Recall} = \frac{TP}{TP + FN}$$
    *Where a True Positive ($TP$) is any detection with a single $IoU \ge 0.50$ with a ground truth box, and a False Negative ($FN$) is any ground truth box missed by the detector.*
*   **Mechanics**: As long as the predicted box covers at least 50% of the target, the detection is counted as a successful True Positive. Loose bounding boxes or slight pixel shifts are not penalized.
*   **Result**: This metric isolates **object discovery** from bounding box coordinate precision. It accurately reflects a system's search-and-rescue utility (i.e., "Did the drone locate the human?"). Typical SOTA recall values fall in the **75% to 95%** range.

---

## 2. Comparison Summary Matrix

| Metric Feature | COCO Average Recall (AR@100) | Standard Recall (Recall@0.50) |
| :--- | :--- | :--- |
| **Strictness** | Extremely High (Ablative localization check) | Balanced (Detection-oriented) |
| **IoU Thresholds** | 10 steps averaged: `0.50, 0.55, ..., 0.95` | A single fixed threshold: `IoU >= 0.50` |
| **Operational Confidence** | Evaluated comprehensively across all detections | Calculated at the F1-max confidence threshold |
| **Primary Evaluation Focus** | Bounding box coordinate precision | Target identification and discovery |
| **Typical SOTA Ranges (Thermal)** | **30% – 45%** | **70% – 95%** |

---

## 3. Standard Academic Reference Points

To justify changing our evaluation framework to match academic literature, we reference the methodologies of two peer-reviewed studies published in 2025:

### Reference A: Wang et al. (PLOS One, 2025)
*   **Paper Title**: *Optimized small object detection in low resolution infrared images using super resolution and attention based feature fusion*
*   **Dataset**: **HIT-UAV** (identical to our primary evaluation domain).
*   **Methodology**: They optimize a standard YOLOv8n model using custom attention and super-resolution layers. They evaluate their model using standard **Recall@0.50** at a single IoU overlap.
*   **Reported Recall**: Their baseline YOLOv8n achieved **70.23%**, and their optimized super-resolution + attention model achieved **80.51%** recall.

### Reference B: Robledo-Vega et al. (Sensors, 2025)
*   **Paper Title**: *Embedded Vision System for Thermal Face Detection Using Deep Learning*
*   **Methodology**: They deploy YOLOv8 and YOLO11 models on thermal facial databases.
*   **Recall Measurement**: They measure **Recall@0.50** using the standard Ultralytics validation suite, focusing strictly on object classification and rough localization.

---

## 4. Implementation Strategy for a Fair SOTA Comparison

To establish an oranges-to-oranges comparison with these published baselines, we will implement a new evaluation module in our pipeline benchmark.

### The Objective
Calculate a true **Recall@0.50** for both our baseline models and our software-augmented pipelines (`adaptive`, `adaptive_sr`, `force_sahi`) by checking predictions at a single, fixed $IoU \ge 0.50$ threshold.

```mermaid
sequenceDiagram
    participant D as Dataset (Images & Labels)
    participant P as Pipeline (Standard -> SAHI -> SR)
    participant E as New Metrics Accumulator (Recall@0.50)
    
    D->>P: Stream Frame
    P->>P: Perform Inference (Detections)
    D->>E: Provide Ground Truth BBoxes (IoU >= 0.50)
    P->>E: Provide Predicted BBoxes
    E->>E: Calculate TP (IoU >= 0.50) and FN
    E->>E: Compute Recall = TP / (TP + FN)
```

### Action Plan
1. **Develop a standard IoU-matching function**: A standard function that takes GT boxes and predicted boxes, calculates the bipartite IoU matching, and flags True Positives at $IoU \ge 0.50$.
2. **Integrate into the evaluation loop**: Calculate and log the raw standard `Recall@0.50` alongside the strict COCO `AR@100` in the output CSV reports.
3. **Validate**: Demonstrate that under this normalized standard, our models and pipeline enhancements exceed the SOTA metrics reported in the academic literature.
