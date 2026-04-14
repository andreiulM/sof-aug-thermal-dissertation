from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    frame_width: int = 640
    frame_height: int = 512
    input_channels: int = 1

    model_path: str = "yolo26s.pt"
    model_confidence: float = 0.20
    model_iou_threshold: float = 0.45
    model_device: str = ""
    model_imgsz: int = 640
    half_precision: bool = True

    # If the largest bbox from the standard pass has max(w, h) below this,
    # or if standard finds nothing, the pipeline escalates to SAHI.
    sahi_trigger_size_px: int = 40

    sahi_slice_width: int = 320
    sahi_slice_height: int = 256
    sahi_overlap_ratio_w: float = 0.20
    sahi_overlap_ratio_h: float = 0.20
    
    # Batch size for SAHI processing. Increasing this can improve GPU utilization.
    sahi_batch_size: int = 4
    # If False, SAHI will only run on slices, saving a redundant full-res pass.
    sahi_perform_standard_pred: bool = False

    # NMM merges overlapping boxes from adjacent slices instead of suppressing
    # the lower-confidence one, preserving recall on small targets.
    sahi_postprocess_type: str = "NMM"
    sahi_postprocess_match_metric: str = "IOS"
    sahi_postprocess_match_threshold: float = 0.5
    sahi_postprocess_class_agnostic: bool = True

    esrgan_model_name: str = "RealESRGAN_x2plus"
    esrgan_scale: int = 2
    esrgan_tile: int = 256
    esrgan_half: bool = True

    # If the largest bbox from the SAHI pass has max(w, h) below this,
    # the pipeline escalates to ESRGAN+SAHI. Requires esrgan_auto_enhance=True.
    esrgan_auto_enhance: bool = False
    esrgan_trigger_size_px: int = 20

    max_target_size_px: int = 30

    warmup_frames: int = 5
    metrics_window_size: int = 30

    # --- Autonomous Features ---
    autonomy_enabled: bool = True
    target_fps: float = 10.0           # Target minimum FPS
    contrast_threshold: float = 15.0   # If std dev of pixels < this, boost enhancement
    tracking_enabled: bool = True
    tracking_max_age_frames: int = 5   # Persistence of missed detections
    survey_mode_interval: int = 50     # Every 50 frames, do a forced SAHI scan
    auto_save_detections: bool = True

    draw_detections: bool = True
    bbox_color: tuple = (0, 255, 0)
    bbox_thickness: int = 2
    show_metrics_overlay: bool = True
    display_window_name: str = "Thermal SAR Pipeline"
    
    # If using the pretrained COCO model, this filters out non-human categories
    # If using the fine-tuned HIT-UAV model, we only have class 0 anyway
    target_class_ids: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        if not self.model_device:
            resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
            object.__setattr__(self, "model_device", resolved)
            logger.info("Auto-detected device: %s", resolved)

    @classmethod
    def for_desktop(cls, gpu_id: int = 0) -> PipelineConfig:
        return cls(
            model_device=f"cuda:{gpu_id}",
            half_precision=True,
            esrgan_tile=512,
            warmup_frames=5,
        )

    def summary(self) -> str:
        lines = [
            "=" * 60,
            " THERMAL SAR PIPELINE — ACTIVE CONFIGURATION",
            "=" * 60,
            f"  Device             : {self.model_device}",
            f"  Model              : {self.model_path}",
            f"  FP16               : {self.half_precision}",
            f"  Input Resolution   : {self.frame_width}×{self.frame_height}",
            f"  Confidence Thresh  : {self.model_confidence}",
            f"  SAHI Trigger Size  : {self.sahi_trigger_size_px} px",
            f"  SAHI Slice Size    : {self.sahi_slice_width}×{self.sahi_slice_height}",
            f"  SAHI Postprocess   : {self.sahi_postprocess_type} "
            f"({self.sahi_postprocess_match_metric} @ "
            f"{self.sahi_postprocess_match_threshold})",
            f"  Target Classes     : {self.target_class_ids} (Person: 0)",
            f"  ESRGAN Auto-Enhance: {self.esrgan_auto_enhance} "
            f"(trigger < {self.esrgan_trigger_size_px} px)",
            f"  ESRGAN Scale       : ×{self.esrgan_scale}",
            "=" * 60,
        ]
        return "\n".join(lines)
