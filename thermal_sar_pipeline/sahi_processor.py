from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import numpy as np

from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.prediction import PredictionResult

from thermal_sar_pipeline.config import PipelineConfig
from thermal_sar_pipeline.detector import Detection

logger = logging.getLogger(__name__)


class SAHIProcessor:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._detection_model: Optional[AutoDetectionModel] = None

    def initialize(self, model_path: str) -> None:
        logger.info("Initializing SAHI AutoDetectionModel from: %s", model_path)

        self._detection_model = AutoDetectionModel.from_pretrained(
            model_type="yolov8",  # compatible with YOLOv8/v10/v11/v26 via ultralytics
            model_path=model_path,
            confidence_threshold=self.config.model_confidence,
            device=self.config.model_device,
        )

        logger.info(
            "SAHI model ready — slice=%dx%d, postprocess=%s(%s@%.2f)",
            self.config.sahi_slice_width,
            self.config.sahi_slice_height,
            self.config.sahi_postprocess_type,
            self.config.sahi_postprocess_match_metric,
            self.config.sahi_postprocess_match_threshold,
        )

        if self.config.warmup_frames > 0:
            self._warmup()

    def _warmup(self) -> None:
        logger.info("Warming up GPU with %d dummy frames...", self.config.warmup_frames)
        dummy = np.random.randint(
            0, 255, 
            (self.config.frame_height, self.config.frame_width, 3), 
            dtype=np.uint8
        )
        for _ in range(self.config.warmup_frames):
            get_prediction(dummy, self._detection_model, verbose=0)
        logger.info("GPU warmup complete.")

    def detect_standard(self, frame: np.ndarray) -> List[Detection]:
        self._check_initialized()
        result = get_prediction(
            image=self._to_3ch(frame),
            detection_model=self._detection_model,
            verbose=0,
        )
        return self._convert(result)

    def detect_sahi(self, frame: np.ndarray) -> List[Detection]:
        self._check_initialized()
        result = get_sliced_prediction(
            image=self._to_3ch(frame),
            detection_model=self._detection_model,
            slice_height=self.config.sahi_slice_height,
            slice_width=self.config.sahi_slice_width,
            overlap_height_ratio=self.config.sahi_overlap_ratio_h,
            overlap_width_ratio=self.config.sahi_overlap_ratio_w,
            postprocess_type=self.config.sahi_postprocess_type,
            postprocess_match_metric=self.config.sahi_postprocess_match_metric,
            postprocess_match_threshold=self.config.sahi_postprocess_match_threshold,
            postprocess_class_agnostic=self.config.sahi_postprocess_class_agnostic,
            verbose=0,
        )
        return self._convert(result)

    def _check_initialized(self) -> None:
        if self._detection_model is None:
            raise RuntimeError("SAHIProcessor not initialized. Call initialize() first.")

    @staticmethod
    def _to_3ch(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
            return cv2.cvtColor(
                frame if frame.ndim == 2 else frame.squeeze(2),
                cv2.COLOR_GRAY2BGR,
            )
        return frame

    def _convert(self, result: PredictionResult) -> List[Detection]:
        detections: List[Detection] = []
        for pred in result.object_prediction_list:
            class_id = int(pred.category.id)
            
            if class_id not in self.config.target_class_ids:
                continue

            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            detections.append(
                Detection(
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(pred.score.value),
                    class_id=class_id,
                    class_name=str(pred.category.name),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections
