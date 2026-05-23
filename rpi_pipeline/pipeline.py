import logging
from typing import List
import numpy as np
from ultralytics import YOLO
from rpi_pipeline.config import PipelineConfigRPi
from rpi_pipeline.core import Detection
from rpi_pipeline.slicer import MicroSlicer

logger = logging.getLogger(__name__)


class PipelineResult:
    def __init__(self, detections: List[Detection], mode: str):
        self.detections = detections
        self.mode = mode


class RPiThermalPipeline:
    def __init__(self, config: PipelineConfigRPi):
        self.config = config
        logger.info(
            "Loading NCNN model from %s onto %s...",
            config.model_path,
            config.model_device,
        )
        self.model = YOLO(self.config.model_path, task="detect")
        self.slicer = MicroSlicer(config, self.model)
        self.frame_count = 0

    def __enter__(self):
        logger.info("Warming up pipeline for %d frames...", self.config.warmup_frames)
        dummy_frame = np.zeros(
            (self.config.frame_height, self.config.frame_width, 3), dtype=np.uint8
        )
        for _ in range(self.config.warmup_frames):
            self.model(dummy_frame, device=self.config.model_device, verbose=False)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def process_frame(self, frame: np.ndarray) -> PipelineResult:
        self.frame_count += 1
        standard_dets = self.slicer.detect_standard(frame)

        needs_sahi = False
        if self.config.sahi_enabled:
            if not standard_dets:
                needs_sahi = True
            else:
                max_size = max(max(d.width, d.height) for d in standard_dets)
                if max_size <= self.config.sahi_trigger_size_px:
                    needs_sahi = True

        if needs_sahi:
            sahi_dets = self.slicer.detect_sahi(frame)
            return PipelineResult(sahi_dets, "sahi")

        return PipelineResult(standard_dets, "standard")
