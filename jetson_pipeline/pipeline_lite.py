import logging
from typing import List, Tuple, Any
import cv2
import numpy as np
from ultralytics import YOLO, RTDETR
from jetson_pipeline.core import PipelineConfigLite, Detection
from jetson_pipeline.enhancer_lite import EnhancerLite
from jetson_pipeline.slicer import MicroSlicer

logger = logging.getLogger(__name__)

class PipelineLite:
    def __init__(self, config: PipelineConfigLite):
        self.config = config
        self.model: Any = None
        self.slicer: Any = None
        self.enhancer: Any = None
        self._is_initialized = False

    def initialize(self):
        logger.info("Loading TensorRT Engine: %s", self.config.model_path)
        if "rtdetr" in self.config.model_path.lower():
            self.model = RTDETR(self.config.model_path)
        else:
            self.model = YOLO(self.config.model_path, task="detect")
        self.slicer = MicroSlicer(self.config, self.model)
        self.enhancer = EnhancerLite(self.config)
        if self.config.warmup_frames > 0:
            logger.info("Warming up Jetson Engine...")
            dummy = np.zeros(
                (self.config.frame_height, self.config.frame_width, 3), dtype=np.uint8
            )
            for _ in range(self.config.warmup_frames):
                self.model(dummy, verbose=False)
        self._is_initialized = True

    def process_frame(self, frame: np.ndarray) -> Tuple[List[Detection], np.ndarray]:
        if not self._is_initialized:
            raise RuntimeError("PipelineLite not initialized.")
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = cv2.cvtColor(frame.squeeze(2), cv2.COLOR_GRAY2BGR)
        std_detections = self.slicer.detect_standard(frame)
        mode = "STANDARD"
        needs_slicer = False
        if std_detections:
            max_size = max(max(d.width, d.height) for d in std_detections)
            if max_size < self.config.sahi_trigger_size_px:
                needs_slicer = True
        else:
            needs_slicer = True
            
        if needs_slicer:
            sahi_detections = self.slicer.detect_sahi(frame)
            detections = self.slicer.merge_results(std_detections, sahi_detections)
            mode = "SLICER"
        else:
            detections = std_detections
        needs_enhancer = False
        if self.config.esrgan_auto_enhance and detections:
            max_size = max(max(d.width, d.height) for d in detections)
            if max_size < self.config.esrgan_trigger_size_px:
                needs_enhancer = True
        if mode == "SLICER" and needs_enhancer:
            try:
                enhanced, _ = self.enhancer.enhance(frame)
                enhanced_sahi_detections = self.slicer.detect_sahi(enhanced)
                scale = float(self.config.esrgan_scale)
                rescaled_dets = []
                for det in enhanced_sahi_detections:
                    r_bbox = (
                        det.bbox[0] / scale,
                        det.bbox[1] / scale,
                        det.bbox[2] / scale,
                        det.bbox[3] / scale,
                    )
                    rescaled_dets.append(
                        Detection(
                            bbox=r_bbox,
                            confidence=det.confidence,
                            class_id=det.class_id,
                            class_name=det.class_name,
                        )
                    )
                # Merge high-res SAHI detections with prior results
                detections = self.slicer.merge_results(detections, rescaled_dets)
                if self.config.esrgan_method == "swinir":
                    mode = "SWINIR+SLICER"
                elif self.config.esrgan_method == "dnn":
                    mode = "ESPCN+SLICER"
                else:
                    mode = "BICUBIC+SLICER"
            except (RuntimeError, ValueError) as e:
                logger.warning("Enhancement failed: %s", e)
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{det.class_name} {det.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        mode_label = f"Mode: {mode}"
        cv2.putText(
            annotated,
            mode_label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        return detections, annotated

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass
