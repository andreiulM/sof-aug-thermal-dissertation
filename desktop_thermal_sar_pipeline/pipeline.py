from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.detector import Detection
from desktop_thermal_sar_pipeline.sahi_processor import SAHIProcessor
from desktop_thermal_sar_pipeline.micro_slicer import MicroSlicer
from desktop_thermal_sar_pipeline.enhancer import FrameEnhancer
from desktop_thermal_sar_pipeline.metrics import CUDATimer, FrameMetrics, MetricsTracker
from desktop_thermal_sar_pipeline.autonomy import SceneAutonomyManager

logger = logging.getLogger(__name__)

MODE_STANDARD = "STANDARD"
MODE_SAHI = "SAHI"
MODE_SR_SAHI = "ESRGAN+SAHI"


@dataclass
class PipelineResult:
    detections: List[Detection]
    annotated: np.ndarray
    metrics: FrameMetrics
    mode: str
    raw_frame: np.ndarray
    enhanced: Optional[np.ndarray] = None


class ThermalSARPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self._slicer = None
        self._enhancer: Optional[FrameEnhancer] = None
        self._metrics: Optional[MetricsTracker] = None
        self._frame_counter: int = 0
        self._is_initialized: bool = False
        self._sr_warned: bool = False
        self._autonomy: Optional[SceneAutonomyManager] = None

    def initialize(self) -> None:
        logger.info("\n%s", self.config.summary())

        if self.config.slicer_backend == "microslicer":
            self._slicer = MicroSlicer(self.config)
        else:
            self._slicer = SAHIProcessor(self.config)

        self._slicer.initialize(self.config.model_path)

        self._enhancer = FrameEnhancer(self.config)
        if self.config.sr_auto_enhance:
            if self._enhancer.is_available:
                self._enhancer._initialize()
            else:
                logger.warning(
                    "sr_auto_enhance is True but Real-ESRGAN deps are missing. "
                    "ESRGAN escalation will be skipped at runtime."
                )

        self._metrics = MetricsTracker(window_size=self.config.metrics_window_size)
        self._autonomy = SceneAutonomyManager(self.config)
        self._is_initialized = True
        logger.info(
            "Pipeline initialization complete [Autonomous Mode: %s]",
            self.config.autonomy_enabled,
        )

    def _largest_bbox_dim(self, detections: List[Detection]) -> float:
        """Returns the max(width, height) of the largest detection, or 0 if empty."""
        if not detections:
            return 0.0
        return max(max(d.width, d.height) for d in detections)

    def _needs_sahi(self, detections: List[Detection]) -> bool:
        if not self.config.sahi_enabled:
            return False
        if not detections:
            return True  # No detections = SAHI should search for missed small targets
        smallest_dim = min(max(d.width, d.height) for d in detections)
        return smallest_dim < self.config.sahi_trigger_size_px

    def _needs_sr(self, detections: List[Detection]) -> bool:
        if not self.config.sr_auto_enhance:
            return False
        if not self._enhancer.is_available:
            if not self._sr_warned:
                logger.warning("SR escalation skipped: dependencies not available.")
                self._sr_warned = True
            return False
        if not detections:
            return True  # SR should attempt recovery on frames where SAHI found nothing
        smallest_dim = min(max(d.width, d.height) for d in detections)
        return smallest_dim < self.config.sr_trigger_size_px

    def process_frame(self, frame: np.ndarray) -> PipelineResult:
        if not self._is_initialized:
            raise RuntimeError(
                "Pipeline not initialized. Call initialize before process_frame."
            )

        # Determine slicer label name dynamically
        slicer_label = (
            "MICROSLICER" if self.config.slicer_backend == "microslicer" else "SAHI"
        )

        # FIX 3: Unified RGB Conversion at start of frame process
        if frame.ndim == 2:
            frame_3ch = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame_3ch = cv2.cvtColor(frame.squeeze(2), cv2.COLOR_GRAY2BGR)
        else:
            frame_3ch = frame

        self._frame_counter += 1
        timer = CUDATimer(self.config.model_device)
        enhanced_frame = None

        # Intermediate results for metric analysis
        dets_std_count = None
        dets_sahi_count = None
        dets_sr_sahi_count = None

        with timer:
            # Stage 1: Standard Inference (Skip if forced SAHI)
            if self.config.sahi_trigger_size_px < 1000:
                detections = self._slicer.detect_standard(frame_3ch)
                dets_std_count = len(detections)
                mode = MODE_STANDARD
            else:
                detections = []
                mode = "SAHI"  # Start in SAHI

            # Stage 2: Slicing (SAHI)
            # Escalates if standard found only small things, or if forced.
            if mode == "SAHI" or self._needs_sahi(detections):
                detections = self._slicer.detect_sahi(frame_3ch)
                dets_sahi_count = len(detections)
                mode = "SAHI"
                if self.config.sahi_trigger_size_px < 1000:
                    logger.debug(
                        "Escalated to %s (largest bbox < %d px)",
                        slicer_label,
                        self.config.sahi_trigger_size_px,
                    )

            # Stage 3: sr and slicing (intensive)
            if mode == "SAHI" and self._needs_sr(detections):
                try:
                    enhanced, enh_ms = self._enhancer.enhance(frame_3ch)
                    enhanced_frame = enhanced
                    detections = self._slicer.detect_sahi(enhanced)
                    detections = self._scale_detections(detections, frame_3ch, enhanced)
                    dets_sr_sahi_count = len(detections)
                    enhancer_name = self.config.enhancer_type.upper()
                    mode = f"{enhancer_name}+SAHI"
                    logger.info(
                        f"Escalated to {enhancer_name}+{slicer_label} in %.1f ms (largest bbox < %d px)",
                        enh_ms,
                        self.config.sr_trigger_size_px,
                    )
                except Exception as e:
                    logger.warning(
                        "SR escalation failed, keeping slicing result: %s", e
                    )

            # Stage 4: Autonomous Adaptation
            if self.config.autonomy_enabled:
                scene_status = self._autonomy.analyze_scene(frame_3ch)

                # Check for low contrast boost
                if scene_status["low_contrast"] and mode != "ESRGAN+SAHI":
                    try:
                        logger.debug(
                            "Autonomous: Boosting enhancement due to low contrast..."
                        )
                        enhanced, enh_ms = self._enhancer.enhance(frame_3ch)
                        enhanced_frame = enhanced
                        detections = self._slicer.detect_sahi(enhanced)
                        detections = self._scale_detections(
                            detections, frame_3ch, enhanced
                        )
                        mode = "ESRGAN+SAHI (AUTO-LV)"
                    except Exception as e:
                        logger.warning("Autonomous ESRGAN boost failed: %s", e)

                # Check for survey scan
                if scene_status["force_scan"] and mode == MODE_STANDARD:
                    logger.debug("Autonomous: Performing scheduled survey scan...")
                    detections = self._slicer.detect_sahi(frame_3ch)
                    mode = "SAHI (SURVEY)"

            # Persistence
            detections = self._autonomy.smooth_detections(
                detections, self._frame_counter
            )

            # Translate mode string dynamically for final metrics and logs
            if "SAHI" in mode:
                mode = mode.replace("SAHI", slicer_label)

        latency_ms = timer.elapsed_ms
        self._autonomy.record_latency(latency_ms)
        fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0

        frame_metrics = FrameMetrics(
            frame_id=self._frame_counter,
            latency_ms=latency_ms,
            fps=fps,
            mode=mode,
            num_detections=len(detections),
            dets_standard=dets_std_count,
            dets_sahi=dets_sahi_count,
            dets_sr_sahi=dets_sr_sahi_count,
        )
        self._metrics.record(frame_metrics)

        annotated = self._annotate_frame(frame_3ch, detections, frame_metrics)

        return PipelineResult(
            detections=detections,
            annotated=annotated,
            metrics=frame_metrics,
            mode=mode,
            raw_frame=frame,
            enhanced=enhanced_frame,
        )

    @staticmethod
    def _scale_detections(
        detections: List[Detection],
        original: np.ndarray,
        enhanced: np.ndarray,
    ) -> List[Detection]:
        """Scale bbox coordinates from enhanced-frame space back to original-frame space."""
        scale_x = original.shape[1] / enhanced.shape[1]
        scale_y = original.shape[0] / enhanced.shape[0]
        scaled = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            scaled.append(
                Detection(
                    bbox=(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y),
                    confidence=d.confidence,
                    class_id=d.class_id,
                    class_name=d.class_name,
                )
            )
        return scaled

    def enhance_frame(
        self,
        frame: np.ndarray,
        output_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        if not self._is_initialized:
            raise RuntimeError("Pipeline not initialized.")
        if not self._enhancer.is_available:
            raise RuntimeError(
                "Real-ESRGAN is not available. Install with: pip install realesrgan basicsr"
            )
        return self._enhancer.enhance(frame, output_path)

    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        metrics: FrameMetrics,
    ) -> np.ndarray:
        annotated = frame.copy()  # Frame is guaranteed to be 3CH BGR here

        if not self.config.draw_detections:
            return annotated

        for det in detections:
            x1, y1, x2, y2 = [int(c) for c in det.bbox]

            color = self.config.bbox_color
            if det.is_small_target(self.config.max_target_size_px):
                color = (0, 255, 255)

            # FIX 4: Visual fading/handling for ghost tracks
            if det.age > 0:
                color = (128, 128, 128)  # Draw ghost tracks in uniform gray

            cv2.rectangle(
                annotated, (x1, y1), (x2, y2), color, self.config.bbox_thickness
            )

            label = f"{det.class_name} {det.confidence:.2f}"
            if det.age > 0:
                label += f" [G:{det.age}]"

            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(
                annotated,
                (x1, y1 - label_size[1] - 6),
                (x1 + label_size[0], y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 0),
                1,
            )

        if self.config.show_metrics_overlay:
            self._draw_hud(annotated, metrics)

        return annotated

    def _draw_hud(self, frame: np.ndarray, metrics: FrameMetrics) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (280, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Dynamic mode colors based on backend slicer
        mode_color = (0, 255, 0)
        if "MICROSLICER" in metrics.mode or "SAHI" in metrics.mode:
            if "+" in metrics.mode:
                mode_color = (0, 100, 255)  # SR mode color
            else:
                mode_color = (0, 200, 255)  # Slicing mode color

        lines = [
            (f"Mode: {metrics.mode}", mode_color),
            (f"FPS:  {metrics.fps:.1f}", (255, 255, 255)),
            (f"Lat:  {metrics.latency_ms:.1f} ms", (255, 255, 255)),
            (f"Dets: {metrics.num_detections}", (255, 255, 255)),
        ]

        if self.config.autonomy_enabled:
            lines.append(("AUTONOMY: ACTIVE", (0, 255, 255)))

        y_offset = 20
        for text, color in lines:
            cv2.putText(
                frame,
                text,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            y_offset += 20

    @property
    def metrics_tracker(self) -> MetricsTracker:
        if self._metrics is None:
            raise RuntimeError("Pipeline not initialized.")
        return self._metrics

    @property
    def frame_count(self) -> int:
        return self._frame_counter

    def release(self) -> None:
        logger.info("Releasing pipeline resources...")

        if self._enhancer is not None:
            self._enhancer.release()

        if self._metrics is not None:
            logger.info("\n%s", self._metrics.report())
            csv_path = self._metrics.export_csv("search_rescue_metrics.csv")
            if csv_path:
                logger.info("Analysis data exported to: %s", csv_path)

        cv2.destroyAllWindows()
        self._is_initialized = False
        logger.info("Pipeline resources released.")

    def __enter__(self) -> "ThermalSARPipeline":
        self.initialize()
        return self

    def __exit__(self, *exc) -> None:
        self.release()
