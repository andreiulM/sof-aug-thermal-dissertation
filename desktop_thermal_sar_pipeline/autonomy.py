import logging
import time
from collections import deque
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.detector import Detection

logger = logging.getLogger(__name__)

class SceneAutonomyManager:
    """
    Handles dynamic adaptation of the pipeline based on scene content,
    hardware performance, and temporal consistency.
    """
    def __init__(self, config: PipelineConfig):
        self.config = config
        self._latency_history = deque(maxlen=20)
        self._active_tracks: List[Dict[str, any]] = []
        self._scan_counter = 0
        self._next_track_id = 0

    def analyze_scene(self, frame: np.ndarray) -> Dict[str, any]:
        """Analyzes frame properties like contrast to recommend processing modes."""
        status = {
            "low_contrast": False,
            "force_scan": False,
            "latency_critical": False
        }

        # 1. Contrast Analysis
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        std_dev = np.std(gray)
        if std_dev < self.config.contrast_threshold:
            status["low_contrast"] = True
            logger.debug(f"Autonomous: Low contrast detected ({std_dev:.1f} < {self.config.contrast_threshold})")

        # 2. Survey Mode (Periodic deep scan)
        self._scan_counter += 1
        if self._scan_counter >= self.config.survey_mode_interval:
            status["force_scan"] = True
            self._scan_counter = 0
            logger.debug("Autonomous: Triggering scheduled survey scan.")

        # 3. Latency Check
        if self._latency_history:
            avg_latency = sum(self._latency_history) / len(self._latency_history)
            if avg_latency > (1000.0 / self.config.target_fps):
                status["latency_critical"] = True
        
        return status

    def record_latency(self, latency_ms: float):
        self._latency_history.append(latency_ms)

    def smooth_detections(self, current_detections: List[Detection], frame_id: int) -> List[Detection]:
        """
        Maintains temporal persistence of detections using IOU tracking.
        Reduces flickering and maintains targets through brief occlusions.
        """
        if not self.config.tracking_enabled:
            return current_detections

        new_tracks = []
        matched_indices = set()

        # Update existing tracks
        for track in self._active_tracks:
            best_iou = 0
            best_idx = -1
            
            for i, det in enumerate(current_detections):
                if i in matched_indices:
                    continue
                iou = self._calculate_iou(track["detection"].bbox, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            
            if best_iou > 0.3:
                # Match found
                track["detection"] = current_detections[best_idx]
                track["age"] = 0
                track["hits"] += 1
                new_tracks.append(track)
                matched_indices.add(best_idx)
            else:
                # No match, age the track
                track["age"] += 1
                if track["age"] <= self.config.tracking_max_age_frames:
                    new_tracks.append(track)
        
        # Add new detections as tracks
        for i, det in enumerate(current_detections):
            if i not in matched_indices:
                self._next_track_id += 1
                new_tracks.append({
                    "id": self._next_track_id,
                    "detection": det,
                    "age": 0,
                    "hits": 1
                })
                if det.confidence > 0.8:
                    logger.info(f"Autonomous: [ALERT] Found high-confidence {det.class_name} (ID: {self._next_track_id})")

        self._active_tracks = new_tracks
        
        # Return only 'active' detections (those that are currently visible or surviving)
        final_detections = []
        for t in self._active_tracks:
            det = t["detection"]
            det.age = t["age"]
            final_detections.append(det)
        return final_detections

    @staticmethod
    def _calculate_iou(bbox1: Tuple[float, float, float, float], 
                      bbox2: Tuple[float, float, float, float]) -> float:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        union_area = (x2_1 - x1_1) * (y2_1 - y1_1) + \
                     (x2_2 - x1_2) * (y2_2 - y1_2) - inter_area
        
        return inter_area / union_area if union_area > 0 else 0

    def get_recommendation(self, status: Dict[str, any], current_mode: str) -> str:
        """Decides if we should override the current pipeline mode."""
        if not self.config.autonomy_enabled:
            return current_mode
        
        # If latency is critical, we might want to DOWNGRADE, but usually, 
        # we prioritize detection in SAR. 
        # If contrast is low, we UPGRADE to ESRGAN if possible.
        
        return current_mode # Placeholder for more complex state machine
