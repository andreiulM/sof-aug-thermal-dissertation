import logging
from typing import List, Tuple
import numpy as np
import cv2
from rpi_pipeline.config import PipelineConfigRPi
from rpi_pipeline.core import Detection

logger = logging.getLogger(__name__)


class MicroSlicer:
    def __init__(self, config: PipelineConfigRPi, model):
        self.config = config
        self.model = model

    def _get_slice_bboxes(
        self, image_h: int, image_w: int
    ) -> List[Tuple[int, int, int, int]]:
        slice_h = self.config.slice_height
        slice_w = self.config.slice_width
        step_h = int(slice_h * (1 - self.config.overlap_ratio))
        step_w = int(slice_w * (1 - self.config.overlap_ratio))

        bboxes = []
        y = 0
        while y < image_h:
            x = 0
            while x < image_w:
                x_max = min(x + slice_w, image_w)
                y_max = min(y + slice_h, image_h)
                x_min = max(0, x_max - slice_w)
                y_min = max(0, y_max - slice_h)
                bboxes.append((x_min, y_min, x_max, y_max))
                if x + slice_w >= image_w:
                    break
                x += step_w
            if y + slice_h >= image_h:
                break
            y += step_h
        return bboxes

    def detect_sahi(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        slice_bboxes = self._get_slice_bboxes(h, w)
        all_detections = []

        for x1, y1, x2, y2 in slice_bboxes:
            crop = frame[y1:y2, x1:x2]
            results = self.model(crop, device=self.config.model_device, verbose=False)[
                0
            ]
            for box in results.boxes:
                b = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                if cls_id in self.config.target_class_ids:
                    global_b = (b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1)
                    all_detections.append(
                        Detection(
                            bbox=global_b,
                            confidence=conf,
                            class_id=cls_id,
                            class_name=results.names[cls_id],
                        )
                    )

        if not all_detections:
            return []

        boxes = [
            [d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]]
            for d in all_detections
        ]
        scores = [d.confidence for d in all_detections]

        keep_indices = cv2.dnn.NMSBoxes(
            boxes,
            scores,
            score_threshold=self.config.model_confidence,
            nms_threshold=self.config.model_iou_threshold,
        )

        if len(keep_indices) == 0:
            return []

        return [all_detections[i] for i in np.array(keep_indices).flatten()]

    def detect_standard(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, device=self.config.model_device, verbose=False)[0]
        dets = []
        for box in results.boxes:
            b = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            if cls_id in self.config.target_class_ids:
                dets.append(
                    Detection(
                        bbox=(b[0], b[1], b[2], b[3]),
                        confidence=conf,
                        class_id=cls_id,
                        class_name=results.names[cls_id],
                    )
                )
        return dets
