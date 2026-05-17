import logging
from typing import List, Tuple
import numpy as np
import torch
import torchvision
from jetson_pipeline.core import PipelineConfigLite, Detection

logger = logging.getLogger(__name__)

class MicroSlicer:
    def __init__(self, config: PipelineConfigLite, model):
        self.config = config
        self.model = model
        self._cached_slices = None
        self._last_h = 0
        self._last_w = 0
        self._class_names = None
        
    def _get_slice_bboxes(self, image_h: int, image_w: int) -> List[Tuple[int, int, int, int]]:
        if self._cached_slices is not None and image_h == self._last_h and image_w == self._last_w:
            return self._cached_slices
            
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
            
        self._cached_slices = bboxes
        self._last_h = image_h
        self._last_w = image_w
        return bboxes

    def detect_sahi(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        slice_bboxes = self._get_slice_bboxes(h, w)
        all_detections = []
        is_rtdetr = hasattr(self.model, "task") and "rtdetr" in str(self.model).lower()
        
        for i, (x1, y1, x2, y2) in enumerate(slice_bboxes):
            results = self.model(
                frame[y1:y2, x1:x2], 
                device=self.config.model_device, 
                conf=self.config.model_confidence,
                verbose=False
            )[0]
            if self._class_names is None:
                self._class_names = results.names
            
            if results.boxes is not None and len(results.boxes) > 0:
                data = results.boxes.data.cpu().numpy()
                for row in data:
                    conf = float(row[4])
                    cls_id = int(row[5])
                    if is_rtdetr or cls_id in self.config.target_class_ids:
                        mapped_id = 0 if is_rtdetr else cls_id
                        global_b = (row[0] + x1, row[1] + y1, row[2] + x1, row[3] + y1)
                        all_detections.append(Detection(
                            bbox=global_b,
                            confidence=conf,
                            class_id=mapped_id,
                            class_name=self._class_names[mapped_id] if mapped_id in self._class_names else "person"
                        ))
        
        if not all_detections:
            return []
            
        if not all_detections:
            return []
            
        return self._apply_nms(all_detections)

    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        if not detections:
            return []
        boxes_tensor = torch.tensor([d.bbox for d in detections], dtype=torch.float32)
        scores_tensor = torch.tensor([d.confidence for d in detections], dtype=torch.float32)
        keep_indices = torchvision.ops.nms(
            boxes_tensor, 
            scores_tensor, 
            iou_threshold=self.config.model_iou_threshold
        )
        return [detections[i] for i in keep_indices.tolist()]

    def merge_results(self, std_dets: List[Detection], sahi_dets: List[Detection]) -> List[Detection]:
        """
        Merges standard and SAHI detections, applying a final NMS pass.
        This prevents SAHI from 'overwriting' valid large-scale detections.
        """
        combined = std_dets + sahi_dets
        if not combined:
            return []
        return self._apply_nms(combined)

    def detect_standard(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(
            frame, 
            device=self.config.model_device, 
            conf=self.config.model_confidence,
            verbose=False
        )[0]
        if self._class_names is None:
            self._class_names = results.names
            
        dets = []
        is_rtdetr = hasattr(self.model, "task") and "rtdetr" in str(self.model).lower()
        if results.boxes is not None and len(results.boxes) > 0:
            data = results.boxes.data.cpu().numpy()
            for row in data:
                conf = float(row[4])
                cls_id = int(row[5])
                if is_rtdetr or cls_id in self.config.target_class_ids:
                    mapped_id = 0 if is_rtdetr else cls_id
                    dets.append(Detection(
                        bbox=(row[0], row[1], row[2], row[3]),
                        confidence=conf,
                        class_id=mapped_id,
                        class_name=self._class_names[mapped_id] if mapped_id in self._class_names else "person"
                    ))
        return dets
