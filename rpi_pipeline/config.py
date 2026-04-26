from typing import Tuple

class PipelineConfigRPi:
    def __init__(self, **kwargs):
        self.frame_width: int = kwargs.get("frame_width", 640)
        self.frame_height: int = kwargs.get("frame_height", 512)
        self.model_path: str = kwargs.get("model_path", "yolo26s_ncnn_model")
        self.model_confidence: float = kwargs.get("model_confidence", 0.20)
        self.model_iou_threshold: float = kwargs.get("model_iou_threshold", 0.45)
        self.model_device: str = kwargs.get("model_device", "cpu")
        self.sahi_trigger_size_px: int = kwargs.get("sahi_trigger_size_px", 35)
        self.slice_width: int = kwargs.get("slice_width", 480)
        self.slice_height: int = kwargs.get("slice_height", 384)
        self.overlap_ratio: float = kwargs.get("overlap_ratio", 0.15)
        self.target_class_ids: Tuple[int, ...] = kwargs.get("target_class_ids", (0,))
        self.warmup_frames: int = kwargs.get("warmup_frames", 3)
