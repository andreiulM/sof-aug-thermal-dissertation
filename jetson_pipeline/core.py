from typing import Tuple

class Detection:
    def __init__(
        self,
        bbox: Tuple[float, float, float, float],
        confidence: float,
        class_id: int,
        class_name: str = "person",
        age: int = 0
    ):
        self.bbox = bbox
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
        self.age = age
        x1, y1, x2, y2 = self.bbox
        self.area_px = (x2 - x1) * (y2 - y1)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0,
        )

    def is_small_target(self, max_size: int = 30) -> bool:
        return max(self.width, self.height) <= max_size

class PipelineConfigLite:
    def __init__(self, **kwargs):
        self.frame_width: int = kwargs.get("frame_width", 640)
        self.frame_height: int = kwargs.get("frame_height", 512)
        self.model_path: str = kwargs.get("model_path", "yolo26s.engine")
        self.model_confidence: float = kwargs.get("model_confidence", 0.05)
        self.model_iou_threshold: float = kwargs.get("model_iou_threshold", 0.45)
        self.model_device: str = kwargs.get("model_device", "cuda:0")
        self.sahi_trigger_size_px: int = kwargs.get("sahi_trigger_size_px", 60)
        self.slice_width: int = kwargs.get("slice_width", 384)
        self.slice_height: int = kwargs.get("slice_height", 320)
        self.overlap_ratio: float = kwargs.get("overlap_ratio", 0.25)
        self.esrgan_auto_enhance: bool = kwargs.get("esrgan_auto_enhance", False)
        self.esrgan_trigger_size_px: int = kwargs.get("esrgan_trigger_size_px", 20)
        self.esrgan_scale: int = kwargs.get("esrgan_scale", 2)
        # esrgan_method selects the SR backend for EnhancerLite:
        #   "swinir"  – SwinIR-Light x2 (neural SR, requires swinir_realsr_x2.pth)
        #   "dnn"     – OpenCV ESPCN (requires ESPCN_x2.pb)
        #   "bicubic" – OpenCV INTER_CUBIC (zero-dependency fallback)
        self.esrgan_method: str = kwargs.get("esrgan_method", "bicubic")
        self.target_class_ids: Tuple[int, ...] = kwargs.get("target_class_ids", (0,))
        self.warmup_frames: int = kwargs.get("warmup_frames", 5)
