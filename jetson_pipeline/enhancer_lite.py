import logging
import cv2
import numpy as np
import os
import time
from typing import Tuple

from jetson_pipeline.core import PipelineConfigLite

logger = logging.getLogger(__name__)

class EnhancerLite:
    def __init__(self, config: PipelineConfigLite):
        self.config = config
        self.scale = config.esrgan_scale
        self.method = config.esrgan_method
        self.sr = None
        
        if self.method == "dnn":
            try:
                from cv2 import dnn_superres
                self.sr = dnn_superres.DnnSuperResImpl_create()
                model_path = "weights/ESPCN_x2.pb" 
                if os.path.exists(model_path):
                    self.sr.readModel(model_path)
                    self.sr.setModel("espcn", self.scale)
                    logger.info("Initialized OpenCV DNN SuperRes (ESPCN x2)")
                else:
                    logger.warning(f"DNN Model {model_path} not found. Falling back to Bicubic.")
                    self.method = "bicubic"
            except ImportError:
                logger.warning("opencv-contrib-python not found. Falling back to Bicubic.")
                self.method = "bicubic"

        if self.method == "bicubic":
            logger.info(f"Initialized OpenCV Interpolation Enhancer (Scale: x{self.scale})")

    def enhance(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.time()
        
        if self.method == "dnn" and self.sr is not None:
            enhanced = self.sr.upsample(frame)
        else:
            h, w = frame.shape[:2]
            enhanced = cv2.resize(
                frame, 
                (w * self.scale, h * self.scale), 
                interpolation=cv2.INTER_CUBIC
            )
            
        latency_ms = (time.time() - t0) * 1000.0
        return enhanced, latency_ms
