import logging
import time
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

# --- Monkeypatch for BasicSR/Torchvision compatibility ---
try:
    import torchvision
    if not hasattr(torchvision.transforms, 'functional_tensor'):
        import torchvision.transforms.functional as F
        sys.modules['torchvision.transforms.functional_tensor'] = sys.modules['torchvision.transforms.functional']
except ImportError:
    pass

from thermal_sar_pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)

_ESRGAN_AVAILABLE = False
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    _ESRGAN_AVAILABLE = True
except Exception as e:
    logger.warning(f"Real-ESRGAN could not be loaded: {e}")


class FrameEnhancer:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._upsampler: Optional[object] = None
        self._is_initialized: bool = False

    def _initialize(self) -> None:
        if not _ESRGAN_AVAILABLE:
            raise RuntimeError(
                "Real-ESRGAN is not installed. "
                "Run: pip install realesrgan basicsr gfpgan"
            )

        logger.info("Initializing Real-ESRGAN (scale=x%d)...", self.config.esrgan_scale)

        # RealESRGAN_x2plus: 64 features, 23 RRDB blocks
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=self.config.esrgan_scale,
        )

        model_path = self._find_model_weights()

        self._upsampler = RealESRGANer(
            scale=self.config.esrgan_scale,
            model_path=model_path,
            model=model,
            tile=self.config.esrgan_tile,
            tile_pad=10,
            pre_pad=0,
            half=self.config.esrgan_half,
            device=self.config.model_device,
        )

        self._is_initialized = True
        logger.info(
            "Real-ESRGAN initialized: scale=x%d, tile=%d, fp16=%s",
            self.config.esrgan_scale,
            self.config.esrgan_tile,
            self.config.esrgan_half,
        )

    def _find_model_weights(self) -> str:
        model_filename = f"{self.config.esrgan_model_name}.pth"
        search_paths = [
            Path("weights") / model_filename,
            Path.home() / ".cache" / "realesrgan" / model_filename,
        ]

        for path in search_paths:
            if path.exists():
                logger.info("Found ESRGAN weights: %s", path)
                return str(path)

        raise FileNotFoundError(
            f"ESRGAN weights not found locally. "
            f"Place {model_filename} in ./weights/ or ~/.cache/realesrgan/"
        )

    def enhance(
        self,
        frame: np.ndarray,
        output_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        if not self._is_initialized:
            self._initialize()

        if frame.ndim == 2:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame_bgr = cv2.cvtColor(frame.squeeze(2), cv2.COLOR_GRAY2BGR)
        else:
            frame_bgr = frame

        if torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            enhanced, _ = self._upsampler.enhance(frame_bgr, outscale=self.config.esrgan_scale)
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
        else:
            t0 = time.perf_counter()
            enhanced, _ = self._upsampler.enhance(frame_bgr, outscale=self.config.esrgan_scale)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        logger.info(
            "Frame enhanced: %dx%d → %dx%d in %.1f ms",
            frame_bgr.shape[1], frame_bgr.shape[0],
            enhanced.shape[1], enhanced.shape[0],
            latency_ms,
        )

        if output_path:
            cv2.imwrite(output_path, enhanced)
            logger.info("Enhanced frame saved to: %s", output_path)

        return enhanced, latency_ms

    @property
    def is_available(self) -> bool:
        return _ESRGAN_AVAILABLE

    def release(self) -> None:
        if self._upsampler is not None:
            del self._upsampler
            self._upsampler = None
            self._is_initialized = False

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Real-ESRGAN resources released.")
