import logging
import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from jetson_pipeline.core import PipelineConfigLite

logger = logging.getLogger(__name__)


class EnhancerLite:
    """
    Image super-resolution enhancer for the Jetson pipeline.

    Supported backends (selected via config.sr_method):
      - "swinir"  : SwinIR-Light x2 (self-contained PyTorch, no basicsr needed)
      - "dnn"     : OpenCV DNN SuperRes (ESPCN x2, requires ESPCN_x2.pb weight)
      - "bicubic" : OpenCV bicubic resize (always available, zero-dependency fallback)

    SwinIR weights expected at: weights/swinir_realsr_x2.pth
    Download from:
      https://github.com/JingyunLiang/SwinIR/releases
      File: 002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth
    """

    def __init__(self, config: PipelineConfigLite):
        self.config = config
        self.scale = config.sr_scale
        self.method = config.sr_method  # "swinir" | "dnn" | "bicubic"
        self.sr = None             # OpenCV DNN handle
        self._swinir = None        # SwinIR model handle
        self._swinir_device = None  # torch.device used for SwinIR

        if self.method == "swinir":
            self._init_swinir()
        elif self.method == "dnn":
            self._init_dnn()

        if self.method == "bicubic":
            logger.info(
                "EnhancerLite: Bicubic interpolation (scale x%d)", self.scale
            )

    # ------------------------------------------------------------------
    # Initializers
    # ------------------------------------------------------------------

    def _init_swinir(self):
        """Load SwinIR-Light model. Raises FileNotFoundError on missing weights."""
        try:
            import torch
            from jetson_pipeline.swinir_arch import build_swinir_light_x2

            search_paths = [
                os.path.join("weights", "swinir_thermal_e260.pth"),
                os.path.join("weights", "swinir_realsr_x2.pth"),
                os.path.join("weights", "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth")
            ]
            weight_path = None
            for path in search_paths:
                if os.path.exists(path):
                    weight_path = path
                    break

            if not weight_path:
                raise FileNotFoundError(
                    "SwinIR weights not found locally in weights/ folder. "
                    "Download from: https://github.com/JingyunLiang/SwinIR/releases "
                    "(002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth)"
                )

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = build_swinir_light_x2()

            # Load pretrained weights — handle both raw state-dict and
            # wrapped checkpoints from the official SwinIR release
            checkpoint = torch.load(weight_path, map_location=device)
            if "params_ema" in checkpoint:
                state_dict = checkpoint["params_ema"]
            elif "params" in checkpoint:
                state_dict = checkpoint["params"]
            elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint

            model.load_state_dict(state_dict, strict=True)
            model.eval()
            model.to(device)

            # Use half precision on CUDA for faster Jetson inference
            if device.type == "cuda":
                model = model.half()

            self._swinir = model
            self._swinir_device = device
            logger.info(
                "EnhancerLite: SwinIR-Light x2 loaded on %s%s",
                device,
                " (FP16)" if device.type == "cuda" else " (FP32)",
            )

        except Exception as exc:  # pylint: disable=broad-except
            logger.error(
                "EnhancerLite: SwinIR init failed: %s", exc
            )
            raise

    def _init_dnn(self):
        """Load OpenCV DNN SuperRes (ESPCN). Raises FileNotFoundError on missing weights."""
        try:
            from cv2 import dnn_superres  # type: ignore

            self.sr = dnn_superres.DnnSuperResImpl_create()
            model_path = os.path.join("weights", "ESPCN_x2.pb")
            if os.path.exists(model_path):
                self.sr.readModel(model_path)
                self.sr.setModel("espcn", self.scale)
                logger.info("EnhancerLite: OpenCV DNN SuperRes (ESPCN x2)")
            else:
                raise FileNotFoundError(
                    f"DNN ESPCN model weights not found at '{model_path}'. "
                    "Please download them and place them in the weights/ folder."
                )
        except (ImportError, AttributeError) as exc:
            logger.error(
                "EnhancerLite: opencv-contrib-python (dnn_superres) not available: %s", exc
            )
            raise

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def enhance(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Upscale frame by self.scale. Returns (enhanced_bgr, latency_ms)."""
        t0 = time.time()

        if self.method == "swinir" and self._swinir is not None:
            enhanced = self._enhance_swinir(frame)
        elif self.method == "dnn" and self.sr is not None:
            enhanced = self.sr.upsample(frame)
        else:
            h, w = frame.shape[:2]
            enhanced = cv2.resize(
                frame,
                (w * self.scale, h * self.scale),
                interpolation=cv2.INTER_CUBIC,
            )

        latency_ms = (time.time() - t0) * 1000.0
        return enhanced, latency_ms

    def _enhance_swinir(self, frame: np.ndarray) -> np.ndarray:
        """Run SwinIR inference on a single BGR uint8 frame."""
        import torch

        # BGR uint8 → RGB float32 [0, 1] → tensor (1, C, H, W)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        tensor = tensor.to(self._swinir_device)

        if self._swinir_device.type == "cuda":
            tensor = tensor.half()

        with torch.no_grad():
            out = self._swinir(tensor)

        # Clamp, convert back to uint8 BGR
        out = out.squeeze(0).float().clamp(0.0, 1.0)
        out_np = (out.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        enhanced = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
        return enhanced
