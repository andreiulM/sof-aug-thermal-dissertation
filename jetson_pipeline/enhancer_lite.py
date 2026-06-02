import logging
import os
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from jetson_pipeline.core import PipelineConfigLite

logger = logging.getLogger(__name__)


class TRTSwinIR:
    """
    TensorRT engine wrapper for SwinIR execution using PyTorch zero-copy CUDA memory.
    Supports both TensorRT 8.x/9.x and TensorRT 10.x.
    """
    def __init__(self, engine_path: str):
        import tensorrt as trt
        import torch

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
            
        self.context = self.engine.create_execution_context()
        self.is_trt10 = not hasattr(self.engine, "get_binding_index")
        
        if not self.is_trt10:
            self.input_idx = self.engine.get_binding_index("input")
            self.output_idx = self.engine.get_binding_index("output")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        import torch
        if self.is_trt10:
            self.context.set_input_shape("input", x.shape)
            output_shape = self.context.get_tensor_shape("output")
            out = torch.empty(tuple(output_shape), dtype=x.dtype, device=x.device)
            self.context.set_tensor_address("input", x.data_ptr())
            self.context.set_tensor_address("output", out.data_ptr())
            self.context.execute_async_v3(0)
        else:
            self.context.set_binding_shape(self.input_idx, x.shape)
            output_shape = self.context.get_binding_shape(self.output_idx)
            out = torch.empty(tuple(output_shape), dtype=x.dtype, device=x.device)
            bindings = [None, None]
            bindings[self.input_idx] = x.data_ptr()
            bindings[self.output_idx] = out.data_ptr()
            self.context.execute_v2(bindings)
        return out


class EnhancerLite:
    """
    Image super-resolution enhancer for the Jetson pipeline.

    Supported backends (selected via config.sr_method):
      - "swinir"  : SwinIR-Light x2 (TensorRT engine or fallback PyTorch)
      - "dnn"     : OpenCV DNN SuperRes (ESPCN x2, requires ESPCN_x2.pb weight)
      - "bicubic" : OpenCV bicubic resize (always available, zero-dependency fallback)
    """

    def __init__(self, config: PipelineConfigLite):
        self.config = config
        self.scale = config.sr_scale
        self.method = config.sr_method  # "swinir" | "dnn" | "bicubic"
        self.sr = None             # OpenCV DNN handle
        self._swinir = None        # SwinIR model handle (PyTorch or TRT)
        self._swinir_device = None  # torch.device used for SwinIR
        self._is_engine = False     # Flag for TensorRT engine mode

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
        """Load SwinIR-Light model. Checks for a TensorRT engine first, then falls back to PyTorch .pth."""
        try:
            import torch

            # 1. Search for TensorRT engine file
            h, w = self.config.frame_height, self.config.frame_width
            engine_search_names = [
                f"swinir_thermal_e260_{w}x{h}.engine",
                "swinir_thermal_e260.engine",
                f"swinir_realsr_x2_{w}x{h}.engine",
                "swinir_realsr_x2.engine",
            ]
            engine_path = None
            for name in engine_search_names:
                path = os.path.join("weights", name)
                if os.path.exists(path):
                    engine_path = path
                    break

            if engine_path:
                try:
                    logger.info("EnhancerLite: Found SwinIR TensorRT engine at %s, loading...", engine_path)
                    self._swinir = TRTSwinIR(engine_path)
                    self._swinir_device = torch.device("cuda")
                    self._is_engine = True
                    logger.info("EnhancerLite: SwinIR TensorRT Engine loaded successfully.")
                    return
                except Exception as trt_exc:
                    logger.warning("EnhancerLite: Failed to load SwinIR TensorRT engine (%s). Falling back to PyTorch...", trt_exc)

            # 2. PyTorch .pth Fallback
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

            if device.type == "cuda":
                model = model.half()

            self._swinir = model
            self._swinir_device = device
            self._is_engine = False
            logger.info(
                "EnhancerLite: SwinIR-Light x2 PyTorch loaded on %s%s",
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

        if self._swinir_device.type == "cuda" and not self._is_engine:
            tensor = tensor.half()

        with torch.no_grad():
            out = self._swinir(tensor)

        # Clamp, convert back to uint8 BGR
        out = out.squeeze(0).float().clamp(0.0, 1.0)
        out_np = (out.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        enhanced = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
        return enhanced

