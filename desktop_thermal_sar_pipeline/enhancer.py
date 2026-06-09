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

from desktop_thermal_sar_pipeline.config import PipelineConfig

logger = logging.getLogger(__name__)

_ESRGAN_AVAILABLE = False
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    _ESRGAN_AVAILABLE = True
except Exception as e:
    logger.warning(f"Real-ESRGAN could not be loaded: {e}")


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
            output_shape = tuple(self.context.get_tensor_shape("output"))
            out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
            self.context.set_tensor_address("input", x.data_ptr())
            self.context.set_tensor_address("output", out.data_ptr())
            self.context.execute_async_v3(0)
        else:
            self.context.set_binding_shape(self.input_idx, x.shape)
            output_shape = tuple(self.context.get_binding_shape(self.output_idx))
            out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
            bindings = [None, None]
            bindings[self.input_idx] = x.data_ptr()
            bindings[self.output_idx] = out.data_ptr()
            self.context.execute_v2(bindings)
        return out


class FrameEnhancer:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._upsampler: Optional[object] = None
        self._is_initialized: bool = False
        self._is_engine: bool = False
        self.resolved_model_path: Optional[str] = None

    @property
    def resolved_path(self) -> Optional[str]:
        return self.resolved_model_path

    def _initialize(self) -> None:
        if self.config.enhancer_type == "clahe":
            self._initialize_clahe()
        elif self.config.enhancer_type == "swinir":
            self._initialize_swinir()
        else:
            self._initialize_realesrgan()

    def _initialize_realesrgan(self) -> None:
        # Check if TensorRT engine exists first
        engine_search_names = [
            "RealESRGAN_x2plus.engine",
            f"RealESRGAN_x2plus_{self.config.frame_width}x{self.config.frame_height}.engine"
        ]
        
        engine_path = None
        if not getattr(self.config, "force_pytorch", False):
            for name in engine_search_names:
                paths = [
                    Path("desktop_engines/enhancers") / name,
                    Path("weights") / name
                ]
                for p in paths:
                    if p.exists():
                        engine_path = p
                        break
                if engine_path:
                    break
                
        if engine_path:
            try:
                logger.info("FrameEnhancer: Found Real-ESRGAN TensorRT engine at %s, loading...", engine_path)
                self._upsampler = TRTSwinIR(str(engine_path))
                self.resolved_model_path = str(Path(engine_path).absolute())
                self._is_engine = True
                self._is_initialized = True
                logger.info("FrameEnhancer: Real-ESRGAN TensorRT Engine loaded successfully.")
                return
            except Exception as trt_exc:
                logger.warning("FrameEnhancer: Failed to load Real-ESRGAN TensorRT engine (%s). Falling back to PyTorch...", trt_exc)

        if not _ESRGAN_AVAILABLE:
            raise RuntimeError(
                "Real-ESRGAN is not installed. "
                "Run: pip install realesrgan basicsr gfpgan"
            )

        logger.info("Initializing Real-ESRGAN (scale=x%d)...", self.config.sr_scale)

        # RealESRGAN_x2plus: 64 features, 23 RRDB blocks
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=self.config.sr_scale,
        )

        model_path = self._find_model_weights()
        self.resolved_model_path = str(Path(model_path).absolute())

        self._upsampler = RealESRGANer(
            scale=self.config.sr_scale,
            model_path=model_path,
            model=model,
            tile=self.config.esrgan_tile,
            tile_pad=10,
            pre_pad=0,
            half=self.config.esrgan_half,
            device=self.config.model_device,
        )

        self._is_engine = False
        self._is_initialized = True
        logger.info(
            "Real-ESRGAN initialized: scale=x%d, tile=%d, fp16=%s",
            self.config.sr_scale,
            self.config.esrgan_tile,
            self.config.esrgan_half,
        )

    def _initialize_clahe(self) -> None:
        clip = self.config.clahe_clip_limit
        grid = self.config.clahe_grid_size
        self._clahe = cv2.createCLAHE(
            clipLimit=clip, tileGridSize=(grid, grid)
        )
        self.resolved_model_path = "CLAHE (OpenCV)"
        self._is_initialized = True
        logger.info(
            "CLAHE initialized: clipLimit=%.1f, gridSize=%dx%d",
            clip, grid, grid,
        )

    def _initialize_swinir(self) -> None:
        logger.info("Initializing SwinIR (scale=x%d)...", self.config.sr_scale)
        
        # 1. Search for TensorRT engine file
        h, w = self.config.frame_height, self.config.frame_width
        engine_search_names = [
            f"swinir_thermal_e260_{w}x{h}.engine",
            "swinir_thermal_e260.engine",
            f"swinir_realsr_x2_{w}x{h}.engine",
            "swinir_realsr_x2.engine",
        ]
        engine_path = None
        if not getattr(self.config, "force_pytorch", False):
            for name in engine_search_names:
                paths = [
                    Path("desktop_engines/enhancers") / name,
                    Path("weights") / name
                ]
                for p in paths:
                    if p.exists():
                        engine_path = p
                        break
                if engine_path:
                    break

        if engine_path:
            try:
                logger.info("FrameEnhancer: Found SwinIR TensorRT engine at %s, loading...", engine_path)
                self._upsampler = TRTSwinIR(str(engine_path))
                self.resolved_model_path = str(Path(engine_path).absolute())
                self._is_engine = True
                self._is_initialized = True
                logger.info("FrameEnhancer: SwinIR TensorRT Engine loaded successfully.")
                return
            except Exception as trt_exc:
                logger.warning("FrameEnhancer: Failed to load SwinIR TensorRT engine (%s). Falling back to PyTorch...", trt_exc)

        # 2. PyTorch .pth Fallback
        try:
            from jetson_pipeline.swinir_arch import SwinIR
        except ImportError:
            raise RuntimeError("Could not import SwinIR from jetson_pipeline.swinir_arch")

        device = torch.device(self.config.model_device)
        model = SwinIR(
            upscale=self.config.sr_scale,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6],
            embed_dim=60,
            num_heads=[6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="pixelshuffledirect",
            resi_connection="1conv",
        )

        model_filename = "swinir_realsr_x2.pth"
        search_paths = [
            Path("weights") / "swinir_thermal_e260.pth",
            Path("weights") / model_filename,
            Path("weights") / "002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth",
        ]

        model_path = None
        for path in search_paths:
            if path.exists():
                model_path = path
                break

        if not model_path:
            raise FileNotFoundError(
                f"SwinIR weights not found locally. "
                f"Place 002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth in ./weights/"
            )

        checkpoint = torch.load(model_path, map_location="cpu")
        if "params_ema" in checkpoint:
            state_dict = checkpoint["params_ema"]
        elif "params" in checkpoint:
            state_dict = checkpoint["params"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        model.load_state_dict(state_dict, strict=True)
        self.resolved_model_path = str(Path(model_path).absolute())
        model.eval()
        model.to(device)

        if self.config.half_precision and device.type == "cuda":
            model = model.half()

        self._upsampler = model
        self._is_engine = False
        self._is_initialized = True
        logger.info(
            "SwinIR initialized: scale=x%d, fp16=%s",
            self.config.sr_scale,
            self.config.half_precision and device.type == "cuda",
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

        if self.config.enhancer_type == "clahe":
            enhanced, latency_ms = self._enhance_clahe(frame)
        elif self.config.enhancer_type == "swinir":
            enhanced, latency_ms = self._enhance_swinir(frame)
        else:
            enhanced, latency_ms = self._enhance_realesrgan(frame)

        if output_path:
            cv2.imwrite(output_path, enhanced)
            logger.info("Enhanced frame saved to: %s", output_path)

        return enhanced, latency_ms

    def _enhance_realesrgan(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        if self._is_engine:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
            
            device = torch.device(self.config.model_device)
            tensor = tensor.to(device)

            if torch.cuda.is_available():
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                with torch.no_grad():
                    out = self._upsampler(tensor)
                end_event.record()
                torch.cuda.synchronize()
                latency_ms = start_event.elapsed_time(end_event)
            else:
                t0 = time.perf_counter()
                with torch.no_grad():
                    out = self._upsampler(tensor)
                latency_ms = (time.perf_counter() - t0) * 1000.0

            out = out.squeeze(0).float().clamp(0.0, 1.0)
            out_np = (out.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            enhanced = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

            logger.info(
                "Real-ESRGAN TRT enhanced: %dx%d -> %dx%d in %.1f ms",
                frame.shape[1], frame.shape[0],
                enhanced.shape[1], enhanced.shape[0],
                latency_ms,
            )
            return enhanced, latency_ms

        frame_bgr = frame  # Input is now already 3CH BGR

        if torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            enhanced, _ = self._upsampler.enhance(frame_bgr, outscale=self.config.sr_scale)
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
        else:
            t0 = time.perf_counter()
            enhanced, _ = self._upsampler.enhance(frame_bgr, outscale=self.config.sr_scale)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        logger.info(
            "Real-ESRGAN enhanced: %dx%d -> %dx%d in %.1f ms",
            frame_bgr.shape[1], frame_bgr.shape[0],
            enhanced.shape[1], enhanced.shape[0],
            latency_ms,
        )
        return enhanced, latency_ms

    def _enhance_swinir(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        
        device = torch.device(self.config.model_device)
        tensor = tensor.to(device)

        if self.config.half_precision and device.type == "cuda" and not self._is_engine:
            tensor = tensor.half()

        if torch.cuda.is_available():
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.no_grad():
                out = self._upsampler(tensor)
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self._upsampler(tensor)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        out = out.squeeze(0).float().clamp(0.0, 1.0)
        out_np = (out.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
        enhanced = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        logger.info(
            "SwinIR enhanced: %dx%d -> %dx%d in %.1f ms",
            frame.shape[1], frame.shape[0],
            enhanced.shape[1], enhanced.shape[0],
            latency_ms,
        )
        return enhanced, latency_ms

    @property
    def is_available(self) -> bool:
        if self.config.enhancer_type in ("swinir", "clahe"):
            return True
        return _ESRGAN_AVAILABLE

    def release(self) -> None:
        if self._upsampler is not None:
            del self._upsampler
            self._upsampler = None
            self._is_initialized = False

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            logger.info("Enhancer resources released.")

        if hasattr(self, "_clahe") and self._clahe is not None:
            self._clahe = None
            self._is_initialized = False
            logger.info("CLAHE enhancer released.")

    def _enhance_clahe(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Apply CLAHE on the L channel of LAB color space.

        This boosts local contrast of thermal heat signatures without
        changing image dimensions or hallucinating RGB textures.
        """
        t0 = time.perf_counter()

        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = self._clahe.apply(l_ch)
        enhanced = cv2.merge([l_ch, a_ch, b_ch])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "CLAHE enhanced: %dx%d in %.2f ms",
            frame.shape[1], frame.shape[0], latency_ms,
        )
        return enhanced, latency_ms
