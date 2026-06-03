import os
import sys
import types
from pathlib import Path
import torch

# Ensure workspace root is in python path
sys.path.append(str(Path(__file__).parent.absolute()))

from jetson_pipeline.swinir_arch import SwinIR

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
except ImportError:
    print("[!] basicsr is not installed. Real-ESRGAN export will fail.")
    RRDBNet = None


def onnx_friendly_forward_swinir(self, x):
    """
    ONNX-compatible forward pass for SwinIR.
    """
    H, W = x.shape[2], x.shape[3]
    x = self.check_image_size(x)
    
    mean = self.mean.to(x.dtype)
    x = (x - mean) * self.img_range

    x_first = self.conv_first(x)
    res = self.conv_after_body(self.forward_features(x_first)) + x_first

    if self.upsampler == "pixelshuffledirect":
        x = self.upsample(res)
    else:
        x = x + self.conv_last(res)

    x = x / self.img_range + mean
    return x[:, :, : H * self.upscale, : W * self.upscale]


def export_swinir_to_onnx(weights_path: Path, onnx_path: Path, width: int = 640, height: int = 512, scale: int = 2):
    print(f"\n--- Exporting SwinIR (scale=x{scale}) ---")
    print(f"[*] Loading PyTorch SwinIR model...")
    model = SwinIR(
        upscale=scale,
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

    print(f"[*] Loading weights from: {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu")
    if "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
    elif "params" in checkpoint:
        state_dict = checkpoint["params"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    model.forward = types.MethodType(onnx_friendly_forward_swinir, model)

    print(f"[*] Creating dummy input of shape (1, 3, {height}, {width})...")
    dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)

    print(f"[*] Exporting to ONNX: {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=14,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "output": {0: "batch_size", 2: "height", 3: "width"}
        }
    )
    print(f"[+] ONNX export complete: {onnx_path}")


def export_realesrgan_to_onnx(weights_path: Path, onnx_path: Path, width: int = 512, height: int = 512, scale: int = 2):
    print(f"\n--- Exporting Real-ESRGAN (scale=x{scale}) ---")
    if RRDBNet is None:
        print("[X] Skipping Real-ESRGAN export (basicsr not available).")
        return

    print(f"[*] Loading PyTorch Real-ESRGAN model...")
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=scale,
    )

    print(f"[*] Loading weights from: {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu")
    if "params_ema" in checkpoint:
        state_dict = checkpoint["params_ema"]
    elif "params" in checkpoint:
        state_dict = checkpoint["params"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"[*] Creating dummy input of shape (1, 3, {height}, {width})...")
    dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)

    print(f"[*] Exporting to ONNX: {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=14,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "output": {0: "batch_size", 2: "height", 3: "width"}
        }
    )
    print(f"[+] ONNX export complete: {onnx_path}")


def compile_onnx_to_tensorrt(onnx_path: Path, engine_path: Path, use_fp16: bool = True, opt_h=512, opt_w=640, min_h=16, min_w=16, max_h=1024, max_w=1280):
    try:
        import tensorrt as trt
    except ImportError:
        print("[!] TensorRT python package is not installed.")
        print(f"[!] Please compile manually using trtexec:")
        print(f"    trtexec --onnx={onnx_path} --saveEngine={engine_path} --minShapes=input:1x3x{min_h}x{min_w} --optShapes=input:1x3x{opt_h}x{opt_w} --maxShapes=input:1x3x{max_h}x{max_w} {'--fp16' if use_fp16 else ''}")
        return False

    print(f"\n--- Compiling TensorRT Engine for {onnx_path.stem} ---")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 * 1024 * 1024 * 1024)
    
    if use_fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[+] FP16 precision enabled.")
        else:
            print("[!] Warning: Platform does not support fast FP16. Falling back to FP32.")

    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    current_cwd = os.getcwd()
    try:
        os.chdir(onnx_path.parent)
        with open(onnx_path.name, "rb") as model_file:
            parsed = parser.parse(model_file.read())
    finally:
        os.chdir(current_cwd)
        
    if not parsed:
        print("[X] Failed to parse ONNX file.")
        for error in range(parser.num_errors):
            print(f"    Error {error}: {parser.get_error(error)}")
        return False

    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(input_name, (1, 3, min_h, min_w), (1, 3, opt_h, opt_w), (4, 3, max_h, max_w))
    config.add_optimization_profile(profile)

    print(f"[*] Building and optimizing engine (this might take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("[X] Engine compilation failed.")
        return False
        
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
        
    print(f"[+] Engine compilation complete: {engine_path}")
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export PyTorch Enhancers (SwinIR, Real-ESRGAN) to TensorRT Engine format.")
    parser.add_argument("--swinir-weights", type=str, default="weights/swinir_thermal_e260.pth", help="Path to PyTorch SwinIR weights")
    parser.add_argument("--esrgan-weights", type=str, default="weights/RealESRGAN_x2plus.pth", help="Path to PyTorch RealESRGAN weights")
    parser.add_argument("--output-dir", type=str, default="desktop_engines/enhancers", help="Output directory")
    parser.add_argument("--no-fp16", action="store_false", dest="fp16", help="Disable FP16 and build FP32 engine")
    parser.add_argument("--models", type=str, default="both", choices=["swinir", "esrgan", "both"], help="Which model to export")

    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.models in ["swinir", "both"]:
        weights = Path(args.swinir_weights)
        if weights.exists():
            onnx_path = output_dir / f"{weights.stem}.onnx"
            engine_path = output_dir / f"{weights.stem}.engine"
            export_swinir_to_onnx(weights, onnx_path, width=640, height=512)
            compile_onnx_to_tensorrt(
                onnx_path, engine_path, use_fp16=args.fp16,
                opt_h=512, opt_w=640, min_h=16, min_w=16, max_h=1024, max_w=1280
            )
        else:
            print(f"[X] SwinIR weights not found at: {weights}")

    if args.models in ["esrgan", "both"]:
        weights = Path(args.esrgan_weights)
        if weights.exists():
            onnx_path = output_dir / f"{weights.stem}.onnx"
            engine_path = output_dir / f"{weights.stem}.engine"
            export_realesrgan_to_onnx(weights, onnx_path, width=512, height=512)
            compile_onnx_to_tensorrt(
                onnx_path, engine_path, use_fp16=args.fp16,
                opt_h=512, opt_w=512, min_h=32, min_w=32, max_h=1024, max_w=1024
            )
        else:
            print(f"[X] Real-ESRGAN weights not found at: {weights}")
    
    print("\n[🎉] Desktop Model Export Script complete!")
