import os
import sys
import types
from pathlib import Path
import torch
import torch.nn as nn

# Ensure workspace root is in python path
sys.path.append(str(Path(__file__).parent.absolute()))

from jetson_pipeline.swinir_arch import SwinIR

def onnx_friendly_forward(self, x):
    """
    ONNX-compatible forward pass for SwinIR.
    Casts mean locally rather than modifying self.mean (which breaks trace).
    Uses a standard crop to retrieve the exact upscaled dimensions.
    """
    H, W = x.shape[2], x.shape[3]
    x = self.check_image_size(x)
    
    # Cast mean locally instead of in-place type_as assignment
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


def export_pytorch_to_onnx(weights_path: Path, onnx_path: Path, width: int = 640, height: int = 512, scale: int = 2):
    """
    Loads PyTorch SwinIR weights and exports the model to ONNX format.
    """
    print(f"[*] Loading PyTorch SwinIR model with scale=x{scale}...")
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

    # Monkeypatch the forward method to be ONNX compatible
    model.forward = types.MethodType(onnx_friendly_forward, model)

    print(f"[*] Creating dummy input of shape (1, 3, {height}, {width})...")
    dummy_input = torch.randn(1, 3, height, width, dtype=torch.float32)

    print(f"[*] Exporting to ONNX: {onnx_path}...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        opset_version=14,  # Opsets 12-16 are widely compatible with TensorRT
        input_names=["input"],
        output_names=["output"],
        # Fixed shape yields maximum compilation optimization in TensorRT.
        # But we can allow batch size to be dynamic if required.
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )
    print(f"[+] ONNX export complete: {onnx_path}")


def compile_onnx_to_tensorrt(onnx_path: Path, engine_path: Path, use_fp16: bool = True):
    """
    Parses the ONNX model and builds a TensorRT engine using the python API.
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("[!] TensorRT python package is not installed.")
        print("[!] You can compile the ONNX model using the 'trtexec' CLI tool instead:")
        print(f"    trtexec --onnx={onnx_path} --saveEngine={engine_path} {'--fp16' if use_fp16 else ''}")
        return False

    print(f"[*] Initializing TensorRT Logger and Builder...")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    
    # 1. Create builder config
    config = builder.create_builder_config()
    
    # Set workspace size limit (e.g. 4GB)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 6 * 1024 * 1024 * 1024)
    
    # Set precision (FP16 is highly recommended)
    if use_fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[+] FP16 precision enabled.")
        else:
            print("[!] Warning: Platform does not support fast FP16. Falling back to FP32.")

    # 2. Parse ONNX network
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    print(f"[*] Parsing ONNX file: {onnx_path}")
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

    # 3. Handle dynamic batching profiles
    profile = builder.create_optimization_profile()
    # Input name must match ONNX input name
    input_name = network.get_input(0).name
    
    # Retrieve the shape of the dummy input from ONNX (channels, height, width)
    input_shape = network.get_input(0).shape
    h, w = input_shape[2], input_shape[3]
    
    # Set profile shapes: min, opt, max
    # Standard batch size is 1, but we can set max_batch to 4 or 8 if we do batched inference
    profile.set_shape(input_name, (1, 3, h, w), (1, 3, h, w), (8, 3, h, w))
    config.add_optimization_profile(profile)

    # 4. Build and serialize the engine
    print(f"[*] Building and optimizing engine (this might take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("[X] Engine compilation failed.")
        return False
        
    print(f"[*] Saving serialized engine to: {engine_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
        
    print(f"[+] Engine compilation complete: {engine_path}")
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Export PyTorch SwinIR weights to TensorRT Engine format.")
    parser.add_argument("--weights", type=str, default="weights/swinir_thermal_e260.pth", help="Path to PyTorch .pth weights")
    parser.add_argument("--width", type=int, default=640, help="Expected input width (default: 640)")
    parser.add_argument("--height", type=int, default=512, help="Expected input height (default: 512)")
    parser.add_argument("--scale", type=int, default=2, help="SwinIR upscaling factor (default: 2)")
    parser.add_argument("--fp16", action="store_true", default=True, help="Compile engine using FP16 precision (default: True)")
    parser.add_argument("--no-fp16", action="store_false", dest="fp16", help="Disable FP16 and build FP32 engine")
    parser.add_argument("--output-dir", type=str, default="desktop_engines", help="Output directory for ONNX and Engine files")

    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[X] Weights file not found: {weights_path}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_name = weights_path.stem
    onnx_path = output_dir / f"{base_name}_{args.width}x{args.height}.onnx"
    engine_path = output_dir / f"{base_name}_{args.width}x{args.height}.engine"

    # Step 1: Export PyTorch to ONNX
    export_pytorch_to_onnx(
        weights_path=weights_path,
        onnx_path=onnx_path,
        width=args.width,
        height=args.height,
        scale=args.scale
    )

    # Step 2: Compile ONNX to TensorRT
    success = compile_onnx_to_tensorrt(
        onnx_path=onnx_path,
        engine_path=engine_path,
        use_fp16=args.fp16
    )
    
    if success:
        print("\n[🎉] Done! SwinIR is ready for deployment in TensorRT engine format.")
    else:
        print("\n[!] PyTorch exported to ONNX successfully, but TensorRT compilation was skipped or failed.")
