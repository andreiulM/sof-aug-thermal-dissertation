import tensorrt as trt
import argparse
import json
import os
import torch

def check_engine(engine_path):
    if not os.path.exists(engine_path):
        print(f"[ERROR] File not found: {engine_path}")
        return

    print(f"Loading TensorRT Engine: {engine_path}")
    
    # Initialize CUDA context to prevent segmentation faults during deserialization
    if torch.cuda.is_available():
        _ = torch.zeros(1).cuda()
    
    # Initialize TensorRT logger
    trt_logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(trt_logger, namespace="")
    
    # Deserialize the engine
    with open(engine_path, "rb") as f, trt.Runtime(trt_logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
        
        if not engine:
            print("[ERROR] Failed to load engine. Make sure it was compiled on this exact JetPack version and GPU architecture.")
            return

        print("\n=== Engine Summary ===")
        print(f"Engine Name: {engine.name}")
        print(f"Device Memory Size: {engine.device_memory_size / (1024*1024):.2f} MB")
        
        # Use the TensorRT 8.2+ Engine Inspector to read the exact layer precisions
        try:
            inspector = engine.create_engine_inspector()
            engine_info_json = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            
            info_dict = json.loads(engine_info_json)
            layers = info_dict.get("Layers", [])
            
            # Extract all unique precisions used across all compiled layers
            precisions = set()
            for layer in layers:
                if "Precision" in layer:
                    precisions.add(layer["Precision"])
                # Fallback if the JSON structure uses different casing
                elif "precision" in layer:
                    precisions.add(layer["precision"])
            
            print("\n=== Layer Precisions Detected ===")
            if not precisions:
                print("No precision data could be extracted from the engine inspector.")
                return

            for p in sorted(precisions):
                print(f" - {p}")
            
            print("\n=== Verdict ===")
            if "FP16" in precisions or "Half" in precisions:
                print("✅ YES! This engine uses FP16 Mixed Precision.")
            if "INT8" in precisions:
                print("✅ YES! This engine uses INT8 Quantization.")
            
            if len(precisions) == 1 and "FP32" in precisions:
                print("❌ NO! This engine is strictly FP32. It does not use mixed precision or INT8.")
                
        except AttributeError:
            print("[ERROR] Engine Inspector is not available in your TensorRT version.")
        except Exception as e:
            print(f"[ERROR] Failed to parse engine layers: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a TensorRT .engine file to see if it uses FP16/INT8.")
    parser.add_argument("engine_path", help="Path to the TensorRT .engine file")
    args = parser.parse_args()
    
    check_engine(args.engine_path)
