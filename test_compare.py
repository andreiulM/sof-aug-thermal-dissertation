import cv2
import glob
from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.micro_slicer import MicroSlicer
from desktop_thermal_sar_pipeline.sahi_processor import SAHIProcessor

test_images = glob.glob("wisard_dataset/test/images/*.jpg")
img_path = test_images[0]
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img_3ch = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

config = PipelineConfig(model_path="runs/detect/yolo26n_thermal_sar2/weights/best.pt")
config.model_confidence = 0.25

print(f"Testing on {img_path}")

print("--- SAHIProcessor ---")
sp = SAHIProcessor(config)
sp.initialize(config.model_path)
sp_dets = sp.detect_standard(img_3ch)
for d in sp_dets[:3]:
    print(d)

print("--- MicroSlicer ---")
ms = MicroSlicer(config)
ms.initialize(config.model_path)
ms_dets = ms.detect_standard(img_3ch)
for d in ms_dets[:3]:
    print(d)
