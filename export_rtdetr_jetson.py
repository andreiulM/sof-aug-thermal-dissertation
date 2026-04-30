import os
import logging
from ultralytics import RTDETR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rtdetr_exporter")

def export_all_rtdetr(base_dir="runs/detect"):
    if not os.path.exists(base_dir):
        logger.error("Directory %s not found", base_dir)
        return

    for root, dirs, _ in os.walk(base_dir):
        for d in dirs:
            if "rtdetr" in d.lower():
                weights_path = os.path.join(root, d, "weights", "best.pt")
                if os.path.exists(weights_path):
                    logger.info("Exporting: %s", weights_path)
                    try:
                        model = RTDETR(weights_path)
                        model.export(
                            format="engine",
                            half=True,
                            simplify=True,
                            device=0,
                            workspace=4
                        )
                    except Exception as e:
                        logger.error("Failed to export %s: %s", weights_path, e)

if __name__ == "__main__":
    export_all_rtdetr()
