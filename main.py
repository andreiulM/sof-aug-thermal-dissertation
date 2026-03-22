from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from thermal_sar_pipeline.config import PipelineConfig
from thermal_sar_pipeline.pipeline import ThermalSARPipeline


class SyntheticThermalSource:
    """
    Generates 640x512 grayscale frames
    """

    def __init__(
        self,
        width: int = 640,
        height: int = 512,
        num_targets: int = 5,
        seed: int = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.num_targets = num_targets
        self.rng = np.random.RandomState(seed)
        self.frame_count = 0

        self._targets = []
        for _ in range(num_targets):
            self._targets.append({
                "x": self.rng.randint(30, width - 30),
                "y": self.rng.randint(30, height - 30),
                "size": self.rng.randint(10, 30),
                "intensity": self.rng.randint(180, 255),
                "dx": self.rng.uniform(-0.5, 0.5),
                "dy": self.rng.uniform(-0.5, 0.5),
            })

        y_coords = np.linspace(0, 1, height).reshape(-1, 1)
        self._bg_gradient = (80 + 40 * y_coords).astype(np.uint8)
        self._bg_gradient = np.broadcast_to(self._bg_gradient, (height, width)).copy()

    def read(self) -> tuple[bool, np.ndarray]:
        self.frame_count += 1

        noise = self.rng.normal(0, 8, (self.height, self.width)).astype(np.float32)
        frame = self._bg_gradient.astype(np.float32) + noise

        for target in self._targets:
            target["x"] += target["dx"]
            target["y"] += target["dy"]

            if target["x"] < 20 or target["x"] > self.width - 20:
                target["dx"] *= -1
            if target["y"] < 20 or target["y"] > self.height - 20:
                target["dy"] *= -1

            cx, cy = int(target["x"]), int(target["y"])
            sz = target["size"]
            intensity = target["intensity"]

            y_grid, x_grid = np.ogrid[
                max(0, cy - sz * 2):min(self.height, cy + sz * 2),
                max(0, cx - sz * 2):min(self.width, cx + sz * 2),
            ]
            dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
            sigma_sq = (sz / 2.0) ** 2
            blob = intensity * np.exp(-dist_sq / (2 * sigma_sq))

            y_start = max(0, cy - sz * 2)
            y_end = min(self.height, cy + sz * 2)
            x_start = max(0, cx - sz * 2)
            x_end = min(self.width, cx + sz * 2)

            frame[y_start:y_end, x_start:x_end] += blob.astype(np.float32)

        frame = np.clip(frame, 0, 255).astype(np.uint8)
        return True, frame

    def release(self) -> None:
        pass


def create_video_source(
    source_path: Optional[str],
    config: PipelineConfig,
) -> object:
    if source_path and Path(source_path).exists():
        logging.info("Opening video file: %s", source_path)
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            logging.error("Failed to open video: %s", source_path)
            sys.exit(1)
        return cap
    else:
        if source_path:
            logging.warning(
                "Video file not found: %s — falling back to synthetic frames.",
                source_path,
            )
        logging.info(
            "Using synthetic thermal source (%dx%d)",
            config.frame_width, config.frame_height,
        )
        return SyntheticThermalSource(
            width=config.frame_width,
            height=config.frame_height,
            num_targets=5,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thermal SAR Pipeline — UAV Search and Rescue Inference Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Path to IR video file (default: synthetic frames)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to YOLO weights (overrides config default)",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Disable GUI display (for server/CI environments)",
    )
    parser.add_argument(
        "--enhance-demo", action="store_true",
        help="Demonstrate Real-ESRGAN enhancement after main loop",
    )
    parser.add_argument(
        "--max-frames", type=int, default=300,
        help="Maximum frames to process (default: 300)",
    )
    parser.add_argument(
        "--gpu", type=int, default=None,
        help="CUDA device index (default: auto-detect)",
    )
    parser.add_argument(
        "--confidence", type=float, default=None,
        help="Detection confidence threshold (overrides config)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(name)-30s │ %(levelname)-7s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")

    config_kwargs = {}
    if args.model:
        config_kwargs["model_path"] = args.model
    if args.confidence is not None:
        config_kwargs["model_confidence"] = args.confidence
    if args.gpu is not None:
        config_kwargs["model_device"] = f"cuda:{args.gpu}"

    config = PipelineConfig(**config_kwargs)

    source = create_video_source(args.source, config)

    logger.info("=" * 60)
    logger.info("  THERMAL SAR PIPELINE — STARTING DEMO")
    logger.info("=" * 60)

    last_frame = None

    try:
        with ThermalSARPipeline(config) as pipeline:

            for frame_idx in range(args.max_frames):
                ret, frame = source.read()
                if not ret:
                    logger.info("Video source exhausted at frame %d.", frame_idx)
                    break

                result = pipeline.process_frame(frame)

                last_frame = frame

                if frame_idx % 10 == 0:
                    logger.info(str(result.metrics))

                if not args.headless:
                    display = result.annotated
                    if display.shape[1] < 800:
                        scale = 800 / display.shape[1]
                        display = cv2.resize(
                            display, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_NEAREST,
                        )

                    cv2.imshow(config.display_window_name, display)

                    key = cv2.waitKey(1) & 0xFF

                    if key in (ord("q"), 27):
                        logger.info("User requested quit at frame %d.", frame_idx)
                        break
                    elif key == ord("e"):
                        logger.info("Operator requested Real-ESRGAN enhancement...")
                        try:
                            enhanced, enh_latency = pipeline.enhance_frame(
                                frame,
                                output_path=f"enhanced_frame_{frame_idx:04d}.png",
                            )
                            logger.info(
                                "Enhancement complete: %dx%d → %dx%d in %.1f ms",
                                frame.shape[1], frame.shape[0],
                                enhanced.shape[1], enhanced.shape[0],
                                enh_latency,
                            )
                            cv2.imshow("Enhanced (Real-ESRGAN x2)", enhanced)
                        except RuntimeError as e:
                            logger.warning("Enhancement failed: %s", e)
                        except Exception as e:
                            logger.error("An unexpected error occurred during enhancement: %s", e)
                    elif key == ord("s"):
                        save_path = f"saved_frame_{frame_idx:04d}.png"
                        cv2.imwrite(save_path, result.annotated)
                        logger.info("Frame saved to: %s", save_path)
                    elif key == ord(" "):
                        logger.info("Paused. Press any key to resume...")
                        cv2.waitKey(0)


            if args.enhance_demo and last_frame is not None:
                logger.info("=" * 60)
                logger.info("  REAL-ESRGAN ENHANCEMENT DEMO")
                logger.info("=" * 60)

                try:
                    enhanced, enh_latency = pipeline.enhance_frame(
                        last_frame,
                        output_path="demo_enhanced_frame.png",
                    )
                    logger.info(
                        "Demo enhancement: %dx%d → %dx%d in %.1f ms",
                        last_frame.shape[1], last_frame.shape[0],
                        enhanced.shape[1], enhanced.shape[0],
                        enh_latency,
                    )

                    if not args.headless:
                        cv2.imshow("Enhanced (Real-ESRGAN x2)", enhanced)
                        logger.info("Press any key to close...")
                        cv2.waitKey(0)

                except Exception as e:
                    logger.warning("Real-ESRGAN demo skipped: %s", e)

    finally:
        source.release()
        logger.info("Demo complete.")


if __name__ == "__main__":
    main()
