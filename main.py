from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.pipeline import ThermalSARPipeline


def create_video_source(
    source_path: Optional[str],
    config: PipelineConfig,
) -> object:
    if not source_path:
        logging.error("No video source provided! Provide a path using --source.")
        sys.exit(1)
        
    if not Path(source_path).exists():
        logging.error("Failed to open video. File does not exist: %s", source_path)
        sys.exit(1)

    logging.info("Opening video file: %s", source_path)
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        logging.error("Failed to open video stream: %s", source_path)
        sys.exit(1)
        
    return cap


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
    parser.add_argument(
        "--esrgan", action="store_true",
        help="Enable automatic ESRGAN enhancement for small objects",
    )
    parser.add_argument(
        "--sahi-only", action="store_true",
        help="Force SAHI processing for every frame",
    )
    parser.add_argument(
        "--no-sahi", action="store_true",
        help="Disable SAHI (standard inference only)",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Frame processing stride (default: 1, e.g. 2 to process every 2nd frame)",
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
    
    if args.esrgan:
        config_kwargs["sr_auto_enhance"] = True
    
    if args.sahi_only:
        # Force SAHI by setting trigger to a huge value
        config_kwargs["sahi_trigger_size_px"] = 9999
    elif args.no_sahi:
        # Disable SAHI by setting trigger to 0
        config_kwargs["sahi_trigger_size_px"] = 0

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
                
                # Skip frames based on stride to optimize FPS
                if frame_idx % args.stride != 0:
                    continue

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
                                "Enhancement complete: %dx%d -> %dx%d in %.1f ms",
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
                        "Demo enhancement: %dx%d -> %dx%d in %.1f ms",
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
