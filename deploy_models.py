import os
import subprocess
import logging
import glob

# Configuration
REMOTE_USER = "amanta"
REMOTE_HOST = "agx-orin"
REMOTE_DIR = "~/trained_models_batched"
LOCAL_RUNS_DIR = "runs/detect"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("model_deployer")


def deploy_models():
    # 1. Ensure remote directory exists
    logger.info(f"Ensuring remote directory {REMOTE_DIR} exists on {REMOTE_HOST}...")
    try:
        subprocess.run(
            ["ssh", f"{REMOTE_USER}@{REMOTE_HOST}", f"mkdir -p {REMOTE_DIR}"],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to create remote directory: {e}")
        return

    # 2. Find all best.pt files
    # Typical path: runs/detect/<run_name>/weights/best.pt
    pattern = os.path.join(LOCAL_RUNS_DIR, "**/weights/best.pt")
    model_paths = glob.glob(pattern, recursive=True)

    if not model_paths:
        logger.warning(f"No models found in {LOCAL_RUNS_DIR}")
        return

    logger.info(f"Found {len(model_paths)} models. Starting deployment...")

    for local_path in model_paths:
        # Extract run name from the path
        # local_path: runs/detect/yolo_run1/weights/best.pt
        # parts: ['runs', 'detect', 'yolo_run1', 'weights', 'best.pt']
        parts = os.path.normpath(local_path).split(os.sep)

        if len(parts) >= 3:
            # The run name is the parent of the 'weights' folder
            run_name = parts[-3]
            remote_filename = f"{run_name}.pt"
            remote_path = f"{REMOTE_USER}@{REMOTE_HOST}:{REMOTE_DIR}/{remote_filename}"

            logger.info(f"Deploying: {run_name} -> {remote_path}")

            try:
                subprocess.run(["scp", local_path, remote_path], check=True)
                logger.info(f"Successfully deployed {remote_filename}")
            except subprocess.CalledProcessError as e:
                logger.error(f"Failed to deploy {run_name}: {e}")
        else:
            logger.warning(f"Skipping malformed path: {local_path}")

    logger.info("Deployment complete.")


if __name__ == "__main__":
    deploy_models()
