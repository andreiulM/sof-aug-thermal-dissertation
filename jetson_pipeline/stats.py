import time
import threading
import logging
from typing import Dict, List, Optional
from jtop import jtop

logger = logging.getLogger(__name__)


class JetsonStatsCollector:
    """
    Clean jtop-only stats collector for NVIDIA Jetson AGX Orin.
    Requires jtop to be installed and service to be active.
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.running = False
        self.stats_history: List[Dict] = []
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def _collect_loop(self):
        try:
            with jtop() as jetson:
                while self.running and jetson.ok():
                    stats = {
                        "timestamp": time.time(),
                        "power_mode": str(
                            getattr(jetson.nvpmodel, "name", jetson.nvpmodel)
                        ),
                        "power_total": jetson.power.get("tot", {}).get("avg", 0) / 1000.0,
                        # On Orin, CPU/GPU/CV share a rail. We pull from VDD_CPU_GPU_CV and VDD_SOC
                        "power_gpu": jetson.power.get("rail", {}).get("VDD_CPU_GPU_CV", {}).get("avg", 0) / 1000.0,
                        "power_cpu": jetson.power.get("rail", {}).get("VDD_SOC", {}).get("avg", 0) / 1000.0,
                        # GPU utilization for Orin (GA10B)
                        "gpu_util": jetson.gpu.get("status", {}).get("load", 0),
                        "cpu_util": jetson.cpu.get("total", {}).get("user", 0)
                        + jetson.cpu.get("total", {}).get("system", 0),
                        # Key is 'used', not 'use'
                        "ram_util": jetson.memory.get("RAM", {}).get("used", 0)
                        / (1024**2),
                        # Temps: jtop 4.2.8 returns -256 if engine is gated. We filter these out.
                        "temp_gpu": max(0, jetson.temperature.get("GPU", {}).get("temp", 0)),
                        "temp_cpu": max(0, jetson.temperature.get("CPU", {}).get("temp", 0)),
                    }

                    with self._lock:
                        self.stats_history.append(stats)
                    time.sleep(self.interval)
        except Exception as e:
            logger.error(f"jtop collection failed: {e}")
            self.running = False

    def start(self):
        if self.running:
            return
        self.running = True
        self.stats_history = []
        self._thread = threading.Thread(target=self._collect_loop, daemon=True)
        self._thread.start()
        logger.info("Jetson Stats Collection (jtop) started.")

    def stop(self) -> List[Dict]:
        self.running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.info(f"Stats Collection stopped. Samples: {len(self.stats_history)}")
        return self.stats_history

    def get_averages(self) -> Dict:
        with self._lock:
            if not self.stats_history:
                return {}

            # Find numeric keys to average
            numeric_keys = [
                k
                for k, v in self.stats_history[0].items()
                if isinstance(v, (int, float)) and k != "timestamp"
            ]

            averages = {}
            if "power_mode" in self.stats_history[0]:
                averages["power_mode"] = self.stats_history[0]["power_mode"]

            for key in numeric_keys:
                values = [s[key] for s in self.stats_history if key in s]
                if values:
                    averages[f"avg_{key}"] = sum(values) / len(values)
                    averages[f"max_{key}"] = max(values)
            return averages

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
