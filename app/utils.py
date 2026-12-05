"""AquaVision Utility Functions
Helper utilities for device selection, timing, and file exports.
"""

import io
import time
from pathlib import Path
from typing import Tuple, Union
import numpy as np
import torch
from PIL import Image


def get_default_device() -> str:
    """Return 'cuda' if GPU is available and initialized, else 'cpu'."""
    if torch.cuda.is_available():
        try:
            _ = torch.cuda.get_device_name(0)
            return "cuda"
        except Exception:
            return "cpu"
    return "cpu"


def get_device_info() -> dict:
    """Return dictionary of PyTorch and hardware device details."""
    device = get_default_device()
    info = {
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    return info


class Timer:
    """Context manager and manual timer for measuring execution durations."""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.elapsed_sec = 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self):
        self.start_time = time.perf_counter()
        self.end_time = None

    def stop(self) -> float:
        if self.start_time is not None:
            self.end_time = time.perf_counter()
            self.elapsed_sec = self.end_time - self.start_time
        return self.elapsed_sec


def image_to_bytes(image: Union[Image.Image, np.ndarray], format: str = "PNG") -> bytes:
    """Convert a PIL Image or uint8 RGB numpy array into encoded image bytes."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        image = Image.fromarray(image)

    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """Ensure directory exists and return Path object."""
    path = Path(dir_path)
    path.mkdir(parents=True, exist_ok=True)
    return path
