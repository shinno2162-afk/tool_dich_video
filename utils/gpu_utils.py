"""GPU detection and device management."""
import logging

logger = logging.getLogger(__name__)


def get_device() -> str:
    """Return 'cuda' if GPU available, else 'cpu'."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            logger.info(f"GPU detected: {name}")
            return "cuda"
    except ImportError:
        pass
    logger.info("No GPU detected, using CPU")
    return "cpu"


def get_device_info() -> dict:
    """Return detailed device info for UI display."""
    info = {"device": "cpu", "name": "CPU", "vram_gb": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["name"] = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory
            info["vram_gb"] = round(vram / 1024**3, 1)
    except ImportError:
        pass
    return info


def get_compute_type(device: str) -> str:
    """Return optimal compute type for faster-whisper."""
    if device == "cuda":
        try:
            import torch
            cap = torch.cuda.get_device_capability(0)
            if cap[0] >= 8:  # Ampere or newer
                return "float16"
            return "float16"
        except Exception:
            return "float16"
    return "int8"