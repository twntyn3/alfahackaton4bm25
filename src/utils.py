"""Utility functions for the RAG pipeline."""
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Mitigate CUDA memory fragmentation on smaller GPUs (see PyTorch docs)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None  # type: ignore

try:
    from flashrag.utils.utils import GPUMisconfigurationError, ensure_cuda_device, get_device
except ModuleNotFoundError as exc:  # pragma: no cover - runtime environment specific
    project_root = Path(__file__).resolve().parent.parent
    flashrag_root = project_root / "FlashRAG"
    if str(flashrag_root) not in sys.path:
        sys.path.insert(0, str(flashrag_root))
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    try:
        from flashrag.utils.utils import GPUMisconfigurationError, ensure_cuda_device, get_device
    except ModuleNotFoundError as inner_exc:  # pragma: no cover - runtime environment specific
        if inner_exc.name == "torch":
            class GPUMisconfigurationError(RuntimeError):
                """Fallback error when torch is unavailable."""

            def ensure_cuda_device(device_index: int) -> None:
                raise GPUMisconfigurationError(
                    "PyTorch is required for CUDA operations but is not installed in the current environment."
                )

            def get_device() -> str:
                raise GPUMisconfigurationError(
                    "PyTorch is required for CUDA operations but is not installed in the current environment."
                )
        else:
            raise

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True  # force reconfiguration
)
logger = logging.getLogger(__name__)

# ensure immediate flushing
for handler in logger.handlers:
    handler.flush()
sys.stdout.flush()


def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file and return list of dictionaries."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse line in {file_path}: {e}")
    return data


def save_jsonl(data: List[Dict[str, Any]], file_path: str) -> None:
    """Save list of dictionaries to JSONL file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def get_timestamp() -> str:
    """Get current timestamp in format YYYYMMDD_HHMMSS."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def validate_corpus_format(doc: Dict[str, Any]) -> bool:
    """Validate that document has required fields."""
    return "id" in doc and "contents" in doc and isinstance(doc["contents"], str)


def validate_chunk_format(chunk: Dict[str, Any]) -> bool:
    """Validate that chunk has required fields."""
    required = ["id", "contents"]
    return all(field in chunk for field in required) and isinstance(chunk["contents"], str)


def _parse_cuda_device(requested: str) -> Optional[int]:
    """Extract CUDA device index from string like 'cuda' or 'cuda:1'."""
    if torch is None or not torch.cuda.is_available():
        return None
    if requested == "cuda":
        try:
            return torch.cuda.current_device()
        except Exception:
            return 0
    if ":" in requested:
        try:
            return int(requested.split(":", 1)[1])
        except ValueError:
            return None
    return None


from typing import Optional
import logging

logger = logging.getLogger(__name__)

def resolve_device(device: Optional[str] = None) -> str:
    """
    Локальный хак для разработки/отладки на машине без CUDA (Mac и т.п.).
    Всегда возвращаем 'cpu' и НИКОГДА не бросаем GPUMisconfigurationError.
    """
    if device is None or device == "auto":
        logger.info("Device auto-detection: forcing CPU for local run.")
        return "cpu"

    dev = str(device).lower()
    if dev.startswith("cuda") or dev.startswith("gpu"):
        logger.warning(
            f"CUDA/GPU device '{device}' запрошен, но в локальном режиме принудительно используем CPU."
        )
        return "cpu"

    # Всё остальное тоже считаем CPU
    logger.info(f"Using explicit device '{device}', but mapping it to CPU for local run.")
    return "cpu"



def supports_fp16(device: str) -> bool:
    """Return True if the runtime supports fp16 on the specified device."""
    if torch is None:
        return False
    if not device.startswith("cuda"):
        return False
    try:
        idx = _parse_cuda_device(device) or 0
        major, minor = torch.cuda.get_device_capability(idx)
        return major >= 6  # Pascal+ have native fp16 support
    except Exception:  # pragma: no cover - depends on hardware
        return False

