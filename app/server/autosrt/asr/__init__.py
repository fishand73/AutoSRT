"""ASR engine abstractions, model management, and N100-optimized implementations."""

from .base import AsrEngineError, AsrEngineManager, AsrResult, BaseAsrEngine
from .diarizer import DiarizationResult, cluster_speaker_embeddings, diarize_cues
from .model_manager import MODEL_CATALOG, ModelManager

__all__ = [
    "AsrEngineError",
    "AsrEngineManager",
    "AsrResult",
    "BaseAsrEngine",
    "DiarizationResult",
    "MODEL_CATALOG",
    "ModelManager",
    "cluster_speaker_embeddings",
    "diarize_cues",
]
