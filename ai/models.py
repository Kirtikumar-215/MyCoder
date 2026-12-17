"""Data models for local Ollama discovery, capabilities, and inference responses."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class OllamaModelInfo:
    """Metadata and hardware suitability assessment for an installed Ollama model."""

    name: str
    size_bytes: int = 0
    parameter_size: str = ""
    quantization_level: str = ""
    family: str = ""
    modified_at: str = ""
    is_embedding_only: bool = False
    vram_fit: str = "unknown"  # "optimal", "tight", "cpu_offload", "too_large"
    suitability_score: int = 0
    suitability_note: str = ""
    details: dict = field(default_factory=dict)

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / (1024 ** 3), 2) if self.size_bytes > 0 else 0.0


@dataclass(slots=True)
class OllamaStatusSnapshot:
    """Point-in-time status of the local Ollama daemon and installed models."""

    is_running: bool
    version: str = ""
    base_url: str = "http://127.0.0.1:11434"
    models: list[OllamaModelInfo] = field(default_factory=list)
    recommended_model: str = ""
    recommendation_reason: str = ""
    error_message: str = ""


@dataclass(slots=True)
class OllamaTestResult:
    """Result of testing connectivity and inference on a specific model."""

    success: bool
    model: str
    latency_ms: int
    response_preview: str = ""
    error_type: str = ""
    error_message: str = ""
