"""Hardware-aware Ollama model discovery and suitability scoring."""

from __future__ import annotations

import re

from ai.models import OllamaModelInfo, OllamaStatusSnapshot
from ai.ollama_client import OllamaClient
from core.exceptions import OllamaError


_EMBEDDING_HINTS = ("embed", "minilm", "bge-", "e5-", "nomic-embed", "snowflake-arctic-embed")
_CODER_HINTS = ("coder", "codellama", "deepseek-coder", "starcoder", "qwen2.5-coder", "qwen3-coder")
_INSTRUCT_HINTS = ("qwen", "llama", "mistral", "gemma", "phi", "deepseek", "command-r")

RECOMMENDED_MODELS_FOR_6GB_VRAM = (
    "qwen2.5-coder:7b",
    "llama3.1:8b",
    "qwen2.5:7b",
    "mistral:7b",
)


def parse_param_billions(param_str: str, model_name: str) -> float | None:
    """Extract approximate parameter count in billions from metadata or name."""
    for source in (param_str, model_name):
        if not source:
            continue
        match = re.search(r"(\d+(?:\.\d+)?)\s*([bBmM])\b", source)
        if match:
            num = float(match.group(1))
            unit = match.group(2).lower()
            return num / 1000.0 if unit == "m" else num
    return None


def assess_model_suitability(
    model: OllamaModelInfo,
    *,
    vram_gb: float = 6.0,
    ram_gb: float = 16.0,
) -> OllamaModelInfo:
    """Evaluate how well an installed model fits a 16 GB RAM / 6 GB VRAM Windows laptop."""
    name_lower = model.name.lower()
    if any(hint in name_lower for hint in _EMBEDDING_HINTS):
        model.is_embedding_only = True
        model.vram_fit = "not_applicable"
        model.suitability_score = 0
        model.suitability_note = "Embedding model; unsuitable for instruction orchestration."
        return model

    size_gb = model.size_gb
    params_b = parse_param_billions(model.parameter_size, model.name)
    score = 50

    # Fit check for 6 GB VRAM + 16 GB system RAM.
    if size_gb == 0:
        model.vram_fit = "unknown"
    elif size_gb <= (vram_gb - 0.8):  # <= ~5.2 GB fits cleanly in 6GB VRAM + KV cache
        model.vram_fit = "optimal"
        score += 30
    elif size_gb <= (vram_gb + 1.5):  # partial GPU/CPU offload, still usable on 16GB RAM
        model.vram_fit = "tight"
        score += 15
    elif size_gb <= (ram_gb * 0.65):
        model.vram_fit = "cpu_offload"
        score -= 10
    else:
        model.vram_fit = "too_large"
        score -= 40

    # Prefer 7B/8B-class quantized models, or compact 3B-4B models when VRAM is tight.
    if params_b is not None:
        if 6.5 <= params_b <= 9.0:
            score += 20
        elif 3.0 <= params_b < 6.5:
            score += 12
        elif params_b > 14.0:
            score -= 25

    if any(hint in name_lower for hint in _CODER_HINTS):
        score += 15
    elif any(hint in name_lower for hint in _INSTRUCT_HINTS):
        score += 8

    quant_lower = model.quantization_level.lower()
    if "q4" in quant_lower or "q5" in quant_lower:
        score += 8
    elif "fp16" in quant_lower or "f16" in quant_lower:
        score -= 15

    model.suitability_score = max(1, min(100, score))

    if model.vram_fit == "optimal":
        model.suitability_note = f"Fits 6 GB VRAM ({size_gb:.1f} GB). Good balance of speed and quality."
    elif model.vram_fit == "tight":
        model.suitability_note = f"Tight VRAM fit ({size_gb:.1f} GB); minor CPU offload possible."
    elif model.vram_fit == "cpu_offload":
        model.suitability_note = f"Heavy CPU offload ({size_gb:.1f} GB); slower on 6 GB VRAM."
    elif model.vram_fit == "too_large":
        model.suitability_note = f"Too large ({size_gb:.1f} GB) for 16 GB RAM / 6 GB VRAM; risk of OOM."
    else:
        model.suitability_note = "Size unknown; verify memory usage before long tasks."

    return model


class ModelDiscoveryService:
    """Discovers installed Ollama models and recommends a suitable local model."""

    def __init__(self, client: OllamaClient, vram_gb: float = 6.0, ram_gb: float = 16.0) -> None:
        self._client = client
        self._vram_gb = vram_gb
        self._ram_gb = ram_gb

    def inspect_environment(self, preferred_model: str = "") -> OllamaStatusSnapshot:
        """Probe local Ollama daemon, list installed models, and compute recommendation."""
        running, version, err = self._client.is_running()
        if not running:
            return OllamaStatusSnapshot(
                is_running=False,
                base_url=self._client.base_url,
                error_message=err,
                recommendation_reason=(
                    "Ollama is not running. Start Ollama locally; for 6 GB VRAM / 16 GB RAM, "
                    f"a quantized 7B/8B model such as '{RECOMMENDED_MODELS_FOR_6GB_VRAM[0]}' is recommended."
                ),
            )

        try:
            models = self._client.list_models()
        except OllamaError as exc:
            return OllamaStatusSnapshot(
                is_running=True,
                version=version,
                base_url=self._client.base_url,
                error_message=str(exc),
                recommendation_reason=(
                    f"Consider installing a quantized 7B/8B model such as '{RECOMMENDED_MODELS_FOR_6GB_VRAM[0]}'."
                ),
            )

        assessed = [
            assess_model_suitability(m, vram_gb=self._vram_gb, ram_gb=self._ram_gb)
            for m in models
        ]
        assessed.sort(key=lambda m: m.suitability_score, reverse=True)

        usable = [m for m in assessed if not m.is_embedding_only and m.vram_fit != "too_large"]
        if not usable:
            usable = [m for m in assessed if not m.is_embedding_only]

        recommended = ""
        reason = ""
        if preferred_model and any(m.name == preferred_model for m in assessed):
            chosen = next(m for m in assessed if m.name == preferred_model)
            recommended = chosen.name
            reason = f"Using configured model '{chosen.name}' ({chosen.suitability_note})"
        elif usable:
            best = usable[0]
            recommended = best.name
            reason = f"Auto-selected '{best.name}' (score {best.suitability_score}/100): {best.suitability_note}"
        else:
            reason = (
                "No suitable instruction-following model installed. "
                f"Recommended manual pull for 6 GB VRAM: `ollama pull {RECOMMENDED_MODELS_FOR_6GB_VRAM[0]}` "
                f"or `ollama pull {RECOMMENDED_MODELS_FOR_6GB_VRAM[1]}`."
            )

        return OllamaStatusSnapshot(
            is_running=True,
            version=version,
            base_url=self._client.base_url,
            models=assessed,
            recommended_model=recommended,
            recommendation_reason=reason,
        )
