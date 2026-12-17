"""Domain-specific exception hierarchy for MY CODER."""


class MyCoderError(Exception):
    """Base exception for all MY CODER application errors."""


class ConfigurationError(MyCoderError):
    """Raised when configuration loading, saving, or validation fails."""


class SecurityViolationError(MyCoderError):
    """Raised when an operation violates filesystem or safety policies."""


class DatabaseError(MyCoderError):
    """Raised when SQLite persistence encounters an error."""


class InvalidStateTransitionError(MyCoderError):
    """Raised when a task state machine transition is not permitted."""


class OllamaError(MyCoderError):
    """Base exception for Ollama client and model operations."""


class OllamaConnectionError(OllamaError):
    """Raised when MY CODER cannot reach the local Ollama service."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama HTTP request exceeds its configured timeout."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested Ollama model is not installed locally."""


class OllamaOutOfMemoryError(OllamaError):
    """Raised when Ollama reports insufficient RAM or VRAM to load/run a model."""


class TaskExecutionError(MyCoderError):
    """Raised when an automation task fails during execution."""


class EmergencyStopError(MyCoderError):
    """Raised when execution is halted immediately by Emergency Stop."""
