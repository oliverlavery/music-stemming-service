"""demucs-mlx-client: Remote client for Demucs-MLX music stem separation service."""

__version__ = "1.0.0"
__author__ = "AI Music Stemming Service"

from .client import DemucsMLXClient, StemResult, SeparationResult
from .exceptions import (
    DemucsMLXError,
    ServerError,
    NetworkError,
    ValidationError,
    JobFailedError,
)

__all__ = [
    "DemucsMLXClient",
    "StemResult",
    "SeparationResult",
    "DemucsMLXError",
    "ServerError",
    "NetworkError",
    "ValidationError",
    "JobFailedError",
]
