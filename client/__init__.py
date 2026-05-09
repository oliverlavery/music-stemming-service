"""
demucs-mlx-remote: Remote client for Demucs-MLX music stem separation service.

This package provides a Python client and CLI for the Demucs-MLX music stemming
service, allowing you to offload audio source separation to a remote Apple Silicon
Mac running the Demucs-MLX server.

Quick Start
-----------

CLI usage::

    $ demucs-mlx-remote song.mp3
    $ demucs-mlx-remote song.mp3 -o ./stems -n htdemucs_6s
    $ demucs-mlx-remote --health-check

Python API::

    from demucs_mlx_remote import DemucsMLXClient
    
    client = DemucsMLXClient("http://your-mac-ip:8000")
    result = client.separate("song.mp3", output_dir="./stems")
    
    for stem in result.stems:
        print(f"{stem.name}: {stem.local_path}")

Environment Variables
---------------------

DEMUCS_MLX_SERVER_URL : str
    Server URL (default: http://localhost:8000)
DEMUCS_MLX_SERVER_HOST : str
    Server host (default: localhost)
DEMUCS_MLX_SERVER_PORT : str
    Server port (default: 8000)
"""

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
