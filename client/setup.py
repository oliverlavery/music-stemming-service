#!/usr/bin/env python3
from setuptools import setup, find_packages

setup(
    name="demucs-mlx-client",
    version="1.0.0",
    description="Network client for Demucs-MLX music stem separation",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["httpx>=0.24.0", "tqdm>=4.65.0"],
    extras_require={"dev": ["pytest>=7.0.0", "respx>=0.20.0"]},
    entry_points={"console_scripts": ["demucs-mlx-remote=demucs_mlx_client.cli:main"]},
)