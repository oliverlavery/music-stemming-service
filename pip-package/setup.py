from setuptools import setup, find_packages

setup(
    name="demucs-mlx-client",
    version="1.0.0",
    description="Network client and CLI for Demucs-MLX music stem separation",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "httpx>=0.25.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0.0", "respx>=0.20.0", "pytest-httpx>=0.29.0"],
    },
    entry_points={
        "console_scripts": [
            "demucs-mlx-remote=demucs_mlx_client.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
    ],
)
