# Demucs-MLX Client

Python client and CLI for the Demucs-MLX remote music stem separation service.

## Install

```bash
pip install -e ".[dev]"
```

## CLI Usage

```bash
demucs-mlx-remote song.mp3 -o ./stems
demucs-mlx-remote --health-check
demucs-mlx-remote --list-models
```

## Library Usage

```python
from demucs_mlx_client import DemucsMLXClient

client = DemucsMLXClient("http://server:8000")
result = client.separate("song.mp3", output_dir="./stems")
```
