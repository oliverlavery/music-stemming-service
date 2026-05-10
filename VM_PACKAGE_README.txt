# Demucs-MLX Client — VM Deployment Guide

This package lets agents in VMs, Docker containers, or remote machines use the
Demucs-MLX music stem separation service running on the macOS host.

## Quick Install

```bash
tar xzf demucs-mlx-deploy.tar.gz
cd demucs-mlx-deploy
./install.sh          # pip-installs demucs-mlx-client
```

## Point at the Server

The host runs the Demucs-MLX service on all interfaces (port 8000). Set the
URL to match your network topology:

```bash
# If VM uses host networking / bridge
export DEMUCS_MLX_SERVER_URL="http://$(route -n get default | grep gateway | awk '{print $2}'):8000"

# Or hard-code it
export DEMUCS_MLX_SERVER_URL="http://192.168.64.1:8000"
```

## CLI Usage

```bash
# Separate a track
demucs-mlx-remote song.mp3 -o ./stems

# Custom model (4 stems → 6 stems)
demucs-mlx-remote song.mp3 -o ./stems -n htdemucs_6s

# Check server health
demucs-mlx-remote --health-check

# List models
demucs-mlx-remote --list-models

# Submit and poll later
demucs-mlx-remote song.mp3 --no-wait
demucs-mlx-remote --job-status <JOB_ID>
```

## Python Library

```python
from demucs_mlx_client import DemucsMLXClient

client = DemucsMLXClient()
result = client.separate("song.mp3", output_dir="./stems", model="htdemucs")
print(f"Extracted {len(result.stems)} stems")
# ['drums', 'bass', 'other', 'vocals']
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Connection refused | Verify host firewall allows port 8000 |
| Large uploads fail | Check `DEMUCS_MLX_MAX_UPLOAD_SIZE_MB` on server |
| Slow first request | Model is downloading to host; subsequent runs are fast |

## For LLMs (API Summary)

This service wraps `demucs-mlx` in a network API. Key concepts:

- **Upload** → `POST /separate` with audio file
- **Poll** → `GET /jobs/{id}` for status (`pending` → `processing` → `completed`/`failed`)
- **Download** → `GET /download/{id}/{stem}` (WAV) or `/download-all/{id}` (ZIP)
- **Models** → `htdemucs` (4 stems), `htdemucs_6s` (6 stems), others
- **Client** → `DemucsMLXClient(base_url, timeout=600)` handles upload + poll + download

Do not try to install `demucs-mlx` inside the VM — only the lightweight client is needed.
