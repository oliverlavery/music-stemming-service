# AI Music Stemming Service

A network-accessible music source separation service built around [Demucs-MLX](https://github.com/CVue/demucs-mlx). It exposes a FastAPI server that agents in VMs, Docker containers, and other machines can call over the network, and provides a drop-in Python client + CLI that feel just like using `demucs-mlx` locally.

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│ Host (Apple Silicon)                                           │
│  ┌─────────────────┐    ┌─────────────────────────────────────┐│
│  │ FastAPI Server  │────│ Demucs-MLX (MLX GPU accelerated)     ││
│  │ 0.0.0.0:8787    │    │                                     ││
│  └─────────────────┘    └─────────────────────────────────────┘│
└────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
   ┌────▼────┐         ┌─────▼─────┐        ┌──────▼─────┐
   │ Docker  │         │  VM/LXC   │        │ Remote dev │
   │ Agent   │         │  Agent    │        │   laptop   │
   └─────────┘         └───────────┘        └────────────┘
        demucs-mlx-remote (CLI + Python library)
```

## Quick Start

### 1. Start the server

```bash
cd ~/src/music-stemming-service
source venv/bin/activate
python server/main.py
```

Or install as a launchd service (macOS) so it starts at boot:

```bash
./setup-launchd.sh install
```

### 2. Check health

```bash
curl http://localhost:8787/health
```

### 3. Separate a track via CLI

```bash
demucs-mlx-remote song.mp3 -o ./stems
```

### 4. Use the Python library

```python
from demucs_mlx_client import DemucsMLXClient

client = DemucsMLXClient("http://192.168.1.50:8787")
result = client.separate("song.mp3", output_dir="./stems")
print(f"Got {len(result.stems)} stems")
```

## Project Layout

```
.
├── server/              FastAPI + Demucs-MLX service
│   ├── main.py          API endpoints, job manager, separator
│   └── requirements.txt
├── pip-package/         Python client library & CLI
│   ├── setup.py
│   └── src/demucs_mlx_client/
│       ├── __init__.py
│       ├── client.py    Synchronous httpx client
│       ├── cli.py       demucs-mlx-remote CLI
│       └── exceptions.py
├── docs/                Detailed docs (API, CLI, deployment)
├── tests/               pytest suite (client, server, integration)
├── build_package.py     VM deploy helper (builds a deployable artifact)
├── packager.py          Standalone archive builder
└── setup-launchd.sh     macOS service installer
```

## Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4) for MLX GPU acceleration
- Python 3.10+ (tested on 3.14)
- `demucs-mlx` and `mlx` (installed automatically in venv)

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Server health, MLX availability, model count |
| GET | `/models` | List available separation models |
| GET | `/models/{name}` | Model metadata (sources list) |
| POST | `/separate` | Upload audio + separate (blocks until done) |
| GET | `/jobs` | List jobs |
| GET | `/jobs/{id}` | Job status + stem metadata |
| DELETE | `/jobs/{id}` | Remove job and clean files |
| GET | `/download/{id}/{stem}` | Download one stem WAV |
| GET | `/download-all/{id}` | Download all stems as ZIP |

## Environment Variables

### Server

| Variable | Default | Description |
|----------|---------|-------------|
| `DEMUCS_MLX_HOST` | `0.0.0.0` | Bind address |
| `DEMUCS_MLX_PORT` | `8787` | Listen port |
| `DEMUCS_MLX_MODEL` | `htdemucs` | Default model |
| `DEMUCS_MLX_WORKERS` | `1` | Thread pool workers |
| `DEMUCS_MLX_UPLOAD_DIR` | `/tmp/demucs-mlx-uploads` | Upload staging |
| `DEMUCS_MLX_OUTPUT_DIR` | `/tmp/demucs-mlx-outputs` | Output staging |
| `DEMUCS_MLX_MAX_UPLOAD_SIZE_MB` | `500` | Max upload MB |

### Client / CLI

| Variable | Default | Description |
|----------|---------|-------------|
| `DEMUCS_MLX_SERVER_URL` | `http://localhost:8787` | Full server URL |
| `DEMUCS_MLX_SERVER_HOST` | `localhost` | Host shorthand |
| `DEMUCS_MLX_SERVER_PORT` | `8787` | Port shorthand |

## Client Installation

```bash
cd pip-package
pip install -e ".[dev]"
```

## Deployment to VMs / Containers

Run `python build_package.py` to produce a self-contained tarball with the client library + a VM-specific README explaining how agents should invoke the service.

## Testing

```bash
cd tests
pytest -v
```

## License

MIT
