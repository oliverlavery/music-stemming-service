# API Reference

## HTTP API

The server exposes a standard REST API over HTTP. All responses are JSON unless downloading files.

### Authentication

Currently unauthenticated (trusted network / VPN / WireGuard recommended). Add an API key middleware in `server/main.py` if needed.

### Endpoints

#### `GET /health`

**Response**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "models_available": 8,
  "active_jobs": 2,
  "mlx_available": true,
  "default_model": "htdemucs"
}
```

#### `GET /models`

**Response**
```json
{
  "models": [
    {"name": "htdemucs", "description": "Source separation model"},
    {"name": "htdemucs_6s", "description": "6-source HTDemucs"}
  ]
}
```

#### `GET /models/{model_name}`

Returns metadata including the list of source stems this model produces.

**Response**
```json
{
  "name": "htdemucs",
  "description": "Source separation model",
  "sources": ["drums", "bass", "other", "vocals"]
}
```

#### `POST /separate`

Upload an audio file and run separation.

**Form fields**
- `file` (required): Audio file (mp3, wav, flac, etc.)
- `model`: Model name (default: `htdemucs`)
- `segment`: Segment length in seconds
- `overlap`: Overlap ratio (0.0–1.0)
- `shifts`: Number of random shifts for better quality
- `seed`: Random seed
- `batch_size`: MLX batch size (default: 8)
- `no_split`: Disable chunk splitting (`true`/`false`)

**Response**
```json
{
  "job_id": "uuid",
  "status": "completed",
  "stems": [
    {
      "name": "vocals",
      "filename": "vocals.wav",
      "size_bytes": 4234242,
      "download_url": "/download/uuid/vocals"
    }
  ],
  "error": null
}
```

#### `GET /jobs`

Query param `status` optional (pending, processing, completed, failed).

#### `GET /jobs/{job_id}`

Full job status with stem metadata.

#### `DELETE /jobs/{job_id}`

Remove job and delete uploaded + output files.

#### `GET /download/{job_id}/{stem_name}`

Download a single stem WAV file.

#### `GET /download-all/{job_id}`

Download all stems as a ZIP archive.

## Python Client API

### `DemucsMLXClient`

```python
from demucs_mlx_client import DemucsMLXClient

client = DemucsMLXClient("http://server:8787", timeout=600.0)
```

### `client.separate(path, **kwargs)`

Upload, process, optionally download stems.

```python
result = client.separate(
    "song.mp3",
    output_dir="./stems",
    model="htdemucs_6s",
    shifts=2,
    wait=True,        # block until done (default)
)
```

Returns a `SeparationResult`.

### `client.download_stems(result, dest_dir)`

Download all stems from a completed result.

### `client.download_all_zip(job_id, dest_path)`

Download everything as a ZIP.

### `client.status(job_id)`

Poll a non-blocking job.

### Exceptions

- `NetworkError` — cannot reach server
- `ServerError` — 5xx from server
- `ValidationError` — bad parameters
- `JobFailedError` — separation failed on server

## CLI Reference

```
demucs-mlx-remote [-h] [input] [-o OUTPUT] [-n MODEL]
                  [--host HOST] [--port PORT]
                  [--shifts SHIFTS] [--overlap OVERLAP]
                  [--segment SEGMENT] [--seed SEED]
                  [--batch-size BATCH_SIZE] [--no-split]
                  [--health-check] [--list-models]
                  [--job-status JOB_ID] [--download-zip JOB_ID]
                  [--download-dest DEST] [--no-wait] [-v]
```

### Examples

```bash
# Basic separation
demucs-mlx-remote song.mp3

# Custom model and output
demucs-mlx-remote song.mp3 -o ./stems -n htdemucs_6s

# Check server
demucs-mlx-remote --health-check

# Submit without waiting
demucs-mlx-remote song.mp3 --no-wait
# Later...
demucs-mlx-remote --job-status <JOB_ID>

# Download all stems as zip
demucs-mlx-remote --download-zip <JOB_ID> --download-dest ./archive.zip
```
