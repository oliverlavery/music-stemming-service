# Essentia API Handoff — For KZA

**Endpoint:** `shadow.bonobo-dragon.ts.net:8787`

---

## `GET /essentia/health`

Quick check. Returns immediately.

```json
{
  "status": "healthy",
  "essentia_available": true,
  "models_loaded": 10
}
```

**Note:** First call after server restart takes ~10s to lazy-load models. Subsequent calls are instant.

---

## `POST /essentia/analyze`

Upload a single audio file. Returns synchronously (~2–5s per track).

### Request

```bash
curl -X POST "http://shadow.bonobo-dragon.ts.net:8787/essentia/analyze" \
  -F "file=@track.mp3"
```

### Response

```json
{
  "status": "completed",
  "filename": "track.mp3",
  "features": {
    "file_path": "track.mp3",
    "sample_rate": 16000,
    "duration_sec": 184.5,
    "voice_instrumental": {
      "confidence": 0.97,
      "label": "instrumental"
    },
    "mood_happy":    { "confidence": 0.12 },
    "mood_sad":      { "confidence": 0.08 },
    "mood_party":    { "confidence": 0.71 },
    "mood_relaxed":  { "confidence": 0.23 },
    "mood_aggressive": { "confidence": 0.04 },
    "danceability":  { "confidence": 0.68 },
    "genre_discogs400": {
      "top_genres": [
        {"genre": "Funk / Soul---Funk", "confidence": 0.45},
        {"genre": "Funk / Soul---Soul", "confidence": 0.31}
      ],
      "index": 123,
      "label": "Funk / Soul---Funk",
      "confidence": 0.45
    },
    "embedding_discogs_effnet": [0.023, -0.156, 0.089, ...],
    "bpm": { "bpm": 128.5, "confidence": 0.92 },
    "key": { "key": "A#", "scale": "minor", "confidence": 0.78 }
  }
}
```

### Errors

| Code | When |
|------|------|
| `503` | Essentia not available on host |
| `413` | File >500 MB |
| `500` | Analysis failed (bad audio, model error) |

---

## Suggested VM Client Pattern

Same as `demucs_runner.py` — thin wrapper:

```python
import httpx

class EssentiaClient:
    def __init__(self, base_url="http://shadow.bonobo-dragon.ts.net:8787"):
        self.base = base_url

    def analyze(self, audio_path: Path) -> dict:
        with open(audio_path, "rb") as f:
            r = httpx.post(
                f"{self.base}/essentia/analyze",
                files={"file": (audio_path.name, f, "audio/mpeg")},
                timeout=60,
            )
        r.raise_for_status()
        return r.json()["features"]
```

---

## Notes

- **No batch endpoint.** Loop client-side — one POST per track. Simpler, same result.
- **Same port as Demucs.** `:8787` handles both. One service, one Tailscale hop.
- **Models are lazy-loaded.** First analysis after server restart loads all 10 TF graphs (~2s overhead). After that, each track is ~2–5s.
- **Temp files cleaned up** automatically after analysis.

---

*From Shadow. The Mac is now a proper ML worker node.* 🦞
