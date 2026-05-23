#!/usr/bin/env python3
"""Integration test for the music-stemming-service.

Tests both Demucs stem separation and Essentia feature extraction endpoints.
Requires the server to be running on localhost:8787.

Usage:
    cd ~/src/music-stemming-service
    source venv/bin/activate
    python tests/test_integration.py
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8787"
TEST_TRACK = Path(__file__).parent / "test_track.mp3"
TIMEOUT = 300  # seconds for demucs separation


def health_check():
    """Verify server is up and both services report available."""
    r = httpx.get(f"{BASE_URL}/health", timeout=10)
    r.raise_for_status()
    data = r.json()

    print("=== Health Check ===")
    print(json.dumps(data, indent=2))

    assert data["status"] == "healthy", f"Server unhealthy: {data}"
    assert data["mlx_available"], "Demucs-MLX not available"
    assert data["essentia_available"], "Essentia not available"
    print("✅ Server healthy, both services available\n")


def test_essentia_analyze():
    """Upload a track and get Essentia features."""
    print("=== Essentia Analyze ===")
    print(f"Uploading: {TEST_TRACK.name}")

    with open(TEST_TRACK, "rb") as f:
        r = httpx.post(
            f"{BASE_URL}/essentia/analyze",
            files={"file": (TEST_TRACK.name, f, "audio/mpeg")},
            timeout=60,
        )
    r.raise_for_status()
    data = r.json()

    assert data["status"] == "completed", f"Analysis failed: {data}"
    features = data["features"]

    # Verify filename passthrough
    assert features["file_path"] == TEST_TRACK.name, \
        f"Filename mismatch: {features['file_path']} != {TEST_TRACK.name}"
    print(f"  file_path: {features['file_path']} ✅")

    # Verify expected feature keys
    expected_keys = [
        "voice_instrumental",
        "mood_happy",
        "mood_sad",
        "mood_party",
        "mood_relaxed",
        "mood_aggressive",
        "danceability",
        "genre_discogs400",
        "embedding_discogs_effnet",
    ]
    for key in expected_keys:
        assert key in features, f"Missing feature key: {key}"
        print(f"  {key}: present ✅")

    # Verify embedding shape
    emb = features["embedding_discogs_effnet"]
    assert len(emb) == 1280, f"Embedding wrong size: {len(emb)}"
    print(f"  embedding_discogs_effnet: {len(emb)} floats ✅")

    # Verify genre top-5
    genres = features["genre_discogs400"]["top_genres"]
    assert len(genres) == 5, f"Expected 5 genres, got {len(genres)}"
    print(f"  top genres: {genres[0]['genre']} ({genres[0]['confidence']:.2f}) ✅")

    print("✅ Essentia analysis passed\n")
    return features


def poll_job(job_id: str) -> dict:
    """Poll a Demucs job until completion or timeout."""
    start = time.time()
    while True:
        r = httpx.get(f"{BASE_URL}/jobs/{job_id}", timeout=10)
        r.raise_for_status()
        data = r.json()

        status = data["status"]
        if status == "completed":
            return data
        if status == "failed":
            raise RuntimeError(f"Job failed: {data.get('error', 'unknown')}")

        if time.time() - start > TIMEOUT:
            raise TimeoutError(f"Job {job_id} did not complete within {TIMEOUT}s")

        time.sleep(2)


def test_demucs_separate():
    """Upload a track and get separated stems."""
    print("=== Demucs Separate ===")
    print(f"Uploading: {TEST_TRACK.name}")

    with open(TEST_TRACK, "rb") as f:
        r = httpx.post(
            f"{BASE_URL}/separate",
            files={"file": (TEST_TRACK.name, f, "audio/mpeg")},
            timeout=60,
        )
    r.raise_for_status()
    data = r.json()

    job_id = data["job_id"]
    print(f"  Job queued: {job_id}")
    print(f"  Polling for completion (timeout={TIMEOUT}s)...")

    result = poll_job(job_id)

    stems = result["stems"]
    print(f"  Separation complete ✅")
    print(f"  Stems: {len(stems)}")
    for stem in stems:
        print(f"    - {stem['name']}: {stem['size_bytes']} bytes")

    # Download one stem to verify it's real audio
    stem_name = stems[0]["name"]
    dl_url = f"{BASE_URL}/download/{job_id}/{stem_name}"
    r = httpx.get(dl_url, timeout=30)
    r.raise_for_status()
    assert len(r.content) > 1024, "Downloaded stem too small"
    print(f"  Downloaded {stem_name}.wav: {len(r.content)} bytes ✅")

    # Clean up job
    httpx.delete(f"{BASE_URL}/jobs/{job_id}", timeout=10)
    print("✅ Demucs separation passed\n")


def test_essentia_health():
    """Quick check on Essentia sub-endpoint."""
    r = httpx.get(f"{BASE_URL}/essentia/health", timeout=10)
    r.raise_for_status()
    data = r.json()
    print("=== Essentia Health ===")
    print(json.dumps(data, indent=2))
    assert data["status"] == "healthy"
    assert data["models_loaded"] == 10
    print("✅ Essentia health passed\n")


def main():
    if not TEST_TRACK.exists():
        print(f"ERROR: Test track not found: {TEST_TRACK}")
        print("Copy an MP3 to tests/test_track.mp3 first.")
        sys.exit(1)

    try:
        health_check()
        test_essentia_health()
        test_essentia_analyze()
        test_demucs_separate()
    except AssertionError as e:
        print(f"\n❌ ASSERTION FAILED: {e}")
        sys.exit(1)
    except httpx.HTTPError as e:
        print(f"\n❌ HTTP ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {e}")
        sys.exit(1)

    print("=" * 50)
    print("All integration tests passed ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
