"""Tests for the Demucs-MLX client library."""

import json
from pathlib import Path

import httpx
import pytest

from demucs_mlx_client import (
    DemucsMLXClient,
    DemucsMLXError,
    JobFailedError,
    NetworkError,
    ServerError,
    ValidationError,
)

# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    return DemucsMLXClient("http://testserver", timeout=30.0)


# ── Health ──────────────────────────────────────────────────────────────────


def test_server_health_ok(client, httpx_mock):
    raw = {
        "status": "healthy",
        "version": "1.0.0",
        "models_available": 8,
        "active_jobs": 0,
        "mlx_available": True,
    }
    httpx_mock.add_response(url="http://testserver/health", json=raw)
    assert client.server_health() == raw


def test_server_health_network_error(client):
    """Without mocking the endpoint, httpx raises a connection error."""
    with pytest.raises(NetworkError):
        client.server_health()


# ── Models ──────────────────────────────────────────────────────────────────


def test_list_models(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/models",
        json={"models": [{"name": "htdemucs", "description": "Default"}]},
    )
    models = client.list_models()
    assert models == {"htdemucs": "Default"}


def test_model_info(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/models/htdemucs",
        json={"name": "htdemucs", "sources": ["drums", "bass", "other", "vocals"]},
    )
    info = client.model_info("htdemucs")
    assert info["sources"] == ["drums", "bass", "other", "vocals"]


# ── Separation (blocking) ───────────────────────────────────────────────────


def test_separate_success(client, httpx_mock, tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt")

    job_id = "test-job-1"
    # POST /separate returns queued
    httpx_mock.add_response(
        method="POST",
        url="http://testserver/separate",
        json={
            "job_id": job_id,
            "status": "pending",
            "message": "Job queued",
        },
    )
    # Poll chain
    httpx_mock.add_response(
        url=f"http://testserver/jobs/{job_id}",
        json={"job_id": job_id, "status": "processing", "stems": [], "error": None},
    )
    httpx_mock.add_response(
        url=f"http://testserver/jobs/{job_id}",
        json={
            "job_id": job_id,
            "status": "completed",
            "stems": [
                {
                    "name": "vocals",
                    "filename": "vocals.wav",
                    "size_bytes": 42,
                    "download_url": f"/download/{job_id}/vocals",
                }
            ],
            "error": None,
        },
    )
    # Download stem
    httpx_mock.add_response(
        url=f"http://testserver/download/{job_id}/vocals",
        content=b"fake-wav-data",
    )

    result = client.separate(str(audio), output_dir=str(tmp_path / "out"), poll_interval=0.01)
    assert result.status == "completed"
    assert len(result.stems) == 1
    assert result.stems[0].name == "vocals"
    dest = tmp_path / "out" / "vocals.wav"
    assert dest.exists()
    assert dest.read_bytes() == b"fake-wav-data"


def test_separate_file_not_found(client, tmp_path):
    with pytest.raises(ValidationError, match="not found"):
        client.separate(str(tmp_path / "nope.wav"))


def test_separate_job_failed(client, httpx_mock, tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    job_id = "fail-job"
    httpx_mock.add_response(
        method="POST",
        url="http://testserver/separate",
        json={"job_id": job_id, "status": "pending", "message": "Job queued"},
    )
    httpx_mock.add_response(
        url=f"http://testserver/jobs/{job_id}",
        json={"job_id": job_id, "status": "failed", "stems": [], "error": "Memory error"},
    )
    with pytest.raises(JobFailedError, match="Memory error"):
        client.separate(str(audio), output_dir=str(tmp_path / "out"), poll_interval=0.01)


def test_separate_no_wait(client, httpx_mock, tmp_path):
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    httpx_mock.add_response(
        method="POST",
        url="http://testserver/separate",
        json={"job_id": "j2", "status": "pending", "message": "Job queued"},
    )
    result = client.separate(str(audio), wait=False)
    assert result.status == "pending"
    assert result.job_id == "j2"


# ── Download helpers ────────────────────────────────────────────────────────


def test_download_stem(client, httpx_mock, tmp_path):
    httpx_mock.add_response(
        url="http://testserver/download/j3/drums",
        content=b"drums-data",
    )
    dest = client.download_stem("j3", "drums", dest_dir=str(tmp_path))
    assert dest.name == "drums.wav"
    assert dest.read_bytes() == b"drums-data"


def test_download_all_zip(client, httpx_mock, tmp_path):
    httpx_mock.add_response(
        url="http://testserver/download-all/j4",
        content=b"PK\x03\x04",  # zip magic
    )
    dest = client.download_all_zip("j4", str(tmp_path / "all.zip"))
    assert dest.exists()
    assert dest.read_bytes() == b"PK\x03\x04"


# ── Error handling ──────────────────────────────────────────────────────────


def test_500_raises_server_error(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/health", status_code=500, text="Internal Server Error"
    )
    with pytest.raises(ServerError, match="500"):
        client.server_health()


def test_422_raises_validation_error(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/health", status_code=422, text="Unprocessable Entity"
    )
    with pytest.raises(ValidationError, match="422"):
        client.server_health()


def test_404_raises_demucs_error(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/health", status_code=404, text="Not Found"
    )
    with pytest.raises(DemucsMLXError, match="404"):
        client.server_health()


# ── Job listing / status ────────────────────────────────────────────────────


def test_list_jobs(client, httpx_mock):
    httpx_mock.add_response(
        url="http://testserver/jobs",
        json={
            "jobs": [
                {"job_id": "j1", "status": "completed", "stems": [], "error": None},
            ]
        },
    )
    results = client.list_jobs()
    assert len(results) == 1
    assert results[0].job_id == "j1"


def test_delete_job(client, httpx_mock):
    httpx_mock.add_response(
        method="DELETE",
        url="http://testserver/jobs/j1",
        status_code=200,
        json={"message": "deleted"},
    )
    client.delete_job("j1")


# ── Environment fallback ────────────────────────────────────────────────────


def test_default_base_url(monkeypatch):
    monkeypatch.delenv("DEMUCS_MLX_SERVER_URL", raising=False)
    from demucs_mlx_client.client import DEFAULT_BASE_URL

    assert DEFAULT_BASE_URL == "http://localhost:8787"
